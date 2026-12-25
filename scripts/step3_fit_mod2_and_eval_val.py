"""Step 3: Fit Module 2 on TRAIN split (ODE-filtered Ridge) and benchmark full FDI-BMS on VAL split."""

from pathlib import Path
import time
import numpy as np
import pandas as pd

from fdi_bms import CellParams, FDIBMS, FaultMode, ObserverConfig, ProtectionConfig
from fdi_bms.kit_loader import load_kit_cell
from fdi_bms.module1_resistance import OnlineResistanceAnchor
from fdi_bms.module2_ec_heat import BoundedECHeatCompensator


def healthy_mask_no_rig_faults(data) -> np.ndarray:
    """Exclude known KIT rig hardware faults strictly when measuring healthy FAR or fitting Module 2."""
    days = data.time_s / 86400.0
    ok = data.valid_mask.copy()
    ok &= ~((days >= 44.0) & (days <= 50.0))  # Nov 2022 dew-point shutdown
    if data.t_amb_nominal_c == 25.0:
        ok &= days < 190.0                    # Apr 2023 Pool 2 Peltier failure
    # Exclude unmarked EOL room-temp storage rests
    ok &= ~((np.abs(data.i_a) < 0.05) & (np.abs(data.t_surf_c - data.t_amb_nominal_c) > 8.0))
    return ok


def fit_module2_on_train(catalog: pd.DataFrame, cell: CellParams, obs_cfg: ObserverConfig) -> BoundedECHeatCompensator:
    train_hc = catalog[
        (catalog["split"] == "train") & (catalog["corpus"] == "cyclic") & (catalog["age_chg_rate"] >= 1.0)
    ].drop_duplicates("protocol_id")

    mod2 = BoundedECHeatCompensator(cell, obs_cfg, n_knots=11)
    m = len(mod2.knots) + 1
    xtx = np.zeros((m, m), dtype=np.float64)
    xty = np.zeros(m, dtype=np.float64)
    total_pts = 0

    print(f"[1] Fitting Module 2 (ODE-filtered Ridge) on {len(train_hc)} healthy TRAIN high-C cells...")
    for _, row in train_hc.iterrows():
        t_pool = float(row["age_temp_C"])
        data = load_kit_cell(row["path_30s"], row["cell_id"], t_pool)
        clean = healthy_mask_no_rig_faults(data)

        # Estimate cell's BoL resting bath offset from first 500 clean rest points
        rest_idx = np.where(clean & (np.abs(data.i_a) < 0.05))[0][:500]
        t_amb_eff = float(np.median(data.t_surf_c[rest_idx])) if len(rest_idx) >= 10 else t_pool

        # Run Module 1 online to obtain realistic Q_Joule(t) (zero OCV lookup!)
        m1 = OnlineResistanceAnchor(cell, obs_cfg)
        n = len(data.time_s)
        dt = np.diff(data.time_s, prepend=data.time_s[0])
        dt[0] = 30.0
        q_joule = np.zeros(n, dtype=np.float64)
        for k in range(n):
            if not clean[k]:
                continue
            if data.segment_start[k] or dt[k] <= 0.0 or dt[k] > 600.0:
                m1.reset_step_history()
                continue
            est = m1.step(float(data.i_a[k]), float(data.v_v[k]), float(data.t_surf_c[k]), float(dt[k]))
            q_joule[k] = est.q_joule_w

        # Reconstruct Coulomb-counted SOC (0..1) anchored only at rest endpoints (same as runtime)
        soc_01 = np.clip(data.soc_ref_pct / 100.0, 0.0, 1.0)
        psi, y_res = mod2.build_filtered_design_matrix(
            data.i_a, soc_01, data.t_surf_c, q_joule, t_amb_eff, dt, data.segment_start, clean
        )
        active = clean & (~data.segment_start) & (np.abs(data.i_a) >= 0.5) & (np.abs(y_res) < 8.0)
        if np.sum(active) < 200:
            continue

        P_a = psi[active]
        y_a = y_res[active]
        xtx += P_a.T @ P_a
        xty += P_a.T @ y_a
        total_pts += int(np.sum(active))

    mod2.solve_ridge_from_normal_equations(xtx, xty, ridge_alpha=1.0e4, smooth_alpha=5.0e4)
    mod2.save_weights("outputs/module2_weights.npz")
    print(f"    Fitted on {total_pts:,} active TRAIN points.")
    print(f"    Learned dU/dT knots [mV/K]: {np.round(mod2.s_knots_v_k * 1e3, 3)}")
    print(f"    Learned c_pol_ohm         : {mod2.c_pol_ohm * 1e3:.2f} mOhm")
    return mod2


def evaluate_val_cell(
    row: pd.Series,
    cell: CellParams,
    obs_cfg: ObserverConfig,
    prot_cfg: ProtectionConfig,
    weights_path: str,
    use_2s: bool = False,
    nrows: int | None = None,
) -> dict:
    path = row["path_2s"] if (use_2s and row["path_2s"]) else row["path_30s"]
    t_pool = float(row["age_temp_C"])
    ref_cu = row["path_30s"] if (use_2s and row["path_30s"]) else None
    data = load_kit_cell(path, row["cell_id"], t_pool, nrows=nrows, checkup_ref_csv=ref_cu)
    healthy = healthy_mask_no_rig_faults(data)

    # First valid temperature for initialization
    first_v = np.where(healthy)[0]
    t_init = float(data.t_surf_c[first_v[0]]) if len(first_v) > 0 else t_pool
    soc_init = float(np.clip(data.soc_ref_pct[first_v[0]] / 100.0, 0.0, 1.0)) if len(first_v) > 0 else 0.5

    bms = FDIBMS(cell=cell, obs_cfg=obs_cfg, prot_cfg=prot_cfg, t_init_c=t_init, soc_init=soc_init)
    bms.mod2.load_weights(weights_path)

    n = len(data.time_s)
    innov_sq_sum = 0.0
    innov_count = 0
    cnt_cool = 0
    cnt_exo = 0
    cnt_amb = 0
    cnt_aged = 0
    r_est_arr = np.full(n, np.nan, dtype=np.float64)

    t0 = time.perf_counter()
    prev_k = -1
    for k in range(n):
        if not healthy[k]:
            prev_k = -1
            continue
        if prev_k < 0 or data.segment_start[k]:
            bms.reset_thermal_after_gap(float(data.t_surf_c[k]))
            prev_k = k
            continue
        dt = float(data.time_s[k] - data.time_s[prev_k])
        prev_k = k
        if dt <= 0.0 or dt > 600.0:
            bms.reset_thermal_after_gap(float(data.t_surf_c[k]))
            continue

        out = bms.step(float(data.i_a[k]), float(data.v_v[k]), float(data.t_surf_c[k]), t_pool, dt)
        r_est_arr[k] = out.res.r_ref_25c_ohm * 1.0e3

        # Ignore initial 15-min tare warm-up in metrics
        if bms.mod3._tare_locked:
            innov_sq_sum += out.obs.prior_innov_h0_k ** 2
            innov_count += 1
            mode = out.cmd.mode
            if mode in (FaultMode.MODE_A_COOLING, FaultMode.MODE_D_COMPOUND):
                cnt_cool += 1
            if mode == FaultMode.MODE_C_EXOTHERMIC:
                cnt_exo += 1
            if mode == FaultMode.MODE_A_AMB_SHIFT:
                cnt_amb += 1
            if mode in (FaultMode.MODE_B_AGING, FaultMode.MODE_D_COMPOUND):
                cnt_aged += 1

    elapsed = time.perf_counter() - t0
    prior_rmse = float(np.sqrt(innov_sq_sum / max(innov_count, 1)))

    # Benchmark Module 1 online R_ref_25C against embedded Check-Up R0 + R1 (1s PULSE)
    cu_idx = np.where(np.isfinite(data.r0_checkup_mohm) & np.isfinite(data.r1_checkup_mohm))[0]
    r_errs = []
    for ci in cu_idx:
        # Look at median online R_ref in the 48h window right before Check-Up
        ct = data.time_s[ci]
        w = (data.time_s >= ct - 72 * 3600) & (data.time_s <= ct - 26 * 3600) & np.isfinite(r_est_arr)
        if np.sum(w) >= 20:
            r_gt = float(data.r0_checkup_mohm[ci] + data.r1_checkup_mohm[ci])
            r_hat = float(np.median(r_est_arr[w]))
            r_errs.append(abs(r_hat - r_gt) / r_gt * 100.0)

    denom = max(innov_count, 1)
    return {
        "cell_id": row["cell_id"],
        "corpus": "wltc_2s" if use_2s else "cyclic",
        "T_pool": t_pool,
        "chg_C": row["age_chg_rate"],
        "max_EFC": float(np.nanmax(data.efc)),
        "tare_K": bms.mod3.t_amb_tare_k,
        "prior_RMSE_C": prior_rmse,
        "R1s_MAPE_pct": float(np.mean(r_errs)) if r_errs else np.nan,
        "FAR_cool_pct": 100.0 * cnt_cool / denom,
        "FAR_exo_pct": 100.0 * cnt_exo / denom,
        "FAR_amb_pct": 100.0 * cnt_amb / denom,
        "ModeB_pct": 100.0 * cnt_aged / denom,
        "steps": innov_count,
        "sec": elapsed,
    }


def main() -> None:
    Path("outputs").mkdir(exist_ok=True)
    cat = pd.read_csv("outputs/kit_catalog_splits.csv")

    cell = CellParams.kit_hg2()
    obs_cfg = ObserverConfig(enable_startup_tare=True)
    prot_cfg = ProtectionConfig()

    fit_module2_on_train(cat, cell, obs_cfg)

    # Evaluate on 8 unseen VAL cyclic cells (1 replicate per protocol across all 4 pools) + 2 VAL 2s WLTC
    val = cat[cat["split"] == "val"]
    val_cyc = val[val["corpus"] == "cyclic"].drop_duplicates("protocol_id")
    val_wltc = val[val["corpus"] == "wltc"].drop_duplicates("protocol_id").head(2)

    print(f"\n[2] Evaluating full FDI-BMS (Modules 1-4) on {len(val_cyc)} unseen VAL cyclic + {len(val_wltc)} VAL 2s WLTC cells...")
    results = []
    for _, r in val_cyc.iterrows():
        res = evaluate_val_cell(r, cell, obs_cfg, prot_cfg, "outputs/module2_weights.npz", use_2s=False)
        results.append(res)
        print(
            f"    {res['cell_id']} (T={res['T_pool']:2.0f}C, {res['chg_C']:.2f}C, EFC={res['max_EFC']:4.0f}) | "
            f"tare={res['tare_K']:+.2f}K | priorRMSE={res['prior_RMSE_C']:.3f}C | "
            f"R1s_MAPE={res['R1s_MAPE_pct']:4.1f}% | FAR(cool={res['FAR_cool_pct']:.2f}%, "
            f"exo={res['FAR_exo_pct']:.2f}%, amb={res['FAR_amb_pct']:.2f}%) | {res['sec']:.1f}s"
        )

    for _, r in val_wltc.iterrows():
        res = evaluate_val_cell(r, cell, obs_cfg, prot_cfg, "outputs/module2_weights.npz", use_2s=True, nrows=300_000)
        results.append(res)
        print(
            f"    {res['cell_id']} (wltc_2s T={res['T_pool']:2.0f}C) | "
            f"tare={res['tare_K']:+.2f}K | priorRMSE={res['prior_RMSE_C']:.3f}C | "
            f"FAR(cool={res['FAR_cool_pct']:.2f}%, exo={res['FAR_exo_pct']:.2f}%, amb={res['FAR_amb_pct']:.2f}%) | {res['sec']:.1f}s"
        )

    df_val = pd.DataFrame(results)
    df_val.to_csv("outputs/val_benchmark_summary.csv", index=False)
    print("\nVAL Aggregate Summary:")
    print(
        f"    Mean prior 1-step RMSE : {df_val['prior_RMSE_C'].mean():.3f} C\n"
        f"    Mean Module 1 1s MAPE  : {df_val['R1s_MAPE_pct'].mean():.2f}%\n"
        f"    Mean FAR Mode A (cool) : {df_val['FAR_cool_pct'].mean():.3f}% (target < 1.0%)\n"
        f"    Mean FAR Mode C (exo)  : {df_val['FAR_exo_pct'].mean():.3f}% (target < 1.0%)"
    )


if __name__ == "__main__":
    main()