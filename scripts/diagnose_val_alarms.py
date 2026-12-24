"""Fast diagnostic inspector for the 4 VAL alarm cells + signed Module 1 error by pool."""

import numpy as np
import pandas as pd

from fdi_bms import CellParams, FDIBMS, FaultMode, ObserverConfig, ProtectionConfig
from fdi_bms.kit_loader import load_kit_cell
from scripts.step3_fit_mod2_and_eval_val import healthy_mask_no_rig_faults


def inspect_alarm_cell(row: pd.Series, use_2s: bool = False, nrows: int | None = None) -> None:
    path = row["path_2s"] if (use_2s and row["path_2s"]) else row["path_30s"]
    t_pool = float(row["age_temp_C"])
    data = load_kit_cell(path, row["cell_id"], t_pool, nrows=nrows)
    healthy = healthy_mask_no_rig_faults(data)

    first_v = np.where(healthy)[0]
    t_init = float(data.t_surf_c[first_v[0]])
    soc_init = float(np.clip(data.soc_ref_pct[first_v[0]] / 100.0, 0.0, 1.0))

    cell = CellParams.kit_hg2()
    obs_cfg = ObserverConfig(enable_startup_tare=True)
    prot_cfg = ProtectionConfig()
    bms = FDIBMS(cell=cell, obs_cfg=obs_cfg, prot_cfg=prot_cfg, t_init_c=t_init, soc_init=soc_init)
    bms.mod2.load_weights("outputs/module2_weights.npz")

    n = len(data.time_s)
    r_est = np.full(n, np.nan)
    ru_vals, qa_vals, dta_vals, dts_vals = [], [], [], []
    first_events: dict[str, str] = {}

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
        r_est[k] = out.res.r_ref_25c_ohm * 1e3
        if not bms.mod3._tare_locked:
            continue

        ru_vals.append(out.obs.r_u_est_k_w)
        qa_vals.append(out.obs.q_anom_est_w)
        dta_vals.append(out.obs.delta_t_amb_est_k)
        dts_vals.append(float(data.t_surf_c[k]) - (t_pool + bms.mod3.t_amb_tare_k))

        m = out.cmd.mode.value
        if m not in ("HEALTHY", "MODE_B_AGING") and m not in first_events:
            p = out.obs.probs
            first_events[m] = (
                f"day={data.time_s[k]/86400:.2f} (EFC={data.efc[k]:.0f}) | "
                f"I={data.i_a[k]:+.2f}A V={data.v_v[k]:.3f}V Ts={data.t_surf_c[k]:.2f}C "
                f"(tare={bms.mod3.t_amb_tare_k:+.2f}K) | "
                f"Rref={out.res.r_ref_25c_ohm*1e3:.1f}mO Qj={out.res.q_joule_w:.2f}W Qec={out.q_ec_w:+.2f}W | "
                f"Ru={out.obs.r_u_est_k_w:.2f} Qa={out.obs.q_anom_est_w:.2f}W dTa={out.obs.delta_t_amb_est_k:+.2f}K | "
                f"P=({p[0]:.2f},{p[1]:.2f},{p[2]:.2f},{p[3]:.2f}) | "
                f"dvdt={out.obs.rest_dv_dt_mv_min} tstat={out.obs.rest_dv_dt_t_stat}"
            )

    # Signed Check-Up R1s comparison
    cu_idx = np.where(np.isfinite(data.r0_checkup_mohm) & np.isfinite(data.r1_checkup_mohm))[0]
    signed_errs = []
    for ci in cu_idx:
        ct = data.time_s[ci]
        w = (data.time_s >= ct - 72 * 3600) & (data.time_s <= ct - 26 * 3600) & np.isfinite(r_est)
        if np.sum(w) >= 20:
            r_gt = float(data.r0_checkup_mohm[ci] + data.r1_checkup_mohm[ci])
            r_hat = float(np.median(r_est[w]))
            signed_errs.append((r_hat - r_gt) / r_gt * 100.0)

    print(f"\n=== {row['cell_id']} (T_pool={t_pool:.0f}C, {'2s' if use_2s else '30s'}, tare={bms.mod3.t_amb_tare_k:+.2f}K) ===")
    print(
        f"  Distributions [p10 / p50 / p90 / p99]: "
        f"Ru={np.round(np.percentile(ru_vals, [10, 50, 90, 99]), 2)} | "
        f"dTa={np.round(np.percentile(dta_vals, [10, 50, 90, 99]), 2)} | "
        f"Qa={np.round(np.percentile(qa_vals, [50, 90, 99]), 2)}"
    )
    if signed_errs:
        print(f"  Signed R1s error (R_hat - R_gt)/R_gt: med={np.median(signed_errs):+.1f}% | range=[{np.min(signed_errs):+.1f}%, {np.max(signed_errs):+.1f}%]")
    for mode_name, desc in first_events.items():
        print(f"  First {mode_name:<17}: {desc}")


def main() -> None:
    cat = pd.read_csv("outputs/kit_catalog_splits.csv")
    targets = [
        ("P019_1_S01_C04", False, None),
        ("P035_1_S08_C04", False, None),
        ("P043_1_S11_C04", False, None),
        ("P067_1_S01_C02", True, 300_000),
    ]
    for cid, use_2s, nrows in targets:
        row = cat[cat["cell_id"] == cid].iloc[0]
        inspect_alarm_cell(row, use_2s=use_2s, nrows=nrows)


if __name__ == "__main__":
    main()