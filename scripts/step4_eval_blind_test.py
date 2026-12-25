"""Step 4: Blind TEST split evaluation + real KIT rig-fault detection (Nov 2022 & Apr 2023)."""

from pathlib import Path
import time
import numpy as np
import pandas as pd

from fdi_bms import CellParams, FDIBMS, FaultMode, ObserverConfig, ProtectionConfig
from fdi_bms.kit_loader import load_kit_cell
from scripts.step3_fit_mod2_and_eval_val import evaluate_val_cell


def run_rig_fault_replay(
    row: pd.Series,
    event_name: str,
    day_start: float,
    day_fault_onset: float,
    day_end: float,
    cell: CellParams,
    obs_cfg: ObserverConfig,
    prot_cfg: ProtectionConfig,
    weights_path: str,
) -> dict:
    """Replay a real unmasked KIT rig-fault window and measure detection delay & isolation."""
    t_pool = float(row["age_temp_C"])
    data = load_kit_cell(row["path_30s"], row["cell_id"], t_pool)
    days = data.time_s / 86400.0
    win = data.valid_mask & (days >= day_start) & (days <= day_end)
    idx = np.where(win)[0]

    t_init = float(data.t_surf_c[idx[0]])
    soc_init = float(np.clip(data.soc_ref_pct[idx[0]] / 100.0, 0.0, 1.0))
    bms = FDIBMS(cell=cell, obs_cfg=obs_cfg, prot_cfg=prot_cfg, t_init_c=t_init, soc_init=soc_init)
    bms.mod2.load_weights(weights_path)

    first_amb_day: float | None = None
    pre_fault_false_alarms = 0
    exo_false_trips = 0
    cool_false_trips = 0
    post_amb_steps = 0
    post_total_steps = 0
    peak_dta = 0.0

    prev_k = -1
    for k in idx:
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
        if not bms.mod3._tare_locked:
            continue

        d = float(days[k])
        mode = out.cmd.mode
        if d < day_fault_onset:
            if mode not in (FaultMode.HEALTHY, FaultMode.MODE_B_AGING):
                pre_fault_false_alarms += 1
        else:
            post_total_steps += 1
            if abs(out.obs.delta_t_amb_est_k) > abs(peak_dta):
                peak_dta = out.obs.delta_t_amb_est_k
            if mode == FaultMode.MODE_A_AMB_SHIFT:
                post_amb_steps += 1
                if first_amb_day is None:
                    first_amb_day = d
            elif mode == FaultMode.MODE_C_EXOTHERMIC:
                exo_false_trips += 1
            elif mode in (FaultMode.MODE_A_COOLING, FaultMode.MODE_D_COMPOUND):
                cool_false_trips += 1

    delay_min = (first_amb_day - day_fault_onset) * 1440.0 if first_amb_day is not None else np.nan
    detected = first_amb_day is not None
    print(
        f"    {event_name:<34} | {row['cell_id']} | detected={str(detected):<5} | "
        f"delay={delay_min:6.1f} min | peak_dTa={peak_dta:+6.2f}K | "
        f"amb_recall={100*post_amb_steps/max(post_total_steps,1):5.1f}% | "
        f"false_exo={exo_false_trips} | pre_FA={pre_fault_false_alarms}",
        flush=True,
    )
    return {
        "event": event_name,
        "cell_id": row["cell_id"],
        "detected": detected,
        "delay_min": delay_min,
        "peak_dTa_K": peak_dta,
        "amb_recall_pct": 100.0 * post_amb_steps / max(post_total_steps, 1),
        "false_exo_steps": exo_false_trips,
        "false_cool_steps": cool_false_trips,
        "pre_fault_FA_steps": pre_fault_false_alarms,
    }


def main() -> None:
    cat = pd.read_csv("outputs/kit_catalog_splits.csv")
    weights = "outputs/module2_weights.npz"
    cell = CellParams.kit_hg2()
    obs_cfg = ObserverConfig(enable_startup_tare=True)
    prot_cfg = ProtectionConfig()

    print("[PART A] Real KIT Rig-Fault Validation (Unmasked Hardware Anomalies on TEST Cells):")
    p049 = cat[cat["protocol_id"] == "P049"].iloc[0]
    p061 = cat[cat["protocol_id"] == "P061"].iloc[0]
    rig_rows = [
        run_rig_fault_replay(p049, "Nov 2022 Dew-Point (Pool 2, 25C)", 35.0, 46.25, 49.0, cell, obs_cfg, prot_cfg, weights),
        run_rig_fault_replay(p061, "Nov 2022 Dew-Point (Pool 3, 40C)", 35.0, 46.25, 49.0, cell, obs_cfg, prot_cfg, weights),
        run_rig_fault_replay(p049, "Apr 2023 Peltier Drop (Pool 2)",   184.0, 192.8, 200.0, cell, obs_cfg, prot_cfg, weights),
    ]
    pd.DataFrame(rig_rows).to_csv("outputs/test_rig_faults.csv", index=False)

    print("\n[PART B] Blind Healthy Aging-Immunity Evaluation on Unseen TEST Split:")
    test = cat[cat["split"] == "test"]
    test_cyc = test[test["corpus"] == "cyclic"].drop_duplicates("protocol_id")
    test_wltc = test[test["corpus"] == "wltc"].drop_duplicates("protocol_id")

    results = []
    for _, r in test_cyc.iterrows():
        res = evaluate_val_cell(r, cell, obs_cfg, prot_cfg, weights, use_2s=False)
        results.append(res)
        print(
            f"    {res['cell_id']} (T={res['T_pool']:2.0f}C, {res['chg_C']:.2f}C, EFC={res['max_EFC']:4.0f}) | "
            f"tare={res['tare_K']:+.2f}K | priorRMSE={res['prior_RMSE_C']:.3f}C | "
            f"R1s_MAPE={res['R1s_MAPE_pct']:4.1f}% | FAR(cool={res['FAR_cool_pct']:.2f}%, "
            f"exo={res['FAR_exo_pct']:.2f}%, amb={res['FAR_amb_pct']:.2f}%) | {res['sec']:.1f}s",
            flush=True,
        )

    for _, r in test_wltc.iterrows():
        res = evaluate_val_cell(r, cell, obs_cfg, prot_cfg, weights, use_2s=True, nrows=300_000)
        results.append(res)
        print(
            f"    {res['cell_id']} (wltc_2s T={res['T_pool']:2.0f}C) | "
            f"tare={res['tare_K']:+.2f}K | priorRMSE={res['prior_RMSE_C']:.3f}C | "
            f"FAR(cool={res['FAR_cool_pct']:.2f}%, exo={res['FAR_exo_pct']:.2f}%, amb={res['FAR_amb_pct']:.2f}%) | {res['sec']:.1f}s",
            flush=True,
        )

    df_test = pd.DataFrame(results)
    df_test.to_csv("outputs/test_blind_summary.csv", index=False)
    print("\nBLIND TEST Aggregate Summary (16 unseen protocols: 12 cyclic + 4 WLTC 2s):")
    print(
        f"    Mean prior 1-step RMSE : {df_test['prior_RMSE_C'].mean():.3f} C\n"
        f"    Mean Module 1 1s MAPE  : {df_test['R1s_MAPE_pct'].mean():.2f}%\n"
        f"    Mean FAR Mode A (cool) : {df_test['FAR_cool_pct'].mean():.3f}% (target < 1.0%)\n"
        f"    Mean FAR Mode C (exo)  : {df_test['FAR_exo_pct'].mean():.3f}% (target < 1.0%)"
    )


if __name__ == "__main__":
    main()