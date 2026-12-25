"""Audit Step 4 loose ends: Nov 2022 onset, Apr 2023 Peltier baseline, P071_1 tare, and max EFC."""

import numpy as np
import pandas as pd

from fdi_bms import CellParams, FDIBMS, ObserverConfig, ProtectionConfig
from fdi_bms.kit_loader import load_kit_cell


def trace_window(row: pd.Series, d_start: float, d_end: float, label: str) -> None:
    t_pool = float(row["age_temp_C"])
    data = load_kit_cell(row["path_30s"], row["cell_id"], t_pool)
    days = data.time_s / 86400.0
    m = data.valid_mask & (days >= d_start) & (days <= d_end)
    idx = np.where(m)[0]

    print(f"\n=== {label} ({row['cell_id']}, days {d_start}-{d_end}, T_pool={t_pool:.0f}C) ===")
    if len(idx) == 0:
        print("  No valid rows in window.")
        return

    # 6-hour temperature timeline (raw vs pool)
    d = d_start
    while d < d_end:
        sub = m & (days >= d) & (days < d + 0.25)
        if np.sum(sub) >= 10:
            mr = sub & (np.abs(data.i_a) < 0.05)
            t_rest = float(np.median(data.t_surf_c[mr])) if np.any(mr) else np.nan
            print(
                f"  d={d:6.2f}-{d+0.25:6.2f} | Ts med={np.median(data.t_surf_c[sub]):5.2f}C "
                f"min={np.min(data.t_surf_c[sub]):5.2f}C max={np.max(data.t_surf_c[sub]):5.2f}C "
                f"| rest={t_rest:5.2f}C"
            )
        d += 0.25

    # Check tare locked in replay
    bms = FDIBMS(
        cell=CellParams.kit_hg2(),
        obs_cfg=ObserverConfig(enable_startup_tare=True),
        prot_cfg=ProtectionConfig(),
        t_init_c=float(data.t_surf_c[idx[0]]),
        soc_init=float(np.clip(data.soc_ref_pct[idx[0]] / 100.0, 0.0, 1.0)),
    )
    bms.mod2.load_weights("outputs/module2_weights.npz")
    first_amb = None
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
        if bms.mod3._tare_locked and out.cmd.mode.value == "MODE_A_AMB_SHIFT" and first_amb is None:
            first_amb = (float(days[k]), float(data.t_surf_c[k]), out.obs.delta_t_amb_est_k)
    print(f"  Replay tare_K={bms.mod3.t_amb_tare_k:+.2f}K | first_MODE_A_AMB_SHIFT={first_amb}")


def main() -> None:
    cat = pd.read_csv("outputs/kit_catalog_splits.csv")
    p049 = cat[cat["protocol_id"] == "P049"].iloc[0]
    p061 = cat[cat["protocol_id"] == "P061"].iloc[0]
    trace_window(p049, 45.5, 47.0, "Nov 2022 Onset (Pool 2)")
    trace_window(p061, 45.5, 47.0, "Nov 2022 Onset (Pool 3)")
    trace_window(p049, 184.0, 195.0, "Apr 2023 Peltier Baseline (Pool 2)")

    # Check P071_1 first 300k rows (why tare never locked)
    p071 = cat[cat["cell_id"] == "P071_1_S11_C03"].iloc[0]
    d71 = load_kit_cell(
        p071["path_2s"], p071["cell_id"], float(p071["age_temp_C"]),
        nrows=300_000, checkup_ref_csv=p071["path_30s"],
    )
    print(
        f"\n=== P071_1 (first 300k rows @ 2s) ===\n"
        f"  days=[{d71.time_s[0]/86400:.2f}, {d71.time_s[-1]/86400:.2f}] | "
        f"valid={int(np.sum(d71.valid_mask)):,}/{len(d71.time_s):,} | "
        f"rest_valid={int(np.sum(d71.valid_mask & (np.abs(d71.i_a) <= 0.05))):,}"
    )

    # Report max EFC across remaining TEST cyclic cells (all 36) to check 2092-4900 range
    test_cyc = cat[(cat["split"] == "test") & (cat["corpus"] == "cyclic")].drop_duplicates("protocol_id")
    print("\n=== Max EFC across sampled TEST cyclic protocols ===")
    for _, r in test_cyc.iterrows():
        t_df = pd.read_csv(r["path_30s"], sep=";", usecols=["EFC"], engine="c")
        print(f"  {r['cell_id']} (T={r['age_temp_C']:2.0f}C): max_EFC={t_df['EFC'].max():.0f}")


if __name__ == "__main__":
    main()