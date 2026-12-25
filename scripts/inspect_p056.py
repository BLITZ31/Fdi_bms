"""Targeted 25-second diagnostic for P056_1's Mode C latch and 0.951 C prior RMSE."""

import numpy as np
import pandas as pd

from fdi_bms import CellParams, FDIBMS, FaultMode, ObserverConfig, ProtectionConfig
from fdi_bms.kit_loader import load_kit_cell
from scripts.step3_fit_mod2_and_eval_val import healthy_mask_no_rig_faults


def main() -> None:
    cat = pd.read_csv("outputs/kit_catalog_splits.csv")
    row = cat[cat["cell_id"] == "P056_1_S16_C00"].iloc[0]
    t_pool = float(row["age_temp_C"])
    data = load_kit_cell(row["path_30s"], row["cell_id"], t_pool)
    healthy = healthy_mask_no_rig_faults(data)
    days = data.time_s / 86400.0

    first_v = np.where(healthy)[0][0]
    cell = CellParams.kit_hg2()
    obs_cfg = ObserverConfig(enable_startup_tare=True)
    prot_cfg = ProtectionConfig()
    bms = FDIBMS(
        cell=cell,
        obs_cfg=obs_cfg,
        prot_cfg=prot_cfg,
        t_init_c=float(data.t_surf_c[first_v]),
        soc_init=float(np.clip(data.soc_ref_pct[first_v] / 100.0, 0.0, 1.0)),
    )
    bms.mod2.load_weights("outputs/module2_weights.npz")

    ring: list[str] = []
    latched = False
    prev_k = -1
    for k in range(len(data.time_s)):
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
        if not bms.mod3._tare_locked:
            continue

        p = out.obs.probs
        line = (
            f"d={days[k]:6.3f} EFC={data.efc[k]:5.1f} I={data.i_a[k]:+5.2f} V={data.v_v[k]:.3f} "
            f"Ts={data.t_surf_c[k]:5.2f} Qj={out.res.q_joule_w:.2f} Qec={out.q_ec_w:+.2f} "
            f"PE={int(out.obs.pe_active)} Ru={out.obs.r_u_est_k_w:5.2f} Qa={out.obs.q_anom_est_w:4.2f} "
            f"dTa={out.obs.delta_t_amb_est_k:+5.2f} P=({p[0]:.2f},{p[1]:.2f},{p[2]:.2f},{p[3]:.2f}) "
            f"s_exo={out.cmd.cusum_exo:5.2f} dvdt={out.obs.rest_dv_dt_mv_min} ts={out.obs.rest_dv_dt_t_stat}"
        )
        if out.cmd.cusum_exo > 0.5 or out.cmd.mode == FaultMode.MODE_C_EXOTHERMIC:
            ring.append(line)
            if len(ring) > 30:
                ring.pop(0)

        if (not latched) and out.cmd.mode == FaultMode.MODE_C_EXOTHERMIC:
            latched = True
            print("=== P056_1 Steps Leading Into Mode C Latch ===")
            for ln in ring:
                print("  " + ln)
            break

    print("\n=== P056_1 10-Day Thermal Timeline ===")
    max_day = float(np.max(days[healthy]))
    d0 = 0.0
    while d0 < max_day:
        m = healthy & (days >= d0) & (days < d0 + 10.0)
        if np.sum(m) >= 20:
            mr = m & (np.abs(data.i_a) < 0.05)
            ma = m & (np.abs(data.i_a) >= 1.0)
            tr = float(np.median(data.t_surf_c[mr])) if np.any(mr) else np.nan
            ta = float(np.median(data.t_surf_c[ma])) if np.any(ma) else np.nan
            tmax = float(np.max(data.t_surf_c[m]))
            qor = float(np.mean(np.maximum(0.0, data.i_a[m] * (data.v_v[m] - data.ocv_ref_v[m]))))
            print(f"  {d0:5.0f}-{d0+10:5.0f}d | rest={tr:6.2f}C | act={ta:6.2f}C | max={tmax:6.2f}C | Qor={qor:.3f}W")
        d0 += 10.0


if __name__ == "__main__":
    main()