"""Quick 10-second root-cause check on the two remaining VAL outliers: P043_1 and P067_1."""

import numpy as np
import pandas as pd

from fdi_bms.config import CellParams, ObserverConfig
from fdi_bms.kit_loader import load_kit_cell
from fdi_bms.module1_resistance import OnlineResistanceAnchor
from scripts.step3_fit_mod2_and_eval_val import healthy_mask_no_rig_faults


def inspect_cell(row: pd.Series, use_2s: bool = False, nrows: int | None = None) -> None:
    path = row["path_2s"] if (use_2s and row["path_2s"]) else row["path_30s"]
    t_pool = float(row["age_temp_C"])
    data = load_kit_cell(path, row["cell_id"], t_pool, nrows=nrows)
    healthy = healthy_mask_no_rig_faults(data)
    days = data.time_s / 86400.0

    # Compare Module 1 Q_Joule vs offline oracle Q_irr = I*(V - ocv_est_V)
    cell = CellParams.kit_hg2()
    obs_cfg = ObserverConfig()
    m1 = OnlineResistanceAnchor(cell, obs_cfg)
    n = len(data.time_s)
    qj = np.zeros(n)
    q_oracle = np.maximum(0.0, data.i_a * (data.v_v - data.ocv_ref_v))

    prev_k = -1
    for k in range(n):
        if not healthy[k]:
            prev_k = -1
            continue
        if prev_k < 0 or data.segment_start[k]:
            m1.reset_step_history()
            prev_k = k
            continue
        dt = float(data.time_s[k] - data.time_s[prev_k])
        prev_k = k
        if dt <= 0.0 or dt > 600.0:
            m1.reset_step_history()
            continue
        est = m1.step(float(data.i_a[k]), float(data.v_v[k]), float(data.t_surf_c[k]), dt)
        qj[k] = est.q_joule_w

    print(f"\n=== {row['cell_id']} ({'2s' if use_2s else '30s'}, T_pool={t_pool:.0f}C) ===")
    act = healthy & (np.abs(data.i_a) >= 1.0) & np.isfinite(q_oracle)
    if np.any(act):
        print(
            f"  Active heat mean: Q_oracle={np.mean(q_oracle[act]):.3f} W | "
            f"Q_M1={np.mean(qj[act]):.3f} W | ratio(M1/oracle)={np.mean(qj[act])/np.mean(q_oracle[act]):.3f}"
        )

    # Print daily/bin breakdown of rest T_s, active T_s, and max T_s
    max_day = float(np.max(days[healthy]))
    step_d = 1.0 if max_day <= 10.0 else 10.0
    print(f"  Timeline (bin={step_d:.0f}d): day_range | rest_Ts_med | active_Ts_med | max_Ts | mean_Q_oracle | mean_Q_M1")
    d0 = 0.0
    while d0 < max_day:
        m = healthy & (days >= d0) & (days < d0 + step_d)
        if np.sum(m) >= 20:
            mr = m & (np.abs(data.i_a) < 0.05)
            ma = m & (np.abs(data.i_a) >= 1.0)
            tr = float(np.median(data.t_surf_c[mr])) if np.any(mr) else np.nan
            ta = float(np.median(data.t_surf_c[ma])) if np.any(ma) else np.nan
            tmax = float(np.max(data.t_surf_c[m]))
            qo = float(np.mean(q_oracle[m]))
            qm = float(np.mean(qj[m]))
            print(f"    {d0:5.1f}-{d0+step_d:5.1f}d | rest={tr:6.2f}C | act={ta:6.2f}C | max={tmax:6.2f}C | Qor={qo:.3f}W | QM1={qm:.3f}W")
        d0 += step_d


def main() -> None:
    cat = pd.read_csv("outputs/kit_catalog_splits.csv")
    inspect_cell(cat[cat["cell_id"] == "P043_1_S11_C04"].iloc[0], use_2s=False)
    inspect_cell(cat[cat["cell_id"] == "P067_1_S01_C02"].iloc[0], use_2s=True, nrows=300_000)


if __name__ == "__main__":
    main()