"""
Step 5b: Out-of-Distribution (OOD) Generalization & Robustness Stress Test.

Freezes ObserverConfig and ProtectionConfig (zero retuning!) and stresses the
observer against:
  1. Randomized dynamic drive cycles (non-periodic pulses, jitter, variable rests, dt=10s/30s)
  2. +/-20% plant-model mismatch on (C_c, C_s, R_c, R_u_nom) + unmodeled entropic heat + NTC spikes
  3. Three distinct physical platforms:
       - 18650 NMC oil-bath (R_u = 3.23 K/W, dt = 30 s)
       - 18650 NMC EV air-cooled (R_u = 9.56 K/W, dt = 10 s)
       - 21700 NMC 5.0 Ah cell (2x thermal mass, R_u = 2.50 K/W, R_fresh = 14 mOhm, dt = 30 s)
"""

from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd

from fdi_bms import CellParams, FDIBMS, FaultMode, ObserverConfig, ProtectionConfig
from fdi_bms.thermal_math import arrhenius_factor, exact_2node_discretize


def generate_random_drive_cycle(
    n_steps: int,
    dt: float,
    i_scale_a: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Piecewise-random dynamic charge / discharge / rest profile with transient jitter."""
    i_prof = np.zeros(n_steps, dtype=np.float64)
    k = 0
    mode_choices = ["charge", "discharge", "rest"]
    last_mode = "rest"

    while k < n_steps:
        if last_mode == "rest":
            m = rng.choice(["charge", "discharge"])
            dur_s = float(rng.uniform(240.0, 660.0))   # 4 to 11 min active segment
        else:
            m = rng.choice(mode_choices, p=[0.20, 0.20, 0.60])
            dur_s = float(rng.uniform(360.0, 720.0)) if m == "rest" else float(rng.uniform(180.0, 480.0))

        steps = max(3, int(round(dur_s / dt)))
        end = min(n_steps, k + steps)
        if m == "rest":
            i_prof[k:end] = 0.0
        else:
            sign = 1.0 if m == "charge" else -1.0
            base = float(rng.uniform(0.65, 1.25)) * i_scale_a
            # Correlated drive jitter around base current
            jitter = rng.normal(0.0, 0.18 * i_scale_a, size=end - k)
            i_prof[k:end] = np.clip(sign * base + jitter, -1.6 * i_scale_a, 1.6 * i_scale_a)
        last_mode = m
        k = end

    return i_prof


def run_ood_episode(
    *,
    cell_nom: CellParams,
    dt: float,
    i_scale_a: float,
    r_u_fault_mult: float = 1.0,
    r_age_mult: float = 1.0,
    q_isc_w: float = 0.0,
    amb_shift_k: float = 0.0,
    mismatch_frac: float = 0.20,
    seed: int = 100,
) -> dict:
    rng = np.random.default_rng(seed)
    t_amb_nom = float(rng.uniform(15.0, 35.0))
    total_s = 7200.0  # 2 hours
    n_steps = int(round(total_s / dt))
    fault_step = int(round(1200.0 / dt))  # Fault injected at t = 20 min

    # Perturb TRUE plant parameters by +/- mismatch_frac relative to observer's nominal CellParams
    def jitter_param(val: float) -> float:
        return val * float(rng.uniform(1.0 - mismatch_frac, 1.0 + mismatch_frac))

    c_c_true = jitter_param(cell_nom.c_core_j_k)
    c_s_true = jitter_param(cell_nom.c_surf_j_k)
    r_c_true = jitter_param(cell_nom.r_core_k_w)
    r_u_true_nom = jitter_param(cell_nom.r_u_nom_k_w)
    ocv_slope = float(rng.uniform(0.70, 1.05))
    du_dt_unmodeled = float(rng.uniform(-3.0e-4, 3.0e-4))  # Unmodeled entropic term [V/K]

    # Observer gets ONLY nominal CellParams + frozen ObserverConfig / ProtectionConfig
    bms = FDIBMS(
        cell=cell_nom,
        obs_cfg=ObserverConfig(),
        prot_cfg=ProtectionConfig(),
        t_init_c=t_amb_nom,
        soc_init=0.55,
    )

    i_req = generate_random_drive_cycle(n_steps, dt, i_scale_a, rng)
    spike_steps = set(rng.choice(np.arange(fault_step // 2, n_steps - 5), size=3, replace=False).tolist())

    tc, ts, soc = t_amb_nom, t_amb_nom, 0.55
    tc_errs = []
    modes_post = []
    final_mode = FaultMode.HEALTHY

    for k in range(n_steps):
        # Keep SOC away from hard rail cutoffs during randomized cycling
        i_cmd = float(i_req[k])
        if soc >= 0.88 and i_cmd > 0.0:
            i_cmd = 0.0
        elif soc <= 0.14 and i_cmd < 0.0:
            i_cmd = 0.0

        active = k >= fault_step
        r_u_true = r_u_true_nom * (r_u_fault_mult if active else 1.0)
        q_isc = q_isc_w if active else 0.0
        t_amb_true = t_amb_nom + (amb_shift_k if active else 0.0)

        f_arr = arrhenius_factor(tc, cell_nom.alpha_t_per_k, cell_nom.t_ref_c)
        r_true = cell_nom.r_fresh_25c_ohm * r_age_mult * f_arr
        i_short = q_isc / 3.7 if q_isc > 0.0 else 0.0
        soc = float(np.clip(soc + (i_cmd - i_short) * dt / (3600.0 * cell_nom.nominal_capacity_ah), 0.05, 0.95))

        u_ocv = 3.25 + ocv_slope * soc
        v_meas = u_ocv + i_cmd * r_true + float(rng.normal(0.0, 0.0025))

        q_rev = i_cmd * (tc + 273.15) * du_dt_unmodeled
        q_total = (i_cmd ** 2) * r_true + q_rev + q_isc

        F_t, G_t = exact_2node_discretize(dt, r_c_true, r_u_true, c_c_true, c_s_true)
        x_next = F_t @ np.array([tc, ts]) + G_t @ np.array([q_total, t_amb_true])
        tc, ts = float(x_next[0]), float(x_next[1])

        ts_meas = ts + float(rng.normal(0.0, 0.25))
        if k in spike_steps:
            ts_meas += float(rng.choice([-3.8, 3.8]))

        out = bms.step(i_cmd, v_meas, ts_meas, t_amb_nom, dt)
        final_mode = out.cmd.mode
        tc_errs.append(out.obs.t_core_est_c - tc)
        if k >= fault_step + int(round(600.0 / dt)):
            modes_post.append(final_mode.value)

    post_mode_counts = Counter(modes_post)
    n_post = max(len(modes_post), 1)
    return {
        "final_mode": final_mode.value,
        "post_far_cool_pct": 100.0 * (post_mode_counts[FaultMode.MODE_A_COOLING.value] + post_mode_counts[FaultMode.MODE_D_COMPOUND.value]) / n_post,
        "post_far_exo_pct": 100.0 * post_mode_counts[FaultMode.MODE_C_EXOTHERMIC.value] / n_post,
        "tc_rmse_c": float(np.sqrt(np.mean(np.square(tc_errs[10:])))),
    }


def main() -> None:
    platforms = [
        (
            "18650 Oil (Ru=3.23, dt=30s)",
            CellParams(r_u_nom_k_w=3.23),
            30.0,
            4.2,
        ),
        (
            "18650 EV Air (Ru=9.56, dt=10s)",
            CellParams(r_u_nom_k_w=9.56),
            10.0,
            3.5,
        ),
        (
            "21700 5Ah NMC (2x mass, Ru=2.50, dt=30s)",
            CellParams(
                c_core_j_k=62.0,
                c_surf_j_k=5.5,
                r_core_k_w=2.40,
                r_u_nom_k_w=2.50,
                r_fresh_25c_ohm=0.014,
                nominal_capacity_ah=5.0,
            ),
            30.0,
            7.0,
        ),
    ]

    scenarios = [
        ("Healthy (+/-20% + spikes)", FaultMode.HEALTHY,           dict()),
        ("Mode A Cooling (3.2x Ru)",  FaultMode.MODE_A_COOLING,    dict(r_u_fault_mult=3.2)),
        ("Amb Shift (-3.5 K)",        FaultMode.MODE_A_AMB_SHIFT,  dict(amb_shift_k=-3.5)),
        ("Amb Shift (+5.0 K)",        FaultMode.MODE_A_AMB_SHIFT,  dict(amb_shift_k=+5.0)),
        ("Mode B Aging (2.2x R)",     FaultMode.MODE_B_AGING,      dict(r_age_mult=2.2)),
        ("Mode C Soft ISC (1.5 W)",   FaultMode.MODE_C_EXOTHERMIC, dict(q_isc_w=1.5)),
        ("Mode D Compound",           FaultMode.MODE_D_COMPOUND,   dict(r_age_mult=2.2, r_u_fault_mult=3.2)),
    ]

    rows = []
    seeds = (101, 202, 303, 404, 505)  # 5 randomized OOD trials per (platform, scenario) = 105 runs
    for p_name, cell_nom, dt, i_scale in platforms:
        for s_name, expected, kw in scenarios:
            for sd in seeds:
                res = run_ood_episode(
                    cell_nom=cell_nom, dt=dt, i_scale_a=i_scale, mismatch_frac=0.20, seed=sd, **kw
                )
                rows.append(
                    {
                        "platform": p_name,
                        "scenario": s_name,
                        "seed": sd,
                        "expected": expected.value,
                        "predicted": res["final_mode"],
                        "correct": res["final_mode"] == expected.value,
                        "tc_rmse_c": res["tc_rmse_c"],
                        "post_far_cool_pct": res["post_far_cool_pct"],
                        "post_far_exo_pct": res["post_far_exo_pct"],
                    }
                )

    df = pd.DataFrame(rows)
    Path("outputs").mkdir(exist_ok=True)
    df.to_csv("outputs/step5b_ood_stress_test.csv", index=False)

    print("=== Step 5b: OOD Stress Test (105 runs | Random Drive Cycles | +/-20% Plant Mismatch) ===")
    grp = df.groupby(["platform", "scenario"], sort=False).agg(
        acc_pct=("correct", lambda s: 100.0 * s.mean()),
        top_pred=("predicted", lambda s: Counter(s).most_common(1)[0][0]),
        tc_rmse_c=("tc_rmse_c", "mean"),
    ).reset_index()
    print(grp.to_string(index=False, float_format=lambda x: f"{x:.2f}"))

    healthy = df[df["expected"] == FaultMode.HEALTHY.value]
    print("\nOOD Aggregate Summary (Zero Observer Retuning Across 3 Platforms):")
    for p_name, sub in df.groupby("platform", sort=False):
        print(f"  {p_name:<42}: acc = {100.0 * sub['correct'].mean():5.1f}% ({sub['correct'].sum()}/{len(sub)}) | Tc RMSE = {sub['tc_rmse_c'].mean():.2f} C")
    print(f"  OVERALL OOD Accuracy                      : {100.0 * df['correct'].mean():5.1f}% ({df['correct'].sum()}/{len(df)})")
    print(f"  Healthy OOD FAR (Mode A / Mode C)         : {healthy['post_far_cool_pct'].mean():.2f}% / {healthy['post_far_exo_pct'].mean():.2f}%")


if __name__ == "__main__":
    main()