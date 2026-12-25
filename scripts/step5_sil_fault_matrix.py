"""
Step 5: Ansys-Matched Fault-Injection Matrix, Soft-ISC Sensitivity Sweep,
Closed-Loop SIL Protection Benchmark & Auditable Embedded Profiler.

Uses verified 18650 parameters (C_c=33.2 J/K, C_s=3.2 J/K, R_c=3.06 K/W,
surface area A=4.1846e-3 m^2 mapping h=74/25/5 W/(m^2*K) -> R_u=3.23/9.56/47.8 K/W).
"""

from collections import Counter
from pathlib import Path
import time
import numpy as np
import pandas as pd

from fdi_bms import CellParams, FDIBMS, FaultMode, ObserverConfig, ProtectionConfig
from fdi_bms.thermal_math import arrhenius_factor, exact_2node_discretize

# Total cylindrical 18650 area including both end caps [m^2]
AREA_18650_M2 = np.pi * 0.018 * 0.065 + 2.0 * np.pi * (0.009 ** 2)  # ~4.1846e-3 m^2
R_GAS = 8.314462618
EA_SEI_J_MOL = 50_000.0  # Literature thermal SEI acceleration energy (assumption, stated explicitly)


def h_to_ru(h_w_m2k: float) -> float:
    return float(1.0 / (h_w_m2k * AREA_18650_M2))


def sei_accel_factor(t_c: float, t_ref_c: float = 25.0) -> float:
    """Relative Arrhenius thermal aging stress rate vs 25 C baseline."""
    return float(np.exp((EA_SEI_J_MOL / R_GAS) * (1.0 / (t_ref_c + 273.15) - 1.0 / (t_c + 273.15))))


def simulate_episode(
    *,
    h_nom: float = 74.0,
    h_fault: float | None = None,
    r_mult: float = 1.0,
    q_isc_w: float = 0.0,
    amb_shift_k: float = 0.0,
    t_amb_c: float = 25.0,
    i_amp_a: float = 4.5,
    dt: float = 30.0,
    n_steps: int = 240,
    fault_step: int = 40,
    closed_loop: bool = False,
    controller: str = "fdi",           # "fdi" or "static"
    static_cutoff_c: float = 55.0,
    cooling_recovery_h: float | None = None,  # Optional h achieved when PWM > 0.5
    inject_ntc_spikes: bool = False,
    seed: int = 7,
) -> dict:
    rng = np.random.default_rng(seed)
    ru_nom = h_to_ru(h_nom)
    cell = CellParams(r_u_nom_k_w=ru_nom)
    bms = FDIBMS(cell=cell, t_init_c=t_amb_c, soc_init=0.60) if controller == "fdi" else None

    tc, ts, soc = t_amb_c, t_amb_c, 0.60
    static_tripped = False
    first_trip_step: int | None = None
    first_mode_step: dict[str, int] = {}
    first_ts50: int | None = None
    first_ts60: int | None = None
    tc_errors: list[float] = []
    dtcs_errors: list[float] = []
    tc_peak = tc
    ts_peak = ts
    sei_stress = 0.0
    final_mode = FaultMode.HEALTHY
    mode_hist: list[str] = []

    for k in range(n_steps):
        # Alternating 10-min charge / 10-min rest / 10-min discharge / 10-min rest
        phase = (k // 20) % 4
        i_req = i_amp_a if phase == 0 else (-i_amp_a if phase == 2 else 0.0)
        active = k >= fault_step

        h_true = h_fault if (active and h_fault is not None) else h_nom
        q_isc = q_isc_w if active else 0.0
        t_amb_true = t_amb_c + (amb_shift_k if active else 0.0)

        # Apply control action from prior step
        i_cmd = i_req
        if closed_loop:
            if controller == "fdi" and k > 0:
                if last_cmd.contactor_open:
                    i_cmd = 0.0
                else:
                    i_cmd = float(np.clip(i_req, -last_cmd.i_max_a, last_cmd.i_max_a))
                if active and h_fault is not None and cooling_recovery_h is not None and last_cmd.cooling_pwm > 0.5:
                    h_true = cooling_recovery_h
            elif controller == "static":
                if static_tripped:
                    i_cmd = 0.0

        # True 2-node electro-thermal plant step
        f_arr = arrhenius_factor(tc, cell.alpha_t_per_k, cell.t_ref_c)
        r_true = cell.r_fresh_25c_ohm * r_mult * f_arr
        i_short = q_isc / 3.7 if q_isc > 0.0 else 0.0
        soc = float(np.clip(soc + (i_cmd - i_short) * dt / (3600.0 * cell.nominal_capacity_ah), 0.05, 0.95))

        u_ocv = 3.25 + 0.85 * soc
        v_meas = u_ocv + i_cmd * r_true + float(rng.normal(0.0, 0.002))

        q_total = (i_cmd ** 2) * r_true + q_isc
        F_true, G_true = exact_2node_discretize(dt, cell.r_core_k_w, h_to_ru(h_true), cell.c_core_j_k, cell.c_surf_j_k)
        x_next = F_true @ np.array([tc, ts]) + G_true @ np.array([q_total, t_amb_true])
        tc, ts = float(x_next[0]), float(x_next[1])

        ts_meas = ts + float(rng.normal(0.0, 0.20))
        if inject_ntc_spikes and k in (65, 115, 175):
            ts_meas += 3.6

        tc_peak = max(tc_peak, tc)
        ts_peak = max(ts_peak, ts)
        sei_stress += dt * sei_accel_factor(tc)

        if active and first_ts50 is None and ts >= 50.0:
            first_ts50 = k
        if active and first_ts60 is None and ts >= 60.0:
            first_ts60 = k
        if controller == "static" and ts_meas >= static_cutoff_c:
            static_tripped = True
            if first_trip_step is None:
                first_trip_step = k

        if bms is not None:
            out = bms.step(i_cmd, v_meas, ts_meas, t_amb_c, dt)
            last_cmd = out.cmd
            final_mode = out.cmd.mode
            mode_hist.append(final_mode.value)
            tc_errors.append(out.obs.t_core_est_c - tc)
            dtcs_errors.append((out.obs.t_core_est_c - out.obs.t_surf_est_c) - (tc - ts))
            if active and final_mode.value not in first_mode_step:
                first_mode_step[final_mode.value] = k
            if out.cmd.contactor_open and first_trip_step is None:
                first_trip_step = k

    tc_rmse = float(np.sqrt(np.mean(np.square(tc_errors[10:])))) if tc_errors else np.nan
    dtcs_rmse = float(np.sqrt(np.mean(np.square(dtcs_errors[10:])))) if dtcs_errors else np.nan
    trip_delay_min = ((first_trip_step - fault_step) * dt / 60.0) if (first_trip_step is not None and first_trip_step >= fault_step) else np.nan
    ts50_delay_min = ((first_ts50 - fault_step) * dt / 60.0) if first_ts50 is not None else np.nan
    ts60_delay_min = ((first_ts60 - fault_step) * dt / 60.0) if first_ts60 is not None else np.nan

    return {
        "final_mode": final_mode.value,
        "dominant_post_fault": Counter(mode_hist[fault_step + 10:]).most_common(1)[0][0] if mode_hist else "STATIC",
        "tc_rmse_c": tc_rmse,
        "dtcs_rmse_c": dtcs_rmse,
        "tc_peak_c": tc_peak,
        "ts_peak_c": ts_peak,
        "sei_stress": sei_stress,
        "first_mode_step": first_mode_step,
        "trip_delay_min": trip_delay_min,
        "ts50_delay_min": ts50_delay_min,
        "ts60_delay_min": ts60_delay_min,
        "lead_vs_50_min": (ts50_delay_min - trip_delay_min) if (np.isfinite(ts50_delay_min) and np.isfinite(trip_delay_min)) else np.nan,
        "lead_vs_60_min": (ts60_delay_min - trip_delay_min) if (np.isfinite(ts60_delay_min) and np.isfinite(trip_delay_min)) else np.nan,
    }


def run_fault_matrix() -> pd.DataFrame:
    """Open-loop isolation matrix across Modes HEALTHY, A, A_AMB, B, C, D (3 seeds each)."""
    specs = [
        ("Healthy (h=74)",            FaultMode.HEALTHY,           dict(h_nom=74.0)),
        ("Healthy + NTC Spikes",      FaultMode.HEALTHY,           dict(h_nom=74.0, inject_ntc_spikes=True)),
        ("Mode A (h:74->25)",         FaultMode.MODE_A_COOLING,    dict(h_nom=74.0, h_fault=25.0)),
        ("Mode A (h:74->5)",          FaultMode.MODE_A_COOLING,    dict(h_nom=74.0, h_fault=5.0)),
        ("Mode A (EV h:25->5)",       FaultMode.MODE_A_COOLING,    dict(h_nom=25.0, h_fault=5.0)),
        ("Amb Shift (-3 K)",          FaultMode.MODE_A_AMB_SHIFT,  dict(h_nom=74.0, amb_shift_k=-3.0)),
        ("Amb Shift (+5 K)",          FaultMode.MODE_A_AMB_SHIFT,  dict(h_nom=74.0, amb_shift_k=+5.0)),
        ("Mode B Aging (2.0x R)",     FaultMode.MODE_B_AGING,      dict(h_nom=74.0, r_mult=2.0)),
        ("Mode B Aging (3.0x R)",     FaultMode.MODE_B_AGING,      dict(h_nom=74.0, r_mult=3.0)),
        ("Mode C ISC (1.0 W, h=74)",  FaultMode.MODE_C_EXOTHERMIC, dict(h_nom=74.0, q_isc_w=1.0)),
        ("Mode C ISC (1.5 W, h=25)",  FaultMode.MODE_C_EXOTHERMIC, dict(h_nom=25.0, q_isc_w=1.5)),
        ("Mode C ISC (3.0 W, h=25)",  FaultMode.MODE_C_EXOTHERMIC, dict(h_nom=25.0, q_isc_w=3.0)),
        ("Mode D (2.5xR, h:74->25)",  FaultMode.MODE_D_COMPOUND,   dict(h_nom=74.0, r_mult=2.5, h_fault=25.0)),
        ("Mode D (3.0xR, h:25->5)",   FaultMode.MODE_D_COMPOUND,   dict(h_nom=25.0, r_mult=3.0, h_fault=5.0)),
    ]

    rows = []
    for name, expected, kwargs in specs:
        for seed in (7, 19, 42):
            res = simulate_episode(seed=seed, **kwargs)
            correct = res["final_mode"] == expected.value
            rows.append(
                {
                    "scenario": name,
                    "seed": seed,
                    "expected": expected.value,
                    "predicted": res["final_mode"],
                    "correct": correct,
                    "tc_rmse_c": res["tc_rmse_c"],
                    "dtcs_rmse_c": res["dtcs_rmse_c"],
                    "trip_delay_min": res["trip_delay_min"],
                }
            )
    df = pd.DataFrame(rows)
    print("[1] Fault-Injection Isolation Matrix (14 scenarios x 3 seeds = 42 runs):")
    summary = df.groupby(["scenario", "expected"], sort=False).agg(
        acc_pct=("correct", lambda s: 100.0 * s.mean()),
        pred_mode=("predicted", lambda s: Counter(s).most_common(1)[0][0]),
        tc_rmse_c=("tc_rmse_c", "mean"),
        dtcs_rmse_c=("dtcs_rmse_c", "mean"),
    ).reset_index()
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print(f"    --> Overall isolation accuracy: {100.0 * df['correct'].mean():.1f}% ({df['correct'].sum()}/{len(df)})")
    print(f"    --> Mean Delta-T_cs RMSE      : {df['dtcs_rmse_c'].mean():.3f} C (target <= 0.15 C on Fluent)")
    return df


def run_isc_sensitivity_sweep() -> pd.DataFrame:
    """Minimum detectable Q_anom vs R_u (oil bath h=74 vs EV air/plate h=25, 5) at 40 C hot-day ambient."""
    rows = []
    for h_val in (74.0, 25.0, 5.0):
        ru = h_to_ru(h_val)
        for q_w in (0.5, 0.75, 1.0, 1.5, 2.0, 3.0):
            res = simulate_episode(
                h_nom=h_val, q_isc_w=q_w, t_amb_c=40.0, i_amp_a=3.5, n_steps=320, fault_step=40, seed=7
            )
            caught_c = res["final_mode"] == FaultMode.MODE_C_EXOTHERMIC.value
            rows.append(
                {
                    "h_w_m2k": h_val,
                    "R_u_k_w": ru,
                    "Q_isc_w": q_w,
                    "caught_ModeC": caught_c,
                    "final_mode": res["final_mode"],
                    "fdi_delay_min": res["trip_delay_min"],
                    "ts50_delay_min": res["ts50_delay_min"],
                    "ts60_delay_min": res["ts60_delay_min"],
                    "lead_vs_50_min": res["lead_vs_50_min"],
                    "lead_vs_60_min": res["lead_vs_60_min"],
                    "ts_peak_c": res["ts_peak_c"],
                }
            )
    df = pd.DataFrame(rows)
    print("\n[2] Soft-ISC Sensitivity & Early-Warning Lead Time (T_amb=40 C, 160-min window):")
    print(df.to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    return df


def run_closed_loop_sil() -> pd.DataFrame:
    """Compare closed-loop FDI-BMS vs static 55 C surface-cutoff BMS across Modes A, B, C, D."""
    cases = [
        ("Mode A (EV h:25->5, PWM recovers h->18)", dict(h_nom=25.0, h_fault=5.0, t_amb_c=35.0, i_amp_a=4.0, cooling_recovery_h=18.0, n_steps=300)),
        ("Mode B (2.5x Aging @ 38 C, 4.5 A)",        dict(h_nom=25.0, r_mult=2.5, t_amb_c=38.0, i_amp_a=4.5, n_steps=300)),
        ("Mode C (2.0 W ISC @ 40 C, h=25)",          dict(h_nom=25.0, q_isc_w=2.0, t_amb_c=40.0, i_amp_a=3.5, n_steps=300)),
        ("Mode D (2.5x Aging + h:25->5, rec->15)",   dict(h_nom=25.0, r_mult=2.5, h_fault=5.0, t_amb_c=35.0, i_amp_a=4.0, cooling_recovery_h=15.0, n_steps=300)),
    ]
    rows = []
    for name, kw in cases:
        fdi = simulate_episode(closed_loop=True, controller="fdi", static_cutoff_c=55.0, seed=7, **kw)
        stc = simulate_episode(closed_loop=True, controller="static", static_cutoff_c=55.0, seed=7, **kw)
        dt_c_saved = stc["tc_peak_c"] - fdi["tc_peak_c"]
        sei_red_pct = (1.0 - fdi["sei_stress"] / max(stc["sei_stress"], 1e-9)) * 100.0
        rows.append(
            {
                "scenario": name,
                "fdi_mode": fdi["final_mode"],
                "static_Tc_peak_C": stc["tc_peak_c"],
                "fdi_Tc_peak_C": fdi["tc_peak_c"],
                "dTc_saved_C": dt_c_saved,
                "SEI_stress_red_pct": sei_red_pct,
                "static_trip_min": stc["trip_delay_min"],
                "fdi_trip_min": fdi["trip_delay_min"],
            }
        )
    df = pd.DataFrame(rows)
    print("\n[3] Closed-Loop SIL Benchmark: FDI-BMS vs Static 55 C Surface-Cutoff BMS:")
    print(df.to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    return df


def profile_embedded_budget(n_steps: int = 10_000) -> None:
    """Auditable float32 RAM & per-step CPU latency profiler (including ring buffer!)."""
    bms = FDIBMS(cell=CellParams(), t_init_c=25.0, soc_init=0.5)
    # Warmup
    for k in range(200):
        bms.step(2.0 if (k % 40 < 20) else -2.0, 3.7, 25.5, 25.0, 30.0)

    times_ms = np.empty(n_steps, dtype=np.float64)
    for k in range(n_steps):
        i_val = 4.0 if (k % 40 < 20) else (-4.0 if (k % 40 < 30) else 0.0)
        t0 = time.perf_counter()
        bms.step(i_val, 3.7, 26.0, 25.0, 30.0)
        times_ms[k] = (time.perf_counter() - t0) * 1000.0

    # Exact float32 footprint audit
    m1_floats = bms.mod1.theta.size + bms.mod1.P.size + 3          # theta, P, _i_rc, _prev_i, _prev_v
    m2_floats = bms.mod2.knots.size + bms.mod2.s_knots_v_k.size + 3  # knots, weights, c_pol, soc, i_lp
    m3_floats = (
        bms.mod3.x0.size + bms.mod3.P0.size
        + bms.mod3.xA.size + bms.mod3.PA.size
        + bms.mod3.xC.size + bms.mod3.PC.size
        + bms.mod3.xAmb.size + bms.mod3.PAmb.size
        + bms.mod3.probs.size + 5
    )
    m4_floats = 10
    core_bytes = (m1_floats + m2_floats + m3_floats + m4_floats) * 4

    buf_30s_bytes = 13 * 2 * 4     # 360 s rest window @ 30 s
    buf_2s_bytes = 181 * 2 * 4     # 360 s rest window @ 2 s
    buf_max_bytes = 600 * 2 * 4    # deque(maxlen=600) ceiling

    print("\n[4] Auditable Embedded MCU Feasibility (float32, pure NumPy):")
    print(f"    Core state + weights (M1-M4) : {core_bytes:,} B  (M1={m1_floats*4}B, M2={m2_floats*4}B, M3={m3_floats*4}B, M4={m4_floats*4}B)")
    print(f"    Rest dV/dt ring buffer (360s): {buf_30s_bytes:,} B @ 30s | {buf_2s_bytes:,} B @ 2s | {buf_max_bytes:,} B max (maxlen=600)")
    print(f"    Total RAM ceiling            : {core_bytes + buf_max_bytes:,} B (target < 10,240 B)")
    print(
        f"    CPU step time (n={n_steps:,})     : mean={np.mean(times_ms):.3f} ms | "
        f"p95={np.percentile(times_ms, 95):.3f} ms | p99={np.percentile(times_ms, 99):.3f} ms (target < 1.000 ms)"
    )


def main() -> None:
    out_dir = Path("outputs")
    out_dir.mkdir(exist_ok=True)
    run_fault_matrix().to_csv(out_dir / "step5_confusion_matrix.csv", index=False)
    run_isc_sensitivity_sweep().to_csv(out_dir / "step5_isc_sensitivity.csv", index=False)
    run_closed_loop_sil().to_csv(out_dir / "step5_closed_loop_sil.csv", index=False)
    profile_embedded_budget()
    print(f"\nSaved Step 5 CSV artifacts to: {out_dir.resolve()}")


if __name__ == "__main__":
    main()