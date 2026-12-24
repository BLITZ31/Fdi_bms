"""Self-contained verification harness for fdi_bms foundation."""

import time
import numpy as np
from fdi_bms import CellParams, FDIBMS, FaultMode
from fdi_bms.thermal_math import arrhenius_factor, crank_nicolson_discretize, exact_2node_discretize


def verify_discretization_no_ringing() -> None:
    dt = 30.0
    F_ex, _ = exact_2node_discretize(dt, r_c=3.06, r_u=1.50, c_c=33.2, c_s=3.2)
    F_cn, _ = crank_nicolson_discretize(dt, r_c=3.06, r_u=1.50, c_c=33.2, c_s=3.2)

    eig_ex = np.linalg.eigvals(F_ex)
    eig_cn = np.linalg.eigvals(F_cn)
    print(f"[1] Discretization @ dt=30s, R_u=1.50 K/W:")
    print(f"    Crank-Nicolson eigenvalues : {np.round(eig_cn, 4)}  (negative -> ringing!)")
    print(f"    Exact e^(A*dt) eigenvalues : {np.round(eig_ex, 4)}  (strictly positive)")
    assert np.all(eig_ex > 0.0), "Exact propagator must have strictly positive eigenvalues!"
    assert np.min(eig_cn) < -0.5, "Expected Crank-Nicolson ringing did not reproduce."


def run_synthetic_scenario(
    name: str,
    r_mult: float = 1.0,
    ru_mult_after: float = 1.0,
    q_isc_w_after: float = 0.0,
    amb_shift_k_after: float = 0.0,
    inject_ntc_spikes: bool = False,
    dt: float = 30.0,
    n_steps: int = 160,
    fault_step: int = 40,
    seed: int = 7,
) -> tuple[FaultMode, float, float]:
    """Plant-in-the-loop synthetic benchmark at dt=30 s (80 minutes simulated)."""
    rng = np.random.default_rng(seed)
    cell = CellParams()
    bms = FDIBMS(cell=cell, t_init_c=25.0, soc_init=0.60)

    tc, ts, soc = 25.0, 25.0, 0.60
    t_amb_nom = 25.0
    tc_errors = []
    out = None
    t0 = time.perf_counter()

    for k in range(n_steps):
        # Alternating 10-min drive/charge pulses and 10-min rest periods
        phase = (k // 20) % 4
        i_cmd = 4.5 if phase == 0 else (-4.5 if phase == 2 else 0.0)

        active = k >= fault_step
        ru_true = cell.r_u_nom_k_w * (ru_mult_after if active else 1.0)
        q_isc = q_isc_w_after if active else 0.0
        t_amb_true = t_amb_nom + (amb_shift_k_after if active else 0.0)

        f_arr = arrhenius_factor(tc, cell.alpha_t_per_k, cell.t_ref_c)
        r_true = cell.r_fresh_25c_ohm * r_mult * f_arr
        i_short = q_isc / 3.7 if q_isc > 0.0 else 0.0
        soc = float(np.clip(soc + (i_cmd - i_short) * dt / (3600.0 * cell.nominal_capacity_ah), 0.05, 0.95))

        u_ocv = 3.25 + 0.85 * soc
        v_meas = u_ocv + i_cmd * r_true + float(rng.normal(0.0, 0.002))

        q_total = (i_cmd ** 2) * r_true + q_isc
        F_true, G_true = exact_2node_discretize(dt, cell.r_core_k_w, ru_true, cell.c_core_j_k, cell.c_surf_j_k)
        x_next = F_true @ np.array([tc, ts]) + G_true @ np.array([q_total, t_amb_true])
        tc, ts = float(x_next[0]), float(x_next[1])

        ts_meas = ts + float(rng.normal(0.0, 0.20))
        if inject_ntc_spikes and k in (55, 95, 130):
            ts_meas += 3.6

        out = bms.step(i_cmd, v_meas, ts_meas, t_amb_nom, dt)
        tc_errors.append(out.obs.t_core_est_c - tc)

    assert out is not None
    ms_per_step = (time.perf_counter() - t0) * 1000.0 / n_steps
    tc_rmse = float(np.sqrt(np.mean(np.square(tc_errors[10:]))))
    p = out.obs.probs
    print(
        f"    {name:<27} -> {out.cmd.mode.value:<17} | TcRMSE={tc_rmse:.2f}C "
        f"| R={out.res.r_ref_25c_ohm*1e3:4.1f}mO Ru={out.obs.r_u_est_k_w:4.1f} "
        f"Qa={out.obs.q_anom_est_w:4.2f}W dTa={out.obs.delta_t_amb_est_k:+4.1f}K "
        f"| P=({p[0]:.2f},{p[1]:.2f},{p[2]:.2f},{p[3]:.2f})"
    )
    return out.cmd.mode, tc_rmse, ms_per_step


def main() -> None:
    verify_discretization_no_ringing()
    print("\n[2] 7-Scenario Synthetic Fault Isolation & Spike-Rejection Bench:")
    m_healthy, _, t_ms = run_synthetic_scenario("Healthy Fresh")
    m_ntc, _, _ = run_synthetic_scenario("Healthy + Dual-NTC Spikes", inject_ntc_spikes=True)
    m_age, _, _ = run_synthetic_scenario("Normal Aging (2.5x R_int)", r_mult=2.5)
    m_cool, _, _ = run_synthetic_scenario("Cooling Loss (3.5x R_u)", ru_mult_after=3.5)
    m_amb_neg, _, _ = run_synthetic_scenario("Pool Peltier Drop (-3.0 K)", amb_shift_k_after=-3.0)
    m_isc, _, _ = run_synthetic_scenario("Soft ISC (1.5 W + dV/dt)", q_isc_w_after=1.5)
    m_comp, _, _ = run_synthetic_scenario("Compound (2.5x R + 3.5x Ru)", r_mult=2.5, ru_mult_after=3.5)

    state_bytes_f32 = (10 + 16 + 60 + 15) * 4
    print(f"\n[3] Embedded Feasibility: ~{state_bytes_f32} bytes (float32) << 10 KB | {t_ms:.3f} ms/step << 1 ms")

    assert m_healthy == FaultMode.HEALTHY
    assert m_ntc == FaultMode.HEALTHY
    assert m_age == FaultMode.MODE_B_AGING
    assert m_cool == FaultMode.MODE_A_COOLING
    assert m_amb_neg == FaultMode.MODE_A_AMB_SHIFT
    assert m_isc == FaultMode.MODE_C_EXOTHERMIC
    assert m_comp == FaultMode.MODE_D_COMPOUND
    print("\nALL FOUNDATION CHECKS PASSED.")


if __name__ == "__main__":
    main()