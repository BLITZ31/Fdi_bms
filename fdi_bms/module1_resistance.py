"""Module 1: Online Electrical Resistance Anchor (1-RC Kalman-RLS + Arrhenius at T_c)."""

from dataclasses import dataclass
import numpy as np
from .config import CellParams, ObserverConfig
from .thermal_math import arrhenius_factor


@dataclass(frozen=True)
class ResistanceEstimate:
    r_ref_25c_ohm: float    # Temperature-normalized 1 s equivalent resistance at 25 C [Ohm]
    r_eff_ohm: float        # Effective sustained DC resistance at current core temp [Ohm]
    q_joule_w: float        # Anchored 1-RC Joule heat R_0*I^2 + R_1*I_1^2 [W]
    r_age_frac: float       # Fractional growth (r_ref / r_fresh - 1)
    updated: bool           # True if estimator updated on this step


class OnlineResistanceAnchor:
    """
    2-parameter Kalman-RLS estimator on current-step transitions:
        dV_signed = R_ref_25c * (f_Arr(T_c) * g_rc(dt) * dI_signed) + beta_ocv * dq_ah

    where g_rc(dt) = 1 + gamma_rc * (1 - exp(-dt / tau_rc)) unifies 2 s WLTC and 30 s
    cyclic step amplitudes to the same 1 s PULSE reference at 25 C.
    """

    def __init__(self, cell: CellParams, cfg: ObserverConfig) -> None:
        self.cell = cell
        self.cfg = cfg
        self.sign = 1.0 if cell.charge_positive else -1.0

        self.theta = np.array([cell.r_fresh_25c_ohm, 0.28], dtype=np.float64)
        self.P = np.diag([0.045 ** 2, 0.40 ** 2]).astype(np.float64)
        self._I2 = np.eye(2, dtype=np.float64)
        self._Q_step = np.diag([cfg.rls_q_r_ref_ohm ** 2, cfg.rls_q_ocv_slope ** 2])
        self._prev_i: float | None = None
        self._prev_v: float | None = None
        self._i_rc: float = 0.0

    def reset_step_history(self) -> None:
        """Reset 1-step derivative memory across masked Check-Up / gap boundaries."""
        self._prev_i = None
        self._prev_v = None
        self._i_rc = 0.0

    def step(
        self,
        current_a: float,
        voltage_v: float,
        t_core_est_c: float,
        dt: float,
    ) -> ResistanceEstimate:
        c = self.cell
        f_arr = arrhenius_factor(t_core_est_c, c.alpha_t_per_k, c.t_ref_c, c.ea_over_r_k, c.w_ct_arrhenius)
        updated = False

        # Exact ZOH update for slow RC branch current I_1
        if dt > 0.0 and c.gamma_rc > 0.0:
            a_rc = 1.0 - float(np.exp(-dt / max(c.tau_rc_s, 0.5)))
            self._i_rc += a_rc * (current_a - self._i_rc)
        else:
            a_rc = 0.0
            self._i_rc = current_a

        if self._prev_i is not None and self._prev_v is not None and dt > 0.0:
            di = self.sign * (current_a - self._prev_i)
            dv = voltage_v - self._prev_v
            dq_ah = self.sign * 0.5 * (current_a + self._prev_i) * dt / 3600.0

            v_mid = 0.5 * (voltage_v + self._prev_v)
            in_linear_ocv = self.cfg.rls_v_min_v <= v_mid <= self.cfg.rls_v_max_v

            if abs(di) >= self.cfg.rls_min_delta_i_a and in_linear_ocv:
                g_rc = 1.0 + c.gamma_rc * a_rc
                P_pred = self.P + self._Q_step

                phi = np.array([f_arr * g_rc * di, dq_ah], dtype=np.float64)
                r_meas = self.cfg.rls_v_meas_std_v ** 2
                p_phi = P_pred @ phi
                s_innov = float(phi @ p_phi) + r_meas
                k_gain = p_phi / s_innov

                err = dv - float(phi @ self.theta)
                err_clamped = float(np.clip(err, -0.35, 0.35))
                self.theta = self.theta + k_gain * err_clamped

                ikh = self._I2 - np.outer(k_gain, phi)
                self.P = ikh @ P_pred @ ikh.T + r_meas * np.outer(k_gain, k_gain)

                self.theta[0] = float(
                    np.clip(self.theta[0], self.cfg.r_ref_min_ohm, self.cfg.r_ref_max_ohm)
                )
                self.theta[1] = float(np.clip(self.theta[1], 0.02, 1.50))
                updated = True

        self._prev_i = current_a
        self._prev_v = voltage_v

        r_ref = float(self.theta[0])
        r0_eff = r_ref * f_arr * self.cfg.r_dc_sustained_gain
        r1_eff = r0_eff * c.gamma_rc
        q_joule = (current_a ** 2) * r0_eff + (self._i_rc ** 2) * r1_eff
        r_eff_dc = r0_eff + r1_eff
        r_age = (r_ref / c.r_fresh_25c_ohm) - 1.0

        return ResistanceEstimate(
            r_ref_25c_ohm=r_ref,
            r_eff_ohm=r_eff_dc,
            q_joule_w=q_joule,
            r_age_frac=r_age,
            updated=updated,
        )