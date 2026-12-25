"""Module 4: LLR-Gated CUSUM Fault Isolator & Protection State Machine."""

from dataclasses import dataclass
import numpy as np
from .config import CellParams, FaultMode, ObserverConfig, ProtectionConfig
from .module1_resistance import ResistanceEstimate
from .module3_mmae_observer import ObserverDiagnostics


@dataclass(frozen=True)
class ProtectionCommand:
    mode: FaultMode
    i_max_a: float
    cooling_pwm: float
    contactor_open: bool
    cusum_cool: float
    cusum_exo: float
    cusum_amb: float
    reason: str


class FaultIsolatorAndController:
    """
    Combines time-scaled CUSUM persistence with MMAE likelihood dominance,
    statistical rest-time dV/dt confirmation, deep-discharge knee guarding,
    cooling-tail guarding, and R-anchor gating.
    """

    def __init__(self, cell: CellParams, obs_cfg: ObserverConfig, prot_cfg: ProtectionConfig) -> None:
        self.cell = cell
        self.obs_cfg = obs_cfg
        self.cfg = prot_cfg

        self.s_cool: float = 0.0
        self.s_exo: float = 0.0
        self.s_amb: float = 0.0
        self.r_age_filt: float = 0.0
        self._r_anchored: bool = False
        self._low_v_cooldown_s: float = 0.0
        self._prev_ts_est: float | None = None
        self._dts_dt_filt_k_min: float = 0.0
        self._contactor_latched_open: bool = False

    def _compute_core_limited_imax(
        self,
        t_core_c: float,
        t_amb_eff_c: float,
        r_u_eff_k_w: float,
        r_eff_ohm: float,
        t_core_limit_c: float,
        is_charging: bool,
    ) -> float:
        """Steady-state thermal-margin current ceiling: I_max = sqrt((T_lim - T_amb) / ((R_c+R_u)*R_eff))."""
        headroom = max(0.0, t_core_limit_c - max(t_amb_eff_c, t_core_c - 2.0))
        denom = max((self.cell.r_core_k_w + r_u_eff_k_w) * max(r_eff_ohm, 1.0e-3), 1.0e-6)
        i_therm = float(np.sqrt(headroom / denom))
        i_cap = min(self.cfg.i_max_cell_a, i_therm)

        if is_charging and t_core_c < self.cfg.t_core_cold_charge_c:
            i_cap = min(i_cap, self.cfg.i_cold_charge_max_a)
        return max(0.0, i_cap)

    def step(
        self,
        res: ResistanceEstimate,
        diag: ObserverDiagnostics,
        current_a: float,
        t_amb_c: float,
        dt: float = 30.0,
        voltage_v: float = 3.7,
    ) -> ProtectionCommand:
        cfg = self.cfg
        p_h0, p_ha, p_hc, p_hamb = diag.probs
        dt_scale = dt / 30.0
        r_u_nom = self.cell.r_u_nom_at(t_amb_c)

        if res.updated:
            self._r_anchored = True

        a_age = 1.0 - float(np.exp(-dt / max(cfg.aging_tau_s, 1.0)))
        self.r_age_filt += a_age * (res.r_age_frac - self.r_age_filt)

        # Filtered surface temperature slope [K/min] (guards unconfirmed Mode C during cooling tails)
        if self._prev_ts_est is not None and 0.0 < dt <= 600.0:
            dts_k_min = (diag.t_surf_est_c - self._prev_ts_est) * (60.0 / dt)
            a_slope = 1.0 - float(np.exp(-dt / 90.0))
            self._dts_dt_filt_k_min += a_slope * (dts_k_min - self._dts_dt_filt_k_min)
        else:
            self._dts_dt_filt_k_min = 0.0
        self._prev_ts_est = diag.t_surf_est_c

        # Deep-discharge knee cooldown (<3.15 V polarization/entropic spike guard)
        if voltage_v < self.obs_cfg.pe_v_min_v:
            self._low_v_cooldown_s = 300.0
        else:
            self._low_v_cooldown_s = max(0.0, self._low_v_cooldown_s - dt)
        in_low_v_knee = self._low_v_cooldown_s > 0.0

        if diag.tare_locked and (not diag.huber_triggered):
            # --- Cooling channel (Mode A: R_u up) ---
            ha_dominant = (p_ha > p_h0) and (p_ha >= p_hc) and (p_ha >= p_hamb)
            cool_inc = (diag.r_cool_norm - cfg.cool_cusum_drift) if (ha_dominant and diag.pe_active) else -0.15
            self.s_cool = float(np.clip(self.s_cool + cool_inc * dt_scale, 0.0, 2.5 * cfg.cool_cusum_thresh))

            # --- Statistically gated Rest dV/dt (rules ISC in or out ONLY) ---
            is_negative_amb = diag.delta_t_amb_est_k < -cfg.amb_cusum_drift_k
            has_rest_stats = (diag.rest_dv_dt_mv_min is not None) and (diag.rest_dv_dt_t_stat is not None)
            rest_confirms_isc = (
                has_rest_stats
                and diag.rest_dv_dt_mv_min <= self.obs_cfg.isc_dv_dt_thresh_mv_min
                and diag.rest_dv_dt_t_stat <= self.obs_cfg.isc_dv_dt_t_stat
            )
            rest_rules_out_isc = has_rest_stats and abs(diag.rest_dv_dt_t_stat) < 1.5

            # Ambient channel: purely thermal dominance (or negative ambient drop)
            amb_evidence = (
                (is_negative_amb and p_hamb > p_h0)
                or (
                    p_hamb > max(p_h0, p_ha, p_hc)
                    and not rest_confirms_isc
                    and abs(diag.delta_t_amb_est_k) > cfg.amb_cusum_drift_k
                )
            )
            amb_inc = (abs(diag.delta_t_amb_est_k) - cfg.amb_cusum_drift_k) if amb_evidence else -0.25
            self.s_amb = float(np.clip(self.s_amb + amb_inc * dt_scale, 0.0, 2.5 * cfg.amb_cusum_thresh_k_steps))

            # Exothermic channel: require strong HC lead, outside <3.15 V knee, and not a mild cooling tail
            under_load = abs(current_a) > self.obs_cfg.rest_i_thresh_a
            load_anchor_ok = self._r_anchored or (not under_load)
            is_cooling_tail = (self._dts_dt_filt_k_min < -0.02) and (diag.q_anom_est_w < 1.2)
            hc_strong_lead = (
                (p_hc > 0.55)
                and (p_hc > 2.0 * p_ha)
                and (p_hc >= 0.90 * p_hamb)
                and (diag.llr_hc_vs_h0 > diag.llr_ha_vs_h0 + 0.15)
                and (not is_cooling_tail)
            )
            hc_supported = (
                load_anchor_ok
                and (not is_negative_amb)
                and (not rest_rules_out_isc)
                and (not in_low_v_knee or rest_confirms_isc)
                and (rest_confirms_isc or hc_strong_lead)
            )

            if hc_supported:
                if rest_confirms_isc:
                    raw_exo_inc = 3.5 * max(0.0, diag.q_anom_est_w - cfg.exo_cusum_drift_confirmed_w)
                    exo_inc = min(raw_exo_inc, cfg.exo_max_inc_confirmed)
                else:
                    raw_exo_inc = max(0.0, diag.q_anom_est_w - cfg.exo_cusum_drift_w)
                    severe_heating = (
                        (diag.q_anom_est_w >= 1.35)
                        and (diag.q_anom_est_w > 1.25 * res.q_joule_w)
                        and (self._dts_dt_filt_k_min >= 0.15)
                    )
                    inc_cap = cfg.exo_max_inc_severe if severe_heating else cfg.exo_max_inc_per_30s
                    exo_inc = min(raw_exo_inc, inc_cap)
            else:
                exo_inc = -0.50 if rest_rules_out_isc else -0.25
            self.s_exo = float(np.clip(self.s_exo + exo_inc * dt_scale, 0.0, 2.5 * cfg.exo_cusum_thresh_w_steps))

        is_aged = self.r_age_filt >= cfg.aging_warn_frac
        is_cool_fault = self.s_cool >= cfg.cool_cusum_thresh
        is_exo_fault = self.s_exo >= cfg.exo_cusum_thresh_w_steps
        is_amb_fault = self.s_amb >= cfg.amb_cusum_thresh_k_steps

        is_charging = (current_a > 0.0) if self.cell.charge_positive else (current_a < 0.0)

        if self._contactor_latched_open or is_exo_fault:
            self._contactor_latched_open = True
            return ProtectionCommand(
                mode=FaultMode.MODE_C_EXOTHERMIC,
                i_max_a=0.0,
                cooling_pwm=cfg.pwm_emergency,
                contactor_open=True,
                cusum_cool=self.s_cool,
                cusum_exo=self.s_exo,
                cusum_amb=self.s_amb,
                reason=f"Persistent exothermic heat ({diag.q_anom_est_w:.2f} W) detected; emergency contactor trip.",
            )

        if is_aged and is_cool_fault:
            i_lim = self._compute_core_limited_imax(
                diag.t_core_est_c, t_amb_c, diag.r_u_est_k_w, res.r_eff_ohm, cfg.t_core_max_aged_c, is_charging
            )
            return ProtectionCommand(
                mode=FaultMode.MODE_D_COMPOUND,
                i_max_a=i_lim,
                cooling_pwm=cfg.pwm_emergency,
                contactor_open=False,
                cusum_cool=self.s_cool,
                cusum_exo=self.s_exo,
                cusum_amb=self.s_amb,
                reason=f"Compound aging (+{100*self.r_age_filt:.0f}%) & cooling loss (R_u={diag.r_u_est_k_w:.1f} K/W).",
            )

        if is_cool_fault:
            i_lim = self._compute_core_limited_imax(
                diag.t_core_est_c, t_amb_c, diag.r_u_est_k_w, res.r_eff_ohm, cfg.t_core_max_normal_c, is_charging
            )
            return ProtectionCommand(
                mode=FaultMode.MODE_A_COOLING,
                i_max_a=i_lim,
                cooling_pwm=cfg.pwm_boost,
                contactor_open=False,
                cusum_cool=self.s_cool,
                cusum_exo=self.s_exo,
                cusum_amb=self.s_amb,
                reason=f"External cooling / TIM degradation (R_u={diag.r_u_est_k_w:.1f} K/W); boosting cooling.",
            )

        if is_amb_fault:
            t_amb_eff = t_amb_c + diag.delta_t_amb_est_k
            i_lim = self._compute_core_limited_imax(
                diag.t_core_est_c, t_amb_eff, r_u_nom, res.r_eff_ohm, cfg.t_core_max_normal_c, is_charging
            )
            pwm = cfg.pwm_boost if diag.delta_t_amb_est_k > 0.0 else cfg.pwm_nominal
            return ProtectionCommand(
                mode=FaultMode.MODE_A_AMB_SHIFT,
                i_max_a=i_lim,
                cooling_pwm=pwm,
                contactor_open=False,
                cusum_cool=self.s_cool,
                cusum_exo=self.s_exo,
                cusum_amb=self.s_amb,
                reason=f"Ambient / bath setpoint shift ({diag.delta_t_amb_est_k:+.1f} K); cell healthy.",
            )

        if is_aged:
            i_lim = self._compute_core_limited_imax(
                diag.t_core_est_c, t_amb_c, r_u_nom, res.r_eff_ohm, cfg.t_core_max_aged_c, is_charging
            )
            return ProtectionCommand(
                mode=FaultMode.MODE_B_AGING,
                i_max_a=i_lim,
                cooling_pwm=cfg.pwm_nominal,
                contactor_open=False,
                cusum_cool=self.s_cool,
                cusum_exo=self.s_exo,
                cusum_amb=self.s_amb,
                reason=f"Normal impedance aging (+{100*self.r_age_filt:.0f}%); tightening core-limited I_max.",
            )

        i_lim = self._compute_core_limited_imax(
            diag.t_core_est_c, t_amb_c, r_u_nom, res.r_eff_ohm, cfg.t_core_max_normal_c, is_charging
        )
        return ProtectionCommand(
            mode=FaultMode.HEALTHY,
            i_max_a=i_lim,
            cooling_pwm=cfg.pwm_nominal,
            contactor_open=False,
            cusum_cool=self.s_cool,
            cusum_exo=self.s_exo,
            cusum_amb=self.s_amb,
            reason="All diagnostic channels nominal.",
        )