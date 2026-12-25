"""Module 3: Parallel MMAE 2-Node Thermal Observer with Scale-Invariant Disturbance Bandwidth."""

from collections import deque
from dataclasses import dataclass
import numpy as np
from .config import CellParams, ObserverConfig
from .thermal_math import exact_2node_discretize


@dataclass(frozen=True)
class ObserverDiagnostics:
    t_core_est_c: float              # MMAE-blended core temperature estimate [C]
    t_surf_est_c: float              # MMAE-blended surface temperature estimate [C]
    prior_innov_h0_k: float          # Un-gameable 1-step-ahead prior innovation of H0 [K]
    r_u_est_k_w: float               # Convective thermal resistance from H_A [K/W]
    r_cool_norm: float               # (r_u_est / r_u_nom(T_amb)) - 1.0
    q_anom_est_w: float              # Anomalous exothermic heat from H_C [W]
    delta_t_amb_est_k: float         # Ambient setpoint shift from H_amb [K]
    probs: tuple[float, float, float, float]  # (P_H0, P_HA, P_HC, P_Hamb)
    llr_ha_vs_h0: float
    llr_hc_vs_h0: float
    llr_hamb_vs_h0: float
    pe_active: bool                  # True when thermal excitation allows R_u updates
    huber_triggered: bool            # True ONLY when ALL 4 models reject a single-step spike
    tare_locked: bool                # True once BoL ambient tare has locked (or if disabled)
    rest_dv_dt_mv_min: float | None  # Relaxed rest voltage slope (None if insufficient window)
    rest_dv_dt_t_stat: float | None  # OLS t-statistic for rest voltage slope


class MMAEThermalObserver:
    """Four-hypothesis Multiple-Model Adaptive Estimation (MMAE) bank."""

    def __init__(self, cell: CellParams, cfg: ObserverConfig, t_init_c: float = 25.0) -> None:
        self.cell = cell
        self.cfg = cfg
        self.sign = 1.0 if cell.charge_positive else -1.0

        self._I2 = np.eye(2, dtype=np.float64)
        self._I3 = np.eye(3, dtype=np.float64)
        self._h2 = np.array([0.0, 1.0], dtype=np.float64)
        self._h3 = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        self._mix_prior = np.array([0.70, 0.10, 0.10, 0.10], dtype=np.float64)

        self._cached_dt: float = -1.0
        self._cached_ru_nom: float = -1.0
        self._F_nom = np.eye(2, dtype=np.float64)
        self._G_nom = np.zeros((2, 2), dtype=np.float64)

        self.t_amb_tare_k: float = 0.0
        self._tare_locked: bool = not cfg.enable_startup_tare
        self._tare_samples: list[float] = []
        self._tare_rest_s: float = 0.0

        self._last_load_sign: float = 0.0  # +1 if last active load was charge, -1 if discharge
        self._rest_elapsed_s: float = 0.0
        self._rest_buf: deque[tuple[float, float]] = deque(maxlen=600)
        self._sim_time_s: float = 0.0
        self._init_filter_states(t_init_c)

    def _eff_thermal_gain_k_w(self, r_u_nom: float) -> float:
        """
        Diagnostic-horizon thermal impedance [K/W]:
            R_eff_diag = R_u * (1 - exp(-tau_diag / ((C_c + C_s) * R_u)))
        Matches R_u under strong cooling and smoothly bounds to tau_diag / C_tot
        in the near-adiabatic limit so HC and Hamb share surface-temp bandwidth.
        """
        c_tot = self.cell.c_core_j_k + self.cell.c_surf_j_k
        tau_sys = max(c_tot * r_u_nom, 1.0)
        return max(r_u_nom * (1.0 - float(np.exp(-self.cfg.dist_horizon_s / tau_sys))), 0.05)

    def _init_filter_states(self, t_c: float, t_amb_c: float | None = None) -> None:
        self.x0 = np.array([t_c, t_c], dtype=np.float64)
        self.P0 = np.diag([1.0, 0.5])

        ru_init = self.cell.r_u_nom_at(t_c if t_amb_c is None else t_amb_c)
        r_eff_init = self._eff_thermal_gain_k_w(ru_init)

        self.xA = np.array([t_c, t_c, np.log(ru_init)], dtype=np.float64)
        self.PA = np.diag([1.0, 0.5, 0.25])

        self.xC = np.array([t_c, t_c, 0.0], dtype=np.float64)
        self.PC = np.diag([1.0, 0.5, 0.50 / (r_eff_init ** 2)])

        self.xAmb = np.array([t_c, t_c, 0.0], dtype=np.float64)
        self.PAmb = np.diag([1.0, 0.5, 0.50])

        self.probs = np.array([0.85, 0.05, 0.05, 0.05], dtype=np.float64)
        self.q_filt_w = 0.0

    def reset_thermal_states(self, t_surf_c: float) -> None:
        """Re-anchor thermal states after a masked Check-Up or logging gap (preserves tare & fault params)."""
        self.x0[0] = t_surf_c
        self.x0[1] = t_surf_c
        self.xA[0] = t_surf_c
        self.xA[1] = t_surf_c
        self.xC[0] = t_surf_c
        self.xC[1] = t_surf_c
        self.xAmb[0] = t_surf_c
        self.xAmb[1] = t_surf_c
        self.q_filt_w = 0.0
        self._rest_elapsed_s = 0.0
        self._rest_buf.clear()

    def _huber_update(
        self,
        x_pred: np.ndarray,
        P_pred: np.ndarray,
        h_vec: np.ndarray,
        I_n: np.ndarray,
        y_meas: float,
        freeze_idx: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray, float, float, float, bool]:
        y_hat = float(x_pred[1])
        innov = y_meas - y_hat
        r_nom = self.cfg.meas_std_k ** 2
        p11 = float(P_pred[1, 1])
        s_nom = p11 + r_nom
        z = abs(innov) / np.sqrt(max(s_nom, 1.0e-9))

        huber_active = z > self.cfg.huber_delta
        r_eff = r_nom * ((z / self.cfg.huber_delta) ** 2) if huber_active else r_nom
        s_eff = p11 + r_eff

        k_gain = P_pred[:, 1] / s_eff
        if freeze_idx is not None:
            k_gain = k_gain.copy()
            k_gain[freeze_idx] = 0.0

        x_upd = x_pred + k_gain * innov
        ikh = I_n - np.outer(k_gain, h_vec)
        P_upd = ikh @ P_pred @ ikh.T + r_eff * np.outer(k_gain, k_gain)

        z2_capped = min((innov ** 2) / max(s_nom, 1.0e-9), self.cfg.nll_cap_z2)
        log_lik = -0.5 * (np.log(2.0 * np.pi * max(s_nom, 1.0e-9)) + z2_capped)
        return x_upd, P_upd, innov, s_nom, float(log_lik), huber_active

    def _update_rest_dv_dt(
        self, current_a: float, voltage_v: float, dt: float
    ) -> tuple[float | None, float | None]:
        self._sim_time_s += dt
        if abs(current_a) > 0.3:
            self._last_load_sign = 1.0 if (self.sign * current_a) > 0.0 else -1.0

        if abs(current_a) <= self.cfg.rest_i_thresh_a:
            self._rest_elapsed_s += dt
            relax_req = (
                self.cfg.rest_relax_sec_post_chg
                if self._last_load_sign > 0.0
                else self.cfg.rest_relax_sec
            )
            if self._rest_elapsed_s >= relax_req:
                self._rest_buf.append((self._sim_time_s, voltage_v))
                while self._rest_buf and (self._sim_time_s - self._rest_buf[0][0]) > self.cfg.rest_window_sec:
                    self._rest_buf.popleft()
                n = len(self._rest_buf)
                span_s = (self._rest_buf[-1][0] - self._rest_buf[0][0]) if n >= 2 else 0.0
                if n >= self.cfg.rest_min_samples and span_s >= self.cfg.rest_min_window_sec:
                    ts = np.array([p[0] for p in self._rest_buf], dtype=np.float64)
                    vs = np.array([p[1] for p in self._rest_buf], dtype=np.float64)
                    t_c = ts - ts.mean()
                    v_m = float(vs.mean())
                    denom = float(np.dot(t_c, t_c))
                    if denom > 1.0:
                        slope_v_per_s = float(np.dot(t_c, vs - v_m) / denom)
                        resid = (vs - v_m) - slope_v_per_s * t_c
                        s2_emp = float(np.dot(resid, resid)) / max(n - 2, 1)
                        s2_eff = max(s2_emp, self.cfg.rest_v_noise_floor_v ** 2)
                        se_v_per_s = float(np.sqrt(s2_eff / denom))
                        t_stat = slope_v_per_s / max(se_v_per_s, 1.0e-12)
                        return slope_v_per_s * 60.0 * 1000.0, float(t_stat)
        else:
            self._rest_elapsed_s = 0.0
            self._rest_buf.clear()
        return None, None

    def step(
        self,
        q_known_w: float,
        t_amb_c: float,
        t_surf_meas_c: float,
        current_a: float,
        voltage_v: float,
        dt: float,
    ) -> ObserverDiagnostics:
        c = self.cell
        cfg = self.cfg
        r_u_nom = c.r_u_nom_at(t_amb_c)

        # Hold fault states cleanly at nominal until one-time BoL thermally steady rest tare locks
        if not self._tare_locked:
            if abs(current_a) <= cfg.rest_i_thresh_a and abs(t_surf_meas_c - t_amb_c) <= 4.5:
                self._tare_rest_s += dt
                self._tare_samples.append(t_surf_meas_c - t_amb_c)
                if self._tare_rest_s >= cfg.tare_rest_sec_required and len(self._tare_samples) >= 6:
                    half = len(self._tare_samples) // 2
                    drift_k = abs(
                        float(np.median(self._tare_samples[half:]))
                        - float(np.median(self._tare_samples[:half]))
                    )
                    if drift_k <= cfg.tare_max_span_k:
                        self.t_amb_tare_k = float(
                            np.clip(np.median(self._tare_samples), cfg.tare_min_k, cfg.tare_max_k)
                        )
                        self._tare_locked = True
                        self._init_filter_states(t_surf_meas_c, t_amb_c)
            else:
                self._tare_rest_s = 0.0
                self._tare_samples.clear()

            if not self._tare_locked:
                return ObserverDiagnostics(
                    t_core_est_c=t_surf_meas_c,
                    t_surf_est_c=t_surf_meas_c,
                    prior_innov_h0_k=0.0,
                    r_u_est_k_w=r_u_nom,
                    r_cool_norm=0.0,
                    q_anom_est_w=0.0,
                    delta_t_amb_est_k=0.0,
                    probs=(0.85, 0.05, 0.05, 0.05),
                    llr_ha_vs_h0=0.0,
                    llr_hc_vs_h0=0.0,
                    llr_hamb_vs_h0=0.0,
                    pe_active=False,
                    huber_triggered=False,
                    tare_locked=False,
                    rest_dv_dt_mv_min=None,
                    rest_dv_dt_t_stat=None,
                )

        t_amb_eff = t_amb_c + self.t_amb_tare_k

        # PE gate: requires genuine known heating excitation AND outside <3.15 V knee
        a_pe = 1.0 - float(np.exp(-dt / max(cfg.pe_q_tau_s, 1.0)))
        self.q_filt_w += a_pe * (max(q_known_w, 0.0) - self.q_filt_w)
        q_exc = max(max(q_known_w, 0.0), self.q_filt_w)
        pe_active = (
            (q_exc * r_u_nom) >= cfg.pe_min_expected_rise_k
            and abs(t_surf_meas_c - t_amb_eff) >= cfg.pe_min_delta_t_k
            and voltage_v >= cfg.pe_v_min_v
        )

        if abs(dt - self._cached_dt) > 1.0e-6 or abs(r_u_nom - self._cached_ru_nom) > 1.0e-6:
            self._F_nom, self._G_nom = exact_2node_discretize(dt, c.r_core_k_w, r_u_nom, c.c_core_j_k, c.c_surf_j_k)
            self._cached_dt = dt
            self._cached_ru_nom = r_u_nom
        F_nom, G_nom = self._F_nom, self._G_nom
        u_nom = np.array([q_known_w, t_amb_eff], dtype=np.float64)
        gu_nom = G_nom @ u_nom
        q_tc = (cfg.q_tc_std_k_per_rt_s ** 2) * dt
        q_ts = (cfg.q_ts_std_k_per_rt_s ** 2) * dt

        # Scale-invariant disturbance noise: HC and Hamb share identical surface-temp mobility
        r_eff_diag = self._eff_thermal_gain_k_w(r_u_nom)
        q_anom_std = cfg.q_dist_k_per_rt_s / r_eff_diag

        # --- Model 0: H0 (Nominal) ---
        x0_p = F_nom @ self.x0 + gu_nom
        P0_p = F_nom @ self.P0 @ F_nom.T
        P0_p[0, 0] += q_tc
        P0_p[1, 1] += q_ts
        self.x0, self.P0, innov0, _, ll0, huber0 = self._huber_update(x0_p, P0_p, self._h2, self._I2, t_surf_meas_c)

        # --- Model 1: HA (Convective R_u Fault, EKF on ln(R_u) with PE gate) ---
        th_u = float(self.xA[2])
        ru_curr = float(np.exp(th_u))
        F_a, G_a = exact_2node_discretize(dt, c.r_core_k_w, ru_curr, c.c_core_j_k, c.c_surf_j_k)
        xA_2_p = F_a @ self.xA[:2] + G_a @ u_nom
        xA_p = np.array([xA_2_p[0], xA_2_p[1], th_u], dtype=np.float64)

        eps = 1.0e-4
        F_ap, G_ap = exact_2node_discretize(dt, c.r_core_k_w, float(np.exp(th_u + eps)), c.c_core_j_k, c.c_surf_j_k)
        d_x2_dth = ((F_ap @ self.xA[:2] + G_ap @ u_nom) - xA_2_p) / eps

        JA = self._I3.copy()
        JA[:2, :2] = F_a
        JA[:2, 2] = d_x2_dth
        PA_p = JA @ self.PA @ JA.T
        PA_p[0, 0] += q_tc
        PA_p[1, 1] += q_ts
        if pe_active:
            PA_p[2, 2] += (cfg.q_log_ru_per_rt_s ** 2) * dt

        self.xA, self.PA, _, _, llA, huberA = self._huber_update(
            xA_p, PA_p, self._h3, self._I3, t_surf_meas_c, freeze_idx=(None if pe_active else 2)
        )
        self.xA[2] = float(np.clip(self.xA[2], np.log(cfg.ru_min_k_w), np.log(cfg.ru_max_k_w)))

        # --- Model 2: HC (Exothermic Q_anom Fault, exact linear 3-state KF) ---
        FC = self._I3.copy()
        FC[:2, :2] = F_nom
        FC[:2, 2] = G_nom[:, 0]
        xC_p = FC @ self.xC
        xC_p[0] += gu_nom[0]
        xC_p[1] += gu_nom[1]
        PC_p = FC @ self.PC @ FC.T
        PC_p[0, 0] += q_tc
        PC_p[1, 1] += q_ts
        PC_p[2, 2] += (q_anom_std ** 2) * dt
        self.xC, self.PC, _, _, llC, huberC = self._huber_update(xC_p, PC_p, self._h3, self._I3, t_surf_meas_c)
        self.xC[2] = float(np.clip(self.xC[2], -0.25, 15.0))

        # --- Model 3: Hamb (Ambient Shift dT_amb, exact linear 3-state KF) ---
        FAmb = self._I3.copy()
        FAmb[:2, :2] = F_nom
        FAmb[:2, 2] = G_nom[:, 1]
        xAmb_p = FAmb @ self.xAmb
        xAmb_p[0] += gu_nom[0]
        xAmb_p[1] += gu_nom[1]
        PAmb_p = FAmb @ self.PAmb @ FAmb.T
        PAmb_p[0, 0] += q_tc
        PAmb_p[1, 1] += q_ts
        PAmb_p[2, 2] += (cfg.q_dist_k_per_rt_s ** 2) * dt
        self.xAmb, self.PAmb, _, _, llAmb, huberAmb = self._huber_update(
            xAmb_p, PAmb_p, self._h3, self._I3, t_surf_meas_c
        )
        self.xAmb[2] = float(np.clip(self.xAmb[2], -25.0, 25.0))

        # --- Rest-Time Electrical dV/dt ONLY acts on HC ---
        rest_dv_dt, rest_t_stat = self._update_rest_dv_dt(current_a, voltage_v, dt)
        llC_elec = 0.0
        if rest_dv_dt is not None and rest_t_stat is not None:
            if rest_dv_dt <= cfg.isc_dv_dt_thresh_mv_min and rest_t_stat <= cfg.isc_dv_dt_t_stat:
                llC_elec = 2.5
            elif abs(rest_t_stat) < 1.5 and float(self.xC[2]) > 0.35:
                llC_elec = -2.0

       # --- MMAE Posterior Probability Update (dt-invariant Markov retention) ---
        pen = cfg.mmae_parsimony_pen
        log_liks = np.array([ll0, llA - pen, llC - pen + llC_elec, llAmb - pen], dtype=np.float64)
        rho = float(0.96 ** (np.clip(dt, 0.1, 600.0) / 30.0))
        prior_p = rho * self.probs + (1.0 - rho) * self._mix_prior
        log_post = np.log(np.maximum(prior_p, 1.0e-12)) + log_liks
        log_post -= np.max(log_post)
        post = np.exp(log_post)
        post = np.maximum(post / np.sum(post), cfg.mmae_prob_floor)
        self.probs = post / np.sum(post)

        t_core_est = float(
            self.probs[0] * self.x0[0] + self.probs[1] * self.xA[0]
            + self.probs[2] * self.xC[0] + self.probs[3] * self.xAmb[0]
        )
        t_surf_est = float(
            self.probs[0] * self.x0[1] + self.probs[1] * self.xA[1]
            + self.probs[2] * self.xC[1] + self.probs[3] * self.xAmb[1]
        )

        r_u_est = float(np.exp(self.xA[2]))
        all_models_spike = bool(huber0 and huberA and huberC and huberAmb)

        return ObserverDiagnostics(
            t_core_est_c=t_core_est,
            t_surf_est_c=t_surf_est,
            prior_innov_h0_k=innov0,
            r_u_est_k_w=r_u_est,
            r_cool_norm=(r_u_est / r_u_nom) - 1.0,
            q_anom_est_w=max(0.0, float(self.xC[2])),
            delta_t_amb_est_k=float(self.xAmb[2]),
            probs=(float(self.probs[0]), float(self.probs[1]), float(self.probs[2]), float(self.probs[3])),
            llr_ha_vs_h0=float(llA - ll0),
            llr_hc_vs_h0=float(llC - ll0),
            llr_hamb_vs_h0=float(llAmb - ll0),
            pe_active=pe_active,
            huber_triggered=all_models_spike,
            tare_locked=True,
            rest_dv_dt_mv_min=rest_dv_dt,
            rest_dv_dt_t_stat=rest_t_stat,
        )