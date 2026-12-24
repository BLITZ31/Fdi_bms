"""Module 2: Bounded Non-Joule Electrochemical Heat Compensator (voltage-free)."""

from pathlib import Path
import numpy as np
from .config import CellParams, ObserverConfig
from .thermal_math import arrhenius_factor, exact_2node_discretize


class BoundedECHeatCompensator:
    """
    Predicts normal non-Joule electrochemical heat:
        Q_ec = Q_rev(I, SOC, T_c) + Q_slow_pol(I_lp, T_c)

    Deliberately excludes live loaded terminal voltage V(t) so soft-ISC voltage
    sag cannot inflate Q_ec and mask Q_anom.
    """

    def __init__(self, cell: CellParams, cfg: ObserverConfig, n_knots: int = 11) -> None:
        self.cell = cell
        self.cfg = cfg
        self.sign = 1.0 if cell.charge_positive else -1.0
        self.knots = np.linspace(0.0, 1.0, n_knots, dtype=np.float64)

        self.s_knots_v_k = np.array(
            [-2.5e-4, -1.0e-4, 0.5e-4, 1.2e-4, 1.0e-4, 0.4e-4, -0.2e-4, -0.6e-4, -0.8e-4, -0.5e-4, -0.2e-4],
            dtype=np.float64,
        )
        if n_knots != len(self.s_knots_v_k):
            self.s_knots_v_k = np.zeros(n_knots, dtype=np.float64)

        self.c_pol_ohm: float = 0.004
        self.soc_est: float = 0.5
        self.i_lp: float = 0.0

    def reset_state(self, soc_init: float = 0.5) -> None:
        self.soc_est = float(np.clip(soc_init, 0.0, 1.0))
        self.i_lp = 0.0

    def save_weights(self, path: str | Path) -> None:
        np.savez(path, knots=self.knots, s_knots_v_k=self.s_knots_v_k, c_pol_ohm=np.array([self.c_pol_ohm]))

    def load_weights(self, path: str | Path) -> None:
        d = np.load(path)
        self.knots = d["knots"].astype(np.float64)
        self.s_knots_v_k = d["s_knots_v_k"].astype(np.float64)
        self.c_pol_ohm = float(d["c_pol_ohm"][0])

    def _basis_row(self, soc: float) -> np.ndarray:
        s = float(np.clip(soc, 0.0, 1.0))
        basis = np.zeros_like(self.knots)
        idx = int(np.searchsorted(self.knots, s, side="right")) - 1
        idx = int(np.clip(idx, 0, len(self.knots) - 2))
        x0, x1 = self.knots[idx], self.knots[idx + 1]
        w1 = (s - x0) / (x1 - x0)
        basis[idx] = 1.0 - w1
        basis[idx + 1] = w1
        return basis

    def step(
        self,
        current_a: float,
        t_core_est_c: float,
        dt: float,
        q_joule_w: float,
        soc_override: float | None = None,
    ) -> float:
        if soc_override is not None:
            self.soc_est = float(np.clip(soc_override, 0.0, 1.0))
        else:
            dsoc = self.sign * current_a * dt / (3600.0 * self.cell.nominal_capacity_ah)
            self.soc_est = float(np.clip(self.soc_est + dsoc, 0.0, 1.0))

        alpha_lp = 1.0 - float(np.exp(-dt / max(self.cfg.ec_pol_tau_s, 1.0)))
        self.i_lp += alpha_lp * (current_a - self.i_lp)

        t_kelvin = t_core_est_c + 273.15
        du_dt = float(self._basis_row(self.soc_est) @ self.s_knots_v_k)
        du_dt = float(np.clip(du_dt, -self.cfg.ec_entropic_bound_v_k, self.cfg.ec_entropic_bound_v_k))

        q_rev = (self.sign * current_a) * t_kelvin * du_dt
        max_rev = self.cfg.ec_entropic_bound_v_k * t_kelvin * abs(current_a)
        q_rev = float(np.clip(q_rev, -max_rev, max_rev))

        f_arr = arrhenius_factor(t_core_est_c, self.cell.alpha_t_per_k, self.cell.t_ref_c, self.cell.ea_over_r_k, self.cell.w_ct_arrhenius)
        q_pol_raw = self.c_pol_ohm * f_arr * (self.i_lp ** 2)
        q_pol_cap = self.cfg.ec_pol_max_frac_joule * max(q_joule_w, 0.05)
        q_pol = float(np.clip(q_pol_raw, 0.0, q_pol_cap))

        return q_rev + q_pol

    def build_filtered_design_matrix(
        self,
        current_a: np.ndarray,
        soc_01: np.ndarray,
        t_surf_meas_c: np.ndarray,
        q_joule_w: np.ndarray,
        t_amb_eff_c: float,
        dt: np.ndarray,
        segment_start: np.ndarray,
        valid_mask: np.ndarray,
        r_u_fit_k_w: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Differentiation-free linear Output-Error regressor filtering through the exact
        2-node thermal ODE. Directly maps basis features -> surface temperature [K].
        """
        c = self.cell
        ru = r_u_fit_k_w if r_u_fit_k_w is not None else c.r_u_nom_k_w
        n = len(current_a)
        k = len(self.knots)
        m = k + 1

        psi_surf = np.zeros((n, m), dtype=np.float64)
        y_res = np.zeros(n, dtype=np.float64)

        # Thermal states: x_j (2,) for Q_Joule + T_amb, and X_basis (2, m) for each basis feature
        x_j = np.array([t_amb_eff_c, t_amb_eff_c], dtype=np.float64)
        X_b = np.zeros((2, m), dtype=np.float64)
        i_lp = 0.0

        last_dt = -1.0
        F, G = np.eye(2), np.zeros((2, 2))
        phi = np.zeros(m, dtype=np.float64)

        for idx in range(n):
            if not valid_mask[idx]:
                continue
            if segment_start[idx] or dt[idx] <= 0.0 or dt[idx] > 600.0:
                x_j[:] = t_surf_meas_c[idx]
                X_b.fill(0.0)
                i_lp = 0.0
                continue

            dti = float(dt[idx])
            if abs(dti - last_dt) > 1.0e-6:
                F, G = exact_2node_discretize(dti, c.r_core_k_w, ru, c.c_core_j_k, c.c_surf_j_k)
                last_dt = dti

            a_lp = 1.0 - float(np.exp(-dti / max(self.cfg.ec_pol_tau_s, 1.0)))
            i_lp += a_lp * (current_a[idx] - i_lp)

            # Propagate Joule + ambient baseline
            x_j = F @ x_j + G[:, 0] * q_joule_w[idx] + G[:, 1] * t_amb_eff_c

            # Build instantaneous basis row phi (no raw voltage!)
            t_k = float(x_j[0]) + 273.15
            phi[:k] = (self.sign * current_a[idx]) * t_k * self._basis_row(float(soc_01[idx]))
            f_arr = arrhenius_factor(float(x_j[0]), c.alpha_t_per_k, c.t_ref_c, c.ea_over_r_k, c.w_ct_arrhenius)
            phi[k] = f_arr * (i_lp ** 2)

            # Propagate basis responses through exact same 2-node thermal dynamics
            X_b = F @ X_b + np.outer(G[:, 0], phi)
            psi_surf[idx] = X_b[1]
            y_res[idx] = t_surf_meas_c[idx] - x_j[1]

        return psi_surf, y_res

    def solve_ridge_from_normal_equations(
        self,
        xtx: np.ndarray,
        xty: np.ndarray,
        ridge_alpha: float = 5.0e4,
        smooth_alpha: float = 2.0e5,
    ) -> None:
        """Solve smooth bounded Ridge regression from accumulated normal equations (X^T X, X^T y)."""
        k = len(self.knots)
        reg = np.eye(k + 1, dtype=np.float64) * ridge_alpha
        reg[k, k] = ridge_alpha * 1.0e-3  # Lighter penalty on scalar c_pol_ohm
        for j in range(k - 1):
            reg[j, j] += smooth_alpha
            reg[j + 1, j + 1] += smooth_alpha
            reg[j, j + 1] -= smooth_alpha
            reg[j + 1, j] -= smooth_alpha

        w = np.linalg.solve(xtx + reg, xty)
        self.s_knots_v_k = np.clip(w[:k], -self.cfg.ec_entropic_bound_v_k, self.cfg.ec_entropic_bound_v_k)
        self.c_pol_ohm = float(np.clip(w[k], 0.0, 0.025))