"""Exact 2-node thermal ODE discretization and Arrhenius utilities."""

import numpy as np


def arrhenius_factor(
    t_c: float,
    alpha_t: float = 0.0165,
    t_ref_c: float = 25.0,
    ea_over_r_k: float | None = None,
    w_ct: float = 1.0,
) -> float:
    """
    Two-component ohmic + Butler-Volmer Arrhenius factor when ea_over_r_k is set:
        f(T) = (1 - w_ct) + w_ct * exp(Ea_ct/R * (1/T_K - 1/T_ref_K))
    Falls back to exp(-alpha_t * (T - T_ref)) when ea_over_r_k is None.
    """
    if ea_over_r_k is not None:
        t_k = max(t_c + 273.15, 220.0)
        t_ref_k = t_ref_c + 273.15
        return float((1.0 - w_ct) + w_ct * np.exp(ea_over_r_k * (1.0 / t_k - 1.0 / t_ref_k)))
    return float(np.exp(-alpha_t * (t_c - t_ref_c)))


def exact_2node_discretize(
    dt: float,
    r_c: float,
    r_u: float,
    c_c: float,
    c_s: float,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Exact Zero-Order-Hold (ZOH) discretization of the 2-node thermal ODE:
        C_c * dT_c/dt = (T_s - T_c)/R_c + Q_gen
        C_s * dT_s/dt = (T_c - T_s)/R_c + (T_amb - T_s)/R_u

    State x = [T_c, T_s]^T, input u = [Q_gen, T_amb]^T.
    Unconditionally stable and oscillation-free for any dt > 0 (including dt = 30 s).
    """
    a11 = -1.0 / (r_c * c_c)
    a12 = 1.0 / (r_c * c_c)
    a21 = 1.0 / (r_c * c_s)
    a22 = -(1.0 / (r_c * c_s) + 1.0 / (r_u * c_s))

    tr = a11 + a22
    disc = float(np.sqrt((a11 - a22) ** 2 + 4.0 * a12 * a21))
    lam1 = 0.5 * (tr + disc)
    lam2 = 0.5 * (tr - disc)

    e1 = float(np.exp(lam1 * dt))
    e2 = float(np.exp(lam2 * dt))

    c1 = (e1 - e2) / disc
    c0 = (lam1 * e2 - lam2 * e1) / disc

    f00 = c0 + c1 * a11
    f01 = c1 * a12
    f10 = c1 * a21
    f11 = c0 + c1 * a22
    F = np.array([[f00, f01], [f10, f11]], dtype=np.float64)

    # Exact steady-state gain matrix M_ss = [[r_c + r_u, 1], [r_u, 1]]; G = (I - F) @ M_ss
    g00 = (1.0 - f00) * (r_c + r_u) - f01 * r_u
    g01 = (1.0 - f00) - f01
    g10 = -f10 * (r_c + r_u) + (1.0 - f11) * r_u
    g11 = -f10 + (1.0 - f11)
    G = np.array([[g00, g01], [g10, g11]], dtype=np.float64)
    return F, G


def crank_nicolson_discretize(
    dt: float,
    r_c: float,
    r_u: float,
    c_c: float,
    c_s: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Reference Crank-Nicolson discretization (kept strictly for ringing ablation tests)."""
    A = np.array(
        [
            [-1.0 / (r_c * c_c), 1.0 / (r_c * c_c)],
            [1.0 / (r_c * c_s), -(1.0 / (r_c * c_s) + 1.0 / (r_u * c_s))],
        ],
        dtype=np.float64,
    )
    B = np.array(
        [
            [1.0 / c_c, 0.0],
            [0.0,       1.0 / (r_u * c_s)],
        ],
        dtype=np.float64,
    )
    I2 = np.eye(2, dtype=np.float64)
    lhs_inv = np.linalg.inv(I2 - 0.5 * dt * A)
    F = lhs_inv @ (I2 + 0.5 * dt * A)
    G = lhs_inv @ (dt * B)
    return F, G