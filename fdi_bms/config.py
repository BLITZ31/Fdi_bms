"""Configuration, verified cell constants, and fault mode definitions."""

from dataclasses import dataclass
from enum import Enum
import numpy as np

class FaultMode(str, Enum):
    HEALTHY = "HEALTHY"
    MODE_A_COOLING = "MODE_A_COOLING"          # Convective / TIM loss (R_u up)
    MODE_A_AMB_SHIFT = "MODE_A_AMB_SHIFT"      # Bath / ambient setpoint shift
    MODE_B_AGING = "MODE_B_AGING"              # Normal impedance aging (R_int up)
    MODE_C_EXOTHERMIC = "MODE_C_EXOTHERMIC"    # Soft ISC / exothermic precursor
    MODE_D_COMPOUND = "MODE_D_COMPOUND"        # Aged cell + cooling degradation


@dataclass(frozen=True)
class CellParams:
    """Ansys Fluent GCI-verified LG INR18650HG2 thermal & electrical constants."""
    c_core_j_k: float = 33.2          # Core heat capacity C_c [J/K]
    c_surf_j_k: float = 3.2           # Casing heat capacity C_s [J/K]
    r_core_k_w: float = 3.06          # Core-to-surface thermal resistance R_c [K/W]
    r_u_nom_k_w: float = 3.23         # Nominal external R_u at 25 C [K/W]
    r_u_temp_coeff: float = 0.0       # Coolant-viscosity temp coeff [1/K] (0 = constant R_u)
    r_fresh_25c_ohm: float = 0.0256   # Fresh 1 s baseline R_int at 25 C [Ohm]
    alpha_t_per_k: float = 0.0165     # Linear-exponent fallback [1/K]
    ea_over_r_k: float | None = None  # Butler-Volmer charge-transfer Ea/R [K]
    w_ct_arrhenius: float = 1.0       # Fraction of R governed by Arrhenius CT/diffusion
    gamma_rc: float = 0.0             # Slow-RC / fast-1s resistance ratio
    tau_rc_s: float = 14.0            # Polarization RC time constant [s]
    t_ref_c: float = 25.0             # Reference temperature [C]
    nominal_capacity_ah: float = 3.0  # LG HG2 nominal capacity [Ah]
    charge_positive: bool = True      # True if I > 0 means charging (KIT convention)

    def r_u_nom_at(self, t_amb_c: float) -> float:
        """Nominal external thermal resistance accounting for coolant viscosity vs T_amb."""
        if self.r_u_temp_coeff == 0.0:
            return self.r_u_nom_k_w
        return float(self.r_u_nom_k_w * np.exp(-self.r_u_temp_coeff * (t_amb_c - self.t_ref_c)))

    @classmethod
    def kit_hg2(cls) -> "CellParams":
        """TRAIN-split-calibrated KIT LG INR18650HG2 parameters (2s WLTC & 30s cyclic unified)."""
        return cls(
            c_core_j_k=33.2,
            c_surf_j_k=3.2,
            r_core_k_w=3.06,
            r_u_nom_k_w=3.35,         # TRAIN oil-bath R_u at 25 C [K/W]
            r_u_temp_coeff=0.015,     # Silicone-oil viscosity curve (4.87@0C, 4.20@10C, 3.35@25C, 2.68@40C)
            r_fresh_25c_ohm=0.0215,   # TRAIN fresh 1 s PULSE baseline [Ohm]
            ea_over_r_k=4400.0,       # Two-term ohmic (62%) + CT Arrhenius (38%, Ea=36.6 kJ/mol)
            w_ct_arrhenius=0.38,
            gamma_rc=0.60,
            tau_rc_s=14.0,
        )


@dataclass(frozen=True)
class ObserverConfig:
    """Tuning parameters for Modules 1-3."""
    # Module 1: Online Kalman-RLS resistance anchor
    rls_v_meas_std_v: float = 0.012       # Voltage step noise + fast RC mismatch [V]
    rls_q_r_ref_ohm: float = 8.0e-4       # Per-update-step R_ref mobility [Ohm]
    rls_q_ocv_slope: float = 1.0e-2       # Per-update-step local dU/dQ mobility [V/Ah]
    rls_min_delta_i_a: float = 0.8        # Minimum current step to trigger update
    rls_v_min_v: float = 3.30             # Avoid lower OCV knee
    rls_v_max_v: float = 4.10             # Avoid upper OCV knee
    r_ref_min_ohm: float = 0.010
    r_ref_max_ohm: float = 0.160
    r_dc_sustained_gain: float = 1.0

    # Module 2: Bounded non-Joule electrochemical compensator
    ec_entropic_bound_v_k: float = 1.0e-3 # |dU/dT| <= 1.0 mV/K
    ec_pol_tau_s: float = 120.0           # Slow diffusion polarization time constant [s]
    ec_pol_max_frac_joule: float = 0.45   # Upper bound on slow-pol heat as fraction of Q_Joule

    # Module 3: Parallel MMAE Kalman Filter bank
    meas_std_k: float = 0.45              # Thermistor + oil-bath ripple 1-sigma [K]
    q_tc_std_k_per_rt_s: float = 0.015    # Core process noise [K / sqrt(s)]
    q_ts_std_k_per_rt_s: float = 0.020    # Surface process noise [K / sqrt(s)]
    q_log_ru_per_rt_s: float = 0.035      # Random walk on ln(R_u) when PE gate is open
    q_dist_k_per_rt_s: float = 0.038      # Shared surface-temp disturbance bandwidth [K / sqrt(s)]
    dist_horizon_s: float = 300.0         # Diagnostic horizon for R_u-normalized Q_anom scaling [s]

    ru_min_k_w: float = 0.4
    ru_max_k_w: float = 80.0
    huber_delta: float = 2.5              # Innovation z-score for Huber downweighting
    nll_cap_z2: float = 16.0              # Cap squared Mahalanobis distance in MMAE likelihood
    mmae_prob_floor: float = 1.0e-3       # Prevents model probability lock-out
    mmae_parsimony_pen: float = 0.08      # Per-step log-likelihood penalty on 3-state models

    # Persistency-of-Excitation (PE) gate for R_u updates (requires genuine known heating!)
    pe_min_delta_t_k: float = 0.6         # Min |T_s - T_amb_eff| [K] AND
    pe_min_expected_rise_k: float = 1.25   # Min Q_exc * R_u_nom [K] AND
    pe_v_min_v: float = 3.15              # Freeze R_u adaptation in <3.15 V deep-discharge knee
    pe_q_tau_s: float = 180.0             # Excitation memory window [s]

    # One-time BoL cold-soak ambient tare (freezes fault states until locked, then resets cleanly)
    enable_startup_tare: bool = False
    tare_rest_sec_required: float = 180.0 # 5 min settled rest at BoL
    tare_max_span_k: float = 0.30
    tare_min_k: float = -1.5
    tare_max_k: float = 3.5

    # Rest-time dV/dt self-discharge detector with charge/discharge asymmetry & t-stat gating
    rest_i_thresh_a: float = 0.05
    rest_relax_sec: float = 180.0         # Post-discharge relax (normal bounce is UP, so down = ISC)
    rest_relax_sec_post_chg: float = 1200.0  # Post-charge relax (normal diffusion decays DOWN for ~20m)
    rest_min_window_sec: float = 240.0    # Require >= 4 min slope window
    rest_window_sec: float = 360.0        # Rolling slope estimation window [s]
    rest_min_samples: int = 6
    rest_v_noise_floor_v: float = 0.002   # Voltage noise floor for t-stat [V]
    isc_dv_dt_thresh_mv_min: float = -0.35
    isc_dv_dt_t_stat: float = -3.0


@dataclass(frozen=True)
class ProtectionConfig:
    """CUSUM thresholds and closed-loop protection envelopes (Module 4)."""
    aging_warn_frac: float = 0.50         # +50% R_int triggers Mode B derating
    aging_tau_s: float = 300.0            # Smoothing time constant for aging channel [s]

    # CUSUM drift allowances (k) and alarm thresholds (h, normalized to 30 s step units)
    cool_cusum_drift: float = 0.90        # Triggers above 1.85x R_u_nom (~6.7 K/W << 9.6 K/W h=25 fault)
    cool_cusum_thresh: float = 6.0

    exo_cusum_drift_w: float = 0.65            # Unconfirmed thermal-only deadband [W]
    exo_cusum_drift_confirmed_w: float = 0.25  # Tight deadband when rest dV/dt confirms ISC [W]       
    exo_cusum_thresh_w_steps: float = 12.0     # Was 14.0
    exo_max_inc_per_30s: float = 0.85
    exo_max_inc_confirmed: float = 3.50        # Was 1.50 (catches 0.75-1.0 W soft ISC inside one 10-min rest)
    exo_max_inc_severe: float = 2.50           # Add: fast trip when Q_anom >= 1.35 W & actively heating

    amb_cusum_drift_k: float = 1.6        # Above Pool 0 ripple, below -2.5 K Peltier / Nov 2022 faults
    amb_cusum_thresh_k_steps: float = 10.0

    # Protection limits
    t_core_max_normal_c: float = 55.0
    t_core_max_aged_c: float = 48.0
    t_core_cold_charge_c: float = 10.0
    i_max_cell_a: float = 10.0
    i_cold_charge_max_a: float = 1.5
    pwm_nominal: float = 0.35
    pwm_boost: float = 0.85
    pwm_emergency: float = 1.00