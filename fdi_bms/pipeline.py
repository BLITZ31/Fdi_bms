"""Unified real-time FDI-BMS pipeline tying Modules 1-4 together."""

from dataclasses import dataclass
from .config import CellParams, ObserverConfig, ProtectionConfig
from .module1_resistance import OnlineResistanceAnchor, ResistanceEstimate
from .module2_ec_heat import BoundedECHeatCompensator
from .module3_mmae_observer import MMAEThermalObserver, ObserverDiagnostics
from .module4_isolator import FaultIsolatorAndController, ProtectionCommand


@dataclass(frozen=True)
class FDIBMSOutput:
    res: ResistanceEstimate
    q_ec_w: float
    obs: ObserverDiagnostics
    cmd: ProtectionCommand


class FDIBMS:
    """Single-step deployable FDI-BMS runtime using only (I, V, T_s, T_amb, dt)."""

    def __init__(
        self,
        cell: CellParams | None = None,
        obs_cfg: ObserverConfig | None = None,
        prot_cfg: ProtectionConfig | None = None,
        t_init_c: float = 25.0,
        soc_init: float = 0.5,
    ) -> None:
        self.cell = cell or CellParams()
        self.obs_cfg = obs_cfg or ObserverConfig()
        self.prot_cfg = prot_cfg or ProtectionConfig()

        self.mod1 = OnlineResistanceAnchor(self.cell, self.obs_cfg)
        self.mod2 = BoundedECHeatCompensator(self.cell, self.obs_cfg)
        self.mod2.reset_state(soc_init=soc_init)
        self.mod3 = MMAEThermalObserver(self.cell, self.obs_cfg, t_init_c=t_init_c)
        self.mod4 = FaultIsolatorAndController(self.cell, self.obs_cfg, self.prot_cfg)
        self._last_t_core_c = t_init_c

    def reset_thermal_after_gap(self, t_surf_c: float, soc_hint: float | None = None) -> None:
        """Re-sync thermal nodes after a masked Check-Up or logging gap while keeping aging/fault memory."""
        self.mod1.reset_step_history()
        self.mod2.i_lp = 0.0
        if soc_hint is not None:
            self.mod2.soc_est = float(max(0.0, min(1.0, soc_hint)))
        self.mod3.reset_thermal_states(t_surf_c)
        self._last_t_core_c = t_surf_c

    def step(
        self,
        current_a: float,
        voltage_v: float,
        t_surf_meas_c: float,
        t_amb_c: float,
        dt: float,
    ) -> FDIBMSOutput:
        # Rest-only endpoint SOC guard (prevents 4,900-cycle Coulomb drift without using loaded V)
        soc_override = None
        if abs(current_a) <= self.obs_cfg.rest_i_thresh_a:
            if voltage_v >= 4.14:
                soc_override = 1.0
            elif voltage_v <= 3.05:
                soc_override = 0.0

        res = self.mod1.step(current_a, voltage_v, self._last_t_core_c, dt)
        q_ec = self.mod2.step(current_a, self._last_t_core_c, dt, res.q_joule_w, soc_override=soc_override)
        obs = self.mod3.step(res.q_joule_w + q_ec, t_amb_c, t_surf_meas_c, current_a, voltage_v, dt)
        cmd = self.mod4.step(res, obs, current_a, t_amb_c + self.mod3.t_amb_tare_k, dt=dt, voltage_v=voltage_v)

        self._last_t_core_c = obs.t_core_est_c
        return FDIBMSOutput(res=res, q_ec_w=q_ec, obs=obs, cmd=cmd)