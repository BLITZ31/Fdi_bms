# Aging-Immune Electro-Thermal Fault Detection, Isolation, and Protection System (FDI-BMS)

A lightweight, software-only battery safety and diagnostic system for cylindrical lithium-ion cells (LG INR18650HG2) using only standard external BMS measurements: current $`I(t)`$, terminal voltage $`V(t)`$, surface temperature $`T_{s,\text{meas}}(t)`$, and ambient temperature $`T_{\text{amb}}(t)`$.

## 1. Research Thesis & Evolution from Project-I

In Project-I, an open-loop Thermal PINN estimated internal core temperature $`T_c(t)`$ without runtime surface-temperature feedback, leaving it vulnerable to unmodeled external cooling changes and causing aging resistance ($`k_{\text{age}}`$) to collapse during training.

Project-II transitions from passive open-loop prediction to **closed-loop electro-thermal fault detection, isolation, and protection (FDI-BMS)**. Conventional thermal BMS monitors cannot distinguish between three physically distinct threats that all raise surface temperature $`T_s`$:

1. **Mode A — External Cooling / Ambient Fault ($`R_u \uparrow`$ or $`\Delta T_{\text{amb}}`$):** Blocked airflow, coolant loss, TIM detachment, or bath/ambient setpoint drift on an otherwise healthy cell.
2. **Mode B — Normal Impedance Aging ($`R_{\text{int}} \uparrow`$):** Gradual lifetime resistance growth ($`0\text{–}4,900\text{ EFC}`$) that increases normal Joule heating.
3. **Mode C — Early Exothermic Fault / Soft Internal Short Circuit ($`Q_{\text{anom}} > 0`$):** Unexplained internal heat generation requiring immediate contactor trip well before static surface cutoffs trigger.
4. **Mode D — Compound Fault ($`R_{\text{int}} \uparrow`$ and $`R_u \uparrow`$):** Simultaneous aging and cooling degradation.

Instead of forcing a single neural network to approximate linear thermal ODEs, the architecture places exact classical estimators where physics is known and restricts data-driven learning strictly to the bounded non-Joule electrochemical residual.

---

## 2. System Architecture & Key Engineering Decisions

The runtime pipeline (`fdi_bms/`) executes four tightly coupled modules at every time step without runtime OCV–SOC lookup tables, EIS hardware, or EFC counters:

* **Module 1 — Online Electrical Resistance Anchor (`module1_resistance.py`):**
  A 2-parameter Kalman-RLS estimator tracks temperature-normalized internal resistance $`\hat{R}_{\text{ref},25^\circ\text{C}}`$ from current-step voltage transitions ($`\Delta V = R_{\text{ref}}\,f_{\text{Arr}}(\hat{T}_c)\,g_{\text{rc}}(\Delta t)\,\Delta I + \beta_{\text{ocv}}\Delta q`$), stripping out 30-second SOC/OCV drift while unifying $`2\text{ s}`$ WLTC and $`30\text{ s}`$ cyclic step amplitudes via a 1-RC scaling factor and two-component Ohmic + Butler-Volmer Arrhenius law ($`w_{\text{ct}} = 0.38`$, $`E_a/R = 4400\text{ K}`$). Arrhenius scaling is evaluated at estimated core temperature $`\hat{T}_c`$ rather than lagged $`T_{s,\text{meas}}`$.
* **Module 2 — Bounded Voltage-Free Electrochemical Heat Compensator (`module2_ec_heat.py`):**
  Models reversible entropic heat ($`I\,\hat{T}_c\,\frac{\partial U}{\partial T}`$) via an 11-knot piecewise-linear spline over Coulomb-counted SOC plus a bounded slow-polarization term. Live loaded voltage $`V(t)`$ is deliberately excluded so a soft-ISC voltage sag can never inflate $`\hat{Q}_{\text{ec}}`$ and mask $`Q_{\text{anom}}`$. Trained offline via differentiation-free 2-node ODE regressor-filtered Ridge regression on healthy `TRAIN` cells only.
* **Module 3 — Parallel MMAE 2-Node Thermal Observer (`module3_mmae_observer.py`):**
  Uses verified LG INR18650HG2 cell constants ($`C_c = 33.2\text{ J/K}`$, $`C_s = 3.2\text{ J/K}`$, $`R_c = 3.06\text{ K/W}`$). To overcome two numerical/structural pitfalls identified during design:
  * **Exact $`2\times 2`$ Matrix Exponential ($`e^{A\Delta t}`$) Discretization (`thermal_math.py`):** Replaced Crank-Nicolson after verifying that Crank-Nicolson's fast eigenvalue hits $`-0.6495`$ at $`\Delta t = 30\text{ s}`$ ($`R_u = 1.50\text{ K/W}`$), causing alternating ringing on current steps. Exact ZOH $`e^{A\Delta t}`$ is unconditionally positive and oscillation-free (`[0.822, 0.0001]`).
  * **4-Hypothesis MMAE Bank ($`H_0, H_A, H_C, H_{\text{amb}}`$):** Replaced a single joint-state augmented EKF (which is algebraically non-identifiable at steady state across $`R_u`$, $`Q_{\text{anom}}`$, and $`\Delta T_{\text{amb}}`$) with four parallel 2–3 state observers combined via Bayesian model probabilities.
  * **Robustness Guards:** Incorporates all-model Huber innovation gating (rejects $`> 3\text{ K}`$ dual-NTC switching jumps without freezing real faults), a Persistency-of-Excitation (PE) freeze on $`\hat{R}_u`$ during low-current stretches and deep-discharge knees ($`V < 3.15\text{ V}`$), one-time beginning-of-life (BoL) settled rest tare, coolant-viscosity $`R_u(T_{\text{amb}})`$ compensation, and an OLS $`t`$-statistic-gated rest-time $`dV/dt`$ check (asymmetric post-discharge vs. post-charge relaxation) to separate soft ISC self-discharge from positive ambient drift.
* **Module 4 — LLR-Gated CUSUM Isolator & Protection State Machine (`module4_isolator.py`):**
  Time-scaled sequential CUSUM detectors (invariant across $`2\text{ s}`$ and $`30\text{ s}`$ sampling) require sustained MMAE likelihood dominance before driving deterministic actions: cooling PWM boost (Mode A), core-temperature-constrained $`I_{\max}(\hat{T}_c, \hat{R}_{\text{eff}})`$ derating + cold Li-plating guard (Mode B/D), or latched emergency contactor trip + max cooling (Mode C).

---

## 3. Repository Structure

```text
Project-II/
├── fdi_bms/
│   ├── __init__.py
│   ├── config.py                  # Verified cell constants, KIT preset, thresholds, FaultMode enum
│   ├── kit_catalog.py             # Fast cell_plsv2 indexer & leak-free protocol-level splitter
│   ├── kit_loader.py              # Fault-preserving KIT CSV loader & asymmetric Check-Up masking
│   ├── module1_resistance.py      # 1-RC Kalman-RLS online electrical resistance anchor
│   ├── module2_ec_heat.py         # Voltage-free bounded spline entropic + polarization compensator
│   ├── module3_mmae_observer.py   # 4-hypothesis MMAE thermal observer + Huber/PE/dVdt fusion
│   ├── module4_isolator.py        # Time-scaled CUSUM isolator & core-limited protection FSM
│   ├── pipeline.py                # Unified step-by-step runtime wrapper (FDIBMS)
│   └── thermal_math.py            # Exact 2x2 e^(A*dt) ZOH propagator, Arrhenius, CN reference
├── outputs/
│   ├── kit_catalog_splits.csv     # Frozen protocol-level train/val/test manifest (180 cells)
│   ├── module2_weights.npz        # Fitted Module 2 entropic spline & polarization weights
│   ├── train_electrothermal_calibration.csv
│   └── val_benchmark_summary.csv
├── scripts/
│   ├── calibrate_kit_train.py     # TRAIN-only oil-bath R_u & sustained DC resistance calibration
│   ├── diagnose_val_alarms.py     # First-alarm & distribution diagnostic inspector
│   └── step3_fit_mod2_and_eval_val.py  # Module 2 TRAIN fit & unseen VAL full-pipeline benchmark
├── tests/
│   └── verify_foundation.py       # Ringing test, 7-scenario SIL fault bench & MCU profiler
├── .gitattributes
└── README.md
```

---

## 4. Progress & Verified Results So Far

### A. Synthetic Foundation Bench & Embedded Feasibility (`tests/verify_foundation.py`)
All 7 synthetic scenarios at $`\Delta t = 30\text{ s}`$ pass with 100% fault isolation accuracy, zero false trips under $`+3.6\text{ K}`$ dual-NTC spikes, and embedded-ready resource usage:

| Scenario | Ground Truth | Isolated Mode | Estimated Parameters | $`T_c`$ RMSE |
| :--- | :--- | :--- | :--- | :---: |
| Healthy Fresh | Nominal | `HEALTHY` | $`R = 26.7\text{ m}\Omega`$, $`R_u = 2.6\text{ K/W}`$ | $`0.31^\circ\text{C}`$ |
| Healthy + Dual-NTC Spikes | $`+3.6\text{ K}`$ jumps | `HEALTHY` | Unperturbed | $`0.32^\circ\text{C}`$ |
| Normal Aging ($`2.5\times`$) | $`64.0\text{ m}\Omega`$ | `MODE_B_AGING` | $`R = 65.3\text{ m}\Omega`$, $`R_u = 3.2\text{ K/W}`$ | $`0.35^\circ\text{C}`$ |
| Cooling Loss ($`3.5\times`$) | $`11.3\text{ K/W}`$ | `MODE_A_COOLING` | $`R_u = 9.3\text{ K/W}`$ | $`0.59^\circ\text{C}`$ |
| Pool Peltier Drop | $`-3.0\text{ K}`$ | `MODE_A_AMB_SHIFT` | $`\Delta T_{\text{amb}} = -3.0\text{ K}`$ | $`0.44^\circ\text{C}`$ |
| Soft ISC ($`1.5\text{ W}`$ + $`dV/dt`$) | $`1.50\text{ W}`$ | `MODE_C_EXOTHERMIC` | $`\hat{Q}_{\text{anom}} = 1.52\text{ W}`$ | $`1.65^\circ\text{C}`$ |
| Compound ($`2.5\times R,\ 3.5\times R_u`$) | $`64\text{ m}\Omega`$, $`11.3\text{ K/W}`$ | `MODE_D_COMPOUND` | $`R = 65.6\text{ m}\Omega`$, $`R_u = 10.9\text{ K/W}`$ | $`0.52^\circ\text{C}`$ |

* **Memory Footprint:** `~404 bytes` in `float32` (target: `< 10 KB`).
* **Compute Latency:** `0.231 ms/step` on CPU in pure NumPy (target: `< 1 ms/step`).

### B. Real KIT Dataset Hygiene, Splits & `TRAIN`-Only Calibration
* **Leak-Free Protocol Splits:** Indexed all **180 active cells** (`144` cyclic 30 s + `36` WLTC 2 s/30 s) across **60 protocols** (`P017`–`P076`) using `cell_plsv2` metadata. Splits are frozen strictly at the protocol level (`Cyclic`: 84 train / 24 val / 36 test; `WLTC`: 12 train / 12 val / 12 test), with known fault/holdout protocols `P049` and `P061` locked in `test`.
* **Fault-Preserving Check-Up Masking:** Empirical analysis showed KIT Check-Ups span a 95th-percentile thermal departure of $`24.8\text{ h}`$ pre-marker and $`18.4\text{ h}`$ post-marker around `R0_mOhm` / `cap_aged_est_Ah`. Replacing the legacy `|T_s - T_amb| > 12 C` drop rule with an asymmetric `[-26 h, +20 h]` Check-Up mask cleanly removed bath-ramp artifacts while preserving both real rig failures as test cases:
  * **Nov 2022 Dew-Point Shutdown (`day 46.3–48.0`, ~41 h):** Preserved on `P049_1` (dropped to $`13.1^\circ\text{C}`$) and `P061_1` (dropped to $`31.8^\circ\text{C}`$).
  * **Apr 2023 Pool 2 Peltier Failure (`day 192.8+`):** Preserved on `P049_1` ($`\sim 2.5\text{–}3.0^\circ\text{C}`$ drop).
* **TRAIN-Only Electro-Thermal Calibration:** On 14 high-C cyclic + 4 WLTC 2 s `TRAIN` cells, Module 1 matched offline oracle sustained DC resistance within $`\pm 6\text{–}9\%`$ across $`0\text{–}40^\circ\text{C}`$ without OCV tables. Centered oil-bath regression gave $`R_u \approx 3.35\text{ K/W}`$ at $`25^\circ\text{C}`$ (consistent with Ansys Fluent's $`3.23\text{ K/W}`$), with silicone-oil viscosity raising $`R_u`$ at $`0\text{–}10^\circ\text{C}`$.
* **Module 2 Offline Fit:** Fitted on **3,257,131 active `TRAIN` points**, recovering a physically consistent NMC/graphite entropic curve ($`-0.27\text{ to }+0.10\text{ mV/K}`$ across mid-SOC) and $`c_{\text{pol}} = 0.63\text{ m}\Omega`$.

### C. Unseen `VAL` Split Benchmark & Iterative Refinement
Evaluated across 8 unseen `VAL` cyclic cells ($`0, 10, 25, 40^\circ\text{C}`$, up to $`2,030\text{ EFC}`$) and 2 unseen `VAL` 2 s WLTC cells:

| Iteration | Mean 1-Step Prior RMSE | Module 1 1 s PULSE MAPE | Mode A (Cooling) FAR | Mode C (Exo/ISC) FAR |
| :--- | :---: | :---: | :---: | :---: |
| Initial `VAL` Baseline | $`0.781^\circ\text{C}`$ | $`20.55\%`$ | $`8.501\%`$ | $`0.384\%`$ (9/10 cells at 0.00%) |
| Post-Arrhenius, Asymmetric Rest & PE Fix | $`0.871^\circ\text{C}`$ | $`15.72\%`$ | **$`0.826\%`$** (`< 1%` target met) | $`0.00\%`$ on 9/10 cells* |

*\*Diagnostic inspection (`diagnose_val_alarms.py`) traced the single Mode C latch (`P019_1`) and residual $`0^\circ\text{C}`$ ambient alarms to three specific edge cases: deep-discharge polarization heat below $`3.15\text{ V}`$, silicone-oil viscosity $`R_u(T_{\text{amb}})`$ at $`0^\circ\text{C}`$, and premature BoL tare lock during initial cooldown. All three fixes have now been implemented in `fdi_bms/` and are ready for `VAL` re-verification.*

---

## 5. How to Reproduce

Run from the repository root (`Project-II/`):

```powershell
# 1. Verify exact discretization, 7-scenario synthetic isolation, and MCU speed/RAM
python -m tests.verify_foundation

# 2. Run TRAIN-only electro-thermal calibration against frozen splits
python -m scripts.calibrate_kit_train

# 3. Fit Module 2 strictly on TRAIN and evaluate full FDI-BMS on unseen VAL split
python -m scripts.step3_fit_mod2_and_eval_val

# 4. Inspect detailed first-alarm snapshots and residual distributions on VAL
python -m scripts.diagnose_val_alarms
```

---

## 6. Next Milestones

1. **Lock `VAL` Thresholds:** Re-run `step3_fit_mod2_and_eval_val.py` to confirm `< 1%` FAR on both Mode A and Mode C across all 4 temperature pools ($`0\text{–}40^\circ\text{C}`$), then freeze all parameters permanently.
2. **Blind `TEST` Split Evaluation:** Run the frozen system once on the 48 unseen `TEST` cells (36 cyclic + 12 WLTC) to verify end-of-life aging immunity and automatic detection of the real Nov 2022 and Apr 2023 KIT rig anomalies on `P049` and `P061`.
3. **Ansys Fluent 3D Fault-Injection Validation:** Replay the GCI-verified 3D Fluent matrix ($`h = 74 \to 25 \to 5\text{ W/(m}^2\cdot\text{K)}`$, $`2\times\text{–}3\times`$ aging, $`0.5\text{–}3.0\text{ W}`$ localized ISC, compound Mode D) to quantify $`\Delta T_{cs}`$ RMSE ($`\le 0.15^\circ\text{C}`$), $`> 95\%`$ fault isolation precision, and minimum detectable $`Q_{\text{anom}}`$ vs. $`R_u`$.
4. **Closed-Loop SIL Benchmark:** Compare Mode C early-warning lead time, peak core temperature reduction ($`\Delta T_{c,\max}`$), and avoided Arrhenius SEI degradation against a conventional static-$`T_s`$-threshold BMS.
