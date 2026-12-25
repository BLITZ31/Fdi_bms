# Aging-Immune Electro-Thermal Fault Detection, Isolation, and Protection System (FDI-BMS)

A lightweight, software-only battery safety and diagnostic system for cylindrical lithium-ion cells (LG INR18650HG2, with zero-retuning generalization verified to 21700 cells) using only standard external BMS measurements: current $`I(t)`$, terminal voltage $`V(t)`$, surface temperature $`T_{s,\text{meas}}(t)`$, and ambient temperature $`T_{\text{amb}}(t)`$.

## 1. Research Thesis & Evolution from Project-I

In Project-I, an open-loop Thermal PINN estimated internal core temperature $`T_c(t)`$ without runtime surface-temperature feedback, leaving it vulnerable to unmodeled external cooling changes and causing aging resistance ($`k_{\text{age}}`$) to collapse during training.

Project-II transitions from passive open-loop prediction to **closed-loop electro-thermal fault detection, isolation, and protection (FDI-BMS)**. Conventional thermal BMS monitors cannot distinguish between four physically distinct threats that all raise surface temperature $`T_s`$:

1. **Mode A — External Cooling / Ambient Fault ($`R_u \uparrow`$ or $`\Delta T_{\text{amb}}`$):** Blocked airflow, coolant loss, TIM detachment, or bath/ambient setpoint drift on an otherwise healthy cell.
2. **Mode B — Normal Impedance Aging ($`R_{\text{int}} \uparrow`$):** Gradual lifetime resistance growth that increases normal Joule heating.
3. **Mode C — Early Exothermic Fault / Soft Internal Short Circuit ($`Q_{\text{anom}} > 0`$):** Unexplained internal heat generation requiring immediate contactor trip well before static surface cutoffs trigger.
4. **Mode D — Compound Fault ($`R_{\text{int}} \uparrow`$ and $`R_u \uparrow`$):** Simultaneous aging and cooling degradation.

Instead of forcing a single neural network to approximate linear thermal ODEs, the architecture places exact classical estimators where physics is known and restricts data-driven learning strictly to the bounded non-Joule electrochemical residual.

---

## 2. System Architecture & Key Engineering Decisions

The runtime pipeline (`fdi_bms/`) executes four tightly coupled modules at every time step without runtime OCV–SOC lookup tables, EIS hardware, or EFC counters:

- **Module 1 — Online Electrical Resistance Anchor (`module1_resistance.py`):**
  A 2-parameter Kalman-RLS estimator tracks temperature-normalized internal resistance $`\hat{R}_{\text{ref},25^\circ\text{C}}`$ from current-step voltage transitions ($`\Delta V = R_{\text{ref}}\,f_{\text{Arr}}(\hat{T}_c)\,g_{\text{rc}}(\Delta t)\,\Delta I + \beta_{\text{ocv}}\Delta q`$), stripping out 30-second SOC/OCV drift while unifying $`2\text{ s}`$ WLTC and $`30\text{ s}`$ cyclic step amplitudes via a 1-RC scaling factor and two-component Ohmic + Butler-Volmer Arrhenius law ($`w_{\text{ct}} = 0.38`$, $`E_a/R = 4400\text{ K}`$). Arrhenius scaling is evaluated at estimated core temperature $`\hat{T}_c`$ rather than lagged $`T_{s,\text{meas}}`$.
- **Module 2 — Bounded Voltage-Free Electrochemical Heat Compensator (`module2_ec_heat.py`):**
  Models reversible entropic heat ($`I\,\hat{T}_c\,\frac{\partial U}{\partial T}`$) via an 11-knot piecewise-linear spline over Coulomb-counted SOC (anchored only at rest endpoints) plus a bounded slow-polarization term. Live loaded voltage $`V(t)`$ is deliberately excluded so a soft-ISC voltage sag can never inflate $`\hat{Q}_{\text{ec}}`$ and mask $`Q_{\text{anom}}`$. Trained offline via differentiation-free 2-node ODE regressor-filtered Ridge regression on healthy `TRAIN` cells only.
- **Module 3 — Scale-Invariant Parallel MMAE 2-Node Thermal Observer (`module3_mmae_observer.py`):**
  Uses verified LG INR18650HG2 cell constants ($`C_c = 33.2\text{ J/K}`$, $`C_s = 3.2\text{ J/K}`$, $`R_c = 3.06\text{ K/W}`$) with four key structural properties:
  - **Exact $`2\times 2`$ Matrix Exponential ($`e^{A\Delta t}`$) Discretization (`thermal_math.py`):** Replaces Crank-Nicolson (whose fast eigenvalue hits $`-0.6495`$ at $`\Delta t = 30\text{ s}`$, $`R_u = 1.50\text{ K/W}`$, causing ringing) with unconditionally positive, oscillation-free ZOH propagation (`[0.822, 0.0001]`).
  - **4-Hypothesis MMAE Bank ($`H_0, H_A, H_C, H_{\text{amb}}`$):** Replaces a non-identifiable joint-state augmented EKF with four parallel 2–3 state observers fused via continuous-time ($`\Delta t`$-invariant) Markov retention ($`\rho(\Delta t) = 0.96^{\Delta t/30}`$).
  - **Dimensionless $`R_u`$-Normalized Disturbance Bandwidth:** Derives $`H_C`$'s process noise from a single shared surface-temperature disturbance bandwidth ($`\sigma_{\Delta T,\text{dist}} = 0.038\text{ K}/\sqrt{\text{s}}`$) scaled by diagnostic-horizon thermal impedance $`R_{\text{eff,diag}} = R_{u,\text{nom}}(1 - e^{-\tau_{\text{diag}}/((C_c+C_s)R_{u,\text{nom}})})`$, giving $`H_C`$ and $`H_{\text{amb}}`$ identical surface-temperature mobility across cooling regimes and cell formats without retuning.
  - **Robustness Guards:** All-model Huber innovation gating (rejects $`> 3\text{ K}`$ dual-NTC spikes), Persistency-of-Excitation (PE) freeze on $`\hat{R}_u`$ during low heating or deep-discharge knees ($`V < 3.15\text{ V}`$), one-time BoL settled rest tare ($`180\text{ s}`$ with first/second-half median drift $`\le 0.25\text{ K}`$), coolant-viscosity $`R_u(T_{\text{amb}})`$ compensation, and asymmetric post-discharge/post-charge OLS $`t`$-statistic-gated rest $`dV/dt`$ confirmation.
- **Module 4 — LLR-Gated CUSUM Isolator & Protection State Machine (`module4_isolator.py`):**
  Time-scaled sequential CUSUM detectors (invariant across $`2\text{ s}`$, $`10\text{ s}`$, and $`30\text{ s}`$ sampling) require sustained MMAE likelihood dominance, deep-discharge knee cooldown, and CV-taper cooling-tail gating before driving deterministic actions: cooling PWM boost (Mode A), core-temperature-constrained $`I_{\max}(\hat{T}_c, \hat{R}_{\text{eff}})`$ derating + cold Li-plating guard (Mode B/D), or latched emergency contactor trip + max cooling (Mode C).

---

## 3. Repository Structure

```text
Fdi_bms/
├── fdi_bms/
│   ├── __init__.py
│   ├── config.py                       # Verified cell constants, KIT preset, thresholds, FaultMode enum
│   ├── kit_catalog.py                  # Fast cell_plsv2 indexer & leak-free protocol-level splitter
│   ├── kit_loader.py                   # Fault-preserving KIT CSV loader & asymmetric Check-Up masking
│   ├── module1_resistance.py           # 1-RC Kalman-RLS online electrical resistance anchor
│   ├── module2_ec_heat.py              # Voltage-free bounded spline entropic + polarization compensator
│   ├── module3_mmae_observer.py        # Scale-invariant 4-hypothesis MMAE observer + Huber/PE/dVdt fusion
│   ├── module4_isolator.py             # Time-scaled CUSUM isolator & core-limited protection FSM
│   ├── pipeline.py                     # Unified step-by-step runtime wrapper (FDIBMS)
│   └── thermal_math.py                 # Exact 2x2 e^(A*dt) ZOH propagator, Arrhenius, CN reference
├── outputs/
│   ├── kit_catalog_splits.csv          # Frozen protocol-level train/val/test manifest (180 cells)
│   ├── module2_weights.npz             # Fitted Module 2 entropic spline & polarization weights
│   ├── train_electrothermal_calibration.csv
│   ├── val_benchmark_summary.csv
│   ├── test_rig_faults.csv             # Real KIT Nov 2022 & Apr 2023 rig-fault detection log
│   ├── test_blind_summary.csv          # Blind KIT TEST split results (16 unseen protocols)
│   ├── step5_confusion_matrix.csv      # 42-run synthetic fault-injection matrix
│   ├── step5_isc_sensitivity.csv       # Soft-ISC minimum detectable Q_anom & lead-time sweep
│   ├── step5_closed_loop_sil.csv       # Closed-loop SIL protection benchmark (FDI vs Static)
│   └── step5b_ood_stress_test.csv      # 105-run cross-platform OOD stress test (+/-20% mismatch)
├── scripts/
│   ├── calibrate_kit_train.py          # TRAIN-only oil-bath R_u & sustained DC resistance calibration
│   ├── diagnose_val_alarms.py          # First-alarm & distribution diagnostic inspector
│   ├── step3_fit_mod2_and_eval_val.py  # Module 2 TRAIN fit & unseen VAL full-pipeline benchmark
│   ├── step4_eval_blind_test.py        # Blind KIT TEST split & real KIT rig-fault validation
│   ├── step5_sil_fault_matrix.py       # 42-run fault matrix, ISC sweep, closed-loop SIL & MCU profiler
│   └── step5b_ood_stress_test.py       # 105-run randomized OOD stress test (18650 Oil, EV Air, 21700)
├── tests/
│   └── verify_foundation.py            # Ringing test, 7-scenario SIL fault bench & MCU speed check
├── .gitattributes
└── README.md
```

---

## 4. Verified Results (Frozen Scale-Invariant Observer)

### A. Synthetic Foundation Bench & Auditable Embedded Feasibility
All 7 foundation scenarios at $`\Delta t = 30\text{ s}`$ (`tests/verify_foundation.py`) pass with 100% isolation accuracy and zero false trips under $`+3.6\text{ K}`$ dual-NTC spikes:

| Scenario | Ground Truth | Isolated Mode | Estimated Parameters | $`T_c`$ RMSE |
| :--- | :--- | :--- | :--- | :---: |
| Healthy Fresh | Nominal | `HEALTHY` | $`R = 26.7\text{ m}\Omega`$, $`R_u = 2.3\text{ K/W}`$ | $`0.30^\circ\text{C}`$ |
| Healthy + Dual-NTC Spikes | $`+3.6\text{ K}`$ jumps | `HEALTHY` | Unperturbed | $`0.31^\circ\text{C}`$ |
| Normal Aging ($`2.5\times`$) | $`64.0\text{ m}\Omega`$ | `MODE_B_AGING` | $`R = 65.3\text{ m}\Omega`$, $`R_u = 3.5\text{ K/W}`$ | $`0.47^\circ\text{C}`$ |
| Cooling Loss ($`3.5\times`$) | $`11.3\text{ K/W}`$ | `MODE_A_COOLING` | $`R_u = 8.0\text{ K/W}`$ | $`0.55^\circ\text{C}`$ |
| Pool Peltier Drop | $`-3.0\text{ K}`$ | `MODE_A_AMB_SHIFT` | $`\Delta T_{\text{amb}} = -3.0\text{ K}`$ | $`0.27^\circ\text{C}`$ |
| Soft ISC ($`1.5\text{ W}`$ + $`dV/dt`$) | $`1.50\text{ W}`$ | `MODE_C_EXOTHERMIC` | $`\hat{Q}_{\text{anom}} = 1.52\text{ W}`$ | $`1.35^\circ\text{C}`$ |
| Compound ($`2.5\times R,\ 3.5\times R_u`$) | $`64\text{ m}\Omega`$, $`11.3\text{ K/W}`$ | `MODE_D_COMPOUND` | $`R = 65.4\text{ m}\Omega`$, $`R_u = 11.7\text{ K/W}`$ | $`0.55^\circ\text{C}`$ |

- **Auditable `float32` RAM Footprint (`step5_sil_fault_matrix.py`):** `380 B` core state & weights (M1–M4) + rest $`dV/dt`$ ring buffer (`104 B` @ 30 s, `1,448 B` @ 2 s, `4,800 B` ceiling) = **`5,180 B` total ceiling** (target: `< 10,240 B`).
- **Compute Latency (`n = 10,000` steps, pure NumPy on CPU):** **`0.205 ms` mean** | `0.252 ms` p95 | `0.409 ms` p99 (target: `< 1.000 ms/step`).

### B. Real KIT Dataset: `TRAIN` Calibration, `VAL` Tuning & Blind `TEST` Validation
- **Leak-Free Protocol Splits:** Indexed all **180 active cells** (`144` cyclic 30 s + `36` WLTC 2 s/30 s) across **60 protocols** (`P017`–`P076`) strictly at the protocol level (`Cyclic`: 84 train / 24 val / 36 test; `WLTC`: 12 train / 12 val / 12 test), with real rig-fault holdouts `P049` and `P061` locked in `test`.
- **Fault-Preserving Check-Up Masking:** Asymmetric `[-26 h, +20 h]` Check-Up mask (with `checkup_ref_csv` support for truncated 2 s WLTC streams) removes bath-ramp artifacts while preserving real rig failures.
- **TRAIN-Only Fit:** Module 1 matched offline oracle sustained DC resistance within $`\pm 6\text{–}9\%`$ across $`0\text{–}40^\circ\text{C}`$ without OCV tables. Module 2 fitted on **3,257,130 active `TRAIN` points** ($`dU/dT \in [-0.263, +0.112]\text{ mV/K}`$ mid-SOC, $`c_{\text{pol}} = 3.76\text{ m}\Omega`$).
- **Real Unmasked KIT Rig-Fault Detection (`outputs/test_rig_faults.csv`):**

| Real KIT Hardware Anomaly | Test Cell | Detected | Delay | Peak $`\Delta\hat{T}_{\text{amb}}`$ | Recall | Pre-Fault FA / False Mode C |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Nov 2022 Dew-Point Shutdown (Pool 2, $`25^\circ\text{C}`$) | `P049_1_S10_C10` | Yes | $`15.0\text{ min}`$ | $`-12.52\text{ K}`$ | $`93.1\%`$ | `0 / 0` |
| Nov 2022 Dew-Point Shutdown (Pool 3, $`40^\circ\text{C}`$) | `P061_1_S16_C09` | Yes | $`49.0\text{ min}`$ | $`-8.08\text{ K}`$ | $`91.7\%`$ | `0 / 0` |
| Apr 2023 Pool 2 Peltier Failure ($`25^\circ\text{C}`$) | `P049_1_S10_C10` | Yes | $`61.0\text{ min}`$ | $`-3.71\text{ K}`$ | $`99.1\%`$ | `0 / 0` |

- **Blind Healthy Aging-Immunity on Unseen `TEST` Split (`16` protocols: `12` cyclic up to `2,092 EFC` + `4` WLTC `2 s`, `outputs/test_blind_summary.csv`):**
  - **Mean 1-Step Prior $`T_s`$ RMSE:** **`0.522 °C`** (`0.101–0.412 °C` on 2 s WLTC)
  - **Mean Module 1 1 s PULSE MAPE:** **`17.30%`** across $`0\text{–}40^\circ\text{C}`$
  - **Mean Mode A (Cooling) FAR:** **`0.036%`** (target: `< 1.0%`)
  - **Mean Mode C (Exothermic / ISC) FAR:** **`0.000%`** (`0` false trips across all 16 unseen protocols; target: `< 1.0%`)

*(Methodological note: the BoL startup tare rest duration was shortened from `600 s` to `180 s` with median-drift gating after auditing why `P071_1` and the Apr 2023 replay window had inter-cycle pauses shorter than `600 s`.)*

### C. Fault-Injection Matrix, Closed-Loop SIL & Cross-Platform OOD Stress Test
- **42-Run Ansys-Matched Fault Matrix (`step5_sil_fault_matrix.py`):** **`95.2%` (`40/42`)** overall isolation accuracy (`100%` on Healthy, Dual-NTC Spikes, Ambient Shifts $`-3\text{ K} / +5\text{ K}`$, Mode B $`2\times/3\times`$ Aging, Mode C $`1.0\text{–}3.0\text{ W}`$ Soft ISC, and Mode D Compound).
- **Closed-Loop SIL Protection Benchmark (FDI-BMS vs. Static $`55^\circ\text{C}`$ Surface Cutoff):**

| Scenario | Static Peak $`T_c`$ | FDI-BMS Peak $`T_c`$ | Peak $`\Delta T_c`$ Saved | Avoided SEI Stress ($`E_a = 50\text{ kJ/mol}`$) |
| :--- | :---: | :---: | :---: | :---: |
| Mode A (`EV h:25→5`, PWM recovers `h→18`) | $`43.97^\circ\text{C}`$ | $`41.89^\circ\text{C}`$ | **`2.08 °C`** | **`12.24%`** |
| Mode B (`2.5×` Aging @ $`38^\circ\text{C}`$, `4.5 A`) | $`47.31^\circ\text{C}`$ | $`46.84^\circ\text{C}`$ | **`0.47 °C`** | **`11.06%`** |
| Mode D (`2.5×` Aging + `h:25→5`, rec `h→15`) | $`54.37^\circ\text{C}`$ | $`45.00^\circ\text{C}`$ | **`9.37 °C`** | **`35.97%`** |

- **105-Run Cross-Platform OOD Stress Test (`step5b_ood_stress_test.py`):** Randomized dynamic drive cycles, $`\pm 20\%`$ plant-model mismatch on $`(C_c, C_s, R_c, R_u)`$, unmodeled entropic heat, and NTC spikes with **zero observer retuning**:
  - `18650 Oil (R_u = 3.23 K/W, dt = 30 s)`: **`91.4%`** (`32/35`)
  - `18650 EV Air (R_u = 9.56 K/W, dt = 10 s)`: **`80.0%`** (`28/35`)
  - `21700 5 Ah NMC (2× thermal mass, R_u = 2.50 K/W, dt = 30 s)`: **`91.4%`** (`32/35`)
  - **Overall OOD Accuracy:** **`87.6%`** (`92/105`) | **Healthy OOD FAR:** **`0.00%` Mode A / `0.00%` Mode C**

---

## 5. How to Reproduce

Run from the repository root (`Fdi_bms/`):

```powershell
# 1. Verify exact discretization, 7-scenario synthetic isolation, and MCU speed/RAM
python -m tests.verify_foundation

# 2. Run TRAIN-only electro-thermal calibration against frozen splits
python -m scripts.calibrate_kit_train

# 3. Fit Module 2 strictly on TRAIN and evaluate on unseen VAL split
python -m scripts.step3_fit_mod2_and_eval_val

# 4. Run frozen blind KIT TEST split & real Nov 2022 / Apr 2023 rig-fault validation
python -m scripts.step4_eval_blind_test

# 5. Run 42-run fault matrix, ISC sensitivity sweep, closed-loop SIL & RAM/CPU profiler
python -m scripts.step5_sil_fault_matrix

# 6. Run 105-run cross-platform OOD stress test (18650 Oil, EV Air, 21700, +/-20% mismatch)
python -m scripts.step5b_ood_stress_test
```

---

## 6. Next Milestone

- **Step 6 — Ansys Fluent 3D CSV Fault-Injection Replay:** Replay GCI-verified 3D Ansys Fluent transient simulations ($`h = 74 \to 25 \to 5\text{ W/(m}^2\cdot\text{K)}`$, localized 3D ISC hotspots, off-center NTC placement, and compound Mode D) to validate core-to-surface gradient tracking ($`\Delta T_{cs}`$ RMSE $`\le 0.15^\circ\text{C}`$) and 3D localized fault isolation.
