"""Train-split-only electro-thermal calibration on high-C cyclic and 2s WLTC KIT cells."""

from pathlib import Path
import numpy as np
import pandas as pd

from fdi_bms.config import CellParams, ObserverConfig
from fdi_bms.kit_loader import load_kit_cell
from fdi_bms.module1_resistance import OnlineResistanceAnchor


def analyze_train_cell(row: pd.Series, use_2s: bool = False, nrows: int | None = None) -> dict:
    path = row["path_2s"] if (use_2s and row["path_2s"]) else row["path_30s"]
    t_pool = float(row["age_temp_C"])
    data = load_kit_cell(path, row["cell_id"], t_pool, nrows=nrows)

    # Exclude Nov 2022 rig shutdown (days 44-50) & Apr 2023+ Pool 2 Peltier drift (day >= 190 at 25C)
    # strictly during healthy-parameter calibration
    days = data.time_s / 86400.0
    no_rig_fault = ~((days >= 44.0) & (days <= 50.0))
    if t_pool == 25.0:
        no_rig_fault &= days < 190.0

    # Also ignore un-stamped EOL room-temp returns at rest (|T_s - T_pool| > 8C at I ~ 0)
    rest = np.abs(data.i_a) < 0.05
    no_unmarked_rt = ~(rest & (np.abs(data.t_surf_c - t_pool) > 8.0))
    clean = data.valid_mask & no_rig_fault & no_unmarked_rt

    # 1. Resting bath baseline offset (actual oil temperature vs nominal 0/10/25/40 setpoint)
    rest_clean = clean & rest
    t_rest_med = float(np.median(data.t_surf_c[rest_clean])) if np.sum(rest_clean) > 20 else t_pool
    t_rest_iqr = float(np.percentile(data.t_surf_c[rest_clean], 75) - np.percentile(data.t_surf_c[rest_clean], 25)) if np.sum(rest_clean) > 20 else np.nan

    # 2. Offline oracle irreversible heat Q_irr = I * (V - U_ocv) on active load (TRAIN DIAGNOSTIC ONLY)
    active = clean & (np.abs(data.i_a) >= 1.5) & np.isfinite(data.ocv_ref_v)
    if np.sum(active) < 200:
        return {"cell_id": row["cell_id"], "T_pool": t_pool, "status": "low_active"}

    q_irr = np.maximum(0.0, data.i_a * (data.v_v - data.ocv_ref_v))
    r_dc_oracle = np.where(np.abs(data.i_a) >= 1.5, (data.v_v - data.ocv_ref_v) / np.where(np.abs(data.i_a) >= 1.5, data.i_a, 1.0), np.nan)

    # Effective thermal resistance R_u = cov(dT_s, Q_irr_filt) / var(Q_irr_filt)
    # Apply 1st-order thermal lag (tau ~ 140 s) to Q_irr so transient lag doesn't bias slope downward
    dt_med = float(np.median(np.diff(data.time_s[:min(500, len(data.time_s))])))
    dt_med = dt_med if dt_med > 0 else 30.0
    alpha = 1.0 - np.exp(-dt_med / 140.0)
    q_lag = np.zeros_like(q_irr)
    val_q = 0.0
    for k in range(len(q_irr)):
        if data.segment_start[k] or not clean[k]:
            val_q = 0.0
        else:
            val_q += alpha * (q_irr[k] - val_q)
        q_lag[k] = val_q

    # Robust OLS slope of (T_s - t_rest_med) vs q_lag on high-excitation clean rows
    exc = clean & (q_lag >= 0.15)
    if np.sum(exc) > 100:
        dt_s = data.t_surf_c[exc] - t_rest_med
        ql = q_lag[exc]
        r_u_slope = float(np.dot(ql, dt_s) / np.dot(ql, ql))
        # Also fit with intercept (absorbs any small bath drift)
        ql_c = ql - ql.mean()
        r_u_cov = float(np.dot(ql_c, dt_s - dt_s.mean()) / max(np.dot(ql_c, ql_c), 1e-6))
    else:
        r_u_slope, r_u_cov = np.nan, np.nan

    # 3. Compare Module 1 online R_eff (zero OCV!) vs oracle R_DC across the same active points
    cell = CellParams()
    m1 = OnlineResistanceAnchor(cell, ObserverConfig())
    r_eff_m1 = np.full(len(data.time_s), np.nan)
    for k in range(len(data.time_s)):
        if not clean[k]:
            continue
        if data.segment_start[k]:
            m1._prev_i = None
            m1._prev_v = None
            dt = dt_med
        else:
            dt = float(data.time_s[k] - data.time_s[k - 1])
            if dt <= 0.0 or dt > 600.0:
                m1._prev_i = None
                m1._prev_v = None
                continue
        est = m1.step(float(data.i_a[k]), float(data.v_v[k]), float(data.t_surf_c[k]), dt)
        r_eff_m1[k] = est.r_eff_ohm

    # Compute fresh-life (EFC < 50) oracle R_DC and 1s Check-Up R0+R1
    fresh_act = active & (data.efc < 50.0) & (r_dc_oracle > 0.01) & (r_dc_oracle < 0.5)
    r_dc_fresh_mohm = float(np.median(r_dc_oracle[fresh_act]) * 1e3) if np.sum(fresh_act) > 30 else np.nan
    r_dc_all_mohm = float(np.median(r_dc_oracle[active & (r_dc_oracle > 0.01) & (r_dc_oracle < 0.5)]) * 1e3)
    r_m1_all_mohm = float(np.nanmedian(r_eff_m1[active]) * 1e3)

    cu_ok = np.isfinite(data.r0_checkup_mohm) & np.isfinite(data.r1_checkup_mohm)
    r_cu_init = float((data.r0_checkup_mohm[cu_ok] + data.r1_checkup_mohm[cu_ok])[0]) if np.any(cu_ok) else np.nan
    r_cu_med = float(np.median(data.r0_checkup_mohm[cu_ok] + data.r1_checkup_mohm[cu_ok])) if np.any(cu_ok) else np.nan

    return {
        "cell_id": row["cell_id"],
        "corpus": "wltc_2s" if use_2s else row["corpus"],
        "T_pool": t_pool,
        "chg_C": row["age_chg_rate"],
        "dis_C": row["age_dischg_rate"],
        "T_rest_med": t_rest_med,
        "T_rest_iqr": t_rest_iqr,
        "max_dTs_p99": float(np.percentile(data.t_surf_c[clean] - t_rest_med, 99)),
        "Q_irr_p95_W": float(np.percentile(q_irr[active], 95)),
        "R_u_slope_KW": r_u_slope,
        "R_u_cov_KW": r_u_cov,
        "R_cu1s_25C_init": r_cu_init,
        "R_cu1s_25C_med": r_cu_med,
        "R_dc_oracle_fresh": r_dc_fresh_mohm,
        "R_dc_oracle_med": r_dc_all_mohm,
        "R_m1_online_med": r_m1_all_mohm,
        "ratio_M1_to_DC": r_m1_all_mohm / r_dc_all_mohm if r_dc_all_mohm > 0 else np.nan,
        "status": "ok",
    }


def main() -> None:
    cat = pd.read_csv("outputs/kit_catalog_splits.csv")
    train = cat[cat["split"] == "train"]

    # Select high-C cyclic train cells (chg >= 1.0C, 1 replicate per protocol) + 1 WLTC 2s train cell per pool
    high_c = train[(train["corpus"] == "cyclic") & (train["age_chg_rate"] >= 1.0)].drop_duplicates("protocol_id")
    wltc_tr = train[train["corpus"] == "wltc"].drop_duplicates("protocol_id")

    print(f"[1] Analyzing {len(high_c)} high-C cyclic TRAIN cells + {len(wltc_tr)} WLTC 2s TRAIN cells (first 400k rows)...")
    rows = []
    for _, r in high_c.iterrows():
        rows.append(analyze_train_cell(r, use_2s=False))
    for _, r in wltc_tr.iterrows():
        rows.append(analyze_train_cell(r, use_2s=True, nrows=400_000))

    res_df = pd.DataFrame(rows)
    res_df.to_csv("outputs/train_electrothermal_calibration.csv", index=False)

    ok = res_df[res_df["status"] == "ok"]
    cols_show = [
        "cell_id", "corpus", "T_pool", "chg_C", "T_rest_med", "max_dTs_p99",
        "Q_irr_p95_W", "R_u_slope_KW", "R_u_cov_KW", "R_dc_oracle_med", "R_m1_online_med", "ratio_M1_to_DC"
    ]
    print("\nPer-cell TRAIN calibration:")
    print(ok[cols_show].round(2).to_string(index=False))

    print("\nSummary median by (corpus, T_pool):")
    grp = ok.groupby(["corpus", "T_pool"])[
        ["T_rest_med", "R_u_slope_KW", "R_u_cov_KW", "R_cu1s_25C_med", "R_dc_oracle_fresh", "R_dc_oracle_med", "R_m1_online_med", "ratio_M1_to_DC"]
    ].median()
    print(grp.round(3).to_string())

    # Fit true Arrhenius on fresh-life oracle R_DC / R_cu1s_25C_init (pure cell physics, no 30s step bias!)
    cyc_ok = ok[(ok["corpus"] == "cyclic") & ok["R_dc_oracle_fresh"].notna() & ok["R_cu1s_25C_init"].notna()]
    if len(cyc_ok) >= 4:
        inv_dt = (1.0 / (cyc_ok["T_rest_med"].to_numpy() + 273.15)) - (1.0 / 298.15)
        y = np.log(cyc_ok["R_dc_oracle_fresh"].to_numpy() / cyc_ok["R_cu1s_25C_init"].to_numpy())
        b0, ea_r = np.linalg.lstsq(np.column_stack([np.ones_like(inv_dt), inv_dt]), y, rcond=None)[0]
        print(f"\nTrue Sustained-DC Arrhenius (TRAIN cyclic fresh): k_dc_vs_1s = {np.exp(b0):.3f} | Ea/R = {ea_r:.1f} K (Ea = {ea_r*8.31446/1000:.1f} kJ/mol)")


if __name__ == "__main__":
    main()