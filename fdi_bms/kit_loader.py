"""Fault-preserving loader for KIT cyclic (30 s), WLTC (2 s / 30 s), and cell_plsv2 logs."""

from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pandas as pd


@dataclass(frozen=True)
class KITCellData:
    cell_id: str
    t_amb_nominal_c: float
    time_s: np.ndarray              # [N] float64
    i_a: np.ndarray                 # [N] float64 (runtime input)
    v_v: np.ndarray                 # [N] float64 (runtime input)
    t_surf_c: np.ndarray            # [N] float64 (runtime input)
    valid_mask: np.ndarray          # [N] bool (True outside check-up buffers & disconnects)
    segment_start: np.ndarray       # [N] bool (True after check-up or logging gap -> reset thermal state)
    is_ntc_jump: np.ndarray         # [N] bool (|dT_s| > 3 K single-step switching jump)
    is_thermal_excursion: np.ndarray  # [N] bool (|T_s - T_amb| > 12 C preserved outside check-ups)
    # Strictly offline benchmark / train-diagnostic arrays (NEVER passed into FDIBMS.step)
    efc: np.ndarray
    r0_checkup_mohm: np.ndarray
    r1_checkup_mohm: np.ndarray
    cap_checkup_ah: np.ndarray
    soc_ref_pct: np.ndarray
    ocv_ref_v: np.ndarray


def load_kit_cell(
    csv_path: str | Path,
    cell_id: str,
    t_amb_nominal_c: float,
    pre_cu_buffer_s: float = 26.0 * 3600.0,
    post_cu_buffer_s: float = 20.0 * 3600.0,
    gap_thresh_s: float = 600.0,
    ntc_jump_k: float = 3.0,
    min_valid_v: float = 2.0,
    nrows: int | None = None,
    checkup_ref_csv: str | Path | None = None,
) -> KITCellData:
    """
    Load a KIT log_age CSV with fault-preserving hygiene:
      - Preserves all real rig thermal anomalies (Nov 2022 shutdown, Apr 2023 Peltier drop).
      - Masks asymmetric Check-Up blocks [ct - 26h, ct + 20h] around R0/cap markers.
      - Optional checkup_ref_csv (e.g., 30 s twin) supplies complete Check-Up timestamps
        when reading a truncated nrows slice of a 1 GB 2 s WLTC file.
    """
    usecols = [
        "timestamp_s",
        "v_raw_V",
        "ocv_est_V",
        "i_raw_A",
        "t_cell_degC",
        "soc_est",
        "EFC",
        "cap_aged_est_Ah",
        "R0_mOhm",
        "R1_mOhm",
    ]
    df = pd.read_csv(csv_path, sep=";", usecols=usecols, nrows=nrows, engine="c")

    t = df["timestamp_s"].to_numpy(dtype=np.float64)
    v = df["v_raw_V"].to_numpy(dtype=np.float64)
    ocv_ref = df["ocv_est_V"].to_numpy(dtype=np.float64)
    i = df["i_raw_A"].to_numpy(dtype=np.float64)
    ts = df["t_cell_degC"].to_numpy(dtype=np.float64)
    efc = df["EFC"].to_numpy(dtype=np.float64)
    r0 = df["R0_mOhm"].to_numpy(dtype=np.float64)
    r1 = df["R1_mOhm"].to_numpy(dtype=np.float64)
    cap = df["cap_aged_est_Ah"].to_numpy(dtype=np.float64)
    soc_ref = df["soc_est"].to_numpy(dtype=np.float64)

    n = len(t)
    dt = np.diff(t, prepend=t[0])
    dt[0] = np.median(dt[1:min(n, 200)]) if n > 1 else 30.0

    # 1. Sensor / disconnect sanity mask
    bad_sensor = (~np.isfinite(t)) | (~np.isfinite(v)) | (~np.isfinite(i)) | (~np.isfinite(ts)) | (v < min_valid_v)

    # 2. Asymmetric vectorized Check-Up mask [ct - pre_cu_buffer_s, ct + post_cu_buffer_s]
    if checkup_ref_csv is not None and str(checkup_ref_csv):
        ref_df = pd.read_csv(
            checkup_ref_csv, sep=";", usecols=["timestamp_s", "R0_mOhm", "cap_aged_est_Ah"], engine="c"
        )
        ref_cu = ref_df["R0_mOhm"].notna() | ref_df["cap_aged_est_Ah"].notna()
        cu_times = np.sort(ref_df.loc[ref_cu, "timestamp_s"].to_numpy(dtype=np.float64))
    else:
        is_cu_marker = np.isfinite(r0) | np.isfinite(cap)
        cu_times = np.sort(t[is_cu_marker])

    cu_mask = np.zeros(n, dtype=bool)
    if len(cu_times) > 0:
        idx_r = np.searchsorted(cu_times, t, side="left")
        idx_l = np.searchsorted(cu_times, t, side="right") - 1
        d_to_next = np.where(idx_r < len(cu_times), cu_times[np.minimum(idx_r, len(cu_times) - 1)] - t, np.inf)
        d_from_prev = np.where(idx_l >= 0, t - cu_times[np.maximum(idx_l, 0)], np.inf)
        cu_mask = (d_to_next <= pre_cu_buffer_s) | (d_from_prev <= post_cu_buffer_s)

    # 3. Initial room-temp -> pool-temp ramp buffer
    init_ramp_mask = np.zeros(n, dtype=bool)
    if n > 0 and abs(ts[0] - t_amb_nominal_c) > 4.0:
        near_pool = np.where(np.abs(ts - t_amb_nominal_c) <= 2.5)[0]
        settle_end_t = t[near_pool[0]] if len(near_pool) > 0 else (t[0] + 6.0 * 3600.0)
        settle_end_t = min(settle_end_t, t[0] + 6.0 * 3600.0)
        init_ramp_mask = t < settle_end_t

    # 4. Large logging-gap boundary + post-gap 30-min settling mask
    is_gap = dt > gap_thresh_s
    gap_settle_mask = np.zeros(n, dtype=bool)
    if np.any(is_gap):
        gap_times = t[is_gap]
        idx_g = np.searchsorted(gap_times, t, side="right") - 1
        has_prev = idx_g >= 0
        dt_since_gap = np.where(has_prev, t - gap_times[np.maximum(idx_g, 0)], np.inf)
        gap_settle_mask = has_prev & (dt_since_gap < 1800.0)

    valid_mask = (~bad_sensor) & (~cu_mask) & (~init_ramp_mask) & (~gap_settle_mask)

    prev_valid = np.concatenate(([False], valid_mask[:-1]))
    segment_start = valid_mask & ((~prev_valid) | is_gap)

    dts_abs = np.abs(np.diff(ts, prepend=ts[0]))
    is_ntc_jump = valid_mask & (~segment_start) & (dts_abs > ntc_jump_k)
    is_thermal_excursion = valid_mask & (np.abs(ts - t_amb_nominal_c) > 12.0)

    return KITCellData(
        cell_id=cell_id,
        t_amb_nominal_c=t_amb_nominal_c,
        time_s=t,
        i_a=i,
        v_v=v,
        t_surf_c=ts,
        valid_mask=valid_mask,
        segment_start=segment_start,
        is_ntc_jump=is_ntc_jump,
        is_thermal_excursion=is_thermal_excursion,
        efc=efc,
        r0_checkup_mohm=r0,
        r1_checkup_mohm=r1,
        cap_checkup_ah=cap,
        soc_ref_pct=soc_ref,
        ocv_ref_v=ocv_ref,
    )


def load_plsv2_benchmarks(plsv2_path: str | Path, soc_target: float = 50.0) -> pd.DataFrame:
    """Extract per-check-up 10 ms and 1 s PULSE resistance benchmarks at 25 C (is_rt=1)."""
    usecols = ["timestamp_s", "is_rt", "soc_nom", "t_avg_degC", "r_ref_10ms_mOhm", "r_ref_1s_mOhm", "seq_nr"]
    df = pd.read_csv(plsv2_path, sep=";", usecols=usecols, engine="c")
    sub = df[(df["seq_nr"] == 0) & (df["is_rt"] == 1) & (df["soc_nom"] == soc_target)].copy()
    if sub.empty:
        sub = df[(df["seq_nr"] == 0) & (df["is_rt"] == 1)].copy()
    return sub.sort_values("timestamp_s").reset_index(drop=True)