"""Fast catalog builder and leak-free protocol-level splitter for the KIT corpus."""

from pathlib import Path
import re
import numpy as np
import pandas as pd

DEFAULT_DATASET_ROOT = Path(r"C:\Users\abh02\Desktop\Project-I\Dataset")
_CELL_RE = re.compile(r"(P\d{3}_\d+_S\d+_C\d+)")


def parse_cell_id(filename: str) -> str:
    m = _CELL_RE.search(filename)
    if not m:
        raise ValueError(f"Could not parse KIT cell ID from filename: {filename}")
    return m.group(1)


def _peek_plsv2_metadata(plsv2_path: Path) -> dict:
    """Read only header + first data row of a cell_plsv2 CSV for instant metadata."""
    with plsv2_path.open("r", encoding="utf-8", errors="replace") as f:
        header = [c.strip().strip('"') for c in f.readline().strip().split(";")]
        row1 = [v.strip().strip('"') for v in f.readline().strip().split(";")]
    rec = dict(zip(header, row1))
    return {
        "age_type": int(float(rec["age_type"])),
        "age_temp_C": float(rec["age_temp"]),
        "age_soc": float(rec["age_soc"]),
        "age_chg_rate": float(rec["age_chg_rate"]),
        "age_dischg_rate": float(rec["age_dischg_rate"]),
        "age_profile": int(float(rec["age_profile"])),
        "r_init_10ms_mOhm": float(rec["r_ref_10ms_mOhm"]),
        "r_init_1s_mOhm": float(rec["r_ref_1s_mOhm"]),
    }


def build_kit_catalog(dataset_root: Path = DEFAULT_DATASET_ROOT) -> pd.DataFrame:
    """Index all 144 cyclic + 36 WLTC cells with exact metadata from cell_plsv2."""
    log_age = dataset_root / "log_age"
    cyclic_map = {parse_cell_id(p.name): p for p in sorted((log_age / "cyclic").glob("*.csv"))}
    wltc30_map = {parse_cell_id(p.name): p for p in sorted((log_age / "Driving_profile_aging_30s").glob("*.csv"))}
    wltc2_map = {parse_cell_id(p.name): p for p in sorted((log_age / "Driving_profile_aging_2s").glob("*.csv"))}
    plsv2_map = {parse_cell_id(p.name): p for p in sorted((log_age / "cell_plsv2").glob("*.csv"))}

    all_ids = sorted(set(cyclic_map) | set(wltc30_map) | set(wltc2_map))
    rows = []
    for cid in all_ids:
        proto = cid.split("_")[0]
        corpus = "cyclic" if cid in cyclic_map else "wltc"
        meta = _peek_plsv2_metadata(plsv2_map[cid]) if cid in plsv2_map else {}
        rows.append(
            {
                "cell_id": cid,
                "protocol_id": proto,
                "corpus": corpus,
                "path_30s": str(cyclic_map.get(cid) or wltc30_map.get(cid) or ""),
                "path_2s": str(wltc2_map.get(cid) or ""),
                "path_plsv2": str(plsv2_map.get(cid) or ""),
                **meta,
            }
        )
    return pd.DataFrame(rows).sort_values(["corpus", "cell_id"]).reset_index(drop=True)


def assign_protocol_splits(
    catalog: pd.DataFrame,
    forced_test_protocols: tuple[str, ...] = ("P049", "P061"),
    train_frac: float = 0.60,
    val_frac: float = 0.20,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Freeze leak-free train/val/test splits at the PROTOCOL level (P###),
    stratified by (corpus, age_temp_C). Replicates and 2s/30s twins never split apart.
    """
    rng = np.random.default_rng(seed)
    df = catalog.copy()
    forced = set(forced_test_protocols)

    proto_tbl = df[["protocol_id", "corpus", "age_temp_C"]].drop_duplicates().reset_index(drop=True)
    proto_split: dict[str, str] = {}

    for p in forced:
        proto_split[p] = "test"

    rem = proto_tbl[~proto_tbl["protocol_id"].isin(forced)]
    for _, grp in rem.groupby(["corpus", "age_temp_C"], sort=True):
        protos = grp["protocol_id"].to_numpy().copy()
        rng.shuffle(protos)
        n = len(protos)
        if n == 3:
            n_train, n_val = 1, 1
        elif n > 3:
            n_train = max(1, int(round(n * train_frac)))
            n_val = max(1, int(round(n * val_frac)))
            if n_train + n_val >= n:
                n_train = max(1, n - 2)
                n_val = 1
        else:
            n_train = 1 if n >= 1 else 0
            n_val = 1 if n == 2 else 0
        for p in protos[:n_train]:
            proto_split[str(p)] = "train"
        for p in protos[n_train : n_train + n_val]:
            proto_split[str(p)] = "val"
        for p in protos[n_train + n_val :]:
            proto_split[str(p)] = "test"

    df["split"] = df["protocol_id"].map(proto_split)
    return df