"""Loading, auditing, cleaning and leak-free splitting of CIC-IDS2017 flows.

Source files: the "GeneratedLabelledFlows" version of CIC-IDS2017 (one parquet per
capture file), mirrored at hf.co/datasets/bvsam/cic-ids-2017 (folder traffic_labels).
That version still contains Flow ID, IPs, ports and Timestamp, which we need for the
leakage audit and for grouping, and then drop before modelling.
"""
from pathlib import Path

import numpy as np
import pandas as pd

FILES = [
    "Monday-WorkingHours.pcap_ISCX.csv.parquet",
    "Tuesday-WorkingHours.pcap_ISCX.csv.parquet",
    "Wednesday-workingHours.pcap_ISCX.csv.parquet",
    "Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv.parquet",
    "Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv.parquet",
    "Friday-WorkingHours-Morning.pcap_ISCX.csv.parquet",
    "Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv.parquet",
    "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv.parquet",
]
# The whole PortScan capture is kept out of train/val/test and used only as the
# regime-shift slice (an attack scenario and an afternoon the models never saw).
SHIFT_FILE = "Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv.parquet"

ID_COLS = ["Flow ID", "Source IP", "Source Port", "Destination IP", "Destination Port", "Timestamp"]
# Protocol is a categorical header field rather than a flow statistic; we drop it with the
# identifiers so the models cannot lean on transport-level shortcuts.
DROP_ALSO = ["Protocol", "Fwd Header Length.1"]  # Fwd Header Length.1 is an exact copy of Fwd Header Length
WINDOW_MIN = 5  # length of a capture window (group key), minutes


def _clean_label(s):
    return " ".join(str(s).replace("\x96", "-").replace("\ufffd", "-").split())


def load_raw(data_dir):
    """Read all capture files and tag each row with its capture file."""
    parts = []
    for f in FILES:
        df = pd.read_parquet(Path(data_dir) / f)
        df.columns = [c.strip() for c in df.columns]
        df["capture"] = f.split(".pcap")[0]
        # every non-identifier column is a numeric feature, whatever dtype the mirror stored it in
        for c in df.columns.difference(ID_COLS + ["Protocol", "Label", "capture"]):
            df[c] = pd.to_numeric(df[c], errors="coerce").astype("float32")  # halves memory
        df["Timestamp"] = pd.to_datetime(df["Timestamp"], errors="coerce", utc=True)
        parts.append(df)
    raw = pd.concat(parts, ignore_index=True)
    # The Thursday-morning file ships with ~288k completely empty trailing rows; they are not flows.
    empty = raw["Label"].isna() & raw["Flow ID"].isna()
    raw = raw[~empty].reset_index(drop=True)
    raw.attrs["empty_rows_dropped"] = int(empty.sum())
    # "Web Attack <0x96> Brute Force" (a cp1252 dash in the original CSVs) -> "Web Attack - Brute Force"
    raw["Label"] = raw["Label"].astype(object).map(_clean_label)
    return raw


def feature_columns(df):
    skip = set(ID_COLS + DROP_ALSO + ["Label", "capture", "group", "y", "split"])
    return [c for c in df.columns if c not in skip]


def audit(raw):
    """Counts asked for in Part A.1, computed on the raw table before any cleaning (column by column, no copies)."""
    feats = feature_columns(raw)
    n = len(raw)
    nan_rows = np.zeros(n, bool)
    inf_rows = np.zeros(n, bool)
    nan_cells = pos = neg = 0
    inf_by_col, constant, near_constant = {}, [], []
    for c in feats:
        a = raw[c].to_numpy()
        isn, isp, isg = np.isnan(a), np.isposinf(a), np.isneginf(a)
        nan_cells += int(isn.sum()); pos += int(isp.sum()); neg += int(isg.sum())
        nan_rows |= isn
        inf_rows |= isp | isg
        if (isp | isg).any():
            inf_by_col[c] = int((isp | isg).sum())
        vc = raw[c].value_counts(dropna=False)
        if len(vc) <= 1:
            constant.append(c)
        elif vc.iloc[0] / n >= 0.999:
            near_constant.append(c)
    dedup_feat_lab = raw[feats + ["Label"]].duplicated()
    return {
        "shape": raw.shape,
        "n_features_after_id_drop": len(feats),
        "class_counts": raw["Label"].value_counts(),
        "nan_cells": nan_cells,
        "nan_rows": int(nan_rows.sum()),
        "posinf_cells": pos,
        "neginf_cells": neg,
        "inf_rows": int(inf_rows.sum()),
        "inf_by_col": pd.Series(inf_by_col, dtype="int64"),
        "constant_cols": constant,
        "near_constant_cols": near_constant,
        "dup_rows_full": int(raw.drop(columns=["capture"]).duplicated().sum()),
        "dup_rows_features_label": int(dedup_feat_lab.sum()),
        "dup_rows_conflicting_label": int(raw.loc[~dedup_feat_lab, feats].duplicated().sum()),
    }


def clean(raw):
    """Turn +-Inf into NaN (imputed later on Train only) and drop exact duplicates."""
    feats = feature_columns(raw)
    df = raw
    for c in feats:
        a = df[c].to_numpy()
        if np.isinf(a).any():
            df[c] = np.where(np.isinf(a), np.nan, a).astype("float32")
    before = len(df)
    df = df.drop_duplicates(subset=feats + ["Label", "capture"]).reset_index(drop=True)
    df["y"] = (df["Label"] != "BENIGN").astype("int8")
    # group key = capture file + 5-minute window of the capture clock
    w = df["Timestamp"].dt.floor(f"{WINDOW_MIN}min").dt.strftime("%H%M")
    df["group"] = df["capture"] + "|" + w
    return df, before - len(df)


def subsample(df, benign_per_capture=60_000, attack_cap=40_000, seed=2026):
    """Fixed-seed subset that fits 2 CPU cores / 7 GB RAM.

    BENIGN: at most `benign_per_capture` rows per capture file.
    Attacks: every class with <= attack_cap rows is kept whole, bigger ones are capped.
    Sampling is uniform inside a capture, so every 5-minute group stays represented.
    """
    rng = np.random.default_rng(seed)
    keep = []
    for cap, g in df[df.y == 0].groupby("capture"):
        idx = g.index.to_numpy()
        keep.append(idx if len(idx) <= benign_per_capture else rng.choice(idx, benign_per_capture, replace=False))
    for lab, g in df[df.y == 1].groupby("Label"):
        idx = g.index.to_numpy()
        keep.append(idx if len(idx) <= attack_cap else rng.choice(idx, attack_cap, replace=False))
    return df.loc[np.sort(np.concatenate(keep))].reset_index(drop=True)


def group_split(df, seed=42, sizes=(0.70, 0.15, 0.15)):
    """Assign whole 5-minute capture windows to Train/Val/Test.

    Windows are stratified by their dominant label (so DoS, web-attack and bot windows
    land in every split where possible) and shuffled at the window level only. Rows are
    never shuffled across windows, so one burst/session window lives in exactly one split.
    """
    rng = np.random.default_rng(seed)
    g = df.groupby("group").agg(n=("y", "size"), lab=("Label", lambda s: s[s != "BENIGN"].mode().iat[0]
                                                      if (s != "BENIGN").any() else "BENIGN"))
    assign = {}
    for lab, gg in g.groupby("lab"):
        names = gg.index.to_numpy()
        rng.shuffle(names)
        n = gg.loc[names, "n"].to_numpy()
        cum = np.cumsum(n) / n.sum()
        if len(names) >= 3:
            # cut points on row mass, but every split gets at least one window
            a = int(np.clip(np.searchsorted(cum, sizes[0]), 0, len(names) - 3))
            b = int(np.clip(np.searchsorted(cum, sizes[0] + sizes[1]), a + 1, len(names) - 2))
            parts = (names[:a + 1], names[a + 1:b + 1], names[b + 1:])
        else:  # a label that lives in 1-2 windows only: rows cannot be split without leakage
            parts = (names, [], [])
        for split, p in zip(["train", "val", "test"], parts):
            for nm in p:
                assign[nm] = split
    return df["group"].map(assign)


def drop_cross_split_duplicates(df, feats):
    """Remove rows whose feature vector already occurs in an earlier split (train > val > test > shift)."""
    h = pd.util.hash_pandas_object(df[feats], index=False).to_numpy()
    split = df["split"].to_numpy()
    seen = np.empty(0, dtype=h.dtype)
    keep = np.ones(len(df), bool)
    for name in ["train", "val", "test", "shift"]:
        m = split == name
        keep[m] = ~np.isin(h[m], seen)
        seen = np.union1d(seen, h[m])
    return df[keep].reset_index(drop=True), int((~keep).sum())
