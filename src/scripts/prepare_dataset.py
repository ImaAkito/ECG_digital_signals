"""
Prepare PTB-XL dataset: raw WFDB → preprocessed .npy + .json + index.csv + label_space.
Uses the CURRENT ECGPreprocessingPipeline so that inference is identical to training.

Split: strat_fold 1-8 → train, 9 → val, 10 → test  (PTB-XL official recommendation)
"""
import os
import json
import argparse
import numpy as np
import pandas as pd
import wfdb
from ast import literal_eval
from pathlib import Path
from tqdm import tqdm
from collections import Counter

from src.preprocessing.ecg_preprocessing_pipeline import ECGPreprocessingPipeline

# ─────────────── Preprocessing config (single source of truth) ───────────────
PREPROC_CFG = dict(
    orig_fs=500,
    target_fs=500,
    target_len=5000,        # 10 s @ 500 Hz
    filter_low=0.5,
    filter_high=40.0,
    filter_order=4,
    baseline_short=0.2,
    baseline_long=0.6,
    smooth_method="mean",
    smooth_window=11,
    polarity_window_sec=2.0,
    normalizer_method="zscore",
    gap_flat_thr=1e-3,
)


def _safe(x, default=0.0):
    try:
        v = float(x)
        return v if np.isfinite(v) else default
    except Exception:
        return default


def _axis_class(val):
    """Classify heart axis from PTB-XL text label."""
    if pd.isna(val):
        return "INDET"
    s = str(val).strip().upper()
    mapping = {
        "MID": "NORMAL",
        "LAD": "LAD",
        "ALAD": "LAD",
        "AXL": "LAD",
        "RAD": "RAD",
        "ARAD": "RAD",
        "AXR": "RAD",
        "SAG": "EXTREME",
    }
    return mapping.get(s, "INDET")


AXIS_CLASSES = ["LAD", "NORMAL", "RAD", "EXTREME", "INDET"]


def _axis_onehot(cls):
    oh = [0.0] * len(AXIS_CLASSES)
    if cls in AXIS_CLASSES:
        oh[AXIS_CLASSES.index(cls)] = 1.0
    else:
        oh[AXIS_CLASSES.index("INDET")] = 1.0
    return oh


def build_label_space(scp_csv: str):
    """Build hierarchical label space from scp_statements.csv."""
    scp = pd.read_csv(scp_csv)
    # Keep only diagnostic SCP codes
    diag = scp[scp["diagnostic"] == 1.0].copy()

    codes_sorted = sorted(diag["scp_code"].tolist())
    code_to_idx = {c: i for i, c in enumerate(codes_sorted)}

    # Groups: CD, HYP, MI, NORM, OTHER, STTC  (standard PTB-XL)
    groups = sorted(diag["diagnostic_class"].dropna().unique().tolist())
    grp_to_idx = {g: i for i, g in enumerate(groups)}

    code_to_group_idx = {}
    for _, row in diag.iterrows():
        c = row["scp_code"]
        g = row.get("diagnostic_class")
        if c in code_to_idx and pd.notna(g) and g in grp_to_idx:
            code_to_group_idx[str(code_to_idx[c])] = grp_to_idx[g]

    # Codes with no mapped group → map to "OTHER" or last group
    other_idx = grp_to_idx.get("OTHER", len(groups) - 1)
    for c, i in code_to_idx.items():
        if str(i) not in code_to_group_idx:
            code_to_group_idx[str(i)] = other_idx

    return {
        "code_to_idx": code_to_idx,
        "groups": groups,
        "axis_classes": AXIS_CLASSES,
        "code_to_group_idx": code_to_group_idx,
    }


def main():
    ap = argparse.ArgumentParser(description="Prepare PTB-XL dataset for training.")
    ap.add_argument("--ptbxl_csv", default="data/raw/ptb-xl/ptbxl_database.csv")
    ap.add_argument("--scp_csv", default="data/raw/ptb-xl/scp_statements.csv")
    ap.add_argument("--records_root", default="data/raw/ptb-xl")
    ap.add_argument("--out_root", default="data/processed_ptbxl_500hz")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    np.random.seed(args.seed)
    out_root = Path(args.out_root)

    # ── 1. Load metadata ──
    df = pd.read_csv(args.ptbxl_csv)
    df["scp_codes_dict"] = df["scp_codes"].apply(literal_eval)
    df = df[df["filename_hr"].notna()].reset_index(drop=True)
    print(f"Records in ptbxl_database.csv: {len(df)}")

    # ── 2. Build label space ──
    label_space = build_label_space(args.scp_csv)
    code_to_idx = label_space["code_to_idx"]
    groups = label_space["groups"]
    code_to_group_idx = label_space["code_to_group_idx"]
    grp_to_idx = {g: i for i, g in enumerate(groups)}
    n_codes = len(code_to_idx)
    n_groups = len(groups)

    # ── 3. Split: strat_fold 1-8 train, 9 val, 10 test ──
    def get_split(fold):
        if fold <= 8:
            return "train"
        elif fold == 9:
            return "val"
        else:
            return "test"

    df["split"] = df["strat_fold"].apply(get_split)
    print(f"Split counts: {df['split'].value_counts().to_dict()}")

    # ── 4. Preprocessing pipeline ──
    pipe = ECGPreprocessingPipeline(**PREPROC_CFG)

    # ── 5. Process and save ──
    for split in ["train", "val", "test"]:
        split_dir = out_root / split
        split_dir.mkdir(parents=True, exist_ok=True)

    index_rows = []
    uid = 0

    for idx, row in tqdm(df.iterrows(), total=len(df), desc="Processing"):
        ecg_id = int(row["ecg_id"])
        rec_path = os.path.join(args.records_root, str(row["filename_hr"]))

        # Load raw WFDB
        try:
            rec = wfdb.rdrecord(rec_path)
        except Exception as e:
            print(f"  SKIP {rec_path}: {e}")
            continue

        raw = rec.p_signal.T.astype(np.float32) if rec.p_signal is not None else rec.adc().T.astype(np.float32)

        # Preprocess
        try:
            out = pipe.process(raw)
            sig = out["signal"].astype(np.float32)
            quality = out.get("quality", {})
        except Exception as e:
            print(f"  SKIP ecg_id={ecg_id} preprocess error: {e}")
            continue

        split = row["split"]

        # ── Codes vector (binary 0/1) ──
        y_codes = np.zeros(n_codes, dtype=np.float32)
        for c in row["scp_codes_dict"].keys():
            if c in code_to_idx:
                y_codes[code_to_idx[c]] = 1.0

        # ── Groups vector (binary 0/1) ──
        y_groups = np.zeros(n_groups, dtype=np.float32)
        for c_idx_str, g_idx in code_to_group_idx.items():
            if y_codes[int(c_idx_str)] > 0:
                y_groups[g_idx] = 1.0

        # ── Metadata ──
        sex = int(row.get("sex", -1))
        age = _safe(row.get("age", -1))
        age_norm = round(age / 100.0, 4) if age > 0 else 0.5

        heart_axis = row.get("heart_axis", None)
        ax_cls = _axis_class(heart_axis)
        ax_oh = _axis_onehot(ax_cls)

        # Quality summary per lead
        qa = {}
        for i in range(12):
            key = f"lead_{i+1}"
            if isinstance(quality, dict) and key in quality:
                qa[key] = quality[key]

        meta = {
            "ecg_id": ecg_id,
            "record_id": uid,
            "patient_id": int(row.get("patient_id", 0)),
            "sex": sex,
            "age_norm": age_norm,
            "axis_class": ax_cls,
            "axis_onehot": ax_oh,
            "axis_deg": _safe(heart_axis, 0.0),
            "quality": qa,
        }

        # ── Save files ──
        fname = f"{uid:06d}"
        npy_path = str(out_root / split / f"{fname}.npy")
        json_path = str(out_root / split / f"{fname}.json")

        np.save(npy_path, sig)

        json_data = {
            "meta": meta,
            "y_codes_idxed": y_codes.tolist(),
            "y_groups": y_groups.tolist(),
        }
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(json_data, f, ensure_ascii=False)

        index_rows.append({
            "uid": uid,
            "split": split,
            "record_id": uid,
            "patient_id": int(row.get("patient_id", 0)),
            "sex": sex,
            "age_norm": age_norm,
            "axis_class": ax_cls,
            "axis_lad": ax_oh[0],
            "axis_normal": ax_oh[1],
            "axis_rad": ax_oh[2],
            "axis_extreme": ax_oh[3],
            "axis_indet": ax_oh[4],
            "path_npy": npy_path,
            "path_json": json_path,
        })
        uid += 1

    # ── Save index.csv ──
    index_df = pd.DataFrame(index_rows)
    index_df.to_csv(str(out_root / "index.csv"), index=False)
    print(f"\nSaved index.csv: {len(index_df)} records")
    print(index_df["split"].value_counts())

    # ── Save label_space_hier.json ──
    ls_path = str(out_root / "label_space_hier.json")
    with open(ls_path, "w", encoding="utf-8") as f:
        json.dump(label_space, f, ensure_ascii=False, indent=2)
    print(f"Saved {ls_path}")

    # ── Save preprocessing config for reproducibility ──
    cfg_path = str(out_root / "preproc_config.json")
    with open(cfg_path, "w", encoding="utf-8") as f:
        json.dump(PREPROC_CFG, f, ensure_ascii=False, indent=2)
    print(f"Saved {cfg_path}")

    print("\nDone!")


if __name__ == "__main__":
    main()
