import os
import json
import argparse
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.data.ecg_dataset import ECGDataset
from src.models.ecg_model import ECGNetCodes
from src.training.calibration import fit_per_class_temperature
from src.train.metrics import micro_f1, macro_f1


class CodesSubsetDataset(torch.utils.data.Dataset):
    def __init__(self, base, idx, other_idx=None):
        self.base = base
        self.idx = np.array(idx, dtype=np.int64)
        self.other_idx = None if other_idx is None else np.array(other_idx, dtype=np.int64)

    def __len__(self):
        return len(self.base)

    def __getitem__(self, i):
        x, meta, yb, yg, yc_full = self.base[i]
        yc = yc_full[self.idx]
        if self.other_idx is not None and self.other_idx.size > 0:
            other = (yc_full[self.other_idx] > 0).any().float()
            yc = torch.cat([yc, other.view(1)], dim=0)
        return x, meta, yb, yg, yc


def _sigmoid(z: np.ndarray) -> np.ndarray:
    z = np.clip(z, -50.0, 50.0)
    return 1.0 / (1.0 + np.exp(-z))


@torch.no_grad()
def collect_logits(model, loader, device):
    yt_all, z_all = [], []
    model.eval()
    for x, meta, _yb, _yg, yc in loader:
        x = torch.nan_to_num(x, 0.0, 0.0, 0.0)
        if yc.max() > 1:
            yc = yc / 100.0
        yc = yc.clamp(0.0, 1.0)

        x = x.to(device)
        meta = meta.to(device)
        lead_mask = (x.abs().amax(dim=2) > 1e-8).float()
        logits = model(x, meta, lead_mask=lead_mask)

        yt_all.append(yc.cpu().numpy())
        z_all.append(logits.cpu().numpy())

    return np.concatenate(yt_all, axis=0), np.concatenate(z_all, axis=0)


def main():
    ap = argparse.ArgumentParser(description="Calibrate codes-only model probabilities on val split.")
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--label_space", default="label_space_hier.json")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--codes_subset_json", required=True)
    ap.add_argument("--out_json", required=True)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--use_transformer", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    subset = json.loads(Path(args.codes_subset_json).read_text(encoding="utf-8"))
    keep_idx = subset["keep_idx"]
    drop_idx = subset.get("other_source_idx", [])
    other_enabled = bool(subset.get("other_enabled", False))
    keep_codes = subset["keep_codes"]

    index_csv = os.path.join(args.data_root, "index.csv")
    label_space_json = os.path.join(args.data_root, args.label_space)
    val_base = ECGDataset(index_csv, "val", label_space_json, lead_dropout_prob=0.0)
    val_ds = CodesSubsetDataset(val_base, keep_idx, other_idx=drop_idx if other_enabled else None)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.workers, pin_memory=True)

    model = ECGNetCodes(
        n_leads=12,
        n_codes=len(keep_codes),
        meta_dim=11,
        d_model=256,
        n_heads=8,
        n_layers=4,
        dropout=0.1,
        return_attn_for_explain=False,
        use_transformer=args.use_transformer,
    ).to(args.device)
    ckpt = torch.load(args.ckpt, map_location=args.device)
    state = ckpt["model_state"] if isinstance(ckpt, dict) and "model_state" in ckpt else ckpt
    model.load_state_dict(state, strict=True)

    y_true, logits = collect_logits(model, val_loader, args.device)
    temp = fit_per_class_temperature(y_true, logits)
    logits_cal = logits / temp[None, :]
    p_raw = _sigmoid(logits)
    p_cal = _sigmoid(logits_cal)

    metrics = {
        "micro_f1_raw": float(micro_f1(y_true, p_raw, 0.5)),
        "micro_f1_cal": float(micro_f1(y_true, p_cal, 0.5)),
        "macro_f1_raw": float(macro_f1(y_true, p_raw, 0.5)),
        "macro_f1_cal": float(macro_f1(y_true, p_cal, 0.5)),
        "mean_prob_raw": float(p_raw.mean()),
        "mean_prob_cal": float(p_cal.mean()),
    }

    out = {
        "type": "per_class_temperature",
        "codes": keep_codes,
        "temperature": temp.tolist(),
        "metrics": metrics,
    }
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    print(f"Saved calibration: {args.out_json}")


if __name__ == "__main__":
    main()
