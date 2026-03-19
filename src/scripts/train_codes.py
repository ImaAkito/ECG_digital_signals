import os
import json
import math
import argparse
import numpy as np
from tqdm import tqdm

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, WeightedRandomSampler

from src.utils.seed import set_global_seed
from src.utils.ema import ModelEMA
from src.utils.saver import save_checkpoint, save_json
from src.data.ecg_dataset import ECGDataset
from src.models.ecg_model import ECGNetCodes
from src.train.losses import FocalBCEWithLogitsLoss
from src.train.metrics import micro_f1, macro_f1, topk_indices_by_freq, auroc_macro, average_precision_macro
from src.augmentation.signal_aug import AugmentECG, AugmentECGConfig

try:
    from torch.optim.swa_utils import AveragedModel, SWALR
    HAS_SWA = True
except Exception:
    HAS_SWA = False


def compute_class_stats(ds: ECGDataset):
    yc = []
    for i in range(len(ds)):
        _, _, _, _, c = ds[i]
        yc.append(c.numpy())
    yc = np.stack(yc, 0)
    code_pos = (yc > 0).sum(0).tolist()
    top20 = topk_indices_by_freq(yc, 20).tolist()
    return {
        "code_pos_counts": code_pos,
        "n_samples": int(len(ds)),
        "top20_code_idx": top20,
    }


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


def build_sample_weights(ds: ECGDataset, code_pos_counts, alpha_code: float = 0.7, floor: float = 0.2):
    code_pos = np.asarray(code_pos_counts, dtype=np.float64)
    code_w = 1.0 / np.maximum(code_pos, 1.0)
    weights = []
    for i in range(len(ds)):
        _, _, _, _, c = ds[i]
        c = c.numpy()
        wi = floor + alpha_code * float((c * code_w).sum())
        weights.append(wi)
    w = np.asarray(weights, dtype=np.float64)
    w = np.maximum(w, 1e-8)
    w = w / (w.mean() + 1e-12)
    return w


def safe_effective_weights(counts_list, beta=0.9999):
    arr = np.asarray(counts_list, dtype=np.float64)
    arr = np.maximum(arr, 1.0)
    eff = 1.0 - np.power(beta, arr)
    w = (1.0 - beta) / eff
    w = w / (w.mean() + 1e-8)
    w = np.nan_to_num(w, nan=1.0, posinf=1.0, neginf=1.0)
    return torch.tensor(w, dtype=torch.float32)


def _topk_hit_rate(y_true: np.ndarray, y_score: np.ndarray, k: int) -> float:
    if k <= 0:
        return 0.0
    yt = (y_true > 0).astype(np.int32)
    if yt.ndim == 1:
        yt = yt[:, None]
    k = min(k, y_score.shape[1])
    topk = np.argpartition(-y_score, kth=k - 1, axis=1)[:, :k]
    hits = []
    for i in range(yt.shape[0]):
        if yt[i].sum() == 0:
            continue
        hits.append(int(np.any(yt[i, topk[i]] == 1)))
    if len(hits) == 0:
        return 0.0
    return float(np.mean(hits))


@torch.no_grad()
def evaluate(model, loader, device, top20_idx, topk: int):
    model.eval()
    yc_t, yc_p = [], []
    for batch in tqdm(loader, desc="val", leave=False):
        x, meta, _yb, _yg, yc = batch
        x = torch.nan_to_num(x, 0.0, 0.0, 0.0)
        if yc.max() > 1:
            yc = yc / 100.0
        yc = yc.clamp(0.0, 1.0)

        x, meta = x.to(device), meta.to(device)
        yc = yc.to(device)
        lead_mask = (x.abs().amax(dim=2) > 1e-8).float()

        lc = model(x, meta, lead_mask=lead_mask)
        yc_t.append(yc.detach().cpu().numpy())
        yc_p.append(torch.sigmoid(lc).detach().cpu().numpy())

    yc_t = np.concatenate(yc_t, 0)
    yc_p = np.concatenate(yc_p, 0)

    return {
        "code_micro_f1": micro_f1(yc_t, yc_p, 0.5),
        "code_macro_f1": macro_f1(yc_t, yc_p, 0.5),
        "code_macro_f1_top20": macro_f1(yc_t[:, top20_idx], yc_p[:, top20_idx], 0.5) if len(top20_idx) > 0 else 0.0,
        "auroc_macro": auroc_macro(yc_t, yc_p),
        "ap_macro": average_precision_macro(yc_t, yc_p),
        "frac_pos_code": float((yc_p >= 0.5).mean()),
        "topk_hit": _topk_hit_rate(yc_t, yc_p, topk),
    }


def build_warmup_cosine_lambda(total_epochs: int, warmup_frac: float = 0.05):
    warmup_epochs = max(1, int(round(warmup_frac * total_epochs)))

    def lr_lambda(epoch: int):
        if epoch < warmup_epochs:
            return float(epoch + 1) / float(warmup_epochs)
        progress = (epoch - warmup_epochs) / max(1, (total_epochs - warmup_epochs))
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    return lr_lambda


def main():
    ap = argparse.ArgumentParser(description="ECGNetCodes training (codes only).")
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--label_space", default="label_space_hier.json")
    ap.add_argument("--save_dir", default="artifacts/ecgnet_codes")

    ap.add_argument("--batch_size", type=int, default=12)
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--weight_decay", type=float, default=1e-2)

    ap.add_argument("--ema", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--lead_dropout_prob", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--warmup_frac", type=float, default=0.05)
    ap.add_argument("--grad_accum", type=int, default=1)
    ap.add_argument("--clip_grad", type=float, default=1.0)
    ap.add_argument("--use_aug", action="store_true")
    ap.add_argument("--no_aug_epochs", type=int, default=2)

    ap.add_argument("--swa", action="store_true")
    ap.add_argument("--swa_start_frac", type=float, default=0.8)
    ap.add_argument("--early_stop_patience", type=int, default=15)
    ap.add_argument("--use_transformer", action="store_true", help="включить Transformer поверх CNN")
    ap.add_argument("--use_rope", action="store_true", help="deprecated: эквивалент --use_transformer")

    ap.add_argument("--sampler_mode", type=str, default="weighted", choices=["none", "weighted"])
    ap.add_argument("--sampler_alpha_code", type=float, default=0.7)
    ap.add_argument("--sampler_floor", type=float, default=0.2)
    ap.add_argument("--min_code_count", type=int, default=100, help="минимум записей на код (фильтрация классов)")
    ap.add_argument("--topk", type=int, default=3, help="K для top-K попадания в диагноз")

    args = ap.parse_args()

    set_global_seed(args.seed, deterministic=True)
    os.makedirs(args.save_dir, exist_ok=True)

    index_csv = os.path.join(args.data_root, "index.csv")
    label_space_json = os.path.join(args.data_root, args.label_space)

    train_ds = ECGDataset(index_csv, "train", label_space_json, lead_dropout_prob=args.lead_dropout_prob)
    val_ds = ECGDataset(index_csv, "val", label_space_json, lead_dropout_prob=0.0)

    # --- фильтрация кодов по минимальному числу записей ---
    with open(label_space_json, "r", encoding="utf-8") as f:
        label_space = json.load(f)
    code_to_idx = label_space["code_to_idx"]
    idx_to_code = {int(v): k for k, v in code_to_idx.items()}

    stats_full = compute_class_stats(train_ds)
    keep_idx = [i for i, c in enumerate(stats_full["code_pos_counts"]) if int(c) >= int(args.min_code_count)]
    if len(keep_idx) == 0:
        raise RuntimeError(f"Нет кодов с count >= {args.min_code_count}")
    keep_codes = [idx_to_code[i] for i in keep_idx]
    drop_idx = [i for i in range(len(stats_full["code_pos_counts"])) if i not in keep_idx]
    use_other = len(drop_idx) > 0
    if use_other:
        keep_codes = keep_codes + ["OTHER"]

    train_ds = CodesSubsetDataset(train_ds, keep_idx, other_idx=drop_idx if use_other else None)
    val_ds = CodesSubsetDataset(val_ds, keep_idx, other_idx=drop_idx if use_other else None)

    stats = compute_class_stats(train_ds)
    save_json(stats, os.path.join(args.save_dir, "class_stats.json"))
    save_json(
        {
            "min_code_count": int(args.min_code_count),
            "keep_idx": keep_idx,
            "keep_codes": keep_codes,
            "other_enabled": bool(use_other),
            "other_source_idx": drop_idx,
        },
        os.path.join(args.save_dir, "codes_subset.json"),
    )

    if args.sampler_mode == "weighted":
        sw = build_sample_weights(
            train_ds,
            stats["code_pos_counts"],
            alpha_code=args.sampler_alpha_code,
            floor=args.sampler_floor,
        )
        sampler = WeightedRandomSampler(weights=torch.tensor(sw, dtype=torch.double), num_samples=len(sw), replacement=True)
        shuffle = False
    else:
        sampler = None
        shuffle = True

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=shuffle,
        sampler=sampler,
        num_workers=args.workers,
        pin_memory=True,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=True,
    )

    code_w = safe_effective_weights(stats["code_pos_counts"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_transformer = bool(args.use_transformer or args.use_rope)
    model = ECGNetCodes(
        n_leads=12,
        n_codes=len(stats["code_pos_counts"]),
        meta_dim=11,
        d_model=256,
        n_heads=8,
        n_layers=4,
        dropout=0.1,
        return_attn_for_explain=False,
        use_transformer=use_transformer,
    ).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    lr_lambda = build_warmup_cosine_lambda(args.epochs, args.warmup_frac)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=torch.cuda.is_available())

    ema = ModelEMA(model, decay=0.999) if args.ema else None

    if args.swa and HAS_SWA:
        swa_model = AveragedModel(model).to(device)
        swa_start_epoch = max(1, int(round(args.swa_start_frac * args.epochs)))
        swa_scheduler = SWALR(opt, swa_lr=args.lr * 0.5)
    else:
        swa_model = None
        swa_start_epoch = None
        swa_scheduler = None

    loss_code = FocalBCEWithLogitsLoss(gamma=2.0, weight=code_w.to(device))

    augmenter = AugmentECG(AugmentECGConfig(fs=500)) if args.use_aug else None

    best_score = -1.0
    best_path = os.path.join(args.save_dir, "best.pt")
    grad_accum = max(1, int(args.grad_accum))
    no_improve = 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        steps_done = 0
        opt.zero_grad(set_to_none=True)

        use_aug_now = (augmenter is not None) and (epoch > args.no_aug_epochs)

        for step, batch in enumerate(tqdm(train_loader, desc=f"train[{epoch}/{args.epochs}]", leave=False)):
            x, meta, _yb, _yg, yc = batch
            x = torch.nan_to_num(x, 0.0, 0.0, 0.0)
            if yc.max() > 1:
                yc = yc / 100.0
            yc = yc.clamp(0.0, 1.0)

            x, meta, yc = x.to(device), meta.to(device), yc.to(device)
            if use_aug_now:
                x = augmenter(x)
            lead_mask = (x.abs().amax(dim=2) > 1e-8).float()

            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=torch.cuda.is_available()):
                lc = model(x, meta, lead_mask=lead_mask)
                L = loss_code(lc, yc)
                L = torch.nan_to_num(L, nan=0.0, posinf=1e4, neginf=0.0)
                L = L / grad_accum

            scaler.scale(L).backward()

            if (step + 1) % grad_accum == 0:
                scaler.unscale_(opt)
                if args.clip_grad is not None and args.clip_grad > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip_grad)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                if ema:
                    ema.update(model)
                steps_done += 1

            total_loss += float(L.detach().cpu())

        if HAS_SWA and args.swa and epoch >= max(1, int(round(args.swa_start_frac * args.epochs))):
            if epoch == max(1, int(round(args.swa_start_frac * args.epochs))):
                swa_model = AveragedModel(model).to(device)
            swa_model.update_parameters(model)
            if 'swa_scheduler' not in locals() or swa_scheduler is None:
                swa_scheduler = SWALR(opt, swa_lr=args.lr * 0.5)
            swa_scheduler.step()
        else:
            sched.step()

        use_model = ema.ema if ema else model
        val_m = evaluate(use_model, val_loader, device, stats["top20_code_idx"], args.topk)

        print(
            f"epoch {epoch}: loss={total_loss/max(1,steps_done):.4f} | "
            f"code_microF1={val_m['code_micro_f1']:.4f} | code_macroF1={val_m['code_macro_f1']:.4f} | "
            f"code_macroF1@Top20={val_m['code_macro_f1_top20']:.4f} | "
            f"auroc_macro={val_m['auroc_macro']:.4f} | ap_macro={val_m['ap_macro']:.4f} | "
            f"topk@{args.topk}={val_m['topk_hit']:.4f} | frac_pos(code)={val_m['frac_pos_code']:.3f}"
        )

        score = val_m["code_micro_f1"]
        if score > best_score:
            best_score = score
            save_checkpoint(
                {"epoch": epoch, "model_state": use_model.state_dict(), "val_metrics": val_m, "best_score": best_score},
                best_path,
            )
            print(f"[*] New best -> {best_path}")
            no_improve = 0
        else:
            no_improve += 1

        if no_improve >= args.early_stop_patience:
            print(f"[EarlyStop] Нет улучшения {no_improve} эпох подряд — останавливаемся.")
            break

    if HAS_SWA and args.swa and "swa_model" in locals() and swa_model is not None:
        save_checkpoint(
            {"epoch": epoch, "model_state": swa_model.state_dict(), "val_metrics": {}, "best_score": best_score},
            os.path.join(args.save_dir, "best_swa.pt"),
        )

    print(f"Best score={best_score:.4f} | ckpt={best_path}")


if __name__ == "__main__":
    main()
