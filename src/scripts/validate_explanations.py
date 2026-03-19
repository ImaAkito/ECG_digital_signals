"""
Validate explainability quality for ECGNetCodes.

This script runs two tests:
1) Perturbation-based faithfulness.
2) Lead consistency against a clinical golden standard.

Enhancements added on top of baseline:
- SmoothGrad saliency.
- Optional transformer-attention gating for temporal importance.
- Optional reciprocal-lead expansion of expected leads.
- Lead-level masking for perturbation tests.
"""

from __future__ import annotations

import argparse
import ast
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import wfdb

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.explain.intervals import top_time_intervals_from_importance
from src.models.ecg_model import ECGNetCodes
from src.preprocessing.ecg_preprocessing_pipeline import ECGPreprocessingPipeline

LEAD_NAMES = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
LEAD_TO_IDX = {name: idx for idx, name in enumerate(LEAD_NAMES)}

# Baseline golden standard: clinically expected leads for each code.
BASE_EXPECTED_LEADS: Dict[str, List[str]] = {
    "NORM": ["I", "II", "V5"],
    "IMI": ["II", "III", "aVF"],
    "ILMI": ["II", "III", "aVF", "V5", "V6"],
    "ASMI": ["V1", "V2", "V3"],
    "LVH": ["V1", "V5", "V6", "I", "aVL"],
    "LAFB": ["I", "II", "aVL"],
    "CRBBB": ["V1", "V2", "V6"],
    "CLBBB": ["V1", "V5", "V6"],
    "IRBBB": ["V1", "V2"],
    "1AVB": ["II"],
    "IVCD": ["V1", "V2", "V5", "V6"],
    "NDT": ["V4", "V5", "V6"],
    "NST_": ["V4", "V5", "V6"],
    "ISC_": ["V4", "V5", "V6", "II", "III", "aVF"],
    "ISCAL": ["I", "aVL", "V5", "V6"],
    "LAO/LAE": ["II", "V1"],
    "PVC": ["II", "V1", "V5"],
}

# Reciprocal leads used to expand the golden standard.
RECIPROCAL_LEADS: Dict[str, List[str]] = {
    "I": ["III", "aVF"],
    "II": ["aVL"],
    "III": ["I", "aVL"],
    "aVR": ["II", "V5"],
    "aVL": ["II", "III", "aVF"],
    "aVF": ["I", "aVL"],
    "V1": ["V5", "V6"],
    "V2": ["V5", "V6"],
    "V3": ["V6"],
    "V4": ["V1"],
    "V5": ["V1", "V2"],
    "V6": ["V1", "V2", "V3"],
}


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, -50.0, 50.0)
    return 1.0 / (1.0 + np.exp(-x))


def _normalize_01(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    mn = float(np.min(x))
    mx = float(np.max(x))
    if mx <= mn:
        return np.zeros_like(x, dtype=np.float32)
    return (x - mn) / (mx - mn + 1e-8)


def _resample_1d(x: np.ndarray, target_len: int) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32).reshape(-1)
    if x.size == 0:
        return np.zeros((target_len,), dtype=np.float32)
    if x.size == target_len:
        return x.astype(np.float32, copy=False)
    src = np.linspace(0.0, 1.0, num=x.size, endpoint=False, dtype=np.float32)
    dst = np.linspace(0.0, 1.0, num=target_len, endpoint=False, dtype=np.float32)
    return np.interp(dst, src, x).astype(np.float32)


def _sort_leads(leads: List[str]) -> List[str]:
    uniq = []
    seen = set()
    for lead in leads:
        if lead in LEAD_TO_IDX and lead not in seen:
            seen.add(lead)
            uniq.append(lead)
    return sorted(uniq, key=lambda name: LEAD_TO_IDX[name])


def _resolve_expected_leads(code: str, include_reciprocal: bool) -> List[str]:
    base = list(BASE_EXPECTED_LEADS.get(code, []))
    if not include_reciprocal or not base:
        return _sort_leads(base)
    merged = list(base)
    for lead in base:
        merged.extend(RECIPROCAL_LEADS.get(lead, []))
    return _sort_leads(merged)


def _qa_to_feats(qa: dict) -> List[float]:
    if not isinstance(qa, dict):
        return [0.0, 0.0, 0.0, 0.0]
    vals = {"nan_ratio": [], "drift_rms": [], "snr_db": [], "power_50hz_db": []}
    for _, d in qa.items():
        if isinstance(d, dict):
            for k in vals:
                v = d.get(k, 0.0)
                try:
                    fv = float(v)
                    if not np.isfinite(fv):
                        fv = 0.0
                except Exception:
                    fv = 0.0
                vals[k].append(fv)
    return [
        float(np.mean(vals["nan_ratio"])) if vals["nan_ratio"] else 0.0,
        float(np.mean(vals["drift_rms"])) if vals["drift_rms"] else 0.0,
        float(np.mean(vals["snr_db"])) if vals["snr_db"] else 0.0,
        float(np.mean(vals["power_50hz_db"])) if vals["power_50hz_db"] else 0.0,
    ]


def _build_meta(quality: dict = None) -> torch.Tensor:
    sex = 0.5
    age_norm = 0.5
    axis_oh = [0, 0, 0, 0, 1]
    qa = _qa_to_feats(quality) if quality else [0.0, 0.0, 0.0, 0.0]
    m = np.array([sex, age_norm] + axis_oh + qa, dtype=np.float32)
    return torch.from_numpy(m[None, :])


def _ensure_12xT(x: np.ndarray, target_len: int = 5000) -> np.ndarray:
    if x.ndim != 2:
        raise ValueError("ECG must be 2D")
    if x.shape[0] != 12 and x.shape[1] == 12:
        x = x.T
    if x.shape[0] > 12:
        x = x[:12]
    elif x.shape[0] < 12:
        pad = np.zeros((12 - x.shape[0], x.shape[1]), dtype=x.dtype)
        x = np.vstack([x, pad])
    t = x.shape[1]
    if t > target_len:
        s = (t - target_len) // 2
        x = x[:, s : s + target_len]
    elif t < target_len:
        pl = (target_len - t) // 2
        x = np.pad(x, ((0, 0), (pl, target_len - t - pl)), mode="edge")
    return x.astype(np.float32)


def _grad_saliency_for_class(
    model: ECGNetCodes,
    x: torch.Tensor,
    meta: torch.Tensor,
    class_idx: int,
) -> np.ndarray:
    xi = x.clone().requires_grad_(True)
    lead_mask = (xi.abs().amax(dim=2) > 1e-8).float()
    logits = model(xi, meta, lead_mask=lead_mask)
    score = logits[:, class_idx]
    model.zero_grad(set_to_none=True)
    score.sum().backward(retain_graph=False)
    grad = xi.grad.detach().abs()[0].cpu().numpy()
    grad = grad / (grad.max(axis=1, keepdims=True) + 1e-8)
    return grad


def _smoothgrad_saliency_for_class(
    model: ECGNetCodes,
    x: torch.Tensor,
    meta: torch.Tensor,
    class_idx: int,
    n_samples: int,
    sigma: float,
) -> np.ndarray:
    n_samples = max(1, int(n_samples))
    sigma = max(0.0, float(sigma))
    base = x.detach()
    lead_std = torch.std(base, dim=2, keepdim=True, unbiased=False).clamp(min=1e-6)
    noise_scale = sigma * lead_std

    accum: Optional[torch.Tensor] = None
    for _ in range(n_samples):
        noise = torch.randn_like(base) * noise_scale
        xi = (base + noise).clone().requires_grad_(True)
        lead_mask = (xi.abs().amax(dim=2) > 1e-8).float()
        logits = model(xi, meta, lead_mask=lead_mask)
        score = logits[:, class_idx]
        model.zero_grad(set_to_none=True)
        score.sum().backward(retain_graph=False)
        grad = xi.grad.detach().abs()[0]
        accum = grad if accum is None else (accum + grad)

    sal = (accum / float(n_samples)).cpu().numpy()
    sal = sal / (sal.max(axis=1, keepdims=True) + 1e-8)
    return sal


def _transformer_attention(
    model: ECGNetCodes,
    x: torch.Tensor,
    meta: torch.Tensor,
) -> Optional[np.ndarray]:
    lead_mask = (x.abs().amax(dim=2) > 1e-8).float()
    with torch.no_grad():
        _, _, attn_w = model(x, meta, return_features=True, lead_mask=lead_mask)
    if attn_w is None:
        return None
    attn = attn_w[0].detach().cpu().numpy().astype(np.float32)
    return _normalize_01(attn)


def load_model(args):
    ckpt_dir = Path(args.ckpt_dir)
    if not ckpt_dir.is_absolute():
        ckpt_dir = PROJECT_ROOT / ckpt_dir
    subset_path = ckpt_dir / "codes_subset.json"
    ckpt_path = ckpt_dir / "best.pt"
    calib_path = ckpt_dir / "calibration.json"

    subset = json.loads(subset_path.read_text(encoding="utf-8"))
    keep_codes = list(subset["keep_codes"])
    n_codes = len(keep_codes)

    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    model = ECGNetCodes(
        n_leads=12,
        n_codes=n_codes,
        meta_dim=11,
        d_model=256,
        n_heads=8,
        n_layers=4,
        dropout=0.1,
        return_attn_for_explain=True,
        use_transformer=True,
    ).to(device)

    ckpt = torch.load(ckpt_path, map_location=device)
    state = ckpt["model_state"] if isinstance(ckpt, dict) and "model_state" in ckpt else ckpt
    model.load_state_dict(state, strict=True)
    model.eval()

    temperature = None
    if calib_path.exists():
        cal = json.loads(calib_path.read_text(encoding="utf-8"))
        temp = np.asarray(cal.get("temperature", []), dtype=np.float32)
        if temp.size == n_codes:
            temperature = temp

    return model, keep_codes, temperature, device


def build_preprocessing_pipeline():
    return ECGPreprocessingPipeline(
        orig_fs=500,
        target_fs=500,
        target_len=5000,
        normalizer_method="zscore",
    )


def load_wfdb_record(record_path: str, pipeline: ECGPreprocessingPipeline):
    rec = wfdb.rdrecord(record_path)
    raw = rec.p_signal.T.astype(np.float32)
    out = pipeline.process(raw)
    sig = _ensure_12xT(out["signal"])
    quality = out.get("quality", {})
    return sig, quality


def _get_saliency_map(
    model: ECGNetCodes,
    x: torch.Tensor,
    meta: torch.Tensor,
    class_idx: int,
    saliency_method: str,
    smoothgrad_samples: int,
    smoothgrad_sigma: float,
) -> np.ndarray:
    if saliency_method == "smoothgrad":
        return _smoothgrad_saliency_for_class(
            model=model,
            x=x,
            meta=meta,
            class_idx=class_idx,
            n_samples=smoothgrad_samples,
            sigma=smoothgrad_sigma,
        )
    return _grad_saliency_for_class(model=model, x=x, meta=meta, class_idx=class_idx)


def get_predictions_and_saliency(
    model: ECGNetCodes,
    signal: np.ndarray,
    quality: dict,
    keep_codes: List[str],
    temperature: Optional[np.ndarray],
    device: torch.device,
    topk: int = 3,
    saliency_method: str = "grad",
    smoothgrad_samples: int = 12,
    smoothgrad_sigma: float = 0.10,
    use_transformer_attention: bool = False,
    top_leads_n: int = 3,
    intervals_per_lead: int = 2,
    interval_win_ms: int = 220,
) -> List[dict]:
    x = torch.from_numpy(signal[None, ...]).to(device)
    meta = _build_meta(quality).to(device)
    lead_mask = (x.abs().amax(dim=2) > 1e-8).float()

    with torch.no_grad():
        logits = model(x, meta, lead_mask=lead_mask).detach().cpu().numpy()[0]
    if temperature is not None:
        logits = logits / np.clip(temperature, 0.5, 5.0)
    probs = _sigmoid(logits)

    transformer_time_full = None
    if use_transformer_attention:
        attn_t = _transformer_attention(model=model, x=x, meta=meta)
        if attn_t is not None:
            transformer_time_full = _normalize_01(_resample_1d(attn_t, target_len=signal.shape[1]))

    k = min(topk, len(keep_codes))
    top_idx = np.argsort(-probs)[:k].tolist()

    results = []
    for i in top_idx:
        code = keep_codes[i]
        prob = float(probs[i])

        lead_sal = _get_saliency_map(
            model=model,
            x=x,
            meta=meta,
            class_idx=i,
            saliency_method=saliency_method,
            smoothgrad_samples=smoothgrad_samples,
            smoothgrad_sigma=smoothgrad_sigma,
        )

        if transformer_time_full is not None:
            eff_sal = lead_sal * transformer_time_full[None, :]
        else:
            eff_sal = lead_sal

        lead_mass = eff_sal.sum(axis=1)
        top_leads_idx = np.argsort(-lead_mass)[:top_leads_n].tolist()
        top_leads = [LEAD_NAMES[j] for j in top_leads_idx]

        highlight_samples = []
        for li in top_leads_idx:
            imp = eff_sal[li]
            ints = top_time_intervals_from_importance(
                imp=imp,
                fs_out=500,
                topk=intervals_per_lead,
                win_ms=interval_win_ms,
            )
            for s, e, _ in ints:
                highlight_samples.append((li, s, e))

        results.append(
            {
                "code_idx": i,
                "code": code,
                "prob": prob,
                "top_leads": top_leads,
                "top_leads_idx": top_leads_idx,
                "highlights": highlight_samples,
                "saliency_method": saliency_method,
                "used_transformer_attention": transformer_time_full is not None,
            }
        )

    return results


def _fill_masked_region(target: np.ndarray, source_lead: np.ndarray, mask_mode: str) -> None:
    if mask_mode == "zero":
        target[...] = 0.0
        return
    if mask_mode == "mean":
        target[...] = float(np.mean(source_lead))
        return
    if mask_mode == "noise":
        std = float(np.std(source_lead))
        std = max(std, 1e-6)
        target[...] = np.random.randn(*target.shape).astype(np.float32) * std
        return
    raise ValueError(f"Unsupported mask_mode: {mask_mode}")


def run_perturbation_test(
    model: ECGNetCodes,
    signal: np.ndarray,
    quality: dict,
    keep_codes: List[str],
    temperature: Optional[np.ndarray],
    device: torch.device,
    topk: int = 3,
    mask_mode: str = "zero",
    mask_scope: str = "segment",
    saliency_method: str = "grad",
    smoothgrad_samples: int = 12,
    smoothgrad_sigma: float = 0.10,
    use_transformer_attention: bool = False,
    top_leads_n: int = 3,
    intervals_per_lead: int = 2,
    interval_win_ms: int = 220,
) -> List[dict]:
    preds = get_predictions_and_saliency(
        model=model,
        signal=signal,
        quality=quality,
        keep_codes=keep_codes,
        temperature=temperature,
        device=device,
        topk=topk,
        saliency_method=saliency_method,
        smoothgrad_samples=smoothgrad_samples,
        smoothgrad_sigma=smoothgrad_sigma,
        use_transformer_attention=use_transformer_attention,
        top_leads_n=top_leads_n,
        intervals_per_lead=intervals_per_lead,
        interval_win_ms=interval_win_ms,
    )

    results = []
    total_points = signal.shape[0] * signal.shape[1]
    for pred in preds:
        code = pred["code"]
        code_idx = pred["code_idx"]
        prob_orig = pred["prob"]
        highlights = pred["highlights"]
        top_leads_idx = pred["top_leads_idx"]

        masked = signal.copy()
        mask_bitmap = np.zeros_like(signal, dtype=bool)

        n_masked_segments = 0
        if mask_scope in ("lead", "hybrid"):
            for li in top_leads_idx:
                _fill_masked_region(masked[li, :], signal[li], mask_mode)
                mask_bitmap[li, :] = True

        if mask_scope in ("segment", "hybrid"):
            for li, s, e in highlights:
                s = max(0, min(int(s), signal.shape[1] - 1))
                e = max(s + 1, min(int(e), signal.shape[1]))
                if mask_scope == "hybrid" and bool(mask_bitmap[li, :].all()):
                    continue
                _fill_masked_region(masked[li, s:e], signal[li], mask_mode)
                mask_bitmap[li, s:e] = True
                n_masked_segments += 1

        x_masked = torch.from_numpy(masked[None, ...]).to(device)
        meta = _build_meta(quality).to(device)
        lead_mask = (x_masked.abs().amax(dim=2) > 1e-8).float()
        with torch.no_grad():
            logits_masked = model(x_masked, meta, lead_mask=lead_mask).detach().cpu().numpy()[0]
        if temperature is not None:
            logits_masked = logits_masked / np.clip(temperature, 0.5, 5.0)
        probs_masked = _sigmoid(logits_masked)
        prob_masked = float(probs_masked[code_idx])

        drop = prob_orig - prob_masked
        drop_pct = drop / max(prob_orig, 1e-8) * 100.0
        masked_fraction_pct = float(mask_bitmap.sum()) / max(float(total_points), 1.0) * 100.0

        results.append(
            {
                "code": code,
                "prob_original": prob_orig,
                "prob_masked": prob_masked,
                "drop_abs": drop,
                "drop_pct": drop_pct,
                "top_leads": pred["top_leads"],
                "n_masked_leads": len(top_leads_idx) if mask_scope in ("lead", "hybrid") else 0,
                "n_masked_segments": n_masked_segments,
                "masked_fraction_pct": masked_fraction_pct,
                "mask_scope": mask_scope,
                "faithful": drop > 0,
            }
        )

    return results


def collect_patient_records(
    ptbxl_csv: Path,
    keep_codes: List[str],
    n_per_diag: int = 30,
    strat_folds: List[int] = None,
):
    import pandas as pd

    df = pd.read_csv(ptbxl_csv)
    if strat_folds:
        df = df[df["strat_fold"].isin(strat_folds)]

    records_by_code: Dict[str, List[dict]] = defaultdict(list)

    for _, row in df.iterrows():
        try:
            scp = ast.literal_eval(row["scp_codes"])
        except Exception:
            continue

        filename_hr = row.get("filename_hr", "")
        if not filename_hr:
            continue
        rec_path = str(PROJECT_ROOT / "data" / "raw" / "ptb-xl" / filename_hr)

        for code_str, likelihood in scp.items():
            if code_str in keep_codes and float(likelihood) >= 80.0:
                records_by_code[code_str].append(
                    {
                        "path": rec_path,
                        "ecg_id": int(row["ecg_id"]),
                        "age": row.get("age", None),
                        "sex": row.get("sex", None),
                    }
                )

    for code in records_by_code:
        recs = records_by_code[code]
        if len(recs) > n_per_diag:
            np.random.shuffle(recs)
            records_by_code[code] = recs[:n_per_diag]

    return dict(records_by_code)


def _apply_recommended_preset(args) -> None:
    if args.preset != "recommended":
        return
    if args.saliency_method == "grad":
        args.saliency_method = "smoothgrad"
    if args.mask_scope == "segment":
        args.mask_scope = "lead"
    args.use_transformer_attention = True
    args.include_reciprocal = True


def _smoke_check(
    model: ECGNetCodes,
    keep_codes: List[str],
    temperature: Optional[np.ndarray],
    device: torch.device,
    pipeline: ECGPreprocessingPipeline,
    records_by_code: Dict[str, List[dict]],
    args,
) -> None:
    first_record = None
    for _, recs in records_by_code.items():
        if recs:
            first_record = recs[0]
            break
    if first_record is None:
        print("  [WARN] Smoke check skipped: no records available")
        return

    sig, quality = load_wfdb_record(first_record["path"], pipeline)
    preds = get_predictions_and_saliency(
        model=model,
        signal=sig,
        quality=quality,
        keep_codes=keep_codes,
        temperature=temperature,
        device=device,
        topk=min(1, args.topk),
        saliency_method=args.saliency_method,
        smoothgrad_samples=args.smoothgrad_samples,
        smoothgrad_sigma=args.smoothgrad_sigma,
        use_transformer_attention=args.use_transformer_attention,
        top_leads_n=args.top_leads,
        intervals_per_lead=args.intervals_per_lead,
        interval_win_ms=args.interval_win_ms,
    )

    if not preds:
        raise RuntimeError("Smoke check failed: no prediction entries returned")
    p0 = preds[0]
    if not np.isfinite(p0["prob"]):
        raise RuntimeError("Smoke check failed: non-finite probability")
    if not p0["top_leads"]:
        raise RuntimeError("Smoke check failed: empty top leads")
    print("  [OK] Smoke check passed")


def main():
    if sys.platform == "win32":
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
            sys.stderr.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    parser = argparse.ArgumentParser(description="Validate XAI explanations for ECGNetCodes")
    parser.add_argument("--ckpt_dir", default="artifacts/ecgnet_codes_tf_topk")
    parser.add_argument("--device", default=None, help="cuda/cpu, default: auto")
    parser.add_argument("--preset", choices=["baseline", "recommended"], default="baseline")

    parser.add_argument("--n_samples", type=int, default=30, help="Records per diagnosis for consistency test")
    parser.add_argument("--n_perturb", type=int, default=50, help="Total records for perturbation test")
    parser.add_argument("--topk", type=int, default=3)

    parser.add_argument("--saliency_method", choices=["grad", "smoothgrad"], default="grad")
    parser.add_argument("--smoothgrad_samples", type=int, default=12)
    parser.add_argument("--smoothgrad_sigma", type=float, default=0.10)
    parser.add_argument("--use_transformer_attention", action="store_true")

    parser.add_argument("--mask_mode", default="zero", choices=["zero", "noise", "mean"])
    parser.add_argument("--mask_scope", default="segment", choices=["segment", "lead", "hybrid"])

    parser.add_argument("--top_leads", type=int, default=3)
    parser.add_argument("--intervals_per_lead", type=int, default=2)
    parser.add_argument("--interval_win_ms", type=int, default=220)

    parser.add_argument("--include_reciprocal", action="store_true")
    parser.add_argument("--skip_smoke_check", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    _apply_recommended_preset(args)

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    print("=" * 70)
    print("  VALIDATION OF EXPLAINABILITY (XAI) - ECGNetCodes")
    print("=" * 70)
    print("\n  Active config:")
    print(f"    preset={args.preset}")
    print(f"    saliency_method={args.saliency_method}")
    print(f"    use_transformer_attention={args.use_transformer_attention}")
    print(f"    mask_mode={args.mask_mode}")
    print(f"    mask_scope={args.mask_scope}")
    print(f"    include_reciprocal={args.include_reciprocal}")

    print("\n[1/5] Loading model...")
    model, keep_codes, temperature, device = load_model(args)
    pipeline = build_preprocessing_pipeline()
    print(f"  Model loaded. Device: {device}")
    print(f"  Codes: {keep_codes}")

    ptbxl_csv = PROJECT_ROOT / "data" / "raw" / "ptb-xl" / "ptbxl_database.csv"
    print(f"\n[2/5] Collecting records from {ptbxl_csv.name}...")
    records_by_code = collect_patient_records(
        ptbxl_csv=ptbxl_csv,
        keep_codes=keep_codes,
        n_per_diag=args.n_samples,
        strat_folds=[9, 10],
    )
    total_recs = sum(len(v) for v in records_by_code.values())
    print(f"  Collected: {total_recs} records for {len(records_by_code)} diagnoses")
    for code in sorted(records_by_code.keys()):
        print(f"    {code}: {len(records_by_code[code])} records")

    if not args.skip_smoke_check:
        print("\n[3/5] Running smoke check...")
        _smoke_check(
            model=model,
            keep_codes=keep_codes,
            temperature=temperature,
            device=device,
            pipeline=pipeline,
            records_by_code=records_by_code,
            args=args,
        )

    print(f"\n{'=' * 70}")
    print(f"  TEST 1: PERTURBATION TEST ({args.mask_mode}/{args.mask_scope})")
    print(f"{'=' * 70}")

    perturb_results = []
    all_recs_flat = []
    for code, recs in records_by_code.items():
        for rec in recs:
            all_recs_flat.append((code, rec))
    np.random.shuffle(all_recs_flat)
    all_recs_flat = all_recs_flat[: args.n_perturb]

    n_ok = 0
    n_fail = 0
    drops_by_code = defaultdict(list)

    for idx, (_, rec) in enumerate(all_recs_flat):
        try:
            sig, quality = load_wfdb_record(rec["path"], pipeline)
        except Exception as exc:
            print(f"  [SKIP] {rec['path']}: {exc}")
            continue

        results = run_perturbation_test(
            model=model,
            signal=sig,
            quality=quality,
            keep_codes=keep_codes,
            temperature=temperature,
            device=device,
            topk=args.topk,
            mask_mode=args.mask_mode,
            mask_scope=args.mask_scope,
            saliency_method=args.saliency_method,
            smoothgrad_samples=args.smoothgrad_samples,
            smoothgrad_sigma=args.smoothgrad_sigma,
            use_transformer_attention=args.use_transformer_attention,
            top_leads_n=args.top_leads,
            intervals_per_lead=args.intervals_per_lead,
            interval_win_ms=args.interval_win_ms,
        )

        for r in results:
            code = r["code"]
            faithful = r["faithful"]
            if faithful:
                n_ok += 1
            else:
                n_fail += 1
            drops_by_code[code].append(r["drop_pct"])
            perturb_results.append(r)

        if (idx + 1) % 10 == 0:
            ratio = n_ok / max(n_ok + n_fail, 1)
            print(f"  [{idx + 1}/{len(all_recs_flat)}] Faithful: {n_ok}/{n_ok + n_fail} ({ratio * 100:.1f}%)")

    print("\n  -- Perturbation test results --")
    total = n_ok + n_fail
    faithful_rate = 0.0
    all_drops = []
    if total > 0:
        faithful_rate = n_ok / total * 100.0
        all_drops = [r["drop_pct"] for r in perturb_results]
        print(f"  Faithful (prob dropped after masking): {n_ok}/{total} ({faithful_rate:.1f}%)")
        print(f"  Mean prob drop:   {np.mean(all_drops):.1f}%")
        print(f"  Median prob drop: {np.median(all_drops):.1f}%")

        print("\n  Per diagnosis:")
        print(f"  {'Code':<10} {'Faithful%':>10} {'MeanDrop%':>10} {'MedDrop%':>10} {'N':>5}")
        print(f"  {'-' * 50}")
        for code in sorted(drops_by_code.keys()):
            drops = drops_by_code[code]
            n_faith = sum(1 for d in drops if d > 0)
            print(
                f"  {code:<10} {n_faith / len(drops) * 100:>9.1f}% "
                f"{np.mean(drops):>9.1f}% {np.median(drops):>9.1f}% {len(drops):>5}"
            )

    print(f"\n{'=' * 70}")
    print("  TEST 2: LEAD CONSISTENCY")
    print(f"{'=' * 70}")

    consistency_results = {}

    for code in sorted(records_by_code.keys()):
        recs = records_by_code[code]
        if len(recs) < 3:
            print(f"\n  {code}: too few records ({len(recs)}), skip")
            continue

        lead_counter = Counter()
        n_processed = 0

        for rec in recs:
            try:
                sig, quality = load_wfdb_record(rec["path"], pipeline)
            except Exception:
                continue

            preds = get_predictions_and_saliency(
                model=model,
                signal=sig,
                quality=quality,
                keep_codes=keep_codes,
                temperature=temperature,
                device=device,
                topk=args.topk,
                saliency_method=args.saliency_method,
                smoothgrad_samples=args.smoothgrad_samples,
                smoothgrad_sigma=args.smoothgrad_sigma,
                use_transformer_attention=args.use_transformer_attention,
                top_leads_n=args.top_leads,
                intervals_per_lead=args.intervals_per_lead,
                interval_win_ms=args.interval_win_ms,
            )

            for pred in preds:
                if pred["code"] == code:
                    for lead in pred["top_leads"]:
                        lead_counter[lead] += 1
                    n_processed += 1
                    break

        if n_processed == 0:
            print(f"\n  {code}: model never predicts this in top-{args.topk}")
            continue

        most_common = lead_counter.most_common(3)
        top_consistent = [lead for lead, _ in most_common]
        top_freqs = [cnt / n_processed * 100.0 for _, cnt in most_common]

        expected = _resolve_expected_leads(code=code, include_reciprocal=args.include_reciprocal)
        if expected:
            overlap = _sort_leads(list(set(top_consistent) & set(expected)))
            match_rate = len(overlap) / min(len(top_consistent), len(expected)) * 100.0
        else:
            overlap = []
            match_rate = -1.0

        consistency_results[code] = {
            "n_samples": n_processed,
            "top_leads": top_consistent,
            "top_freqs_pct": top_freqs,
            "expected": expected,
            "overlap": overlap,
            "match_pct": match_rate,
        }

        print(f"\n  --- {code} ({n_processed} records) ---")
        for lead, cnt in most_common:
            bar = "#" * int(cnt / n_processed * 30)
            print(f"    {lead:<5} {cnt:>3}/{n_processed} ({cnt / n_processed * 100:>5.1f}%) {bar}")

        if expected:
            print(f"    Expected:  {', '.join(expected)}")
            print(f"    Overlap:   {', '.join(overlap) if overlap else 'NONE'} ({match_rate:.0f}%)")
        else:
            print("    (No golden standard defined)")

    print(f"\n{'=' * 70}")
    print("  SUMMARY")
    print(f"{'=' * 70}")

    if total > 0:
        print("\n  Perturbation test:")
        print(f"    Faithfulness rate: {faithful_rate:.1f}%")
        print(f"    Mean drop:         {np.mean(all_drops):.1f}%")
        if faithful_rate > 80:
            print("    [OK] Explanations are predominantly faithful")
        elif faithful_rate > 60:
            print("    [WARN] Explanations are partially faithful")
        else:
            print("    [BAD] Explanations often do not match model decisions")

    if consistency_results:
        matched = [v for v in consistency_results.values() if v["match_pct"] > 0]
        high_match = [v for v in consistency_results.values() if v["match_pct"] >= 50]
        print("\n  Lead consistency:")
        print(f"    Diagnoses matching golden standard: {len(matched)}/{len(consistency_results)}")
        print(f"    Diagnoses with overlap >= 50%:      {len(high_match)}/{len(consistency_results)}")

        print(f"\n  {'Code':<10} {'Model highlights':>25} {'Expected':>25} {'Match':>8}")
        print(f"  {'-' * 70}")
        for code in sorted(consistency_results.keys()):
            cr = consistency_results[code]
            model_leads = ", ".join(cr["top_leads"])
            exp_leads = ", ".join(cr["expected"]) if cr["expected"] else "-"
            mp = f"{cr['match_pct']:.0f}%" if cr["match_pct"] >= 0 else "-"
            print(f"  {code:<10} {model_leads:>25} {exp_leads:>25} {mp:>8}")

    out_dir = PROJECT_ROOT / "artifacts" / "xai_validation"
    out_dir.mkdir(parents=True, exist_ok=True)

    report = {
        "config": {
            "preset": args.preset,
            "saliency_method": args.saliency_method,
            "smoothgrad_samples": args.smoothgrad_samples,
            "smoothgrad_sigma": args.smoothgrad_sigma,
            "use_transformer_attention": args.use_transformer_attention,
            "mask_mode": args.mask_mode,
            "mask_scope": args.mask_scope,
            "include_reciprocal": args.include_reciprocal,
            "topk": args.topk,
            "top_leads": args.top_leads,
            "intervals_per_lead": args.intervals_per_lead,
            "interval_win_ms": args.interval_win_ms,
        },
        "perturbation": {
            "n_total": total,
            "n_faithful": n_ok,
            "faithful_rate_pct": faithful_rate if total > 0 else 0.0,
            "mean_drop_pct": float(np.mean(all_drops)) if all_drops else 0.0,
            "per_code": {
                code: {
                    "mean_drop_pct": float(np.mean(drops)),
                    "median_drop_pct": float(np.median(drops)),
                    "n_faithful": sum(1 for d in drops if d > 0),
                    "n_total": len(drops),
                }
                for code, drops in drops_by_code.items()
            },
        },
        "consistency": consistency_results,
    }
    report_path = out_dir / "xai_validation_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(f"\n  Report saved: {report_path}")


if __name__ == "__main__":
    main()
