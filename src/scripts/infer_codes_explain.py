import os
import json
import argparse
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import numpy as np
import torch
import matplotlib.pyplot as plt
import wfdb

from src.models.ecg_model import ECGNetCodes
from src.preprocessing.ecg_preprocessing_pipeline import ECGPreprocessingPipeline
from src.explain.intervals import top_time_intervals_from_importance


LEAD_NAMES = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, -50.0, 50.0)
    return 1.0 / (1.0 + np.exp(-x))


def _build_preproc_pipeline(args) -> ECGPreprocessingPipeline:
    return ECGPreprocessingPipeline(
        orig_fs=args.orig_fs,
        target_fs=args.target_fs,
        target_len=args.target_len,
        smooth_method=args.smooth_method,
        smooth_window=args.smooth_window,
        normalizer_method=args.normalizer_method,
    )


def _load_signal(args) -> Tuple[np.ndarray, dict]:
    """Load raw signal from WFDB or .npy, apply preprocessing pipeline. Returns (signal, quality)."""
    if args.input_npy:
        x = np.load(args.input_npy).astype(np.float32)
        if x.ndim != 2:
            raise RuntimeError("input_npy must be 2D (12, T) or (T, 12)")
        if x.shape[0] != 12 and x.shape[1] == 12:
            x = x.T
    elif args.wfdb_base:
        rec = wfdb.rdrecord(args.wfdb_base)
        x = rec.p_signal.T.astype(np.float32) if rec.p_signal is not None else rec.adc().T.astype(np.float32)
    else:
        raise RuntimeError("Provide either --input_npy or --wfdb_base")

    # Always preprocess raw signal
    pipe = _build_preproc_pipeline(args)
    out = pipe.process(x)
    return out["signal"].astype(np.float32), out.get("quality", {})


def _ensure_12xT(x: np.ndarray, target_len: int) -> np.ndarray:
    if x.shape[0] > 12:
        x = x[:12]
    elif x.shape[0] < 12:
        pad = np.zeros((12 - x.shape[0], x.shape[1]), dtype=x.dtype)
        x = np.vstack([x, pad])
    t = x.shape[1]
    if t > target_len:
        start = (t - target_len) // 2
        x = x[:, start:start + target_len]
    elif t < target_len:
        pl = (target_len - t) // 2
        pr = target_len - t - pl
        x = np.pad(x, ((0, 0), (pl, pr)), mode="constant")
    return x


def _qa_to_feats(qa: dict) -> List[float]:
    """Compute 4 quality features from quality assessment dict."""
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
    """Build meta vector [sex, age_norm, axis_onehot(5), quality(4)] = 11 features."""
    sex = 0.5
    age_norm = 0.5
    axis_oh = [0, 0, 0, 0, 1]
    qa = _qa_to_feats(quality) if quality else [0.0, 0.0, 0.0, 0.0]
    m = np.array([sex, age_norm] + axis_oh + qa, dtype=np.float32)
    return torch.from_numpy(m[None, :])


def _cam_for_class(model: ECGNetCodes, x: torch.Tensor, meta: torch.Tensor, class_idx: int) -> np.ndarray:
    model.eval()
    xi = x.clone().requires_grad_(True)
    lead_mask = (xi.abs().amax(dim=2) > 1e-8).float()

    logits, feat_time, _ = model(xi, meta, return_features=True, lead_mask=lead_mask)
    holder = {"grad": None}

    def _save_grad(g):
        holder["grad"] = g

    feat_time.register_hook(_save_grad)
    score = logits[:, class_idx]
    model.zero_grad(set_to_none=True)
    score.sum().backward(retain_graph=False)

    grad = holder["grad"]  # [B, C, T']
    w = grad.mean(dim=2)
    cam = torch.relu((w.unsqueeze(-1) * feat_time).sum(dim=1))  # [B, T']
    cam = cam[0].detach().cpu().numpy()
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    return cam


def _lead_contrib_for_class_interval(
    model: ECGNetCodes,
    x: torch.Tensor,
    meta: torch.Tensor,
    class_idx: int,
    t_lo: int,
    t_hi: int,
) -> List[Tuple[str, float]]:
    model.eval()
    xi = x.clone().requires_grad_(True)
    lead_mask = (xi.abs().amax(dim=2) > 1e-8).float()
    logits = model(xi, meta, lead_mask=lead_mask)
    score = logits[:, class_idx]
    model.zero_grad(set_to_none=True)
    score.sum().backward(retain_graph=False)
    grad = xi.grad.detach().abs()  # [1, L, T]
    sal = grad[:, :, t_lo:t_hi].mean(dim=2).squeeze(0).cpu().numpy()
    pairs = list(zip(LEAD_NAMES, sal.tolist()))
    pairs.sort(key=lambda z: -z[1])
    return pairs


def _plot_leads_with_intervals(signal: np.ndarray, fs: int, intervals_sec: List[Tuple[float, float]], title: str, out_png: str) -> None:
    t = np.arange(signal.shape[1]) / float(fs)
    fig, axes = plt.subplots(12, 1, figsize=(14, 12), sharex=True)
    for i, ax in enumerate(axes):
        y = signal[i]
        # robust normalize for visual consistency only
        y = (y - np.median(y)) / (np.std(y) + 1e-8)
        ax.plot(t, y, lw=0.8)
        for s, e in intervals_sec:
            ax.axvspan(s, e, alpha=0.2)
        ax.set_ylabel(LEAD_NAMES[i], rotation=0, labelpad=20)
        ax.grid(alpha=0.2)
    axes[-1].set_xlabel("Time (s)")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out_png, dpi=140)
    plt.close(fig)


def _write_html(out_dir: Path, report: Dict, image_map: Dict[str, str]) -> None:
    preds = report["predictions"]
    expl = report["explanations"]
    payload = {"predictions": preds, "explanations": expl, "image_map": image_map}
    html = f"""<!doctype html>
<html lang="ru">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>ECG Explain Report</title>
  <style>
    body {{ font-family: Arial, sans-serif; margin: 20px; }}
    .row {{ display: flex; gap: 20px; align-items: flex-start; }}
    .panel {{ border: 1px solid #ddd; border-radius: 8px; padding: 12px; }}
    .left {{ width: 360px; }}
    .right {{ flex: 1; }}
    .pred {{ cursor: pointer; padding: 6px 8px; border-radius: 6px; }}
    .pred:hover {{ background: #f3f5f7; }}
    .active {{ background: #eaf2ff; }}
    img {{ max-width: 100%; border: 1px solid #ddd; border-radius: 6px; }}
    .muted {{ color: #666; }}
  </style>
</head>
<body>
  <h2>Расшифровка ЭКГ: top-K диагнозов</h2>
  <div class="row">
    <div class="panel left">
      <h3>Диагнозы</h3>
      <div id="pred-list"></div>
    </div>
    <div class="panel right">
      <h3 id="title"></h3>
      <p id="prob" class="muted"></p>
      <p id="text"></p>
      <p><b>Топ-отведения:</b> <span id="leads"></span></p>
      <p><b>Интервалы (с):</b> <span id="intervals"></span></p>
      <img id="plot" alt="ECG explanation plot" />
    </div>
  </div>
<script>
const data = {json.dumps(payload, ensure_ascii=False)};
const listEl = document.getElementById('pred-list');
const titleEl = document.getElementById('title');
const probEl = document.getElementById('prob');
const textEl = document.getElementById('text');
const leadsEl = document.getElementById('leads');
const intervalsEl = document.getElementById('intervals');
const plotEl = document.getElementById('plot');

function renderSelected(code) {{
  const p = data.predictions.find(x => x.code === code);
  const e = data.explanations[code];
  titleEl.textContent = code;
  probEl.textContent = `Вероятность: ${{p.prob_percent.toFixed(1)}}% | Относительно top-K: ${{p.relative_topk_percent.toFixed(1)}}%`;
  textEl.textContent = e.text;
  leadsEl.textContent = e.top_leads.join(', ');
  intervalsEl.textContent = e.intervals_sec.map(v => `${{v[0].toFixed(2)}}–${{v[1].toFixed(2)}}`).join(', ');
  plotEl.src = data.image_map[code];
  for (const el of document.querySelectorAll('.pred')) {{
    el.classList.toggle('active', el.dataset.code === code);
  }}
}}

for (const p of data.predictions) {{
  const el = document.createElement('div');
  el.className = 'pred';
  el.dataset.code = p.code;
  el.textContent = `${{p.code}} — ${{p.prob_percent.toFixed(1)}}% (top-K: ${{p.relative_topk_percent.toFixed(1)}}%)`;
  el.onclick = () => renderSelected(p.code);
  listEl.appendChild(el);
}}

if (data.predictions.length > 0) {{
  renderSelected(data.predictions[0].code);
}}
</script>
</body>
</html>"""
    (out_dir / "report.html").write_text(html, encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description="Inference + explainability report for ECGNetCodes.")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--codes_subset_json", required=True, help="artifacts/.../codes_subset.json with keep_codes")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--topk", type=int, default=3)
    ap.add_argument("--calibration_json", default=None, help="optional per-class temperature calibration json")
    ap.add_argument("--target_fs", type=int, default=500)
    ap.add_argument("--target_len", type=int, default=5000)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--use_transformer", action="store_true")
    ap.add_argument("--orig_fs", type=int, default=500)
    ap.add_argument("--smooth_method", default="none")
    ap.add_argument("--smooth_window", type=int, default=11)
    ap.add_argument("--normalizer_method", default="zscore")
    ap.add_argument("--input_npy", default=None)
    ap.add_argument("--wfdb_base", default=None)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    subset = json.loads(Path(args.codes_subset_json).read_text(encoding="utf-8"))
    keep_codes = list(subset["keep_codes"])
    n_codes = len(keep_codes)

    model = ECGNetCodes(
        n_leads=12,
        n_codes=n_codes,
        meta_dim=11,
        d_model=256,
        n_heads=8,
        n_layers=4,
        dropout=0.1,
        return_attn_for_explain=True,
        use_transformer=args.use_transformer,
    )
    ckpt = torch.load(args.ckpt, map_location=args.device)
    state = ckpt["model_state"] if isinstance(ckpt, dict) and "model_state" in ckpt else ckpt
    model.load_state_dict(state, strict=True)
    model.to(args.device)
    model.eval()

    sig, quality = _load_signal(args)
    sig = _ensure_12xT(sig, args.target_len)
    x = torch.from_numpy(sig[None, ...]).to(args.device)
    meta = _build_meta(quality).to(args.device)

    with torch.no_grad():
        logits = model(x, meta).detach().cpu().numpy()[0]
    proba = _sigmoid(logits)
    if args.calibration_json:
        cal = json.loads(Path(args.calibration_json).read_text(encoding="utf-8"))
        temp = np.asarray(cal.get("temperature", []), dtype=np.float32)
        if temp.size != logits.shape[0]:
            raise RuntimeError(
                f"Calibration size mismatch: got {temp.size}, expected {logits.shape[0]}"
            )
        logits = logits / np.clip(temp, 0.5, 5.0)
        proba = _sigmoid(logits)
    k = min(args.topk, n_codes)
    topk_idx = np.argsort(-proba)[:k].tolist()

    topk_probs = np.array([proba[i] for i in topk_idx], dtype=np.float32)
    topk_rel = topk_probs / max(float(topk_probs.sum()), 1e-8)
    predictions = [
        {
            "code": keep_codes[i],
            "prob_percent": float(proba[i] * 100.0),
            "relative_topk_percent": float(topk_rel[j] * 100.0),
        }
        for j, i in enumerate(topk_idx)
    ]
    explanations: Dict[str, Dict] = {}
    image_map: Dict[str, str] = {}

    # feature time is downsampled by ~8 in current backbone
    fs_feat = max(1, args.target_fs // 8)
    for i in topk_idx:
        code = keep_codes[i]
        cam = _cam_for_class(model, x, meta, class_idx=i)
        ints = top_time_intervals_from_importance(cam, fs_out=fs_feat, topk=3, win_ms=220)
        intervals_sec = [(s / float(fs_feat), e / float(fs_feat)) for s, e, _ in ints]

        lead_scores = np.zeros((12,), dtype=np.float32)
        for s, e, _ in ints:
            t_lo = int(round(s / float(fs_feat) * args.target_fs))
            t_hi = int(round(e / float(fs_feat) * args.target_fs))
            t_lo = max(0, min(t_lo, args.target_len - 1))
            t_hi = max(t_lo + 1, min(t_hi, args.target_len))
            pairs = _lead_contrib_for_class_interval(model, x, meta, i, t_lo=t_lo, t_hi=t_hi)
            for ln, sc in pairs:
                lead_scores[LEAD_NAMES.index(ln)] += float(sc)
        top_leads_idx = np.argsort(-lead_scores)[:3].tolist()
        top_leads = [LEAD_NAMES[j] for j in top_leads_idx]

        text = (
            f"Диагноз {code} получил высокий балл, потому что модель выделила ключевые интервалы "
            f"и паттерны формы/амплитуды в отведениях {', '.join(top_leads)}."
        )
        explanations[code] = {
            "intervals_sec": intervals_sec,
            "top_leads": top_leads,
            "text": text,
        }

        png_name = f"explain_{code}.png"
        _plot_leads_with_intervals(
            signal=sig,
            fs=args.target_fs,
            intervals_sec=intervals_sec,
            title=f"{code} ({proba[i]*100.0:.1f}%)",
            out_png=str(out_dir / png_name),
        )
        image_map[code] = png_name

    report = {"predictions": predictions, "explanations": explanations}
    (out_dir / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    _write_html(out_dir, report, image_map)
    print(f"Saved report: {out_dir / 'report.json'}")
    print(f"Saved view:   {out_dir / 'report.html'}")


if __name__ == "__main__":
    main()
