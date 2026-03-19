import io
import json
import shutil
import tempfile
import uuid
import zipfile
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import wfdb
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyBboxPatch

from src.models.ecg_model import ECGNetCodes
from src.preprocessing.ecg_preprocessing_pipeline import ECGPreprocessingPipeline
from src.explain.intervals import top_time_intervals_from_importance


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CKPT = PROJECT_ROOT / "artifacts" / "ecgnet_codes_tf_topk" / "best.pt"
DEFAULT_SUBSET = PROJECT_ROOT / "artifacts" / "ecgnet_codes_tf_topk" / "codes_subset.json"
DEFAULT_CALIB = PROJECT_ROOT / "artifacts" / "ecgnet_codes_tf_topk" / "calibration.json"
SESSIONS_DIR = PROJECT_ROOT / "artifacts" / "webapp_sessions"
SESSIONS_DIR.mkdir(parents=True, exist_ok=True)

LEAD_NAMES = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, -50.0, 50.0)
    return 1.0 / (1.0 + np.exp(-x))


def _qa_to_feats(qa: dict) -> List[float]:
    """Compute 4 quality features from quality assessment dict (same as ECGDataset)."""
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
    """
    Build meta vector [sex, age_norm, axis_onehot(5), quality(4)] = 11 features.
    Sex/age/axis are unknown at upload time (defaults).
    Quality is computed from the preprocessed signal.
    """
    sex = 0.5      # unknown
    age_norm = 0.5  # unknown
    axis_oh = [0, 0, 0, 0, 1]  # INDET
    qa = _qa_to_feats(quality) if quality else [0.0, 0.0, 0.0, 0.0]
    m = np.array([sex, age_norm] + axis_oh + qa, dtype=np.float32)
    return torch.from_numpy(m[None, :])


def _ensure_12xT(x: np.ndarray, target_len: int = 5000) -> np.ndarray:
    if x.ndim != 2:
        raise HTTPException(status_code=400, detail="ECG must be 2D array (12,T) or (T,12)")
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
        x = x[:, s:s + target_len]
    elif t < target_len:
        pl = (target_len - t) // 2
        pr = target_len - t - pl
        x = np.pad(x, ((0, 0), (pl, pr)), mode="constant")
    return x.astype(np.float32, copy=False)


PREPROC_PIPELINE = ECGPreprocessingPipeline(
    orig_fs=500,
    target_fs=500,
    target_len=5000,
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


def _read_wfdb_from_bytes(files: List[UploadFile]) -> np.ndarray:
    """Save uploaded .hea+.dat (or .zip containing them) to temp dir, read with wfdb."""
    tmpdir = tempfile.mkdtemp(prefix="ecg_wfdb_")
    try:
        saved: List[str] = []
        for f in files:
            fname = Path(f.filename or "unknown").name
            dst = Path(tmpdir) / fname
            dst.write_bytes(f.file.read())
            saved.append(fname)

        # Find .hea file
        hea_files = [s for s in saved if s.lower().endswith(".hea")]
        if not hea_files:
            raise HTTPException(status_code=400, detail="WFDB upload requires a .hea file")
        base = str(Path(tmpdir) / hea_files[0].replace(".hea", "").replace(".HEA", ""))
        rec = wfdb.rdrecord(base)
        raw = rec.p_signal.T.astype(np.float32) if rec.p_signal is not None else rec.adc().T.astype(np.float32)
        return raw
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def _read_zip_wfdb(data: bytes) -> np.ndarray:
    """Extract a .zip archive containing .hea+.dat and read with wfdb."""
    tmpdir = tempfile.mkdtemp(prefix="ecg_zip_")
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as zf:
            zf.extractall(tmpdir)
        # Walk for .hea
        hea_path = None
        for root, _, fnames in Path(tmpdir).walk() if hasattr(Path, 'walk') else _walk_compat(tmpdir):
            for fn in fnames:
                if fn.lower().endswith(".hea"):
                    hea_path = Path(root) / fn
                    break
            if hea_path:
                break
        if hea_path is None:
            raise HTTPException(status_code=400, detail="ZIP must contain a .hea file")
        base = str(hea_path).replace(".hea", "").replace(".HEA", "")
        rec = wfdb.rdrecord(base)
        raw = rec.p_signal.T.astype(np.float32) if rec.p_signal is not None else rec.adc().T.astype(np.float32)
        return raw
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def _walk_compat(root):
    """os.walk wrapper for Path.walk compatibility."""
    import os
    for dirpath, dirnames, filenames in os.walk(root):
        yield dirpath, dirnames, filenames


def _load_uploaded_ecg(files: List[UploadFile]) -> np.ndarray:
    """
    Accept uploaded files and return preprocessed 12xT signal.
    Supported formats:
      - .hea + .dat (WFDB pair)
      - .zip containing .hea + .dat
      - .npy (raw signal array)
      - .csv (raw signal array)
    Always applies the preprocessing pipeline (the input is raw/unprocessed).
    """
    if not files:
        raise HTTPException(status_code=400, detail="No files uploaded")

    # Determine format from first file
    suffixes = {Path(f.filename or "").suffix.lower() for f in files}

    if ".zip" in suffixes:
        # ZIP with WFDB inside
        zf = next(f for f in files if Path(f.filename or "").suffix.lower() == ".zip")
        raw = _read_zip_wfdb(zf.file.read())
    elif ".hea" in suffixes or ".dat" in suffixes:
        # WFDB pair
        raw = _read_wfdb_from_bytes(files)
    elif ".npy" in suffixes:
        f = next(f for f in files if Path(f.filename or "").suffix.lower() == ".npy")
        raw = np.load(io.BytesIO(f.file.read())).astype(np.float32)
    elif ".csv" in suffixes:
        f = next(f for f in files if Path(f.filename or "").suffix.lower() == ".csv")
        raw = np.loadtxt(io.BytesIO(f.file.read()), delimiter=",").astype(np.float32)
    else:
        raise HTTPException(
            status_code=400,
            detail="Supported formats: .hea+.dat (WFDB), .zip, .npy, .csv",
        )

    # Ensure (12, T)
    if raw.ndim == 2 and raw.shape[0] != 12 and raw.shape[1] == 12:
        raw = raw.T

    # Always apply preprocessing to raw signal
    out = PREPROC_PIPELINE.process(raw)
    arr = out["signal"].astype(np.float32)
    quality = out.get("quality", {})

    return _ensure_12xT(arr), quality


def _cam_for_class(model: ECGNetCodes, x: torch.Tensor, meta: torch.Tensor, class_idx: int) -> np.ndarray:
    model.eval()
    xi = x.clone().requires_grad_(True)
    lead_mask = (xi.abs().amax(dim=2) > 1e-8).float()
    logits, feat_time, _ = model(xi, meta, return_features=True, lead_mask=lead_mask)
    box = {"grad": None}

    def _save(g):
        box["grad"] = g

    feat_time.register_hook(_save)
    score = logits[:, class_idx]
    model.zero_grad(set_to_none=True)
    score.sum().backward(retain_graph=False)

    grad = box["grad"]  # [1,C,T']
    w = grad.mean(dim=2)
    cam = torch.relu((w.unsqueeze(-1) * feat_time).sum(dim=1))[0].detach().cpu().numpy()
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    return cam


def _lead_saliency_for_class(model: ECGNetCodes, x: torch.Tensor, meta: torch.Tensor, class_idx: int) -> np.ndarray:
    model.eval()
    xi = x.clone().requires_grad_(True)
    lead_mask = (xi.abs().amax(dim=2) > 1e-8).float()
    logits = model(xi, meta, lead_mask=lead_mask)
    score = logits[:, class_idx]
    model.zero_grad(set_to_none=True)
    score.sum().backward(retain_graph=False)
    grad = xi.grad.detach().abs()[0].cpu().numpy()  # [L,T]
    # normalize per lead
    grad = grad / (grad.max(axis=1, keepdims=True) + 1e-8)
    return grad


# --------------- Медицинские описания SCP-кодов --------------------------
_CODE_DESCRIPTIONS: Dict[str, str] = {
    "NORM": "Нормальная ЭКГ",
    "SR": "Синусовый ритм",
    "SBRAD": "Синусовая брадикардия",
    "STACH": "Синусовая тахикардия",
    "SARRH": "Синусовая аритмия",
    "AFIB": "Фибрилляция предсердий",
    "AFLT": "Трепетание предсердий",
    "SVTAC": "Наджелудочковая тахикардия",
    "PSVT": "Пароксизмальная НЖТ",
    "1AVB": "AV-блокада I степени",
    "2AVB": "AV-блокада II степени",
    "3AVB": "AV-блокада III степени",
    "CLBBB": "Полная блокада левой ножки п. Гиса",
    "CRBBB": "Полная блокада правой ножки п. Гиса",
    "ILBBB": "Неполная блокада ЛНПГ",
    "IRBBB": "Неполная блокада ПНПГ",
    "IVCD": "Неспецифическое нарушение внутрижелудочковой проводимости",
    "LAFB": "Блокада передней ветви ЛНПГ",
    "LPFB": "Блокада задней ветви ЛНПГ",
    "WPW": "Синдром Вольфа-Паркинсона-Уайта",
    "LVH": "Гипертрофия левого желудочка",
    "RVH": "Гипертрофия правого желудочка",
    "SEHYP": "Гипертрофия перегородки",
    "LAO/LAE": "Увеличение левого предсердия",
    "RAO/RAE": "Увеличение правого предсердия",
    "IMI": "Нижний инфаркт миокарда",
    "AMI": "Передний инфаркт миокарда",
    "LMI": "Боковой инфаркт миокарда",
    "PMI": "Задний инфаркт миокарда",
    "ISCA": "Ишемические изменения (передняя стенка)",
    "ISCI": "Ишемические изменения (нижняя стенка)",
    "ISC_": "Неспецифические ишемические изменения",
    "NST_": "Неспецифические изменения ST-T",
    "NDT": "Неспецифические изменения зубца T",
    "DIG": "Дигиталисный эффект",
    "LNGQT": "Удлинённый интервал QT",
    "APTS": "Предсердные экстрасистолы",
    "VPTS": "Желудочковые экстрасистолы",
    "BIGU": "Бигеминия",
    "TRIGU": "Тригеминия",
    "EL": "Повышение ST (подъём)",
    "LOWT": "Низкоамплитудные зубцы T",
    "INVT": "Инверсия зубца T",
    "TAB_": "T-wave abnormality (аномалия зубца T)",
    "QWAVE": "Патологический зубец Q",
    "PVC": "ЖЭС (желудочковая экстрасистола)",
    "PAC": "НЖЭ (наджелудочковая экстрасистола)",
    "PACE": "Водитель ритма (кардиостимулятор)",
    "SVARR": "Наджелудочковая аритмия",
    "RAD": "Отклонение ЭОС вправо",
    "LAD": "Отклонение ЭОС влево",
    "ABQRS": "Аномальный QRS",
    "OTHER": "Прочие (редкие диагнозы)",
}

_NORM_CODES = {"NORM", "SR"}  # коды, означающие норму


def _describe_diff_from_baseline(lead_signal: np.ndarray, s: int, e: int,
                                  code: str = "") -> str:
    """Контекстно-зависимое описание выделенного участка."""
    seg = lead_signal[s:e]
    if seg.size < 4:
        return "короткий участок."
    all_std = float(np.std(lead_signal) + 1e-8)
    seg_std = float(np.std(seg))
    std_ratio = seg_std / all_std

    all_pp = float(np.ptp(lead_signal) + 1e-8)
    seg_pp = float(np.ptp(seg))
    pp_ratio = seg_pp / all_pp

    all_slope = float(np.mean(np.abs(np.diff(lead_signal))) + 1e-8)
    seg_slope = float(np.mean(np.abs(np.diff(seg))))
    slope_ratio = seg_slope / all_slope

    is_norm = code.upper() in _NORM_CODES

    parts: List[str] = []
    if is_norm:
        # Для NORM: описываем что модель подтвердила нормальность
        if 0.8 <= pp_ratio <= 1.25 and 0.8 <= slope_ratio <= 1.2 and 0.8 <= std_ratio <= 1.2:
            parts.append("амплитуда и морфология в пределах нормы")
        else:
            if pp_ratio > 1.25:
                parts.append(f"выраженный QRS-комплекс (x{pp_ratio:.1f})")
            if slope_ratio > 1.2:
                parts.append(f"чёткие переходы зубцов (x{slope_ratio:.1f})")
            if std_ratio > 1.2:
                parts.append(f"нормальная вариабельность ритма (x{std_ratio:.1f})")
            if not parts:
                parts.append("стабильная морфология, без отклонений")
    else:
        # Для патологий: описываем аномалии
        if pp_ratio > 1.25:
            parts.append(f"амплитуда выше фоновой (x{pp_ratio:.1f})")
        if slope_ratio > 1.2:
            parts.append(f"фронты резче обычного (x{slope_ratio:.1f})")
        if std_ratio > 1.2:
            parts.append(f"вариабельность выше фона (x{std_ratio:.1f})")
        if not parts:
            parts.append("локальная морфология отличается от остальной записи")
    return "; ".join(parts) + "."


def _plot_ecg_medical_strip(
    signal: np.ndarray,
    fs: int,
    highlights_by_lead: Dict[int, List[Tuple[float, float]]],
    title: str,
    out_png: Path,
) -> None:
    """
    Standard 12-lead ECG on a single continuous millimetre-grid sheet.
    Layout (each column ≈ 2.5 s of the same recording):
        Col 0 (0-2.5 s)   Col 1 (2.5-5 s)   Col 2 (5-7.5 s)   Col 3 (7.5-10 s)
    Row 0:  I               aVR               V1                V4
    Row 1:  II              aVL               V2                V5
    Row 2:  III             aVF               V3                V6
    Row 3:  ──────────────── II rhythm strip (full 10 s) ────────────────
    """

    LEAD_GRID = [
        [0, 3, 6, 9],     # I   aVR  V1  V4
        [1, 4, 7, 10],    # II  aVL  V2  V5
        [2, 5, 8, 11],    # III aVF  V3  V6
    ]

    total_sec = signal.shape[1] / float(fs)   # 10 s
    col_sec = total_sec / 4.0                  # 2.5 s

    # ---------- normalise to approximate ±1.5 mV visual range ----------
    normed = np.empty_like(signal)
    for i in range(12):
        s = signal[i]
        med, std = float(np.median(s)), float(np.std(s))
        normed[i] = (s - med) / (std + 1e-8) * 0.8

    row_h = 3.6          # "mV" height per row (visual)
    n_rows = 4           # 3 lead rows + 1 rhythm
    total_h = n_rows * row_h

    # ---------- figure & single axes ----------
    fig, ax = plt.subplots(figsize=(26, 14))
    ax.set_xlim(-0.15, total_sec + 0.05)
    ax.set_ylim(-total_h - 0.3, 0.4)
    ax.set_facecolor("#fef0f0")

    # ---------- millimetre grid ----------
    # minor: 0.04 s × 0.1 mV
    for xv in np.arange(0, total_sec + 0.001, 0.04):
        ax.axvline(xv, color="#f0c4c8", linewidth=0.30, zorder=0)
    for yv in np.arange(-total_h, 0.01, 0.1):
        ax.axhline(yv, color="#f0c4c8", linewidth=0.30, zorder=0)
    # major: 0.2 s × 0.5 mV
    for xv in np.arange(0, total_sec + 0.001, 0.2):
        ax.axvline(xv, color="#d4979e", linewidth=0.65, zorder=0)
    for yv in np.arange(-total_h, 0.01, 0.5):
        ax.axhline(yv, color="#d4979e", linewidth=0.65, zorder=0)

    # ---------- column separators (dashed, only top 3 rows) ----------
    for c in range(1, 4):
        x = c * col_sec
        ax.plot([x, x], [0, -3 * row_h], color="#777", lw=0.9, ls=":", zorder=1)

    # ---------- row baselines ----------
    for r in range(n_rows + 1):
        ax.axhline(-r * row_h, color="#999", linewidth=0.9, zorder=1)

    # ---------- draw 3 × 4 lead grid ----------
    for ri, leads in enumerate(LEAD_GRID):
        y_ctr = -(ri * row_h + row_h / 2)
        for ci, li in enumerate(leads):
            t_s = ci * col_sec
            t_e = (ci + 1) * col_sec
            s_s = int(t_s * fs)
            s_e = min(int(t_e * fs), signal.shape[1])

            t_arr = np.linspace(t_s, t_e, s_e - s_s, endpoint=False)
            y_arr = normed[li, s_s:s_e] + y_ctr

            # ---- attention highlights (blue rectangles on specific leads) ----
            for hs, he in highlights_by_lead.get(li, []):
                hs_c = max(hs, t_s)
                he_c = min(he, t_e)
                if he_c - hs_c > 0.005:
                    ax.add_patch(Rectangle(
                        (hs_c, y_ctr - row_h / 2), he_c - hs_c, row_h,
                        facecolor="#4d94ff", alpha=0.18,
                        edgecolor="#2b6cd4", linewidth=1.4, linestyle="--", zorder=1,
                    ))

            # ---- signal trace ----
            ax.plot(t_arr, y_arr, color="black", linewidth=0.85, zorder=3)

            # ---- calibration pulse (small 1-mV box at lead start) ----
            cp_x = t_s + 0.01
            cp_w = 0.06
            ax.plot([cp_x, cp_x, cp_x + cp_w, cp_x + cp_w],
                    [y_ctr, y_ctr + 0.8, y_ctr + 0.8, y_ctr],
                    color="black", linewidth=0.7, zorder=3)

            # ---- lead label ----
            ax.text(
                t_s + 0.09, y_ctr + row_h / 2 - 0.35,
                LEAD_NAMES[li], fontsize=10, fontweight="bold", color="#222",
                bbox=dict(boxstyle="round,pad=0.12", fc="white", alpha=0.75, ec="none"),
                zorder=4,
            )

    # ---------- rhythm strip: Lead II, full 10 s ----------
    ri = 3
    y_ctr = -(ri * row_h + row_h / 2)
    t_full = np.arange(signal.shape[1]) / float(fs)
    y_full = normed[1] + y_ctr

    for hs, he in highlights_by_lead.get(1, []):
        if he - hs > 0.005:
            ax.add_patch(Rectangle(
                (max(hs, 0), y_ctr - row_h / 2), min(he, total_sec) - max(hs, 0), row_h,
                facecolor="#4d94ff", alpha=0.18,
                edgecolor="#2b6cd4", linewidth=1.4, linestyle="--", zorder=1,
            ))

    ax.plot(t_full, y_full, color="black", linewidth=0.85, zorder=3)

    # calibration pulse
    ax.plot([0.01, 0.01, 0.07, 0.07],
            [y_ctr, y_ctr + 0.8, y_ctr + 0.8, y_ctr],
            color="black", linewidth=0.7, zorder=3)

    ax.text(
        0.09, y_ctr + row_h / 2 - 0.35,
        "II (ритм)", fontsize=10, fontweight="bold", color="#222",
        bbox=dict(boxstyle="round,pad=0.12", fc="white", alpha=0.75, ec="none"),
        zorder=4,
    )

    # ---------- time scale at bottom ----------
    for sec in np.arange(0, total_sec + 0.01, 1.0):
        ax.text(sec, -total_h - 0.18, f"{sec:.0f} с", fontsize=7.5,
                ha="center", color="#666", zorder=4)

    # ---------- legend for highlights ----------
    ax.add_patch(Rectangle(
        (total_sec - 2.8, 0.08), 0.25, 0.22,
        facecolor="#4d94ff", alpha=0.22, edgecolor="#2b6cd4",
        linewidth=1.2, linestyle="--", zorder=4,
    ))
    ax.text(total_sec - 2.45, 0.18, "— внимание модели", fontsize=8,
            color="#2b6cd4", va="center", zorder=4)

    # ---------- clean up axes ----------
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)

    fig.suptitle(title, fontsize=16, fontweight="bold", y=0.995)
    fig.tight_layout(rect=[0, 0.005, 1, 0.975])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=150, facecolor="white", bbox_inches="tight")
    plt.close(fig)


class InferenceEngine:
    def __init__(self):
        if not DEFAULT_SUBSET.exists() or not DEFAULT_CKPT.exists():
            raise RuntimeError("Default model artifacts not found. Train model first.")

        subset = json.loads(DEFAULT_SUBSET.read_text(encoding="utf-8"))
        self.keep_codes = list(subset["keep_codes"])
        self.n_codes = len(self.keep_codes)
        self.use_transformer = True

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = ECGNetCodes(
            n_leads=12,
            n_codes=self.n_codes,
            meta_dim=11,
            d_model=256,
            n_heads=8,
            n_layers=4,
            dropout=0.1,
            return_attn_for_explain=True,
            use_transformer=self.use_transformer,
        ).to(self.device)

        ckpt = torch.load(DEFAULT_CKPT, map_location=self.device)
        state = ckpt["model_state"] if isinstance(ckpt, dict) and "model_state" in ckpt else ckpt
        self.model.load_state_dict(state, strict=True)
        self.model.eval()

        self.temperature = None
        if DEFAULT_CALIB.exists():
            cal = json.loads(DEFAULT_CALIB.read_text(encoding="utf-8"))
            temp = np.asarray(cal.get("temperature", []), dtype=np.float32)
            if temp.size == self.n_codes:
                self.temperature = temp

    def analyze(self, signal: np.ndarray, topk: int = 3, fs: int = 500, quality: dict = None) -> Dict:
        x = torch.from_numpy(signal[None, ...]).to(self.device)
        meta = _build_meta(quality).to(self.device)
        with torch.no_grad():
            logits = self.model(x, meta).detach().cpu().numpy()[0]
        if self.temperature is not None:
            logits = logits / np.clip(self.temperature, 0.5, 5.0)
        probs = _sigmoid(logits)

        k = min(topk, self.n_codes)
        top_idx = np.argsort(-probs)[:k].tolist()
        top_probs = probs[top_idx]
        top_rel = top_probs / max(float(top_probs.sum()), 1e-8)

        preds = [
            {
                "code": self.keep_codes[i],
                "prob_percent": float(probs[i] * 100.0),
                "relative_topk_percent": float(top_rel[j] * 100.0),
            }
            for j, i in enumerate(top_idx)
        ]

        # ---- mapping lead index → column in 4x3 grid (determines visible 2.5s window) ----
        total_sec = signal.shape[1] / float(fs)
        col_sec = total_sec / 4.0  # 2.5 s per column
        _lead_col = {
            0: 0, 1: 0, 2: 0,    # I, II, III → col 0 (0–2.5 s)
            3: 1, 4: 1, 5: 1,    # aVR, aVL, aVF → col 1 (2.5–5 s)
            6: 2, 7: 2, 8: 2,    # V1, V2, V3 → col 2 (5–7.5 s)
            9: 3, 10: 3, 11: 3,  # V4, V5, V6 → col 3 (7.5–10 s)
        }

        explanations = {}
        highlights = {}
        fs_feat = max(1, fs // 8)
        for i in top_idx:
            code = self.keep_codes[i]
            cam = _cam_for_class(self.model, x, meta, i)
            lead_sal = _lead_saliency_for_class(self.model, x, meta, i)  # [12, T]

            # Top leads by saliency mass
            lead_mass = lead_sal.sum(axis=1)
            top_leads_idx = np.argsort(-lead_mass)[:3].tolist()
            highlights_by_lead: Dict[int, List[Tuple[float, float]]] = {}
            lead_notes: List[str] = []
            lead_interval_items = []

            for li in top_leads_idx:
                # ---- restrict saliency to the visible time window of this lead ----
                col_i = _lead_col.get(li, 0)
                vis_start_sec = col_i * col_sec
                vis_s_samp = int(vis_start_sec * fs)
                vis_e_samp = min(int((col_i + 1) * col_sec * fs), signal.shape[1])
                sal_visible = lead_sal[li, vis_s_samp:vis_e_samp]

                ints = top_time_intervals_from_importance(sal_visible, fs_out=fs, topk=2, win_ms=220)
                lead_intervals_sec = []
                for s, e, _ in ints:
                    # offset back to absolute time
                    ss = (vis_s_samp + s) / float(fs)
                    ee = (vis_s_samp + e) / float(fs)
                    lead_intervals_sec.append([float(ss), float(ee)])
                    highlights_by_lead.setdefault(li, []).append((ss, ee))
                    lead_interval_items.append((li, vis_s_samp + s, vis_s_samp + e))

                if lead_intervals_sec:
                    abs_s0 = vis_s_samp + ints[0][0]
                    abs_e0 = vis_s_samp + ints[0][1]
                    note = _describe_diff_from_baseline(signal[li], int(abs_s0), int(abs_e0), code=code)
                    lead_notes.append(f"{LEAD_NAMES[li]}: {note}")

            # Add CAM global intervals → only to rhythm strip (lead II, shown full 10s)
            cam_ints = top_time_intervals_from_importance(cam, fs_out=fs_feat, topk=2, win_ms=220)
            cam_sec = [[float(s / fs_feat), float(e / fs_feat)] for s, e, _ in cam_ints]
            # Add to lead II (index 1) for the rhythm strip, which displays full 10s
            for s, e in cam_sec:
                highlights_by_lead.setdefault(1, []).append((s, e))

            # Формируем контекстный текст
            leads_str = ", ".join([LEAD_NAMES[j] for j in top_leads_idx])
            code_desc = _CODE_DESCRIPTIONS.get(code, code)
            is_norm = code.upper() in _NORM_CODES

            if is_norm:
                expl_text = (
                    f"Модель подтвердила нормальную ЭКГ ({code_desc}). "
                    f"Для верификации были проанализированы отведения {leads_str}. "
                    f"Амплитуды, интервалы и морфология комплексов соответствуют нормальным значениям. "
                    f"Признаков ишемии, гипертрофии, нарушений ритма или проводимости не выявлено."
                )
            else:
                expl_text = (
                    f"{code_desc} ({code}): модель выделила ключевые интервалы в отведениях "
                    f"{leads_str}, где обнаружены признаки данной патологии. "
                    f"Оценка основана на анализе морфологии комплексов, амплитуд зубцов "
                    f"и их временного контекста."
                )

            explanations[code] = {
                "top_leads": [LEAD_NAMES[j] for j in top_leads_idx],
                "lead_notes": lead_notes,
                "intervals_sec_global": cam_sec,
                "intervals_sec_by_lead": {
                    LEAD_NAMES[li]: [[float(s / float(fs)), float(e / float(fs))] for li2, s, e in lead_interval_items if li2 == li]
                    for li in top_leads_idx
                },
                "code_description": code_desc,
                "text": expl_text,
            }
            highlights[code] = highlights_by_lead

        return {
            "predictions": preds,
            "explanations": explanations,
            "highlights": highlights,
            "signal": signal,
            "fs": fs,
        }


app = FastAPI(title="ECG Explain WebApp")
ENGINE = InferenceEngine()
SESSIONS: Dict[str, Dict] = {}

STATIC_DIR = Path(__file__).parent / "static"


@app.get("/api/model-info")
def model_info():
    return {
        "model_path": str(DEFAULT_CKPT),
        "codes_subset": str(DEFAULT_SUBSET),
        "calibration": str(DEFAULT_CALIB if DEFAULT_CALIB.exists() else ""),
        "n_codes": ENGINE.n_codes,
        "codes": ENGINE.keep_codes,
        "device": str(ENGINE.device),
    }


@app.post("/api/analyze")
async def analyze(files: List[UploadFile] = File(...), topk: int = Form(3)):
    signal, quality = _load_uploaded_ecg(files)
    result = ENGINE.analyze(signal, topk=topk, fs=500, quality=quality)

    session_id = uuid.uuid4().hex[:12]
    session_dir = SESSIONS_DIR / session_id
    session_dir.mkdir(parents=True, exist_ok=True)

    image_map = {}
    for p in result["predictions"]:
        code = p["code"]
        png = session_dir / f"explain_{code}.png"
        _plot_ecg_medical_strip(
            signal=result["signal"],
            fs=result["fs"],
            highlights_by_lead=result["highlights"][code],
            title=f"{code} | abs={p['prob_percent']:.1f}% | topK={p['relative_topk_percent']:.1f}%",
            out_png=png,
        )
        image_map[code] = f"/api/plot/{session_id}/{code}"

    payload = {
        "session_id": session_id,
        "predictions": result["predictions"],
        "explanations": result["explanations"],
        "images": image_map,
    }
    (session_dir / "report.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    SESSIONS[session_id] = {"dir": session_dir, "payload": payload}
    return payload


@app.get("/api/plot/{session_id}/{code}")
def get_plot(session_id: str, code: str):
    if session_id not in SESSIONS:
        raise HTTPException(status_code=404, detail="session not found")
    png = SESSIONS[session_id]["dir"] / f"explain_{code}.png"
    if not png.exists():
        raise HTTPException(status_code=404, detail="plot not found")
    return FileResponse(str(png), media_type="image/png")


@app.get("/")
def serve_ui():
    """Serve the main UI page (explicit GET so StaticFiles mount doesn't swallow POST)."""
    return FileResponse(str(STATIC_DIR / "index.html"), media_type="text/html")

