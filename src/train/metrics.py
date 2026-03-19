# === src/train/metrics.py ===
from __future__ import annotations
import numpy as np

# Пытаемся использовать sklearn для AUROC/AP, при отсутствии — будет безопасный фолбэк на numpy
try:
    from sklearn.metrics import roc_auc_score, average_precision_score
    _HAS_SK = True
except Exception:
    _HAS_SK = False


def _to_numpy(x) -> np.ndarray:
    if isinstance(x, np.ndarray):
        return x
    try:
        import torch
        if isinstance(x, torch.Tensor):
            return x.detach().cpu().numpy()
    except Exception:
        pass
    return np.asarray(x)


def _sigmoid(z: np.ndarray) -> np.ndarray:
    z = np.clip(z, -50, 50)  # защита от переполнения
    return 1.0 / (1.0 + np.exp(-z))


def bin_accuracy(y_true, y_pred_score, threshold: float = 0.5) -> float:
    """
    Точность бинарной задачи (NORM vs ABN).
    y_true: (N,) в {0,1}
    y_pred_score: (N,) вероятности/логиты/скор
    """
    yt = _to_numpy(y_true).astype(np.float32).reshape(-1)
    yp = _to_numpy(y_pred_score).astype(np.float32).reshape(-1)

    # если пришли логиты — мягко приведём к вероятностям
    if ((yp < 0).any() and (yp > 1).any()) or (yp.max() > 1.0):
        yp = _sigmoid(yp)

    yhat = (yp >= float(threshold)).astype(np.float32)
    if yt.size == 0:
        return 0.0
    return float((yhat == yt).mean())


def _f1_counts(y_true_bin: np.ndarray, y_pred_bin: np.ndarray):
    tp = float(np.logical_and(y_true_bin == 1.0, y_pred_bin == 1.0).sum())
    fp = float(np.logical_and(y_true_bin == 0.0, y_pred_bin == 1.0).sum())
    fn = float(np.logical_and(y_true_bin == 1.0, y_pred_bin == 0.0).sum())
    return tp, fp, fn


def macro_f1(y_true, y_pred_score, threshold: float = 0.5) -> float:
    """
    Macro-F1 для мульти-лейбла (усреднение по классам).
    Игнорируем классы без положительных истинных примеров (иначе F1 неинформативен).
    """
    Yt = _to_numpy(y_true).astype(np.float32)
    Yp = _to_numpy(y_pred_score).astype(np.float32)

    # вероятности
    if Yp.max() > 1.0 or Yp.min() < 0.0:
        Yp = _sigmoid(Yp)

    if Yt.ndim == 1:
        Yt = Yt[:, None]
        Yp = Yp[:, None]

    n_classes = Yt.shape[1]
    f1_list = []

    for j in range(n_classes):
        yt = Yt[:, j]
        yp = (Yp[:, j] >= float(threshold)).astype(np.float32)
        if yt.sum() == 0.0:  # нет положительных — пропускаем
            continue
        tp, fp, fn = _f1_counts(yt, yp)
        denom = 2.0 * tp + fp + fn
        f1 = 0.0 if denom == 0.0 else (2.0 * tp) / denom
        f1_list.append(f1)

    if len(f1_list) == 0:
        return 0.0
    return float(np.mean(f1_list))


def micro_f1(y_true, y_pred_score, threshold: float = 0.5) -> float:
    """
    Micro-F1 для мульти-лейбла (агрегация TP/FP/FN по всем классам).
    """
    Yt = _to_numpy(y_true).astype(np.float32)
    Yp = _to_numpy(y_pred_score).astype(np.float32)

    if Yp.max() > 1.0 or Yp.min() < 0.0:
        Yp = _sigmoid(Yp)

    if Yt.ndim == 1:
        Yt = Yt[:, None]
        Yp = Yp[:, None]

    Yhat = (Yp >= float(threshold)).astype(np.float32)
    tp = float(np.logical_and(Yt == 1.0, Yhat == 1.0).sum())
    fp = float(np.logical_and(Yt == 0.0, Yhat == 1.0).sum())
    fn = float(np.logical_and(Yt == 1.0, Yhat == 0.0).sum())
    denom = 2.0 * tp + fp + fn
    return 0.0 if denom == 0.0 else float((2.0 * tp) / denom)


def topk_indices_by_freq(Y_true, k: int) -> np.ndarray:
    """
    Возвращает индексы k самых частых классов (по числу позитивов).
    """
    Y = _to_numpy(Y_true).astype(np.float32)
    if Y.ndim == 1:
        Y = Y[:, None]
    pos = Y.sum(axis=0)  # (C,)
    idx = np.argsort(-pos)  # по убыванию
    k = int(max(0, min(int(k), idx.size)))
    return idx[:k]


def auroc_macro(y_true, y_pred_score) -> float:
    """
    Macro-AUROC по классам; классы с константной разметкой (все 0 или все 1) игнорируются.
    """
    Yt = _to_numpy(y_true).astype(np.float32)
    Yp = _to_numpy(y_pred_score).astype(np.float32)

    if Yp.max() > 1.0 or Yp.min() < 0.0:
        Yp = _sigmoid(Yp)

    if Yt.ndim == 1:
        Yt = Yt[:, None]
        Yp = Yp[:, None]

    vals = []
    if _HAS_SK:
        from sklearn.metrics import roc_auc_score
        for j in range(Yt.shape[1]):
            yt = Yt[:, j]
            yp = Yp[:, j]
            if yt.min() == yt.max():  # константная разметка
                continue
            try:
                vals.append(float(roc_auc_score(yt, yp)))
            except Exception:
                pass
    else:
        # простой trapezoid фолбэк через сортировку по score
        for j in range(Yt.shape[1]):
            yt = Yt[:, j]
            yp = Yp[:, j]
            if yt.min() == yt.max():
                continue
            order = np.argsort(-yp)
            yt_sorted = yt[order]
            tp = np.cumsum(yt_sorted == 1)
            fp = np.cumsum(yt_sorted == 0)
            tp = tp.astype(np.float64); fp = fp.astype(np.float64)
            tpr = tp / max(1.0, yt.sum())
            fpr = fp / max(1.0, (yt == 0).sum())
            # площадь под кривой
            area = np.trapz(tpr, fpr)
            vals.append(float(area))

    if len(vals) == 0:
        return 0.0
    return float(np.mean(vals))


def average_precision_macro(y_true, y_pred_score) -> float:
    """
    Macro-AP (Average Precision) по классам; игнорируем константные классы.
    """
    Yt = _to_numpy(y_true).astype(np.float32)
    Yp = _to_numpy(y_pred_score).astype(np.float32)

    if Yp.max() > 1.0 or Yp.min() < 0.0:
        Yp = _sigmoid(Yp)

    if Yt.ndim == 1:
        Yt = Yt[:, None]
        Yp = Yp[:, None]

    vals = []
    if _HAS_SK:
        for j in range(Yt.shape[1]):
            yt = Yt[:, j]
            yp = Yp[:, j]
            if yt.min() == yt.max():
                continue
            try:
                vals.append(float(average_precision_score(yt, yp)))
            except Exception:
                pass
    else:
        # Простой фолбэк AP через дискретизацию порогов
        for j in range(Yt.shape[1]):
            yt = Yt[:, j]
            yp = Yp[:, j]
            if yt.min() == yt.max():
                continue
            # сортируем по score
            order = np.argsort(-yp)
            yt_sorted = yt[order]
            tp = np.cumsum(yt_sorted == 1).astype(np.float64)
            fp = np.cumsum(yt_sorted == 0).astype(np.float64)
            precision = tp / np.maximum(1.0, tp + fp)
            recall = tp / max(1.0, yt.sum())
            # AP как площадь под PR кривой (трапеции)
            ap = 0.0
            for i in range(1, recall.size):
                ap += (recall[i] - recall[i - 1]) * precision[i]
            vals.append(float(ap))

    if len(vals) == 0:
        return 0.0
    return float(np.mean(vals))


def f1_with_thresholds(y_true, y_pred_score, thresholds, average: str = "micro") -> float:
    """
    F1 при *персональных* порогах для каждого класса.
    thresholds:
        - float (один и тот же порог для всех классов), или
        - массив длины C (per-class).
    average: "micro" | "macro"
    """
    Yt = _to_numpy(y_true).astype(np.float32)
    Yp = _to_numpy(y_pred_score).astype(np.float32)

    if Yp.max() > 1.0 or Yp.min() < 0.0:
        Yp = _sigmoid(Yp)

    if Yt.ndim == 1:
        Yt = Yt[:, None]
        Yp = Yp[:, None]

    C = Yt.shape[1]
    thr = np.asarray(thresholds, dtype=np.float32)
    if thr.size == 1:
        thr = np.full((C,), float(thr.reshape(())), dtype=np.float32)
    assert thr.shape[0] == C, f"thresholds len={thr.shape[0]} != n_classes={C}"

    Yhat = (Yp >= thr[None, :]).astype(np.float32)

    if average == "micro":
        tp = float(np.logical_and(Yt == 1.0, Yhat == 1.0).sum())
        fp = float(np.logical_and(Yt == 0.0, Yhat == 1.0).sum())
        fn = float(np.logical_and(Yt == 1.0, Yhat == 0.0).sum())
        denom = 2.0 * tp + fp + fn
        return 0.0 if denom == 0.0 else float((2.0 * tp) / denom)

    elif average == "macro":
        f1_list = []
        for j in range(C):
            yt = Yt[:, j]; yj = Yhat[:, j]
            if yt.sum() == 0.0:   # нет позитивов — пропускаем класс
                continue
            tp, fp, fn = _f1_counts(yt, yj)
            denom = 2.0 * tp + fp + fn
            f1 = 0.0 if denom == 0.0 else (2.0 * tp) / denom
            f1_list.append(f1)
        return 0.0 if len(f1_list) == 0 else float(np.mean(f1_list))

    else:
        raise ValueError(f"Unsupported average='{average}' (use 'micro' or 'macro').")
