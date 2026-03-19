from __future__ import annotations
import numpy as np
from typing import List, Tuple

def top_time_intervals_from_importance(
    imp: np.ndarray,
    fs_out: int,
    topk: int = 3,
    win_ms: int = 200
) -> List[Tuple[int, int, float]]:
    """
    imp: 1D массив важности длины T' (0..1) после CAM/attention.
    fs_out: частота дискретизации признакового времени (≈ target_fs / 16).
    topk: количество непересекающихся окон.
    win_ms: длина окна в миллисекундах.
    Возвращает список (start_idx, end_idx, mean_importance) в индексах шкалы T'.
    """
    imp = np.asarray(imp, dtype=float)
    if imp.ndim != 1:
        raise ValueError("imp must be 1D array")
    T = imp.shape[0]
    if T == 0:
        return []

    win = max(1, int(round(win_ms * 1e-3 * fs_out)))
    if win >= T:
        return [(0, T, float(np.mean(imp)))]

    # скользящая средняя важности по окну
    csum = np.cumsum(np.insert(imp, 0, 0.0))
    scores = []
    for s in range(0, T - win + 1):
        e = s + win
        mean_score = float((csum[e] - csum[s]) / win)
        scores.append((s, e, mean_score))

    # сортируем по убыванию и берём непересекающиеся окна (NMS)
    scores.sort(key=lambda x: -x[2])
    result: List[Tuple[int, int, float]] = []
    for s, e, sc in scores:
        if all(e <= S or s >= E for S, E, _ in result):
            result.append((s, e, sc))
            if len(result) >= topk:
                break
    return result
