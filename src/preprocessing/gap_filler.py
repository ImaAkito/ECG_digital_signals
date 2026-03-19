import numpy as np
from typing import Optional

class ECGGapFiller: #Class for restoring gaps (NaN) and processing flat sections in ECG
    def __init__(self, flat_thr: float = 1e-3, max_gap_ms: float = 80.0, fs: int = 500):
        self.flat_thr = float(flat_thr)
        self.fs = int(fs)
        self.max_gap_samples = int(round(max_gap_ms * 1e-3 * self.fs))

    def _interp_gaps_1d(self, arr: np.ndarray) -> np.ndarray:
        x = arr.copy()
        n = len(x)
        isnan = np.isnan(x)
        if not np.any(isnan):
            return x
        # обрабатываем непрерывные отрезки NaN
        start = None
        for i in range(n):
            if isnan[i] and start is None:
                start = i
            if (not isnan[i] or i == n-1) and start is not None:
                end = i if not isnan[i] else i+1
                length = end - start
                if length <= self.max_gap_samples:
                    left_idx = start-1 if start > 0 else 0
                    right_idx = end if end < n else n-1
                    x[start:end] = np.interp(np.arange(start, end), [left_idx, right_idx], [x[left_idx], x[right_idx]])
                start = None
        return x

    def _flat_to_nan_1d(self, arr: np.ndarray) -> np.ndarray:
        x = arr.copy()
        if np.max(x) - np.min(x) < self.flat_thr:
            x[:] = np.nan
        return x

    def fill_gaps(self, signal: np.ndarray) -> np.ndarray:
        if signal.ndim == 1:
            return self._interp_gaps_1d(signal)
        elif signal.ndim == 2:
            return np.vstack([self._interp_gaps_1d(ch) for ch in signal])
        else:
            raise ValueError('signal must be 1D or 2D array')

    def fix_flatlines(self, signal: np.ndarray) -> np.ndarray:
        if signal.ndim == 1:
            return self._flat_to_nan_1d(signal)
        elif signal.ndim == 2:
            return np.vstack([self._flat_to_nan_1d(ch) for ch in signal])
        else:
            raise ValueError('signal must be 1D or 2D array')