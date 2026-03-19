import numpy as np
from scipy.signal import medfilt, butter, filtfilt
from typing import Optional

class BaselineDriftRemover: #Removing baseline drift from ECGs using median filters
    def __init__(self, fs: int, short_win: float = 0.2, long_win: float = 0.6,
                 lf_cut: float = 0.7, drift_rms_thr: float = 0.15, lf_ratio_thr: float = 0.12):
        self.fs = int(fs)
        self.short_win = float(short_win)
        self.long_win = float(long_win)
        self.lf_cut = float(lf_cut)
        self.drift_rms_thr = float(drift_rms_thr)
        self.lf_ratio_thr = float(lf_ratio_thr)
        wn = self.lf_cut / (0.5 * self.fs)
        self._b_lp, self._a_lp = butter(2, wn, btype='low')

    def _estimate_drift(self, x: np.ndarray) -> tuple[float, float]:
        lf = filtfilt(self._b_lp, self._a_lp, x)
        drift_rms = float(np.sqrt(np.mean(lf**2)))
        total = np.sqrt(np.mean(x**2)) + 1e-12
        lf_ratio = float(min(drift_rms / total, 1.0))
        return drift_rms, lf_ratio

    def _remove_baseline_1d(self, arr: np.ndarray) -> np.ndarray:
        win1 = int(max(3, round(self.short_win * self.fs)))
        win2 = int(max(3, round(self.long_win * self.fs)))
        if win1 % 2 == 0:
            win1 += 1
        if win2 % 2 == 0:
            win2 += 1
        baseline = medfilt(arr, win1)
        baseline = medfilt(baseline, win2)
        return arr - baseline

    def remove(self, signal: np.ndarray) -> np.ndarray:
        if signal.ndim == 1:
            drift_rms, lf_ratio = self._estimate_drift(signal)
            if (drift_rms >= self.drift_rms_thr) or (lf_ratio >= self.lf_ratio_thr):
                return self._remove_baseline_1d(signal)
            else:
                return signal.copy()
        elif signal.ndim == 2:
            out = []
            for ch in signal:
                drift_rms, lf_ratio = self._estimate_drift(ch)
                out.append(self._remove_baseline_1d(ch) if (drift_rms >= self.drift_rms_thr) or (lf_ratio >= self.lf_ratio_thr) else ch.copy())
            return np.vstack(out)
        else:
            raise ValueError('signal must be 1D or 2D array')


def loess_baseline_correction(signal: np.ndarray, frac: float = 0.02) -> np.ndarray: #Removing baseline drift using LOESS regression (smooth approximation)
    if signal.ndim == 1:
        baseline = lowess(signal, np.arange(len(signal)), frac=frac, return_sorted=False)
        return signal - baseline
    elif signal.ndim == 2:
        result = np.zeros_like(signal)
        for i in range(signal.shape[0]):
            baseline = lowess(signal[i], np.arange(signal.shape[1]), frac=frac, return_sorted=False)
            result[i] = signal[i] - baseline
        return result
    else:
        raise ValueError("signal must be 1D or 2D array") 