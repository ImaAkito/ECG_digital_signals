import numpy as np
from typing import Dict, Any
from scipy.signal import butter, filtfilt, welch

class ECGQualityAssessor: #Class for assessing the quality of the ECG signal (flatline, outliers, NaN, noise)       
    def __init__(self, flatline_thr: float = 1e-3, nan_thr: float = 0.01, outlier_thr: float = 5.0, fs: int = 500):
        self.flatline_thr = float(flatline_thr)
        self.nan_thr = float(nan_thr)
        self.outlier_thr = float(outlier_thr)
        self.fs = int(fs)
        wn = 0.7 / (0.5 * self.fs)
        self._b_lp, self._a_lp = butter(2, wn, btype='low')

    def _assess_1d(self, arr: np.ndarray) -> Dict[str, Any]:
        x = np.asarray(arr)
        n = len(x)
        n_nan = int(np.sum(np.isnan(x)))
        nan_ratio = n_nan / max(n, 1)
        is_nan = nan_ratio > self.nan_thr
        valid = x[~np.isnan(x)]
        is_flat = (len(valid) > 0) and (np.max(valid) - np.min(valid) < self.flatline_thr)
        if len(valid) > 0:
            med = np.median(valid)
            mad = np.median(np.abs(valid - med)) + 1e-8
            n_outliers = int(np.sum(np.abs(valid - med) > self.outlier_thr * 1.4826 * mad))
        else:
            n_outliers = 0
        if len(valid) > 0:
            lf = filtfilt(self._b_lp, self._a_lp, np.nan_to_num(x, nan=0.0))
            drift_rms = float(np.sqrt(np.mean(lf**2)))
        else:
            drift_rms = float('nan')
        if len(valid) > 16:
            f, Pxx = welch(np.nan_to_num(x, nan=0.0), fs=self.fs, nperseg=min(len(valid), 2048))
            qrs_mask = (f >= 5.0) & (f <= 15.0)
            band_mask = (f >= 0.5) & (f <= 40.0)
            P_qrs = np.mean(Pxx[qrs_mask]) if np.any(qrs_mask) else 1e-12
            P_tot = np.mean(Pxx[band_mask]) if np.any(band_mask) else 1e-12
            noise = max(P_tot - P_qrs, 1e-12)
            snr_db = 10.0 * np.log10(P_qrs / noise)
            grid_mask = (f >= 49.0) & (f <= 51.0)
            bg_mask = (f >= 40.0) & (f <= 60.0) & (~grid_mask)
            grid_pow = np.mean(Pxx[grid_mask]) if np.any(grid_mask) else 0.0
            bg_pow = np.median(Pxx[bg_mask]) if np.any(bg_mask) else 1e-12
            grid_db = 10.0 * np.log10(max(grid_pow, 1e-20) / max(bg_pow, 1e-20))
        else:
            snr_db = float('nan')
            grid_db = float('nan')
        return {
            'nan_ratio': float(nan_ratio),
            'is_nan': bool(is_nan),
            'is_flat': bool(is_flat),
            'n_outliers': int(n_outliers),
            'drift_rms': float(drift_rms),
            'snr_db': float(snr_db),
            'power_50hz_db': float(grid_db),
        }

    def assess(self, signal: np.ndarray) -> Dict[str, Any]:
        if signal.ndim == 1:
            return self._assess_1d(signal)
        elif signal.ndim == 2:
            result = {}
            for i in range(signal.shape[0]):
                result[f'lead_{i+1}'] = self._assess_1d(signal[i])
            return result
        else:
            raise ValueError('signal must be 1D or 2D array')