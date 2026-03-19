import numpy as np
from typing import Optional
from scipy import signal as spsig

class ECGSignalFilter: #bandpass filtering of the ECG signal using a Butterworth filter
    def __init__(
        self,
        sample_rate: int,
        low_freq: float = 0.5,
        high_freq: float = 40.0,
        order: int = 4,
        auto_notch: bool = True,
        grid_freq: float = 50.0,
        notch_q: float = 30.0,
        notch_thr_db: float = 8.0
    ):
        self.sample_rate = int(sample_rate)
        self.low_freq = float(low_freq)
        self.high_freq = float(high_freq)
        self.order = int(order)
        self.auto_notch = bool(auto_notch)
        self.grid_freq = float(grid_freq)
        self.notch_q = float(notch_q)
        self.notch_thr_db = float(notch_thr_db)
        self._sos = self._design_bandpass()

    def _design_bandpass(self) -> np.ndarray:
        nyq = 0.5 * self.sample_rate
        low = max(1e-6, self.low_freq / nyq)
        high = min(0.999, self.high_freq / nyq)
        if not (0 < low < high < 1):
            raise ValueError("Неверные частоты фильтра.")
        sos = spsig.butter(self.order, [low, high], btype='band', output='sos')
        return sos

    def _need_notch(self, x: np.ndarray) -> bool:
        if not self.auto_notch:
            return False
        fs = self.sample_rate
        nper = int(min(x.shape[-1], 2048))
        if nper < 32:
            return False
        f, Pxx = spsig.welch(x, fs=fs, nperseg=nper)
        mask = (f >= self.grid_freq - 2.0) & (f <= self.grid_freq + 2.0)
        if not np.any(mask):
            return False
        band_power = float(np.mean(Pxx[mask]))
        bg_mask = (f >= self.grid_freq - 10.0) & (f <= self.grid_freq + 10.0) & (~mask)
        if not np.any(bg_mask):
            return False
        bg_power = float(np.median(Pxx[bg_mask]))
        if bg_power <= 0:
            return False
        gain_db = 10.0 * np.log10(max(band_power, 1e-20) / max(bg_power, 1e-20))
        return gain_db >= self.notch_thr_db

    def _apply_notch(self, x: np.ndarray) -> np.ndarray:
        w0 = self.grid_freq / (0.5 * self.sample_rate)
        b, a = spsig.iirnotch(w0, self.notch_q)
        # преобразуем (b, a) би-квадрата в SOS-форму из одного раздела
        sos = np.array([[b[0], b[1], b[2], 1.0, a[1], a[2]]], dtype=np.float64)
        if x.ndim == 1:
            return spsig.sosfiltfilt(sos, x)
        else:
            return np.vstack([spsig.sosfiltfilt(sos, ch) for ch in x])

    def apply(self, signal: np.ndarray) -> np.ndarray:
        if signal.ndim == 1:
            out = spsig.sosfiltfilt(self._sos, signal)
            if self._need_notch(out):
                out = self._apply_notch(out)
            return out
        elif signal.ndim == 2:
            out = np.vstack([spsig.sosfiltfilt(self._sos, ch) for ch in signal])
            # проверку на нотч делаем по усреднённому сигналу
            check = np.mean(out, axis=0)
            if self._need_notch(check):
                out = np.vstack([self._apply_notch(ch) for ch in out])
            return out
        else:
            raise ValueError("signal must be 1D or 2D array")