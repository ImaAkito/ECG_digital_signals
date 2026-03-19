import numpy as np
from scipy.signal import medfilt
from typing import Literal

class ECGSmoother: #Class for smoothing the ECG signal by different methods (moving average, median, Blackman and др.)
    def __init__(self, method: Literal['none', 'mean', 'median', 'blackman'] = 'none', window_size: int = 11):
        self.method = method
        self.window_size = int(window_size)

    def smooth(self, signal: np.ndarray) -> np.ndarray:
        if self.method == 'none' or self.window_size <= 1:
            return signal
        if self.method == 'mean':
            if signal.ndim == 1:
                return np.convolve(signal, np.ones(self.window_size)/self.window_size, mode='same')
            elif signal.ndim == 2:
                return np.vstack([np.convolve(ch, np.ones(self.window_size)/self.window_size, mode='same') for ch in signal])
        elif self.method == 'median':
            if signal.ndim == 1:
                return medfilt(signal, kernel_size=self.window_size)
            elif signal.ndim == 2:
                return np.vstack([medfilt(ch, kernel_size=self.window_size) for ch in signal])
        elif self.method == 'blackman':
            w = np.blackman(self.window_size)
            w /= np.sum(w)
            if signal.ndim == 1:
                return np.convolve(signal, w, mode='same')
            elif signal.ndim == 2:
                return np.vstack([np.convolve(ch, w, mode='same') for ch in signal])
        else:
            raise ValueError(f'Unknown smoothing method: {self.method}')
        return signal