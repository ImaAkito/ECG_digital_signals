import numpy as np
from scipy.signal import resample_poly
from fractions import Fraction
from typing import Optional

class ECGResampler: #Class for changing the sampling frequency of the ECG signal
    def __init__(self, original_fs: int, target_fs: int):
        self.original_fs = int(original_fs)
        self.target_fs = int(target_fs)
        if self.original_fs <= 0 or self.target_fs <= 0:
            raise ValueError("original_fs и target_fs должны быть положительными.")

        frac = Fraction(self.target_fs, self.original_fs).limit_denominator(100)
        self.up = frac.numerator
        self.down = frac.denominator

    def resample_signal(self, signal: np.ndarray) -> np.ndarray:
        if self.original_fs == self.target_fs:
            return signal.copy()
        if signal.ndim == 1:
            return resample_poly(signal, self.up, self.down, padtype='line')
        elif signal.ndim == 2:
            return np.vstack([resample_poly(ch, self.up, self.down, padtype='line') for ch in signal])
        else:
            raise ValueError('signal must be 1D or 2D array')