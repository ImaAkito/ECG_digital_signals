import numpy as np

class ECGPolarityChecker: #Class for checking and correcting the inversion of the ECG signal
    def __init__(self, window_sec: float = 2.0, fs: int = 500):
        self.window_sec = float(window_sec)
        self.fs = int(fs)
        self.key_indices = None  # II, V2, V5 будут вычислены по порядку входа (если известен)

    def _strong_sign_fraction(self, x: np.ndarray, k: float = 2.0) -> float:
        x = x - np.median(x)
        s = np.std(x) + 1e-8
        thr = k * s
        strong_pos = np.sum(x > thr)
        strong_neg = np.sum(x < -thr)
        total = strong_pos + strong_neg + 1e-6
        return (strong_neg - strong_pos) / total  # >0 — доминирует отрицание

    def is_inverted(self, signal: np.ndarray) -> bool:
        if signal.ndim == 1:
            score = self._strong_sign_fraction(signal)
            return score > 0.2
        elif signal.ndim == 2:
            L = signal.shape[0]
            leads = []
            idxs = [1, 6, 9]  # приблизительные позиции для II, V2, V5 (если порядок стандартный)
            for idx in idxs:
                if idx < L:
                    leads.append(signal[idx])
            if not leads:
                leads = [signal[0]]
            scores = [self._strong_sign_fraction(ch) for ch in leads]
            return (np.mean(scores) > 0.2)
        else:
            raise ValueError('signal must be 1D or 2D array')

    def correct(self, signal: np.ndarray) -> np.ndarray:
        return -signal if self.is_inverted(signal) else signal