import numpy as np
from typing import Literal, Union, Optional, Tuple

class ECGNormalizer: #Class for normalizing the ECG signal by different methods (z-score, min-max, custom)  
    def __init__(self, method: Literal['zscore', 'minmax', 'custom'] = 'zscore'):
        self.method = method
        self.train_median: Optional[np.ndarray] = None  # shape (n_leads,)
        self.train_iqr: Optional[np.ndarray] = None     # shape (n_leads,)
        self.clip_lo: Optional[np.ndarray] = None
        self.clip_hi: Optional[np.ndarray] = None

    def fit_global_robust(self, signals: np.ndarray, q_lo: float = 0.025, q_hi: float = 0.975) -> None:
        """
        Оценивает глобальные параметры по train-массиву сигналов формы (N, n_leads, siglen) или итератору таких блоков.
        """
        samples = []
        for block in signals:
            med = np.median(block, axis=2)
            q1 = np.quantile(block, 0.25, axis=2)
            q3 = np.quantile(block, 0.75, axis=2)
            samples.append(np.stack([med.mean(axis=0), q1.mean(axis=0), q3.mean(axis=0)], axis=0))
        agg = np.mean(np.stack(samples, axis=0), axis=0)
        med_all, q1_all, q3_all = agg[0], agg[1], agg[2]
        iqr = q3_all - q1_all
        iqr[iqr < 1e-6] = 1e-6
        self.train_median = med_all.astype(np.float32)
        self.train_iqr = iqr.astype(np.float32)
        self.clip_lo = np.full_like(self.train_median, -np.inf, dtype=np.float32)
        self.clip_hi = np.full_like(self.train_median, +np.inf, dtype=np.float32)

    def save(self, path: str) -> None:
        np.savez(path, train_median=self.train_median, train_iqr=self.train_iqr, clip_lo=self.clip_lo, clip_hi=self.clip_hi)

    def load(self, path: str) -> None:
        d = np.load(path)
        self.train_median = d['train_median'].astype(np.float32)
        self.train_iqr = d['train_iqr'].astype(np.float32)
        self.clip_lo = d['clip_lo'].astype(np.float32)
        self.clip_hi = d['clip_hi'].astype(np.float32)

    def _center_per_record(self, signal: np.ndarray) -> np.ndarray:
        if signal.ndim == 1:
            return signal - np.median(signal)
        elif signal.ndim == 2:
            med = np.median(signal, axis=1, keepdims=True)
            return signal - med
        else:
            raise ValueError('signal must be 1D or 2D array')

    def transform_robust(self, signal: np.ndarray, center_per_record: bool = True) -> np.ndarray:
        if self.train_median is None or self.train_iqr is None:
            raise RuntimeError("Глобальные статы не заданы. Вызовите fit_global_robust(...) или load(...).")
        x = signal
        if center_per_record:
            x = self._center_per_record(x)
        if x.ndim == 1:
            scale = self.train_iqr.mean()
            return (x - self.train_median.mean()) / (scale + 1e-8)
        else:
            if x.shape[0] != self.train_median.shape[0]:
                L = min(x.shape[0], self.train_median.shape[0])
                med = self.train_median[:L][:, None]
                iqr = self.train_iqr[:L][:, None]
                return (x[:L] - med) / (iqr + 1e-8)
            med = self.train_median[:, None]
            iqr = self.train_iqr[:, None]
            return (x - med) / (iqr + 1e-8)

    def normalize(self, signal: np.ndarray) -> np.ndarray:
        """
        Сохранена для совместимости. Для 'custom' вызывает transform_robust().
        """
        if self.method == 'zscore':
            if signal.ndim == 1:
                m = np.mean(signal); s = np.std(signal)
                return (signal - m) / (s + 1e-8)
            elif signal.ndim == 2:
                m = np.mean(signal, axis=1, keepdims=True)
                s = np.std(signal, axis=1, keepdims=True)
                return (signal - m) / (s + 1e-8)
            else:
                raise ValueError('signal must be 1D or 2D array')
        elif self.method == 'minmax':
            if signal.ndim == 1:
                minv = np.min(signal); maxv = np.max(signal)
                return (signal - minv) / (maxv - minv + 1e-8)
            elif signal.ndim == 2:
                minv = np.min(signal, axis=1, keepdims=True)
                maxv = np.max(signal, axis=1, keepdims=True)
                return (signal - minv) / (maxv - minv + 1e-8)
            else:
                raise ValueError('signal must be 1D or 2D array')
        elif self.method == 'custom':
            return self.transform_robust(signal, center_per_record=True)
        else:
            raise ValueError(f'Unknown method: {self.method}')