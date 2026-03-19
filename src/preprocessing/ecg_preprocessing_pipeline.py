import numpy as np
from typing import Dict, Any, Literal, Optional
from .ecg_filter import ECGSignalFilter
from .baseline_correction import BaselineDriftRemover
from .signal_normalizer import ECGNormalizer
from .length_standardizer import ECGLengthStandardizer
from .resampler import ECGResampler
from .polarity_check import ECGPolarityChecker
from .signal_quality import ECGQualityAssessor
from .gap_filler import ECGGapFiller
from .signal_smoothing import ECGSmoother

class ECGPreprocessingPipeline: #Universal preprocessing pipeline for ECG signal with flexible parameters for all stages
    def __init__(
        self,
        orig_fs: int = 500,
        target_fs: int = 500,
        target_len: int = 5000,
        filter_low: float = 0.5,
        filter_high: float = 40.0,
        filter_order: int = 4,
        baseline_short: float = 0.2,
        baseline_long: float = 0.6,
        smooth_method: Literal['none', 'mean', 'median', 'blackman'] = 'none',
        smooth_window: int = 11,
        polarity_window_sec: float = 2.0,
        normalizer_method: Literal['zscore', 'minmax', 'custom'] = 'custom',
        gap_flat_thr: float = 1e-3,
        quality_flat_thr: float = 1e-3,
        quality_nan_thr: float = 0.01,
        quality_outlier_thr: float = 5.0,
    ):
        self.resampler = ECGResampler(orig_fs, target_fs)
        self.filter = ECGSignalFilter(sample_rate=target_fs, low_freq=filter_low, high_freq=filter_high, order=filter_order,
                                      auto_notch=True, grid_freq=50.0, notch_q=30.0, notch_thr_db=8.0)
        self.baseline = BaselineDriftRemover(fs=target_fs, short_win=baseline_short, long_win=baseline_long,
                                             lf_cut=0.7, drift_rms_thr=0.15, lf_ratio_thr=0.12)
        self.smoother = ECGSmoother(method=smooth_method, window_size=smooth_window)
        self.polarity = ECGPolarityChecker(window_sec=polarity_window_sec, fs=target_fs)
        self.gap_filler = ECGGapFiller(flat_thr=gap_flat_thr, max_gap_ms=80.0, fs=target_fs)
        self.normalizer = ECGNormalizer(method=normalizer_method)
        self.length_std = ECGLengthStandardizer(target_length=target_len)
        self.quality = ECGQualityAssessor(flatline_thr=quality_flat_thr, nan_thr=quality_nan_thr,
                                          outlier_thr=quality_outlier_thr, fs=target_fs)

    def _ensure_12_leads(self, sig: np.ndarray) -> np.ndarray:
        if sig.ndim == 1:
            return sig
        L, T = sig.shape
        if L == 12:
            return sig
        if L > 12:
            return sig[:12]
        pad = np.zeros((12 - L, T), dtype=sig.dtype)
        return np.vstack([sig, pad])

    def process(self, signal: np.ndarray) -> Dict[str, Any]:
        x = np.nan_to_num(signal, nan=0.0).astype(np.float32, copy=True)
        x = self.resampler.resample_signal(x)
        x = self.filter.apply(x)
        x = self.baseline.remove(x)
        x = self.smoother.smooth(x)
        x = self.polarity.correct(x)
        x = self.gap_filler.fix_flatlines(x)
        x = self.gap_filler.fill_gaps(x)
        if self.normalizer.method in ('zscore', 'minmax', 'custom'):
            x = self.normalizer.normalize(x)
        x = self.length_std.standardize(x)
        x = self._ensure_12_leads(x) if x.ndim == 2 else x
        quality = self.quality.assess(x)
        return {'signal': x, 'quality': quality}