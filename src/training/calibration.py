import numpy as np
from typing import Tuple
from scipy.optimize import minimize


def _bce_with_logits_mean_per_class(logits: np.ndarray, labels: np.ndarray) -> np.ndarray:
    m = np.maximum(logits, 0.0)
    loss = m - logits * labels + np.log1p(np.exp(-np.abs(logits)))
    return loss.mean(axis=0)


def fit_per_class_temperature_grid(labels: np.ndarray, logits: np.ndarray, T_grid: np.ndarray | None = None) -> np.ndarray:
    C = logits.shape[1]
    if T_grid is None:
        T_grid = np.linspace(0.5, 5.0, 91, dtype=np.float32)
    best_T = np.ones(C, dtype=np.float32)
    best_loss = np.full(C, np.inf, dtype=np.float64)
    for T in T_grid:
        z = logits / T
        loss_c = _bce_with_logits_mean_per_class(z, labels)
        improve = loss_c < best_loss
        best_loss[improve] = loss_c[improve]
        best_T[improve] = T
    return np.clip(best_T, 0.5, 5.0)


def fit_per_class_temperature_lbfgs(labels: np.ndarray, logits: np.ndarray) -> np.ndarray:
    """Per-class temperature scaling via L-BFGS-B minimizing NLL.

    Reparameterize T = exp(u) to enforce positivity. Optimize u in [-2.3, 1.6] ~ T in [0.1, 5.0].
    """
    C = logits.shape[1]
    best_T = np.ones(C, dtype=np.float32)
    for c in range(C):
        y = labels[:, c]
        z0 = logits[:, c]
        def nll(u: float) -> float:
            T = np.exp(u)
            z = z0 / T
            m = np.maximum(z, 0.0)
            loss = m - z * y + np.log1p(np.exp(-np.abs(z)))
            return float(np.mean(loss))
        res = minimize(nll, x0=np.array([0.0], dtype=np.float64), method='L-BFGS-B', bounds=[(-2.3, 1.6)])
        if res.success and np.isfinite(res.fun):
            best_T[c] = float(np.exp(res.x[0]))
        else:
            best_T[c] = 1.0
    return np.clip(best_T, 0.5, 5.0)


def fit_per_class_temperature(labels: np.ndarray, logits: np.ndarray, use_lbfgs: bool = True) -> np.ndarray:
    try:
        if use_lbfgs:
            return fit_per_class_temperature_lbfgs(labels, logits)
        return fit_per_class_temperature_grid(labels, logits)
    except Exception:
        return fit_per_class_temperature_grid(labels, logits)


def apply_temperature(logits: np.ndarray, T: np.ndarray) -> np.ndarray:
    return logits / T[None, :]


