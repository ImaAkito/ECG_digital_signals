from __future__ import annotations
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from typing import Dict, List

def effective_num_weights(counts: np.ndarray, beta: float = 0.9999) -> torch.Tensor:
    counts = np.asarray(counts, dtype=np.float64); counts[counts<1]=1.0
    eff = 1.0 - np.power(beta, counts); w = (1.0 - beta) / eff; w = w / w.mean()
    return torch.tensor(w, dtype=torch.float32)

class FocalBCEWithLogitsLoss(nn.Module):
    def __init__(self, gamma: float = 2.0, weight: torch.Tensor | None = None, reduction: str = "mean"):
        super().__init__(); self.gamma=float(gamma); self.weight=weight; self.reduction=reduction
    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        p = torch.sigmoid(logits); pt = targets*p + (1-targets)*(1-p)
        focal = (1-pt).pow(self.gamma) * bce
        if self.weight is not None:
            w = self.weight.view(1,-1) if self.weight.ndim==1 else self.weight
            focal = focal * w
        return focal.mean() if self.reduction=="mean" else (focal.sum() if self.reduction=="sum" else focal)

def hierarchical_consistency_penalty(
    p_bin: torch.Tensor,        # [B,1]   — ABN
    p_grp: torch.Tensor,        # [B,G]
    p_code: torch.Tensor,       # [B,C]
    code_to_group_idx: List[int],  # len C -> [0..G-1]
    norm_group_index: int | None,
    lambda_code_to_group: float = 0.1,
    lambda_group_to_abn: float = 0.1,
    lambda_norm_vs_abn: float = 0.05
) -> torch.Tensor:
    """
    Штрафы:
      1) code -> group: ReLU(p_code - p_group_g)^2
      2) group(non-NORM) -> ABN: ReLU(p_group - p_abn)^2
      3) NORM против ABN: p_norm * p_abn  (ругать одновременную высокую активность)
    """
    B = p_code.shape[0]
    # 1) code -> group
    gmap = torch.tensor(code_to_group_idx, device=p_code.device, dtype=torch.long)  # [C]
    p_group_for_code = p_grp.gather(1, gmap.view(1,-1).expand(B,-1))
    pen1 = torch.relu(p_code - p_group_for_code).pow(2).mean()

    # 2) group -> ABN (кроме NORM)
    if norm_group_index is not None and 0 <= norm_group_index < p_grp.shape[1]:
        mask = torch.ones(p_grp.shape[1], device=p_grp.device, dtype=torch.bool)
        mask[norm_group_index] = False
        p_grp_non = p_grp[:, mask]
        pen2 = torch.relu(p_grp_non - p_bin).pow(2).mean()
        # 3) NORM vs ABN
        p_norm = p_grp[:, norm_group_index: norm_group_index+1]
        pen3 = (p_norm * p_bin).mean()
    else:
        pen2 = torch.relu(p_grp - p_bin).pow(2).mean()
        pen3 = torch.zeros((), device=p_code.device)

    return lambda_code_to_group*pen1 + lambda_group_to_abn*pen2 + lambda_norm_vs_abn*pen3
