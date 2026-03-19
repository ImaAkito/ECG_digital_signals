from __future__ import annotations
import copy, torch

class ModelEMA:
    """Классический EMA через глубокую копию модели и обновление state_dict."""
    def __init__(self, model: torch.nn.Module, decay: float = 0.999):
        self.ema = copy.deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)
        self.decay = decay

    @torch.no_grad()
    def update(self, model: torch.nn.Module):
        msd = model.state_dict()
        for k, v in self.ema.state_dict().items():
            if k in msd:
                v.copy_(v * self.decay + (1.0 - self.decay) * msd[k].detach())
