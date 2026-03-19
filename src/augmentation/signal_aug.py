from __future__ import annotations
import torch
import torch.nn.functional as F
from dataclasses import dataclass
from typing import Optional

@dataclass
class AugmentECGConfig:
    fs: int = 500
    p_amp_jitter: float = 0.5
    amp_jitter_std: float = 0.10      # 10%

    p_gauss_noise: float = 0.5
    noise_sigma_rel: float = 0.01     # 1% от RMS

    p_time_stretch: float = 0.3
    time_stretch_min: float = 0.97
    time_stretch_max: float = 1.03

    p_baseline_wander: float = 0.5
    bw_min_hz: float = 0.2
    bw_max_hz: float = 0.5
    bw_amp_rel: float = 0.02          # 2% от RMS

    p_cutout: float = 0.5
    cutout_min_ms: float = 10.0
    cutout_max_ms: float = 40.0
    cutout_num: int = 2               # вырезок на отведение

    p_channel_dropout: float = 0.2
    channel_dropout_max: int = 2

class AugmentECG:
    """
    Torch-аугментации для батча ЭКГ: X [B, L, T], float32.
    Все операции дифференцируемые/совместимы с AMP.
    """
    def __init__(self, cfg: Optional[AugmentECGConfig] = None):
        self.cfg = cfg or AugmentECGConfig()

    @torch.no_grad()
    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        assert x.ndim == 3, "x must be [B, L, T]"
        B, L, T = x.shape
        dev = x.device
        cfg = self.cfg
        out = x

        # амплитудный джиттер
        if torch.rand(()) < cfg.p_amp_jitter:
            scale = torch.randn((B, 1, 1), device=dev) * cfg.amp_jitter_std + 1.0
            out = out * scale

        # белый шум
        if torch.rand(()) < cfg.p_gauss_noise:
            # оценка RMS по батчу (устойчивее std)
            rms = torch.sqrt(torch.clamp((out**2).mean(dim=(1,2), keepdim=True), 1e-8))
            sigma = cfg.noise_sigma_rel * rms
            noise = torch.randn_like(out) * sigma
            out = out + noise

        # лёгкий time-stretch (интерполяция линейная)
        if torch.rand(()) < cfg.p_time_stretch:
            rates = torch.empty((B,), device=dev).uniform_(cfg.time_stretch_min, cfg.time_stretch_max)
            stretched = []
            for i in range(B):
                t_new = int(torch.clamp(torch.round(rates[i] * T), min=1).item())
                xi = out[i:i+1]  # [1,L,T]
                yi = F.interpolate(xi, size=t_new, mode="linear", align_corners=False)
                if t_new < T:
                    pad = T - t_new
                    yi = F.pad(yi, (0, pad))
                elif t_new > T:
                    yi = yi[:, :, :T]
                stretched.append(yi)
            out = torch.cat(stretched, dim=0)

        # baseline-wander (синус 0.2–0.5 Гц)
        if torch.rand(()) < cfg.p_baseline_wander:
            freqs = torch.empty((B,1,1), device=dev).uniform_(cfg.bw_min_hz, cfg.bw_max_hz)
            t = torch.arange(T, device=dev).view(1,1,T) / float(cfg.fs)
            wander = torch.sin(2.0 * torch.pi * freqs * t)
            rms = torch.sqrt(torch.clamp((out**2).mean(dim=(1,2), keepdim=True), 1e-8))
            out = out + cfg.bw_amp_rel * rms * wander

        # короткие "вырезки" (cutout) по времени
        if torch.rand(()) < cfg.p_cutout:
            min_len = int(round(cfg.cutout_min_ms * cfg.fs / 1000.0))
            max_len = int(round(cfg.cutout_max_ms * cfg.fs / 1000.0))
            for _ in range(cfg.cutout_num):
                seg_len = int(torch.randint(min_len, max(max_len, min_len+1), (1,), device=dev).item())
                starts = torch.randint(0, max(1, T-seg_len+1), (B, L), device=dev)
                for b in range(B):
                    for l in range(L):
                        s = int(starts[b,l].item()); e = min(T, s + seg_len)
                        out[b, l, s:e] = 0.0

        # случайный дроп-аут отведений (дополняет lead-dropout в датасете)
        if torch.rand(()) < cfg.p_channel_dropout:
            n_drop = int(torch.randint(1, cfg.channel_dropout_max+1, (1,), device=dev).item())
            for b in range(B):
                idx = torch.randperm(L, device=dev)[:n_drop]
                out[b, idx, :] = 0.0

        return out
