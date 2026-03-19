from typing import Optional
import torch
import torch.nn as nn

# -----------------------------
# Вспомогательные блоки
# -----------------------------

class ConvBlock1D(nn.Module):
    def __init__(self, c_in: int, c_out: int, k: int = 7, s: int = 1, dropout: float = 0.0) -> None:
        super().__init__()
        pad = k // 2
        self.conv = nn.Conv1d(c_in, c_out, k, stride=s, padding=pad, bias=False)
        self.bn = nn.BatchNorm1d(c_out)
        self.act = nn.SiLU(inplace=True)
        self.do = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        x = self.bn(x)
        x = self.act(x)
        x = self.do(x)
        return x


class ResidualBlock1D(nn.Module):
    def __init__(self, c_in: int, c_out: int, k: int = 7, s: int = 1, dropout: float = 0.0) -> None:
        super().__init__()
        self.conv1 = ConvBlock1D(c_in, c_out, k=k, s=s, dropout=dropout)
        self.conv2 = ConvBlock1D(c_out, c_out, k=k, s=1, dropout=dropout)
        self.skip = None
        if s != 1 or c_in != c_out:
            self.skip = nn.Conv1d(c_in, c_out, 1, stride=s, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x if self.skip is None else self.skip(x)
        out = self.conv1(x)
        out = self.conv2(out)
        return out + identity


class AttnPool1D(nn.Module):
    """Внимательное усреднение по времени -> [B, C], опц. вернуть веса."""
    def __init__(self, c_in: int, temperature: float = 1.0) -> None:
        super().__init__()
        self.score = nn.Conv1d(c_in, 1, kernel_size=1, bias=False)
        self.temperature = temperature

    def forward(self, x: torch.Tensor, return_weights: bool = False):
        # x: [B, C, T]
        scores = self.score(x).squeeze(1) / max(1e-6, float(self.temperature))  # [B, T]
        attn = torch.softmax(scores, dim=-1)
        pooled = (x * attn.unsqueeze(1)).sum(dim=-1)
        return (pooled, attn) if return_weights else pooled


# -----------------------------
# Основная модель
# -----------------------------

class _ECGBackbone(nn.Module):
    """CNN -> (опционально) Transformer -> AttnPool, возвращает pooled и feat_time."""
    def __init__(
        self,
        n_leads: int,
        d_model: int = 256,
        n_heads: int = 4,
        n_layers: int = 2,
        dropout: float = 0.1,
        use_transformer: bool = False,
    ) -> None:
        super().__init__()
        self.use_transformer = bool(use_transformer)

        self.stem = ConvBlock1D(n_leads, 64, k=7, s=1, dropout=dropout)
        self.block1 = ResidualBlock1D(64, 128, k=7, s=2, dropout=dropout)
        self.block2 = ResidualBlock1D(128, 192, k=7, s=2, dropout=dropout)
        self.block3 = ResidualBlock1D(192, 256, k=7, s=2, dropout=dropout)
        self.proj = nn.Conv1d(256, d_model, 1, bias=False)

        if self.use_transformer:
            enc_layer = nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=n_heads,
                dim_feedforward=4 * d_model,
                dropout=dropout,
                batch_first=True,
                norm_first=True,
                activation="gelu",
            )
            self.encoder = nn.TransformerEncoder(enc_layer, num_layers=n_layers)
            self.enc_norm = nn.LayerNorm(d_model)
        else:
            self.encoder = None
            self.enc_norm = None

        self.pool = AttnPool1D(d_model, temperature=1.0)

    def forward(
        self,
        x: torch.Tensor,
        lead_mask: Optional[torch.Tensor] = None,
        return_attn: bool = False,
    ):
        if lead_mask is not None:
            x = x * lead_mask.unsqueeze(-1)

        z = self.stem(x)
        z = self.block1(z)
        z = self.block2(z)
        z = self.block3(z)
        feat_time = self.proj(z)  # [B, d_model, T']

        if self.use_transformer:
            t = feat_time.transpose(1, 2)  # [B, T', d_model]
            if self.enc_norm is not None:
                t = self.enc_norm(t)
            t = self.encoder(t)
            feat_time = t.transpose(1, 2)

        if return_attn:
            pooled, attn_w = self.pool(feat_time, return_weights=True)
        else:
            pooled = self.pool(feat_time, return_weights=False)
            attn_w = None
        return pooled, feat_time, attn_w


class ECGNet(nn.Module):
    """
    Базовый гибрид: CNN -> (опционально) Transformer -> pooling -> 3 головы.
    Головы: bin(1), groups(G), codes(C).
    """
    def __init__(
        self,
        n_leads: int,
        n_groups: int,
        n_codes: int,
        meta_dim: int = 11,
        d_model: int = 256,
        n_heads: int = 4,
        n_layers: int = 2,
        dropout: float = 0.1,
        return_attn_for_explain: bool = False,
        use_transformer: Optional[bool] = None,
        use_rope: bool = False,
    ) -> None:
        super().__init__()
        self.return_attn_for_explain = return_attn_for_explain
        self.use_transformer = bool(use_rope) if use_transformer is None else bool(use_transformer)
        self.meta_dim = int(meta_dim)

        self.backbone = _ECGBackbone(
            n_leads=n_leads,
            d_model=d_model,
            n_heads=n_heads,
            n_layers=n_layers,
            dropout=dropout,
            use_transformer=self.use_transformer,
        )

        head_in = d_model + (self.meta_dim if self.meta_dim > 0 else 0)
        self.head_bin = nn.Sequential(nn.Linear(head_in, 128), nn.ReLU(True), nn.Dropout(dropout), nn.Linear(128, 1))
        self.head_grp = nn.Sequential(nn.Linear(head_in, 256), nn.ReLU(True), nn.Dropout(dropout), nn.Linear(256, n_groups))
        self.head_code = nn.Sequential(nn.Linear(head_in, 512), nn.ReLU(True), nn.Dropout(dropout), nn.Linear(512, n_codes))

    def forward(
        self,
        x: torch.Tensor,
        meta: torch.Tensor,
        return_features: bool = False,
        lead_mask: Optional[torch.Tensor] = None,
    ):
        """
        x: [B, L, T], meta: [B, M], lead_mask: [B, L] (1=есть, 0=нет)
        returns logits: (bin[B,1], groups[B,G], codes[B,C])
        """
        pooled, feat_time, attn_w = self.backbone(
            x,
            lead_mask=lead_mask,
            return_attn=self.return_attn_for_explain,
        )

        if self.meta_dim > 0:
            pooled = torch.cat([pooled, meta], dim=1)

        lb = self.head_bin(pooled)
        lg = self.head_grp(pooled)
        lc = self.head_code(pooled)

        if return_features:
            return lb, lg, lc, feat_time, attn_w
        return lb, lg, lc


class ECGNetCodes(nn.Module):
    """
    Основная модель только по кодам: CNN -> (опц.) Transformer -> pooling -> codes.
    """
    def __init__(
        self,
        n_leads: int,
        n_codes: int,
        meta_dim: int = 11,
        d_model: int = 256,
        n_heads: int = 4,
        n_layers: int = 2,
        dropout: float = 0.1,
        return_attn_for_explain: bool = False,
        use_transformer: Optional[bool] = None,
        use_rope: bool = False,
    ) -> None:
        super().__init__()
        self.return_attn_for_explain = return_attn_for_explain
        self.use_transformer = bool(use_rope) if use_transformer is None else bool(use_transformer)
        self.meta_dim = int(meta_dim)

        self.backbone = _ECGBackbone(
            n_leads=n_leads,
            d_model=d_model,
            n_heads=n_heads,
            n_layers=n_layers,
            dropout=dropout,
            use_transformer=self.use_transformer,
        )

        head_in = d_model + (self.meta_dim if self.meta_dim > 0 else 0)
        self.head_code = nn.Sequential(nn.Linear(head_in, 512), nn.ReLU(True), nn.Dropout(dropout), nn.Linear(512, n_codes))

    def forward(
        self,
        x: torch.Tensor,
        meta: torch.Tensor,
        return_features: bool = False,
        lead_mask: Optional[torch.Tensor] = None,
    ):
        pooled, feat_time, attn_w = self.backbone(
            x,
            lead_mask=lead_mask,
            return_attn=self.return_attn_for_explain,
        )

        if self.meta_dim > 0:
            pooled = torch.cat([pooled, meta], dim=1)

        lc = self.head_code(pooled)

        if return_features:
            return lc, feat_time, attn_w
        return lc
