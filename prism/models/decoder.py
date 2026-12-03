import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class PositionalEncoding(nn.Module):
    """Standard sinusoidal positional encoding."""

    def __init__(self, d_model: int, dropout: float = 0.0, max_len: int = 5000) -> None:
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * -(math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(x + self.pe[:, : x.size(1)])


class FeedForward(nn.Module):
    """Two-layer MLP with GELU activation."""

    def __init__(self, d_model: int, mlp_ratio: float = 2.0, drop: float = 0.0) -> None:
        super().__init__()
        hidden = int(d_model * mlp_ratio)
        self.net = nn.Sequential(
            nn.Linear(d_model, hidden),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(hidden, d_model),
            nn.Dropout(drop),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class LocalConvMixer(nn.Module):
    """Depthwise-separable 2D conv for local spatial mixing before attention."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=False),
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.GELU(),
        )

    def forward(self, tokens: torch.Tensor, h: int, w: int) -> torch.Tensor:
        b, _, c = tokens.shape
        x = tokens.transpose(1, 2).contiguous().view(b, c, h, w)
        x = self.net(x)
        return x.flatten(2).transpose(1, 2).contiguous()


def masked_mean_pool(tokens: torch.Tensor, mask: Optional[torch.Tensor]) -> torch.Tensor:
    """Mean-pool tokens while ignoring padding positions when mask is provided."""
    if mask is None:
        return tokens.mean(dim=1)
    m = mask.unsqueeze(-1).to(dtype=tokens.dtype)
    denom = m.sum(dim=1).clamp(min=1e-6)
    return (tokens * m).sum(dim=1) / denom


class BidirectionalTextGuidedAttention(nn.Module):
    """Bidirectional (V <- L and L <- V) masked cross-attention with adaptive gating."""

    def __init__(
        self,
        channels: int,
        txt_dim: int = 768,
        num_heads: int = 4,
        drop: float = 0.0,
    ) -> None:
        super().__init__()
        self.local = LocalConvMixer(channels)
        self.txt_proj = nn.Linear(txt_dim, channels)
        self.txt_back_proj = nn.Linear(channels, txt_dim)

        self.vis_pos = PositionalEncoding(channels)
        self.txt_pos = PositionalEncoding(channels)
        self.norm_v = nn.LayerNorm(channels)
        self.norm_t = nn.LayerNorm(channels)

        # V <- L cross-attention
        self.v2l_attn = nn.MultiheadAttention(
            embed_dim=channels, num_heads=num_heads, batch_first=True, dropout=drop
        )
        # L <- V reverse cross-attention (progressive visual grounding of text)
        self.l2v_attn = nn.MultiheadAttention(
            embed_dim=channels, num_heads=num_heads, batch_first=True, dropout=drop
        )

        self.norm1 = nn.LayerNorm(channels)
        self.ffn = FeedForward(channels, mlp_ratio=2.0, drop=drop)
        self.norm2 = nn.LayerNorm(channels)
        self.txt_out_norm = nn.LayerNorm(txt_dim)

        self.gate_mlp = nn.Sequential(
            nn.Linear(channels * 2, max(32, channels // 2)),
            nn.GELU(),
            nn.Linear(max(32, channels // 2), 1),
        )
        self.vis_scale = nn.Parameter(torch.tensor(1.0))
        self.txt_scale = nn.Parameter(torch.tensor(0.0))  # zero-init for safe progressive text update

    def forward(
        self,
        vis_tokens: torch.Tensor,
        h: int,
        w: int,
        txt_tokens: torch.Tensor,
        txt_mask: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        b = vis_tokens.size(0)
        vis_local = self.local(vis_tokens, h, w)
        txt_c = self.txt_proj(txt_tokens)

        v_seq = self.vis_pos(self.norm_v(vis_local))
        t_seq = self.txt_pos(self.norm_t(txt_c))
        key_padding_mask = (txt_mask == 0) if txt_mask is not None else None

        # 1. V <- L with adaptive gate & learnable scale
        v_attn = self.v2l_attn(v_seq, t_seq, t_seq, key_padding_mask=key_padding_mask)[0]
        vis_pool = vis_local.mean(dim=1)
        txt_pool = masked_mean_pool(txt_c, txt_mask)
        g = torch.sigmoid(self.gate_mlp(torch.cat([vis_pool, txt_pool], dim=1))).view(b, 1, 1)

        vis_out = self.norm1(vis_tokens + self.vis_scale * g * v_attn)
        vis_out = self.norm2(vis_out + self.ffn(vis_out))

        # 2. L <- V progressive text update (visually grounded for next stage)
        t_attn = self.l2v_attn(t_seq, v_seq, v_seq)[0]
        txt_delta = self.txt_back_proj(t_attn)
        if txt_mask is not None:
            txt_delta = txt_delta * txt_mask.unsqueeze(-1).to(dtype=txt_delta.dtype)
        txt_out = self.txt_out_norm(txt_tokens + self.txt_scale * txt_delta)

        return vis_out, txt_out


def _build_dct_matrix(n: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    i = torch.arange(n, device=device, dtype=dtype).view(1, n)
    k = torch.arange(n, device=device, dtype=dtype).view(n, 1)
    mat = torch.cos(math.pi * (i + 0.5) * k / n)
    mat[0, :] *= 1.0 / math.sqrt(2.0)
    return mat * math.sqrt(2.0 / n)


class DynamicFrequencyTextModulation(nn.Module):
    """Text-routed 3-band 2D DCT Spectral Filter (with IDCT residual) + Channel FiLM."""

    def __init__(self, channels: int, txt_dim: int = 768, mlp_ratio: float = 0.5, drop: float = 0.0) -> None:
        super().__init__()
        self._dct_cache: dict[tuple[int, torch.device, torch.dtype], torch.Tensor] = {}
        self._band_cache: dict[tuple[int, int, torch.device, torch.dtype], torch.Tensor] = {}

        self.txt_proj = nn.Linear(txt_dim, channels)
        self.band_router = nn.Sequential(
            nn.Linear(txt_dim, max(32, txt_dim // 4)),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(max(32, txt_dim // 4), 3),  # [low, mid, high]
        )
        # Learnable residual scale for direct IDCT spectral filtering (zero-init)
        self.spec_scale = nn.Parameter(torch.tensor(0.0))

        hidden = max(32, int((channels * 2) * mlp_ratio))
        self.film_mlp = nn.Sequential(
            nn.Linear(channels * 2, hidden),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(hidden, channels * 2),
        )
        self.norm = nn.LayerNorm(channels)

    def _get_dct(self, n: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        key = (n, device, dtype)
        if key not in self._dct_cache:
            self._dct_cache[key] = _build_dct_matrix(n, device, dtype)
        return self._dct_cache[key]

    def _get_bands(self, h: int, w: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        key = (h, w, device, dtype)
        if key not in self._band_cache:
            u = torch.arange(h, device=device, dtype=dtype).view(h, 1) / max(1, h - 1)
            v = torch.arange(w, device=device, dtype=dtype).view(1, w) / max(1, w - 1)
            r = torch.sqrt(u.pow(2) + v.pow(2)) / math.sqrt(2.0)
            low = (r < 0.35).to(dtype)
            mid = ((r >= 0.35) & (r < 0.70)).to(dtype)
            high = (r >= 0.70).to(dtype)
            self._band_cache[key] = torch.stack([low, mid, high], dim=0).view(3, 1, 1, h, w)
        return self._band_cache[key]

    def forward(
        self,
        tokens: torch.Tensor,
        h: int,
        w: int,
        txt: torch.Tensor,
        txt_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        b, _, c = tokens.shape
        x = tokens.transpose(1, 2).contiguous().view(b, c, h, w)

        # 1. Orthonormal 2D DCT-II
        dh = self._get_dct(h, x.device, x.dtype)
        dw = self._get_dct(w, x.device, x.dtype)
        freq = torch.matmul(torch.matmul(dh, x), dw.t())  # B x C x H x W
        power = freq.pow(2)

        # 2. Radial 3-Band Decomposition + Text-Conditioned Dynamic Routing
        bands = self._get_bands(h, w, x.device, x.dtype)  # 3 x 1 x 1 x H x W
        txt_pool = masked_mean_pool(txt, txt_mask)        # B x 768
        band_w = torch.softmax(self.band_router(txt_pool), dim=-1)  # B x 3

        # 3. Direct Spectral Filtering + 2D IDCT Residual (D is orthonormal => D^-1 = D^T)
        # Dynamic spectral mask: (B, 1, H, W)
        band_maps = bands.squeeze(1).squeeze(1)  # 3 x H x W
        spec_mask = torch.einsum("bk,khw->bhw", band_w, band_maps).unsqueeze(1)  # B x 1 x H x W
        freq_filtered = freq * spec_mask
        x_spec = torch.matmul(torch.matmul(dh.t(), freq_filtered), dw)  # 2D IDCT
        x = x + self.spec_scale * x_spec

        # 4. Dynamic 3-Band Spectral Energy + Text FiLM
        band_counts = bands.sum(dim=(-2, -1)).clamp(min=1.0)
        band_energies = ((power.unsqueeze(0) * bands).sum(dim=(-2, -1)) / band_counts).permute(1, 0, 2)
        freq_energy = (band_energies * band_w.unsqueeze(-1)).sum(dim=1)  # B x C

        txt_vec = self.txt_proj(txt_pool)
        gamma, beta = self.film_mlp(torch.cat([freq_energy, txt_vec], dim=1)).chunk(2, dim=1)
        gamma = torch.tanh(gamma).view(b, c, 1, 1)
        beta = torch.tanh(beta).view(b, c, 1, 1)

        x = x * (1.0 + gamma) + beta
        out = x.flatten(2).transpose(1, 2).contiguous()
        return self.norm(out)


class TextGuidedSkipGate(nn.Module):
    """Suppresses text-irrelevant encoder skip channels before decoder concatenation."""

    def __init__(self, skip_channels: int, txt_dim: int = 768) -> None:
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(txt_dim, max(32, skip_channels // 2)),
            nn.GELU(),
            nn.Linear(max(32, skip_channels // 2), skip_channels),
        )

    def forward(
        self,
        skip: torch.Tensor,
        txt: torch.Tensor,
        txt_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        t = masked_mean_pool(txt, txt_mask)
        gate = torch.sigmoid(self.proj(t)).view(skip.size(0), skip.size(1), 1, 1)
        # Centered around 1.0 (0.5 + gate in (0.5, 1.5)) so skip signal is never zeroed at init
        return skip * (0.5 + gate)


class DualDomainDecoderBlock(nn.Module):
    """Bidirectional Attention + Dynamic Spectral Filter/FiLM + Text-Gated Skip + 2x Upsample."""

    def __init__(
        self,
        in_channels: int,
        skip_channels: int,
        out_channels: int,
        txt_dim: int = 768,
        num_heads: int = 4,
        bilinear: bool = False,
        drop: float = 0.0,
    ) -> None:
        super().__init__()
        self.spatial_attn = BidirectionalTextGuidedAttention(
            in_channels, txt_dim=txt_dim, num_heads=num_heads, drop=drop
        )
        self.freq_mod = DynamicFrequencyTextModulation(in_channels, txt_dim=txt_dim, drop=drop)
        self.skip_gate = TextGuidedSkipGate(skip_channels, txt_dim=txt_dim)

        if bilinear:
            self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
            up_ch = in_channels
        else:
            self.up = nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2)
            up_ch = out_channels

        self.conv = nn.Sequential(
            nn.Conv2d(up_ch + skip_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
        )

    def forward(
        self,
        vis: torch.Tensor,
        skip_vis: torch.Tensor,
        txt: Optional[torch.Tensor] = None,
        txt_mask: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        b, c, h, w = vis.shape
        if txt is not None:
            tokens = vis.flatten(2).transpose(1, 2).contiguous()
            tokens, txt = self.spatial_attn(tokens, h, w, txt, txt_mask)
            tokens = self.freq_mod(tokens, h, w, txt, txt_mask)
            vis = tokens.transpose(1, 2).contiguous().view(b, c, h, w)
            skip_vis = self.skip_gate(skip_vis, txt, txt_mask)

        x = self.up(vis)
        if x.shape[-2:] != skip_vis.shape[-2:]:
            x = F.interpolate(x, size=skip_vis.shape[-2:], mode="bilinear", align_corners=False)
        return self.conv(torch.cat([x, skip_vis], dim=1)), txt
