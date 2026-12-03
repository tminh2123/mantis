from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .decoder import DualDomainDecoderBlock, masked_mean_pool
from .encoders import ConvNeXtVisionEncoder, FrozenBiomedBERTEncoder


class LightweightTextModulation(nn.Module):
    """Lightweight masked-text FiLM modulation for high-resolution refinement."""

    def __init__(self, channels: int, txt_dim: int = 768) -> None:
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(txt_dim, channels * 2),
            nn.GELU(),
            nn.Linear(channels * 2, channels * 2),
        )

    def forward(
        self,
        x: torch.Tensor,
        txt_tokens: torch.Tensor,
        txt_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        t = masked_mean_pool(txt_tokens, txt_mask)
        gamma, beta = self.proj(t).chunk(2, dim=1)
        gamma = torch.tanh(gamma).view(x.size(0), x.size(1), 1, 1)
        beta = torch.tanh(beta).view(x.size(0), x.size(1), 1, 1)
        return x * (1.0 + gamma) + beta


class HighResRefinementBlock(nn.Module):
    """Bilinear 2x upsample + skip concat + DoubleConv + Lightweight Text FiLM."""

    def __init__(self, in_ch: int, skip_ch: int, out_ch: int, txt_dim: int = 768) -> None:
        super().__init__()
        self.ups = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch + skip_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.GELU(),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.GELU(),
        )
        self.film = LightweightTextModulation(out_ch, txt_dim=txt_dim)

    def forward(
        self,
        x: torch.Tensor,
        skip: torch.Tensor,
        txt_tokens: Optional[torch.Tensor] = None,
        txt_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        x = self.ups(x)
        if x.shape[-2:] != skip.shape[-2:]:
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        x = self.conv(torch.cat([x, skip], dim=1))
        if txt_tokens is not None:
            x = self.film(x, txt_tokens, txt_mask)
        return x


class PrismUNet(nn.Module):
    """Full Prism Dual-Domain Architecture with:
    - Bidirectional V<->L masked cross-attention (progressive text grounding)
    - Dynamic 3-band 2D DCT spectral filter (IDCT residual) + channel FiLM
    - Text-guided encoder skip gating
    - High-resolution refinement with masked text FiLM
    - Multi-scale Deep Supervision + Bottleneck Vision-Language Alignment
    """

    def __init__(
        self,
        vision_type: str = "facebook/convnext-tiny-224",
        bert_type: str = "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext",
        num_classes: int = 1,
        bilinear: bool = False,
        pretrained: bool = True,
        deep_supervision: bool = True,
        align_dim: int = 256,
        dropout: float = 0.15,
        text_mask_rate: float = 0.15,
    ) -> None:
        super().__init__()
        self.deep_supervision = deep_supervision
        self.text_mask_rate = float(text_mask_rate)
        self.vision_encoder = ConvNeXtVisionEncoder(vision_type=vision_type, pretrained=pretrained)
        self.text_encoder = FrozenBiomedBERTEncoder(bert_type=bert_type, pretrained=pretrained)

        # Bottleneck Vision-Language alignment projectors (training only)
        self.vis_align_proj = nn.Sequential(
            nn.Linear(768, align_dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(align_dim, align_dim)
        )
        self.txt_align_proj = nn.Sequential(
            nn.Linear(768, align_dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(align_dim, align_dim)
        )

        # 3 Dual-Domain Decoder Stages (dynamic H, W)
        self.decoder16 = DualDomainDecoderBlock(768, 384, 384, bilinear=bilinear, drop=dropout)
        self.decoder8 = DualDomainDecoderBlock(384, 192, 192, bilinear=bilinear, drop=dropout)
        self.decoder4 = DualDomainDecoderBlock(192, 96, 96, bilinear=bilinear, drop=dropout)

        # 2 High-Res Refinement Stages
        self.refine2 = HighResRefinementBlock(96, 48, 48)
        self.refine1 = HighResRefinementBlock(48, 24, 24)

        self.outc = nn.Conv2d(24, num_classes, kernel_size=1)

        if self.deep_supervision:
            self.aux_head4 = nn.Conv2d(96, num_classes, kernel_size=1)
            self.aux_head8 = nn.Conv2d(192, num_classes, kernel_size=1)
            self.aux_head16 = nn.Conv2d(384, num_classes, kernel_size=1)

    def forward(
        self,
        image: torch.Tensor,
        input_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor | dict[str, object]:
        vis = self.vision_encoder(image)
        if input_ids is not None:
            txt_out = self.text_encoder(input_ids, attention_mask)
            txt_tokens, txt_mask = txt_out["tokens"], txt_out["attention_mask"]
            # Random text token masking during training (always keep token 0 [CLS])
            if self.training and self.text_mask_rate > 0.0 and txt_mask is not None and txt_mask.size(1) > 1:
                keep = (torch.rand_like(txt_mask.float()) > self.text_mask_rate).to(txt_mask.dtype)
                keep[:, 0] = 1
                txt_mask = txt_mask * keep
        else:
            txt_tokens, txt_mask = None, None

        # Bottleneck alignment embeddings (before decoding)
        align_pair = None
        if self.training and txt_tokens is not None:
            v_global = vis["f3"].mean(dim=(2, 3))                # B x 768
            t_global = masked_mean_pool(txt_tokens, txt_mask)    # B x 768
            v_emb = F.normalize(self.vis_align_proj(v_global), dim=-1)
            t_emb = F.normalize(self.txt_align_proj(t_global), dim=-1)
            align_pair = (v_emb, t_emb)

        # Progressive decoding with visually grounded text passed stage-to-stage
        d16, txt_16 = self.decoder16(vis["f3"], vis["f2"], txt_tokens, txt_mask)
        d8, txt_8 = self.decoder8(d16, vis["f1"], txt_16, txt_mask)
        d4, txt_4 = self.decoder4(d8, vis["f0"], txt_8, txt_mask)

        r2 = self.refine2(d4, vis["skip112"], txt_4, txt_mask)
        r1 = self.refine1(r2, vis["skip224"], txt_4, txt_mask)
        logits = self.outc(r1)

        if self.training:
            target_hw = image.shape[-2:]
            aux = []
            if self.deep_supervision:
                aux = [
                    F.interpolate(self.aux_head4(d4), size=target_hw, mode="bilinear", align_corners=False),
                    F.interpolate(self.aux_head8(d8), size=target_hw, mode="bilinear", align_corners=False),
                    F.interpolate(self.aux_head16(d16), size=target_hw, mode="bilinear", align_corners=False),
                ]
            return {"logits": logits, "aux": aux, "align": align_pair}
        return logits
