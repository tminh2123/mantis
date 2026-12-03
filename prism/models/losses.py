from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceBCELoss(nn.Module):
    """Combined Binary Cross-Entropy (logits) and Soft Dice loss."""

    def __init__(self, bce_weight: float = 0.5, smooth: float = 1e-5) -> None:
        super().__init__()
        self.bce_weight = bce_weight
        self.smooth = smooth
        self.bce = nn.BCEWithLogitsLoss()

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce_loss = self.bce(logits, targets)
        probs = torch.sigmoid(logits)
        dims = (1, 2, 3)
        inter = (probs * targets).sum(dim=dims)
        union = probs.sum(dim=dims) + targets.sum(dim=dims)
        dice_loss = 1.0 - ((2.0 * inter + self.smooth) / (union + self.smooth)).mean()
        return self.bce_weight * bce_loss + (1.0 - self.bce_weight) * dice_loss


class InfoNCEAlignmentLoss(nn.Module):
    """Symmetric Vision-Language InfoNCE loss at bottleneck (with B=1 cosine fallback)."""

    def __init__(self, temperature: float = 0.07) -> None:
        super().__init__()
        self.temperature = temperature

    def forward(self, v_emb: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        b = v_emb.size(0)
        if b < 2:
            return (1.0 - (v_emb * t_emb).sum(dim=-1)).mean()
        logits = torch.matmul(v_emb, t_emb.t()) / self.temperature
        labels = torch.arange(b, device=v_emb.device)
        loss_v2t = F.cross_entropy(logits, labels)
        loss_t2v = F.cross_entropy(logits.t(), labels)
        return 0.5 * (loss_v2t + loss_t2v)


class PrismLoss(nn.Module):
    """Composite loss: Main + Deep Supervision DiceBCE + Bottleneck VL Alignment."""

    def __init__(
        self,
        bce_weight: float = 0.5,
        ds_weights: Sequence[float] = (1.0, 0.4, 0.2, 0.1),
        align_weight: float = 0.1,
    ) -> None:
        super().__init__()
        self.seg_loss = DiceBCELoss(bce_weight=bce_weight)
        self.align_loss = InfoNCEAlignmentLoss()
        self.ds_weights = list(ds_weights)
        self.align_weight = align_weight

    def forward(
        self,
        outputs: torch.Tensor | dict[str, object],
        targets: torch.Tensor,
    ) -> torch.Tensor:
        if not isinstance(outputs, dict):
            return self.seg_loss(outputs, targets)

        logits = outputs["logits"]
        total = self.ds_weights[0] * self.seg_loss(logits, targets)

        for idx, aux_pred in enumerate(outputs.get("aux", []), start=1):
            w = self.ds_weights[idx] if idx < len(self.ds_weights) else 0.1
            total = total + w * self.seg_loss(aux_pred, targets)

        align_pair = outputs.get("align")
        if align_pair is not None and self.align_weight > 0.0:
            v_emb, t_emb = align_pair
            total = total + self.align_weight * self.align_loss(v_emb, t_emb)

        return total
