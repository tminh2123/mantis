import torch


@torch.no_grad()
def compute_dice_iou(
    logits: torch.Tensor,
    targets: torch.Tensor,
    threshold: float = 0.5,
    smooth: float = 1e-5,
) -> tuple[float, float]:
    """Compute batch-mean per-sample (macro) Dice and IoU."""
    preds = (torch.sigmoid(logits) > threshold).float()
    dims = (1, 2, 3)
    inter = (preds * targets).sum(dim=dims)
    pred_sum = preds.sum(dim=dims)
    tgt_sum = targets.sum(dim=dims)

    dice = ((2.0 * inter + smooth) / (pred_sum + tgt_sum + smooth)).mean().item()
    iou = ((inter + smooth) / (pred_sum + tgt_sum - inter + smooth)).mean().item()
    return dice, iou


class SegmentationMetricMeter:
    """Tracks both per-sample (macro) and global (micro) Dice & IoU across an epoch."""

    def __init__(self, threshold: float = 0.5, smooth: float = 1e-5) -> None:
        self.threshold = threshold
        self.smooth = smooth
        self.reset()

    def reset(self) -> None:
        self.macro_dice_sum = 0.0
        self.macro_iou_sum = 0.0
        self.count = 0
        self.global_inter = 0.0
        self.global_pred = 0.0
        self.global_tgt = 0.0

    @torch.no_grad()
    def update(self, logits: torch.Tensor, targets: torch.Tensor) -> None:
        preds = (torch.sigmoid(logits) > self.threshold).float()
        dims = (1, 2, 3)
        inter = (preds * targets).sum(dim=dims)
        pred_sum = preds.sum(dim=dims)
        tgt_sum = targets.sum(dim=dims)

        dice_per_sample = (2.0 * inter + self.smooth) / (pred_sum + tgt_sum + self.smooth)
        iou_per_sample = (inter + self.smooth) / (pred_sum + tgt_sum - inter + self.smooth)

        self.macro_dice_sum += dice_per_sample.sum().item()
        self.macro_iou_sum += iou_per_sample.sum().item()
        self.count += preds.size(0)

        self.global_inter += inter.sum().item()
        self.global_pred += pred_sum.sum().item()
        self.global_tgt += tgt_sum.sum().item()

    def compute(self) -> dict[str, float]:
        n = max(1, self.count)
        gdice = (2.0 * self.global_inter + self.smooth) / (self.global_pred + self.global_tgt + self.smooth)
        giou = (self.global_inter + self.smooth) / (
            self.global_pred + self.global_tgt - self.global_inter + self.smooth
        )
        return {
            "dice": self.macro_dice_sum / n,
            "iou": self.macro_iou_sum / n,
            "gdice": gdice,
            "giou": giou,
        }
