import torch


@torch.no_grad()
def compute_dice_iou(
    logits: torch.Tensor,
    targets: torch.Tensor,
    threshold: float = 0.5,
    smooth: float = 1e-5,
) -> tuple[float, float]:
    """Compute batch-mean Dice and IoU from logits and binary targets."""
    preds = (torch.sigmoid(logits) > threshold).float()
    dims = (1, 2, 3)
    inter = (preds * targets).sum(dim=dims)
    pred_sum = preds.sum(dim=dims)
    tgt_sum = targets.sum(dim=dims)

    dice = ((2.0 * inter + smooth) / (pred_sum + tgt_sum + smooth)).mean().item()
    iou = ((inter + smooth) / (pred_sum + tgt_sum - inter + smooth)).mean().item()
    return dice, iou
