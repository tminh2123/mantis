#!/usr/bin/env python3
"""Training & Evaluation entry point for Prism Dual-Domain Text-Guided Segmentation."""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import random
import sys
import tempfile
import time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

os.environ["TOKENIZERS_PARALLELISM"] = "false"

import cv2
import numpy as np
import torch
import torch.nn as nn
import yaml
from torch.optim.lr_scheduler import LambdaLR
from tqdm import tqdm
from transformers import AutoTokenizer

from datasets import get_dataloader, swap_left_right
from models import PrismLoss, PrismUNet
from utils import SegmentationMetricMeter, compute_dice_iou


class ModelEMA:
    """Exponential Moving Average over trainable parameters only (skips frozen BERT)."""

    def __init__(self, model: nn.Module, decay: float = 0.995) -> None:
        self.decay = decay
        self.steps = 0
        self._params: list[tuple[str, torch.Tensor]] = [
            (name, p) for name, p in model.named_parameters() if p.requires_grad
        ]
        self.shadow: dict[str, torch.Tensor] = {
            name: p.detach().clone() for name, p in self._params
        }
        self._shadow_list: list[torch.Tensor] = [self.shadow[name] for name, _ in self._params]
        self._param_list: list[torch.Tensor] = [p for _, p in self._params]

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.steps += 1
        d = min(self.decay, (1.0 + self.steps) / (10.0 + self.steps))
        if not self._shadow_list:
            return
        torch._foreach_mul_(self._shadow_list, d)
        torch._foreach_add_(self._shadow_list, [p.detach() for p in self._param_list], alpha=1.0 - d)

    @contextmanager
    def apply_to(self, model: nn.Module):
        backup = [p.detach().clone() for p in self._param_list]
        for p, s in zip(self._param_list, self._shadow_list):
            p.data.copy_(s)
        try:
            yield
        finally:
            for p, b in zip(self._param_list, backup):
                p.data.copy_(b)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


BAR_FORMAT = "{desc} |{bar:22}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}] {postfix}"


class TqdmLoggingHandler(logging.StreamHandler):
    """StreamHandler that writes via tqdm.write() so logs never collide with progress bars."""

    def emit(self, record: logging.LogRecord) -> None:
        try:
            msg = self.format(record)
            tqdm.write(msg, file=self.stream)
            self.flush()
        except Exception:
            self.handleError(record)


def setup_logger(log_path: Path) -> logging.Logger:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("prism")
    logger.setLevel(logging.INFO)
    logger.handlers = []

    fmt_console = logging.Formatter("%(asctime)s - %(message)s", "%H:%M:%S")
    fmt_file = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")

    ch = TqdmLoggingHandler(sys.stdout)
    ch.setFormatter(fmt_console)
    fh = logging.FileHandler(log_path, mode="w", encoding="utf-8")
    fh.setFormatter(fmt_file)

    logger.addHandler(ch)
    logger.addHandler(fh)
    return logger


def build_model(mcfg: dict, pretrained_override: bool | None = None) -> PrismUNet:
    pretrained = mcfg.get("pretrained", True) if pretrained_override is None else pretrained_override
    return PrismUNet(
        vision_type=mcfg["vision_type"],
        bert_type=mcfg["bert_type"],
        num_classes=mcfg["num_classes"],
        bilinear=mcfg.get("bilinear", False),
        pretrained=pretrained,
        deep_supervision=mcfg.get("deep_supervision", True),
        align_dim=mcfg.get("align_dim", 256),
        dropout=float(mcfg.get("dropout", 0.15)),
        text_mask_rate=float(mcfg.get("text_mask_rate", 0.15)),
    )


def build_scheduler(optimizer: torch.optim.Optimizer, tcfg: dict) -> LambdaLR:
    warmup = max(0, int(tcfg.get("warmup_epochs", 5)))
    t_max = max(warmup + 1, int(tcfg.get("cosine_t_max", tcfg["epochs"])))
    min_ratio = 1e-6 / max(1e-6, float(tcfg["lr"]))

    def lr_lambda(epoch: int) -> float:
        if warmup > 0 and epoch < warmup:
            return float(epoch + 1) / float(warmup)
        progress = min(1.0, float(epoch - warmup) / float(max(1, t_max - warmup)))
        return min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * progress))

    return LambdaLR(optimizer, lr_lambda=lr_lambda)


def build_optimizer(model: PrismUNet, tcfg: dict) -> torch.optim.Optimizer:
    lr = float(tcfg["lr"])
    bb_scale = float(tcfg.get("backbone_lr_scale", 0.1))
    wd = float(tcfg.get("weight_decay", 1e-4))

    backbone_params, other_params = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith("vision_encoder.backbone"):
            backbone_params.append(p)
        else:
            other_params.append(p)

    return torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": lr * bb_scale},
            {"params": other_params, "lr": lr},
        ],
        weight_decay=wd,
    )


def tokenize_batch(
    texts: list[str],
    tokenizer,
    max_len: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    encoded = tokenizer(
        list(texts),
        padding=True,
        truncation=True,
        max_length=max_len,
        return_tensors="pt",
    )
    return encoded["input_ids"].to(device), encoded["attention_mask"].to(device)


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader,
    tokenizer,
    max_token_len: int,
    criterion: nn.Module,
    device: torch.device,
    desc: str = "Val",
    use_tta: bool = False,
) -> dict[str, float]:
    model.eval()
    total_loss, count = 0.0, 0
    meter = SegmentationMetricMeter()

    pbar = tqdm(
        loader,
        desc=desc,
        leave=False,
        dynamic_ncols=True,
        bar_format=BAR_FORMAT,
        file=sys.stdout,
    )
    for batch in pbar:
        images = batch["image"].to(device, non_blocking=True)
        masks = batch["mask"].to(device, non_blocking=True)
        input_ids, attn_mask = tokenize_batch(batch["text"], tokenizer, max_token_len, device)

        logits = model(images, input_ids=input_ids, attention_mask=attn_mask)
        if use_tta:
            flipped_texts = [swap_left_right(t) for t in batch["text"]]
            f_ids, f_mask = tokenize_batch(flipped_texts, tokenizer, max_token_len, device)
            logits_flip = model(torch.flip(images, dims=[3]), input_ids=f_ids, attention_mask=f_mask)
            logits = 0.5 * (logits + torch.flip(logits_flip, dims=[3]))

        loss = criterion(logits, masks)
        meter.update(logits, masks)

        bsz = images.size(0)
        total_loss += loss.item() * bsz
        count += bsz
        cur = meter.compute()
        pbar.set_postfix_str(
            f"loss={total_loss / max(1, count):.4f} | dice={cur['dice'] * 100:5.2f}% | gdice={cur['gdice'] * 100:5.2f}%"
        )

    metrics = meter.compute()
    metrics["loss"] = total_loss / max(1, count)
    return metrics


def train_and_eval(cfg: dict, tag: str) -> None:
    set_seed(cfg["project"].get("seed", 922))
    dcfg, mcfg, tcfg = cfg["data"], cfg["model"], cfg["train"]
    dataset_name = cfg["project"].get("dataset", "qata")
    out_root = Path(tcfg.get("output_dir", "output"))
    ckpt_dir = out_root / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt = ckpt_dir / f"{dataset_name}_{tag}_best.pth"

    logger = setup_logger(out_root / "logs" / f"{dataset_name}_{tag}.log")
    sep = "=" * 100
    sub = "-" * 100
    logger.info(sep)
    logger.info(f"  PRISM TRAINING | dataset={dataset_name} | tag={tag} | {datetime.now():%Y-%m-%d %H:%M:%S}")
    logger.info(sub)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = bool(tcfg.get("amp", True)) and device.type == "cuda"
    max_token_len = int(dcfg.get("max_token_len", 32))
    imagenet_norm = bool(dcfg.get("imagenet_norm", True))

    tokenizer = AutoTokenizer.from_pretrained(mcfg["bert_type"])

    train_loader = get_dataloader(
        dcfg["train_dir"],
        batch_size=tcfg["batch_size"],
        image_size=dcfg["image_size"],
        augment=True,
        shuffle=True,
        num_workers=dcfg["num_workers"],
        imagenet_norm=imagenet_norm,
    )
    val_loader = get_dataloader(
        dcfg["val_dir"],
        batch_size=tcfg["batch_size"],
        image_size=dcfg["image_size"],
        augment=False,
        shuffle=False,
        num_workers=dcfg["num_workers"],
        imagenet_norm=imagenet_norm,
    )

    model = build_model(mcfg).to(device)
    criterion = PrismLoss(
        bce_weight=tcfg["bce_weight"],
        ds_weights=tcfg.get("ds_weights", [1.0, 0.4, 0.2, 0.1]),
        align_weight=tcfg.get("align_weight", 0.1),
    )
    optimizer = build_optimizer(model, tcfg)
    scheduler = build_scheduler(optimizer, tcfg)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    ema_decay = float(tcfg.get("ema_decay", 0.995))
    ema = ModelEMA(model, decay=ema_decay) if ema_decay > 0 else None

    trainable_m = sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6
    frozen_m = sum(p.numel() for p in model.parameters() if not p.requires_grad) / 1e6
    logger.info(
        f"  Device: {device} | AMP: {use_amp} | EMA: {ema_decay if ema else 'off'} | "
        f"Trainable: {trainable_m:.2f}M | Frozen: {frozen_m:.2f}M"
    )
    logger.info(
        f"  Samples: Train={len(train_loader.dataset)} | Val={len(val_loader.dataset)} | "
        f"Epochs: {tcfg['epochs']} | Batch: {tcfg['batch_size']} | LR: {tcfg['lr']:.1e}"
    )
    logger.info(sep)

    best_score = 0.0
    no_improve = 0
    patience = int(tcfg.get("patience", 25))
    grad_clip = float(tcfg.get("grad_clip", 1.0))
    total_epochs = int(tcfg["epochs"])

    for epoch in range(1, total_epochs + 1):
        t0 = time.time()
        model.train()
        tr_loss, tr_count = 0.0, 0
        tr_meter = SegmentationMetricMeter()
        cur_lr = optimizer.param_groups[-1]["lr"]

        pbar = tqdm(
            train_loader,
            desc=f"Ep {epoch:03d}/{total_epochs:03d} [Train]",
            leave=False,
            dynamic_ncols=True,
            bar_format=BAR_FORMAT,
            file=sys.stdout,
        )
        for batch in pbar:
            images = batch["image"].to(device, non_blocking=True)
            masks = batch["mask"].to(device, non_blocking=True)
            input_ids, attn_mask = tokenize_batch(batch["text"], tokenizer, max_token_len, device)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                outputs = model(images, input_ids=input_ids, attention_mask=attn_mask)
                loss = criterion(outputs, masks)

            scaler.scale(loss).backward()
            if grad_clip > 0:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
            if ema is not None:
                ema.update(model)

            logits = outputs["logits"] if isinstance(outputs, dict) else outputs
            tr_meter.update(logits.detach(), masks)
            bsz = images.size(0)
            tr_loss += loss.item() * bsz
            tr_count += bsz
            cur_tr = tr_meter.compute()
            pbar.set_postfix_str(
                f"loss={tr_loss / max(1, tr_count):.4f} | dice={cur_tr['dice'] * 100:5.2f}% | "
                f"iou={cur_tr['iou'] * 100:5.2f}% | lr={cur_lr:.2e}"
            )

        scheduler.step()
        val_desc = f"Ep {epoch:03d}/{total_epochs:03d} [Val]  "
        if ema is not None:
            with ema.apply_to(model):
                val_metrics = evaluate(
                    model, val_loader, tokenizer, max_token_len, criterion, device, desc=val_desc
                )
        else:
            val_metrics = evaluate(
                model, val_loader, tokenizer, max_token_len, criterion, device, desc=val_desc
            )

        elapsed = time.time() - t0
        tr_metrics = tr_meter.compute()
        val_score = 0.5 * (val_metrics["dice"] + val_metrics["gdice"])
        is_best = val_score > best_score
        star = "  ★ BEST" if is_best else ""

        logger.info(
            f"Ep {epoch:03d}/{total_epochs:03d} ({elapsed:5.1f}s | lr={cur_lr:.2e}) | "
            f"Tr   loss={tr_loss / max(1, tr_count):.4f}  dice={tr_metrics['dice'] * 100:5.2f}%  "
            f"gdice={tr_metrics['gdice'] * 100:5.2f}%  iou={tr_metrics['iou'] * 100:5.2f}%"
        )
        logger.info(
            f"                                    | "
            f"Val  loss={val_metrics['loss']:.4f}  dice={val_metrics['dice'] * 100:5.2f}%  "
            f"gdice={val_metrics['gdice'] * 100:5.2f}%  iou={val_metrics['iou'] * 100:5.2f}%  "
            f"giou={val_metrics['giou'] * 100:5.2f}%  score={val_score * 100:5.2f}%{star}"
        )

        if is_best:
            best_score = val_score
            no_improve = 0
            if ema is not None:
                with ema.apply_to(model):
                    state = {k: v.cpu() for k, v in model.state_dict().items()}
            else:
                state = {k: v.cpu() for k, v in model.state_dict().items()}
            torch.save(
                {
                    "epoch": epoch,
                    "model": state,
                    "val_dice": val_metrics["dice"],
                    "val_gdice": val_metrics["gdice"],
                    "val_score": best_score,
                    "config": cfg,
                },
                best_ckpt,
            )
        else:
            no_improve += 1
            if no_improve >= patience:
                logger.info(f"Early stopping at epoch {epoch} (no improvement for {patience} epochs).")
                break

    # Final evaluation on test set using best checkpoint
    if Path(dcfg["test_dir"]).exists() and best_ckpt.exists():
        ckpt = torch.load(best_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        test_loader = get_dataloader(
            dcfg["test_dir"],
            batch_size=tcfg["batch_size"],
            image_size=dcfg["image_size"],
            augment=False,
            shuffle=False,
            num_workers=dcfg["num_workers"],
            imagenet_norm=imagenet_norm,
        )
        test_metrics = evaluate(
            model, test_loader, tokenizer, max_token_len, criterion, device, desc="[Test]   "
        )
        logger.info(sep)
        logger.info(
            f"  [TEST]     best_epoch={ckpt['epoch']:03d} | "
            f"dice={test_metrics['dice'] * 100:5.2f}% | gdice={test_metrics['gdice'] * 100:5.2f}% | "
            f"iou={test_metrics['iou'] * 100:5.2f}% | giou={test_metrics['giou'] * 100:5.2f}%"
        )
        if bool(tcfg.get("use_tta", True)):
            tta_metrics = evaluate(
                model, test_loader, tokenizer, max_token_len, criterion, device,
                desc="[Test+TTA]", use_tta=True,
            )
            logger.info(
                f"  [TEST+TTA] best_epoch={ckpt['epoch']:03d} | "
                f"dice={tta_metrics['dice'] * 100:5.2f}% | gdice={tta_metrics['gdice'] * 100:5.2f}% | "
                f"iou={tta_metrics['iou'] * 100:5.2f}% | giou={tta_metrics['giou'] * 100:5.2f}%"
            )
        logger.info(sep)


def eval_only(cfg: dict, ckpt_path: str) -> None:
    dcfg, mcfg, tcfg = cfg["data"], cfg["model"], cfg["train"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(mcfg["bert_type"])
    model = build_model(mcfg, pretrained_override=False).to(device)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"] if "model" in ckpt else ckpt)

    criterion = PrismLoss(
        bce_weight=tcfg["bce_weight"],
        ds_weights=tcfg.get("ds_weights", [1.0, 0.4, 0.2, 0.1]),
        align_weight=0.0,
    )
    test_loader = get_dataloader(
        dcfg["test_dir"],
        batch_size=tcfg["batch_size"],
        image_size=dcfg["image_size"],
        augment=False,
        shuffle=False,
        num_workers=dcfg["num_workers"],
        imagenet_norm=bool(dcfg.get("imagenet_norm", True)),
    )
    metrics = evaluate(
        model, test_loader, tokenizer, int(dcfg.get("max_token_len", 32)), criterion, device,
        desc="[Eval]", use_tta=bool(tcfg.get("use_tta", False)),
    )
    print(
        f"[EVAL] ckpt={ckpt_path} | dice={metrics['dice'] * 100:.2f}% | "
        f"gdice={metrics['gdice'] * 100:.2f}% | iou={metrics['iou'] * 100:.2f}% | "
        f"giou={metrics['giou'] * 100:.2f}%"
    )


def dry_run(cfg: dict) -> None:
    """Offline end-to-end check: synthetic QaTa dataset + DataLoader + PrismUNet + PrismLoss."""
    mcfg, tcfg, dcfg = cfg["model"], cfg["train"], cfg["data"]
    img_size = int(dcfg["image_size"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        (tmp_path / "images").mkdir()
        (tmp_path / "masks").mkdir()
        texts = {}
        for i in range(4):
            img = np.random.randint(0, 255, (img_size, img_size, 3), dtype=np.uint8)
            msk = np.random.randint(0, 2, (img_size, img_size), dtype=np.uint8) * 255
            cv2.imwrite(str(tmp_path / "images" / f"sample_{i}.png"), img)
            cv2.imwrite(str(tmp_path / "masks" / f"mask_sample_{i}.png"), msk)
            texts[f"sample_{i}.png"] = "Bilateral lower lobe pulmonary infection on left lung"
        (tmp_path / "texts.json").write_text(json.dumps(texts), encoding="utf-8")

        loader = get_dataloader(str(tmp_path), batch_size=2, image_size=img_size, augment=True, shuffle=True, num_workers=0)
        batch = next(iter(loader))

    model = build_model(mcfg, pretrained_override=False).to(device)
    criterion = PrismLoss(
        bce_weight=tcfg["bce_weight"],
        ds_weights=tcfg.get("ds_weights", [1.0, 0.4, 0.2, 0.1]),
        align_weight=tcfg.get("align_weight", 0.1),
    )
    optimizer = build_optimizer(model, tcfg)

    x = batch["image"].to(device)
    y = batch["mask"].to(device)
    input_ids = torch.randint(0, 1000, (x.size(0), 16), device=device)
    attention_mask = torch.ones((x.size(0), 16), dtype=torch.long, device=device)
    attention_mask[1, 10:] = 0

    model.train()
    optimizer.zero_grad()
    out = model(x, input_ids=input_ids, attention_mask=attention_mask)
    loss = criterion(out, y)
    loss.backward()
    optimizer.step()

    model.eval()
    with torch.no_grad():
        eval_logits = model(x, input_ids=input_ids, attention_mask=attention_mask)
    dice, iou = compute_dice_iou(eval_logits, y)
    print(f"[Dry-Run OK] dataset_batch={tuple(x.shape)} | texts={len(batch['text'])} | logits={tuple(eval_logits.shape)}")
    print(
        f"loss={loss.item():.4f} | aux={len(out['aux'])} | align={out['align'] is not None} | "
        f"dummy dice={dice * 100:.2f}%, iou={iou * 100:.2f}%"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Prism Dual-Domain Text-Guided Segmentation")
    parser.add_argument("--config", type=str, default="configs/qata.yaml")
    parser.add_argument("--tag", type=str, default="baseline", help="Experiment tag for logs & checkpoints")
    parser.add_argument("--eval-only", action="store_true", help="Evaluate checkpoint on test_dir")
    parser.add_argument("--ckpt", type=str, default="", help="Checkpoint path for --eval-only")
    parser.add_argument("--dry-run", action="store_true", help="Run offline end-to-end synthetic check")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.dry_run:
        dry_run(cfg)
    elif args.eval_only:
        if not args.ckpt:
            raise ValueError("--ckpt is required with --eval-only")
        eval_only(cfg, args.ckpt)
    else:
        train_and_eval(cfg, tag=args.tag)


if __name__ == "__main__":
    main()
