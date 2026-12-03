"""
Dataset for Prism text-guided medical image segmentation.

Supports both server folder layouts:
    1. QaTa-COV19:
        root/
          images/   *.png | *.jpg
          masks/    mask_*.png | *.png
          texts.json
    2. MosMedData+ / LViT:
        root/
          img/       *.png | *.tif
          labelcol/  *.png
          *_text.xlsx
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
import torchvision.transforms.functional as TF

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


def swap_left_right(text: str) -> str:
    """Swap left/right directional terms in clinical text when horizontally flipping."""
    text = text.replace("left", "__LEFT__").replace("right", "__RIGHT__")
    text = text.replace("Left", "__CLEFT__").replace("Right", "__CRIGHT__")
    text = text.replace("__LEFT__", "right").replace("__RIGHT__", "left")
    text = text.replace("__CLEFT__", "Right").replace("__CRIGHT__", "Left")
    return text


class PrismDataset(Dataset):
    """2D medical image + binary mask + clinical text prompt dataset."""

    def __init__(
        self,
        root_dir: str,
        image_size: int = 224,
        augment: bool = False,
        imagenet_norm: bool = True,
    ) -> None:
        self.root = Path(root_dir)
        self.size = image_size
        self.augment = augment
        self.imagenet_norm = imagenet_norm

        self.img_dir = self._find_dir(["images", "img"])
        self.mask_dir = self._find_dir(["masks", "labelcol"])
        self.texts = self._load_texts()

        self.samples: list[tuple[Path, Path, str]] = []
        for img_path in sorted(self.img_dir.iterdir()):
            if img_path.suffix.lower() not in (".png", ".jpg", ".jpeg", ".tif", ".tiff"):
                continue
            mask_path = self._find_mask(img_path.stem)
            if mask_path is None:
                continue
            text = self._get_text(img_path.name, mask_path.name)
            self.samples.append((img_path, mask_path, text))

    def _find_dir(self, candidates: list[str]) -> Path:
        for name in candidates:
            path = self.root / name
            if path.exists():
                return path
        raise FileNotFoundError(f"None of {candidates} found in {self.root}")

    def _find_mask(self, stem: str) -> Optional[Path]:
        for prefix in ("", "mask_"):
            for ext in (".png", ".tif", ".tiff"):
                path = self.mask_dir / f"{prefix}{stem}{ext}"
                if path.exists():
                    return path
        return None

    def _load_texts(self) -> dict[str, str]:
        json_file = self.root / "texts.json"
        if json_file.exists():
            with open(json_file, "r", encoding="utf-8") as f:
                return json.load(f)

        xlsx_files = list(self.root.glob("*_text.xlsx")) + list(self.root.glob("*_text.xls"))
        if xlsx_files:
            import pandas as pd

            df = pd.read_excel(xlsx_files[0])
            texts: dict[str, str] = {}
            for _, row in df.iterrows():
                img_name = str(row.iloc[0])
                desc = str(row.iloc[1]) if len(row) > 1 else ""
                texts[img_name] = desc.strip()
            return texts

        print(f"Warning: No text annotations found in {self.root}")
        return {}

    def _get_text(self, img_name: str, mask_name: str) -> str:
        for key in (
            img_name,
            mask_name,
            f"mask_{img_name}",
            img_name.rsplit(".", 1)[0],
            mask_name.rsplit(".", 1)[0],
        ):
            if key in self.texts:
                return str(self.texts[key])
        return ""

    @staticmethod
    def _swap_left_right(text: str) -> str:
        return swap_left_right(text)

    def _augment(
        self, image: torch.Tensor, mask: torch.Tensor, text: str
    ) -> tuple[torch.Tensor, torch.Tensor, str]:
        # Text-consistent horizontal flip (preserves upper/lower; swaps left/right in text)
        if random.random() > 0.5:
            image = torch.flip(image, dims=[2])
            mask = torch.flip(mask, dims=[2])
            text = self._swap_left_right(text)

        # Mild affine (small rotation + scale) — preserves upper/lower/left/right semantics
        if random.random() > 0.5:
            angle = random.uniform(-15.0, 15.0)
            scale = random.uniform(0.9, 1.1)
            image = TF.affine(
                image, angle=angle, translate=[0, 0], scale=scale, shear=[0.0],
                interpolation=TF.InterpolationMode.BILINEAR,
            )
            mask = TF.affine(
                mask, angle=angle, translate=[0, 0], scale=scale, shear=[0.0],
                interpolation=TF.InterpolationMode.NEAREST,
            )

        if random.random() > 0.5:
            brightness = random.uniform(0.85, 1.15)
            contrast = random.uniform(0.85, 1.15)
            image = TF.adjust_brightness(image, brightness)
            image = TF.adjust_contrast(image, contrast)

        return image, mask, text

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, object]:
        img_path, mask_path, text = self.samples[idx]

        image = cv2.imread(str(img_path))
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = cv2.resize(image, (self.size, self.size), interpolation=cv2.INTER_LINEAR)

        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        mask = cv2.resize(mask, (self.size, self.size), interpolation=cv2.INTER_NEAREST)
        mask = (mask > 0).astype(np.float32)

        img_t = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0
        mask_t = torch.from_numpy(mask).unsqueeze(0)

        if self.augment:
            img_t, mask_t, text = self._augment(img_t, mask_t, text)

        if self.imagenet_norm:
            img_t = (img_t - IMAGENET_MEAN) / IMAGENET_STD

        return {
            "image": img_t,
            "mask": mask_t,
            "text": text,
            "path": str(img_path),
        }


def get_dataloader(
    root_dir: str,
    batch_size: int = 16,
    image_size: int = 224,
    augment: bool = False,
    shuffle: bool = False,
    num_workers: int = 4,
    imagenet_norm: bool = True,
) -> DataLoader:
    ds = PrismDataset(
        root_dir=root_dir,
        image_size=image_size,
        augment=augment,
        imagenet_norm=imagenet_norm,
    )
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=shuffle and len(ds) >= batch_size,
    )
