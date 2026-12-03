Đây là codebase của một paper repo nghiên cứu. Hãy đọc kỹ cấu trúc, config và code dưới đây.

YÊU CẦU:
1. CHƯA viết code hoàn chỉnh vội.
2. Phân tích luồng chạy chính và hỏi lại tôi những điểm chưa rõ (tensor shape 2D/3D, loss, config YAML).
3. Thảo luận để chốt phương án.
4. Khi tôi nói "CHỐT", hãy xuất toàn bộ kế hoạch thành một block Markdown (plan.md) ghi rõ từng file/hàm cần sửa và lệnh test để giao cho coding agent thực thi.

---

## Repository Structure (`iris`)
```text
iris/
├── configs
│   ├── mosmed.yaml
│   └── qata.yaml
├── datasets
│   ├── __init__.py
│   └── dataset.py
├── docs
│   ├── analysis-report.md
│   ├── delta-bcam-formulation.md
│   └── idea.md
├── models
│   ├── __init__.py
│   ├── iris.py
│   └── losses.py
├── scripts
│   ├── ablation_text.py
│   ├── analyze_dice_distribution.py
│   ├── analyze_dice.py
│   ├── analyze_laterality.py
│   ├── analyze_prediction_confusion.py
│   ├── analyze_prediction_errors.py
│   ├── analyze_text_gt_consistency.py
│   ├── analyze_text.py
│   ├── analyze_tokens.py
│   ├── eval_with_pa_flip.py
│   ├── example.sh
│   ├── visualize_attention.py
│   ├── visualize_worst.py
│   └── visualize.py
├── utils
│   ├── __init__.py
│   ├── logger.py
│   └── metrics.py
├── README.md
└── run.py
```

---

## Source Files

### `configs/mosmed.yaml`
```yaml
# IRIS Configuration - MosMedData+ Dataset

project:
  name: iris
  dataset: mosmed
  seed: 922

data:
  train_dir: "../../../dataset/MosMedDataPlus/Train_Folder"
  val_dir: "../../../dataset/MosMedDataPlus/Val_Folder"
  test_dir: "../../../dataset/MosMedDataPlus/Test_Folder"
  image_size: 224
  num_workers: 4

model:
  visual_encoder: "cnn"
  text_encoder: "clip"
  fusion: "bcam"
  base_channel: 64
  num_heads: 8
  expansion: 4
  dropout: 0.5
  max_token_len: 18
  deep_supervision: true

train:
  epochs: 300
  batch_size: 32
  lr: 3.0e-4  # Lower LR for MosMed
  weight_decay: 1.0e-4
  visual_lr_scale: 0.1
  bce_weight: 0.5
  grad_clip: 1.0
  loss_weights: [0.5, 0.2, 0.15, 0.1, 0.05]
  patience: 20
```

### `configs/qata.yaml`
```yaml
# IRIS Configuration - QaTa-COV19 Dataset
#
# Examples:
#   python run.py --config configs/qata.yaml --tag baseline
#   python run.py --config configs/qata.yaml --tag best \
#     --visual resnet --pretrained path/to/medklip.pth \
#     --text clinicalbert --fusion bifmd --num_heads 8 --expansion 4

project:
  name: iris
  dataset: qata
  seed: 922

data:
  train_dir: "../../../dataset/QaTa-COV19/QaTa-COV19-v2/c2seg/train"
  val_dir: "../../../dataset/QaTa-COV19/QaTa-COV19-v2/c2seg/val"
  test_dir: "../../../dataset/QaTa-COV19/QaTa-COV19-v2/c2seg/test"
  image_size: 224
  num_workers: 4

model:
  visual_encoder: "cnn"
  text_encoder: "clip"
  fusion: "bcam"
  base_channel: 64
  num_heads: 8
  expansion: 4
  dropout: 0.5
  max_token_len: 32
  deep_supervision: true

train:
  epochs: 300
  batch_size: 32
  lr: 1.0e-3
  weight_decay: 1.0e-4
  visual_lr_scale: 0.1
  bce_weight: 0.5
  grad_clip: 1.0
  loss_weights: [0.5, 0.2, 0.15, 0.1, 0.05]
  patience: 20
```

### `datasets/__init__.py`
```python
from .dataset import IRISDataset, get_dataloader

__all__ = ['IRISDataset', 'get_dataloader']
```

### `datasets/dataset.py`
```python
"""
Dataset for IRIS segmentation task.
Ported from C2Seg dataset.

Supports folder structures:
    1. QaTa-COV19 style:
        root/
          images/   *.png | *.jpg
          masks/    mask_*.png
          texts.json

    2. MosMedData+/LViT style:
        root/
          img/       *.png | *.tif
          labelcol/  *.png
          *_text.xlsx
"""

import json
import os
from pathlib import Path
import random
from typing import List, Tuple, Optional

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader


class IRISDataset(Dataset):
    """Medical image segmentation dataset with text prompts."""
    
    def __init__(
        self,
        root_dir: str,
        image_size: int = 224,
        augment: bool = False,
    ):
        self.root = Path(root_dir)
        self.size = image_size
        self.augment = augment

        # Find image and mask directories
        self.img_dir = self._find_dir(['images', 'img'])
        self.mask_dir = self._find_dir(['masks', 'labelcol'])
        
        # Load text mapping
        self.texts = self._load_texts()

        # Collect samples
        self.samples = []
        for img_path in sorted(self.img_dir.iterdir()):
            if img_path.suffix.lower() not in ('.png', '.jpg', '.jpeg', '.tif', '.tiff'):
                continue
            mask_path = self._find_mask(img_path.stem)
            if mask_path is None:
                continue
            text = self._get_text(img_path.name, mask_path.name)
            self.samples.append((img_path, mask_path, text))

    def _find_dir(self, candidates: List[str]) -> Path:
        """Find first existing directory from candidates."""
        for name in candidates:
            path = self.root / name
            if path.exists():
                return path
        raise FileNotFoundError(f"None of {candidates} found in {self.root}")

    def _find_mask(self, stem: str) -> Optional[Path]:
        """Find mask file with various naming conventions."""
        for prefix in ['', 'mask_']:
            for ext in ['.png', '.tif', '.tiff']:
                path = self.mask_dir / f"{prefix}{stem}{ext}"
                if path.exists():
                    return path
        return None

    def _load_texts(self) -> dict:
        """Load text annotations from json or xlsx."""
        # Try JSON first
        json_file = self.root / "texts.json"
        if json_file.exists():
            with open(json_file) as f:
                return json.load(f)
        
        # Try Excel (LViT format)
        xlsx_files = list(self.root.glob("*_text.xlsx")) + list(self.root.glob("*_text.xls"))
        if xlsx_files:
            import pandas as pd
            df = pd.read_excel(xlsx_files[0])
            texts = {}
            for _, row in df.iterrows():
                img_name = str(row.iloc[0])
                desc = str(row.iloc[1]) if len(row) > 1 else ""
                texts[img_name] = desc.strip()
            return texts
        
        print(f"Warning: No text annotations found in {self.root}")
        return {}

    def _get_text(self, img_name: str, mask_name: str) -> str:
        """Get text for image, trying multiple key formats."""
        for key in [img_name, mask_name, f"mask_{img_name}", 
                    img_name.replace('.png', ''), mask_name.replace('.png', '')]:
            if key in self.texts:
                return self.texts[key]
        return ""

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        img_path, mask_path, text = self.samples[idx]

        # Load image
        image = cv2.imread(str(img_path))
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = cv2.resize(image, (self.size, self.size))
        
        # Load mask
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        mask = cv2.resize(mask, (self.size, self.size))
        
        # Binarize mask
        mask[mask <= 0] = 0
        mask[mask > 0] = 1

        # Convert to tensors
        image = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0
        mask = torch.from_numpy(mask).float().unsqueeze(0)  # [1, H, W]

        # Augmentation
        if self.augment:
            if random.random() > 0.5:
                image, mask, text = self._random_rot_flip(image, mask, text)
            if random.random() > 0.5:
                image, mask = self._random_rotate(image, mask)

        # Normalize image (ImageNet stats)
        # mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        # std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
        # image = (image - mean) / std

        return {
            'image': image,
            'mask': mask,
            'text': text,
            'path': str(img_path)
        }

    def _swap_left_right(self, text: str) -> str:
        """Swap left/right in text when image is horizontally flipped."""
        # Use placeholder to avoid double swap
        text = text.replace('left', '__LEFT__').replace('right', '__RIGHT__')
        text = text.replace('__LEFT__', 'right').replace('__RIGHT__', 'left')
        return text

    def _random_rot_flip(
        self, 
        image: torch.Tensor, 
        mask: torch.Tensor,
        text: str
    ) -> Tuple[torch.Tensor, torch.Tensor, str]:
        """Random rotation by 0/90/180/270 + random flip with text adjustment."""
        k = random.randint(0, 3)
        image = torch.rot90(image, k, dims=[1, 2])
        mask = torch.rot90(mask, k, dims=[1, 2])
        
        # Rotation doesn't swap left/right (just rotates the whole image)

        if random.random() > 0.5:
            axis = random.choice([1, 2])
            image = torch.flip(image, dims=[axis])
            mask = torch.flip(mask, dims=[axis])
            
            # Only horizontal flip (axis=2) swaps left/right
            if axis == 2:
                text = self._swap_left_right(text)
        
        return image, mask, text

    def _random_rotate(
        self, 
        image: torch.Tensor, 
        mask: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Random small-angle rotation [-30, 30]."""
        import torchvision.transforms.functional as TF
        
        angle = random.uniform(-30, 30)
        
        image = TF.rotate(image, angle, interpolation=TF.InterpolationMode.BILINEAR)
        mask = TF.rotate(mask, angle, interpolation=TF.InterpolationMode.NEAREST)
        
        return image, mask


def get_dataloader(
    root_dir: str,
    batch_size: int,
    image_size: int = 224,
    augment: bool = False,
    shuffle: bool = True,
    num_workers: int = 4,
) -> DataLoader:
    """Create dataloader for a split."""
    
    dataset = IRISDataset(
        root_dir=root_dir,
        image_size=image_size,
        augment=augment,
    )
    
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=shuffle,  # Drop last for training
    )
```

### `docs/analysis-report.md`
```markdown
# IRIS Analysis Report - QaTa-COV19 Dataset

## Current Status

- Best model: MedKLIP + ClinicalBERT + BiFMD (h8_e4)
- Best Dice: 84.61%
- Target: Beat C2Seg paper (85.25%)

---

## 2. Dice Score Distribution

### Statistics

| Metric | Value |
|--------|-------|
| Samples | 2113 |
| Mean | 84.61% |
| Std | 16.68% |
| Median | 90.24% |
| Min | 0.00% |
| Max | 98.81% |

### Percentiles

| Percentile | Dice |
|------------|------|
| 5th | 51.03% |
| 10th | 65.63% |
| 25th | 80.09% |
| 50th (median) | 90.24% |
| 75th | 95.86% |
| 90th | 97.17% |
| 95th | 97.51% |

### Distribution by Range

| Range | Count | Percentage |
|-------|-------|------------|
| Failed (0-10%) | 22 | 1.0% |
| Very Poor (10-30%) | 20 | 0.9% |
| Poor (30-50%) | 59 | 2.8% |
| Below Avg (50-70%) | 172 | 8.1% |
| Average (70-85%) | 461 | 21.8% |
| Good (85-95%) | 740 | 35.0% |
| Excellent (95-100%) | 639 | 30.2% |

### Key Observations

1. **Bimodal-ish distribution**: 
   - 65% samples are "Good" or "Excellent" (>85%)
   - But 5% samples are "Poor" or worse (<50%)
   
2. **Mean vs Median gap**: Mean 84.61% < Median 90.24%
   - Left-skewed by ~100 bad samples dragging mean down
   
3. **Worst samples pattern**: All 0% Dice cases are "Unilateral, one infected area"
   - Model fails on small, localized infections
   - These need precise location understanding

4. **Improvement potential**: 
   - Fixing ~100 worst samples (< 50%) could boost mean by 2-3%
   - These are likely text-understanding failures

---

## 3. Dataset Analysis

### Token Statistics (ClinicalBERT)

| Split | Samples | Unique Texts | Duplication |
|-------|---------|--------------|-------------|
| Train | 5716 | 273 | 95.2% |
| Test | 2113 | 197 | 90.7% |

### Token Length Distribution

- Min: 12 tokens
- Max: 21 tokens  
- Mean: 15.9 tokens
- Model max_token_len: 18 (effective: 16)

### Truncation Issue

| Split | Truncated | Percentage |
|-------|-----------|------------|
| Train | 1061 | 18.6% |
| Test | 521 | 24.7% |

Truncated texts are typically the most complex (multiple regions).

### Dataset Quality Issues

1. **Low diversity**: Only 273 unique texts for 5716 samples
2. **High duplication**: 95% samples share text with others
3. **Top 2 texts**: Cover 48% of all data
4. **Typos**: "thrr", "lwoer", "midldle" in original data
5. **Truncation**: 18-25% samples lose location info

---

## 3. Error Analysis - Where Model Goes Wrong

### By Text Category

Analyzed all 2113 test samples by text attributes:

| Category | Samples | Mean Dice | Worst (<50%) |
|----------|---------|-----------|--------------|
| Bilateral | 1675 | 88.2% | 2.0% |
| **Unilateral** | 438 | 70.9% | **15.5%** |
| Two areas | 1594 | 88.8% | 1.8% |
| **One area** | 417 | 70.6% | **15.8%** |
| Both sides | 1666 | 88.3% | 1.9% |
| **Left only** | 238 | 68.9% | **18.9%** |
| Right only | 208 | 72.9% | 11.5% |

Main problem: **"Unilateral, one infected area"** - model fails 15.9% of the time.

### Prediction Confusion (101 worst samples)

Compared what model predicts vs ground truth:

| Type | Correct | Wrong | Wrong Rate |
|------|---------|-------|------------|
| Left/Right | 58 | 15 | 20.5% |
| Upper/Middle/Lower | 53 | 17 | 24.3% |
| Number of regions | 85 | 16 | 15.8% |

Patterns found:
- **Left/Right confusion**: Model predicts left when GT is right (10/15 cases)
- **Vertical confusion**: Model often predicts middle when GT is upper
- **Over-segmentation**: Model predicts 2 regions when GT has 1 (12/16 cases)

### Dataset Quality Check

Checked if text labels match ground truth position:

| Dimension | Consistent | Inconsistent |
|-----------|------------|--------------|
| Left/Right | 97.5% | 2.5% (11 samples) |
| Upper/Middle/Lower | 42.4% | 57.6% (392 samples) |

- Left/right labels are reliable
- Vertical labels don't match well (probably different definition of "upper/middle/lower")

### Key Takeaways

1. Model works well on bilateral/two-area cases (89% dice)
2. Model struggles with single small lesions (71% dice)
3. Model has slight bias toward predicting left side
4. Model tends to over-segment (sees extra regions that don't exist)
5. ~80% of worst cases are correct on position - main issue is missing the lesion entirely

---

## 5. Attention Visualization

### Observations

- Combined attention focuses on image **corners/edges** instead of lung regions
- "left" and "right" tokens have **nearly identical** attention patterns
- Model doesn't differentiate laterality well

### Possible Causes

1. Position embedding bias at corners
2. Text encoder (ClinicalBERT) doesn't capture spatial meaning
3. Cross-attention dominated by visual features

---

## 6. Architecture Experiments

### Linear Memory Attention

| Config | Memory Size | Dice | Delta |
|--------|-------------|------|-------|
| Baseline | 0 | 84.61% | - |
| memory_m64 | 64 | 84.16% | -0.45% |
| memory_m128 | 128 | 83.85% | - |

Linear memory didn't help — may need different approach.

#### Architecture Note

`LinearMemoryAttention` implements a **read-write associative memory** between text and visual features, with O(N) complexity instead of standard O(N²) cross-attention.

**Core idea**: thay vì mỗi visual token attend vào tất cả N text tokens (O(NP) matmul), text tokens trước tiên "write" kiến thức vào một memory matrix nhỏ M có kích thước `memory_size × visual_dim`, rồi visual tokens "read" từ M. Toàn bộ P visual tokens cùng đọc từ M duy nhất → không cần attention map P×N.

**Write step** — text tokens nén vào memory M:
```
K = φ(W_k @ text)        # [B, N, memory_size]  — text keys
V = W_v @ text            # [B, N, visual_dim]   — text values
M = K^T @ V / K.sum(0)   # [B, memory_size, visual_dim]
```
Mỗi trong số `memory_size` slots của M là weighted average của text value vectors, với trọng số là feature map của text key tương ứng. Hiểu như: M slots = M "concepts" được rút trích từ text.

**Read step** — visual tokens query memory:
```
Q = φ(W_q @ visual)   # [B, P, memory_size]  — visual queries
O = Q @ M / Q.sum(-1) # [B, P, visual_dim]   — read output
output = LayerNorm(visual + scale * proj(O))
```
Mỗi visual token đọc một combination của M slots, weighted bởi similarity với query. Không có softmax — dùng kernel approximation.

**Feature map** `φ(x) = ELU(x) + 1`: đảm bảo keys/queries dương để linear attention stable (tránh denominator âm). `scale` learnable khởi tạo 0.1 — residual nhỏ để training ổn định ban đầu.

**Tại sao không hiệu quả (+0, -0.45%)**:

1. **Spatial info lost trong bottleneck**: Text tokens "bilateral infection upper left lung" viết vào M=64 slots theo cơ chế averaging. Thông tin vị trí ("upper", "left") bị pha loãng qua K^T @ V — M chỉ capture semantic concept, không preserve spatial specificity. Cross-attention thông thường vẫn giữ N=18 token riêng lẻ.

2. **Memory capacity không đủ vs task complexity**: Với M=64 slots nhưng có nhiều loại text (bilateral/unilateral × upper/middle/lower × left/right × 1/2/3 areas ≈ 36+ combinations), mỗi slot phải represent nhiều pattern overlap nhau → thông tin mờ.

3. **Write chỉ từ text, không từ visual**: M được build hoàn toàn từ text, không conditioned on visual input. Standard cross-attention: visual query attend vào text key — query adapts theo content ảnh. Ở đây: visual query attend vào memory đã fixed (không depend on image) → less dynamic.

4. **ELU+1 feature map vs softmax**: Linear attention thường kém hơn softmax attention trên task yêu cầu "sharp" focus (segmentation boundary rất localised). `φ` tạo smooth, non-sparse attention — visual tokens đọc diffuse combination thay vì focus vào đúng text token ("left" hay "upper").

**Potential fix**: Thay vì fixed M slots, dùng cross-attention nhưng giảm text token length (truncate sớm hơn, max_len=12 thay vì 18) → giảm memory mà giữ token-level granularity.

---
```

### `docs/delta-bcam-formulation.md`
```markdown
# Delta-BCAM: Linear Associative Delta-Memory with Matched-Filter Readout for Multimodal Medical Image Segmentation

## 1. Problem Formulation: Limitations of Softmax Cross-Attention in BCAM

In the baseline C2Seg framework, multimodal interaction between medical image features and clinical linguistic representations at decoder scale $\omega$ is governed by the Bidirectional Complementary Attention Module (BCAM). Let the spatial visual feature map be denoted as $V \in \mathbb{R}^{P \times C}$, where $P = H_\omega \times W_\omega$ represents the number of spatial pixels and $C$ denotes the channel dimension. Let the clinical textual sequence representation be denoted as $L \in \mathbb{R}^{N \times C}$, where $N$ is the number of linguistic tokens.

BCAM projects both modalities through Kolmogorov-Arnold Network (KAN) layers to generate key and value representations:

$$V_{\text{key}} = \text{KAN}(V), \quad V_{\text{value}} = \text{KAN}(V) \quad \in \mathbb{R}^{P \times C}$$

$$L_{\text{key}} = \text{KAN}(L), \quad L_{\text{value}} = \text{KAN}(L) \quad \in \mathbb{R}^{N \times C}$$

The multimodal affinity matrix $A$ is computed via full dot-product cross-correlation:

$$A = \frac{1}{\sqrt{C}} V_{\text{key}} (L_{\text{key}})^\top \in \mathbb{R}^{P \times N}$$

From this single affinity matrix, two directional representations are derived:

$$A^V = \text{Softmax}_{\text{row}}(A) \in \mathbb{R}^{P \times N}, \quad F_v = A^V L_{\text{value}} \in \mathbb{R}^{P \times C}$$

$$A^L = \text{Softmax}_{\text{col}}(A)^\top \in \mathbb{R}^{N \times P}, \quad F_l = \text{Conv}_{1 \times 1}\big(\text{reshape}(A^L V_{\text{value}})\big) \in \mathbb{R}^{P \times C}$$

While BCAM establishes bidirectional alignment, it exhibits critical theoretical and computational drawbacks:

* **Quadratic Cross-Attention Footprint**: The generation and storage of matrix $A$ incurs $\mathcal{O}(P \cdot N)$ computational complexity and memory overhead. At higher spatial resolutions (large $P$) or when scaling to 3D volumetric scans ($P = D \times H \times W$) and extended clinical reports (large $N$), this footprint poses substantial GPU memory pressure.
* **Diffusion of Rare Clinical Descriptors**: Normalized row-wise softmax across $N$ tokens enforces a weighted convex sum over linguistic concepts. In medical contexts where critical diagnostic indicators (such as subtle margin irregularities or localized ground-glass opacities) are represented by only one or two rare tokens, their signal becomes diffused when averaged against frequent non-discriminative clinical phrasing.
* **Absence of Progressive State Retention**: Every pixel independently computes its dot product with the entire token vocabulary without maintaining an associative memory state of what anatomical anomalies have already been detected across adjacent spatial coordinates.

---

## 2. Mathematical Foundations: Delta Rule and Matched-Filter Readout

To overcome the scaling and diffusion limitations of standard cross-attention, the Delta-BCAM module reformulates multimodal alignment through an online linear associative memory matrix $S \in \mathbb{R}^{d \times d}$.

### 2.1 The Gated Delta Rule

In contrast to conventional additive linear attention mechanisms that continuously accumulate outer products ($S_t = S_{t-1} + k_t^\top v_t$) leading to representation saturation, the Delta rule (Widrow-Hoff learning rule) treats memory updating as an online error-correcting gradient descent step.

Given an input key vector $k_t \in \mathbb{R}^{1 \times d}$ normalized such that $\|k_t\|_2 = 1$, and target value vector $v_t \in \mathbb{R}^{1 \times d}$, the reconstruction loss on the current memory state is formulated as:

$$\mathcal{L}_t(S) = \frac{1}{2} \| k_t S - v_t \|_2^2$$

Evaluating the gradient of $\mathcal{L}_t$ with respect to the state matrix $S$ yields:

$$\nabla_S \mathcal{L}_t(S) = k_t^\top (k_t S - v_t)$$

Performing a step of gradient descent with a unit learning rate produces the Delta update rule:

$$S_t = S_{t-1} - k_t^\top (k_t S_{t-1} - v_t) = \left(\mathbf{I} - k_t^\top k_t\right) S_{t-1} + k_t^\top v_t$$

By defining the effective write error $\tilde{v}_t$ as:

$$\tilde{v}_t = v_t - k_t S_{t-1}$$

the update decomposes into two explicit mathematical phases:

$$S_t = S_{t-1} + k_t^\top \tilde{v}_t$$

* **Contraction / Erasure Phase**: The projection operator $(\mathbf{I} - k_t^\top k_t)$ contracts the memory state along the subspace spanned by $k_t$, explicitly purging obsolete or redundant associations stored under that key.
* **Innovation / Write Phase**: The outer product $k_t^\top \tilde{v}_t$ injects solely the unpredicted novelty vector $\tilde{v}_t$ into memory. If the state already reconstructs the incoming value accurately ($k_t S_{t-1} \approx v_t$), $\tilde{v}_t \to 0$ and the memory remains stable.

### 2.2 Sensitivity-Allocated Gating and Matched-Filter Readout

In recurrent gating architectures, state dynamics are governed by channel-wise decay factors $\alpha_t \in (0, 1)^d$, erase gates $b_t \in (0, 1)^d$, and write gates $w_t \in (0, 1)^d$:

$$S_t = \left(\mathbf{I} - k_t^\top (b_t \odot k_t)\right) \text{Diag}(\alpha_t) S_{t-1} + k_t^\top (w_t \odot v_t)$$

Theoretical analysis of the Delta recurrence establishes that state trajectories are substantially more sensitive to perturbations in the write pathway than in the erasure pathway. Because key activations after non-linear gating concentrate on a sparse subset of coordinates (approximately 5% of channels), the effective contraction rank is strictly bounded. Consequently, the erase parameterization can be constrained to a low-rank subspace while reserving full expressivity for the write transformations.

Furthermore, state channels decay at heterogeneous rates $\alpha_{t, j}$. Over long recurrence sequences, slow-decaying channels accumulate norm energies orders of magnitude larger than fast-decaying channels, introducing severe row-energy imbalance. To ensure that readout queries extract unbiased associative signals without prematurely triggering aggressive state erasure, the readout query $q_t$ is dynamically modulated via a matched-filter gate $\gamma_t$:

$$\hat{q}_t = \gamma_t \odot q_t$$

The matched-filter coefficients follow a fractional power-law scaling $\gamma_{t, j} \propto \rho_j^{-p}$ with $p \in (0, 1)$, attenuating high-energy saturated channels while amplifying subtle high-frequency signals.

---

## 3. The Delta-BCAM Module Architecture

Delta-BCAM replaces the dense $P \times N$ cross-attention matrix by structuring the multimodal interaction into two coordinated mathematical stages: Linguistic State Anchoring and Spatial Delta Scanning with Matched-Filter Readout.

### 3.1 Linguistic State Anchoring (Text-to-Memory Initialization)

Because clinical descriptions contain a compact set of tokens ($N \ll P$), linguistic features are directly compiled into a grounded clinical memory matrix $S_0 \in \mathbb{R}^{d \times d}$.

The linguistic token embeddings $L \in \mathbb{R}^{N \times C}$ are projected through KAN transformation layers into key and value spaces:

$$K_l = \text{KAN}_k^L(L) \in \mathbb{R}^{N \times d}, \quad V_l = \text{KAN}_v^L(L) \in \mathbb{R}^{N \times d}$$

Each key vector is normalized under the $L_2$ norm along the channel dimension to ensure numeric stability and bounded spectrum:

$$\bar{k}_{l, j} = \frac{K_{l, j}}{\|K_{l, j}\|_2 + \epsilon}, \quad \forall j \in \{1, \dots, N\}$$

The initial state matrix $S_0$ is synthesized via the associative outer-product sum:

$$S_0 = \sum_{j=1}^N \bar{k}_{l, j}^\top V_{l, j} \in \mathbb{R}^{d \times d}$$

The matrix $S_0$ serves as an explicit semantic dictionary encoding the full spectrum of pathological descriptors, anatomical locations, and structural relations present in the patient notes.

### 3.2 Spatial Delta Scanning and Matched-Filter Readout

The spatial feature map $V \in \mathbb{R}^{H_\omega \times W_\omega \times C}$ is serialized into a spatial sequence of pixels $V = \{v_p\}_{p=1}^P$, where $P = H_\omega W_\omega$. Serialization can follow a standard raster scan order, a Hilbert space-filling curve, or multi-directional sweeps (horizontal, vertical, and diagonal).

At each spatial coordinate $p \in \{1, \dots, P\}$:

1. **Query and Gate Projection**:
   The pixel feature $v_p \in \mathbb{R}^{1 \times C}$ is mapped to a query representation $q_p$ and a matched-filter modulation vector $\gamma_p$:
   $$q_p = \text{KAN}_q^V(v_p) \in \mathbb{R}^{1 \times d}$$
   $$\gamma_p = \sigma\big(W_\gamma v_p + b_\gamma\big) \in \mathbb{R}^{1 \times d}$$
   where $\sigma(\cdot)$ denotes the sigmoid activation function. The modulated query is computed as:
   $$\hat{q}_p = \gamma_p \odot q_p$$

2. **Vision-Dominant Path ($F_v$ Readout)**:
   The modulated query extracts the corresponding pathological guidance directly from the active associative state $S_{p-1}$:
   $$F_v[p] = \hat{q}_p S_{p-1} \in \mathbb{R}^{1 \times d}$$
   This vector represents the visual coordinate $p$ conditioned on the clinical guidance stored in memory.

3. **Spatial Key-Value Projections and Delta Error**:
   The pixel is concurrently mapped to its key and target value representations:
   $$k_p = \frac{\text{KAN}_k^V(v_p)}{\|\text{KAN}_k^V(v_p)\|_2 + \epsilon} \in \mathbb{R}^{1 \times d}, \quad v_p^{\text{val}} = \text{KAN}_v^V(v_p) \in \mathbb{R}^{1 \times d}$$
   The expected value predicted by the existing memory state is retrieved as $k_p S_{p-1}$. The innovation vector (effective write error) is computed as:
   $$\tilde{v}_p = v_p^{\text{val}} - k_p S_{p-1} \in \mathbb{R}^{1 \times d}$$

4. **Language-Dominant Path ($F_l$ Discovery)**:
   In the original BCAM, the language-dominant feature $F_l$ maps token significance back across the pixel grid. In Delta-BCAM, the innovation vector $\tilde{v}_p$ directly measures the anatomical discrepancy between the observed visual patch and the semantic memory:
   $$F_l[p] = \tilde{v}_p \in \mathbb{R}^{1 \times d}$$
   When a pixel matches an expected lesion specified in $S_0$, $\tilde{v}_p$ exhibits high selective activation. For background anatomical structures where visual features align with neutral expectations, $\tilde{v}_p \to 0$.

5. **State Recurrence Update**:
   Using dynamic channel-wise decay $\alpha_p = \sigma(W_\alpha v_p)$ and write gate $w_p = \sigma(W_w v_p)$, the associative state is updated for the subsequent spatial location:
   $$S_p = \left(\mathbf{I} - k_p^\top k_p\right) \text{Diag}(\alpha_p) S_{p-1} + k_p^\top (w_p \odot \tilde{v}_p) \in \mathbb{R}^{d \times d}$$

Upon completing the traversal over all $P$ positions, the resulting sequence tensors are reshaped back to the 2D spatial domain:

$$F_v \in \mathbb{R}^{H_\omega \times W_\omega \times d}, \quad F_l \in \mathbb{R}^{H_\omega \times W_\omega \times d}$$

---

## 4. Downstream Integration with K-Gate and Decoder

The outputs $F_v$ and $F_l$ produced by Delta-BCAM maintain the exact dimensional interface required by the subsequent K-Gate module of C2Seg. The integration proceeds through three sequential operations:

1. **Input Handoff**: The clinical text representation $L$ is compiled into the initial state $S_0$, and the visual tensor $V$ undergoes serialized traversal via the Delta-BCAM engine. The module yields two complementary spatial tensors: vision-dominant readout $F_v \in \mathbb{R}^{H_\omega \times W_\omega \times d}$ and language-dominant innovation $F_l \in \mathbb{R}^{H_\omega \times W_\omega \times d}$.
2. **Nonlinear Attentive Filtering (K-Gate)**: The features are routed through independent dual KAN gating heads to suppress background noise and irrelevant anatomical regions:
   $$g_v = \tanh\left(\text{KAN}_v^{(2)}\left(\text{ReLU}\left(\text{KAN}_v^{(1)}(F_v)\right)\right)\right) \in \mathbb{R}^{H_\omega \times W_\omega \times d}$$
   $$g_l = \tanh\left(\text{KAN}_l^{(2)}\left(\text{ReLU}\left(\text{KAN}_l^{(1)}(F_l)\right)\right)\right) \in \mathbb{R}^{H_\omega \times W_\omega \times d}$$
3. **Channel Fusion and Multiscale Merging**: The gated features are modulated via element-wise multiplication, concatenated along the channel axis, and projected back to the decoder channel dimension $C_\omega$:
   $$F_{\text{gated}} = \left(F_v \odot g_v\right) \mathbin{\Vert} \left(F_l \odot g_l\right) \in \mathbb{R}^{H_\omega \times W_\omega \times 2d}$$
   $$F_{\text{fused}} = \text{Conv}_{1 \times 1}(F_{\text{gated}}) \in \mathbb{R}^{H_\omega \times W_\omega \times C_\omega}$$
   The resulting tensor $F_{\text{fused}}$ is directly summed with the upsampled representation from decoder stage $\omega + 1$ before advancing to subsequent convolution blocks.

---

## 5. Comparative Complexity and Analytical Assessment

The structural differences between the baseline BCAM and the proposed Delta-BCAM module are summarized below:

| Dimension / Metric | Baseline BCAM (Softmax Attention) | Proposed Delta-BCAM (Linear Associative State) |
| :--- | :--- | :--- |
| **Computational Complexity** | $\mathcal{O}(P \cdot N \cdot C)$ | $\mathcal{O}(P \cdot d^2 + N \cdot d^2)$ |
| **Peak Activation Memory** | $\mathcal{O}(P \cdot N)$ (Full affinity matrix $A$) | $\mathcal{O}(d^2)$ (Fixed associative state $S$) |
| **Scaling to 3D Scans ($P \to 10^7$)** | Prohibitive ($\mathcal{O}(P \cdot N)$ memory explosion) | Strict Linear $\mathcal{O}(P)$ with $\mathcal{O}(1)$ working state |
| **Linguistic Signal Retention** | Vulnerable to diffusion via row-wise softmax averaging | Preserved via orthogonal projection $(\mathbf{I} - k^\top k)$ |
| **Channel Energy Imbalance** | Unmitigated (prone to gradient dominance) | Dynamically compensated by Matched-Filter gate $\gamma_p$ |
| **Parameter Efficiency** | Symmetric projection layers | Sensitivity-allocated gating (low-rank erase, high-rank write) |

By replacing the dense affinity matrix with an online error-correcting memory recurrence, Delta-BCAM preserves fine-grained linguistic guidance across arbitrarily large spatial dimensions, achieving high fidelity in anatomical localization while maintaining a constant memory footprint.
```

### `docs/idea.md`
```markdown
# README: Delta-BCAM — Linear Associative Memory for Text-Guided Medical Image Segmentation

## 1. Project Overview & Architectural Vision
Delta-BCAM is a specialized cross-modal interaction module designed to replace the conventional Bidirectional Complementary Attention Module (BCAM) within the C2Seg medical segmentation framework. By reformulating dense pixel-token cross-attention into an online associative memory governed by the Widrow-Hoff Delta rule and matched-filter readout, Delta-BCAM resolves semantic leakage in asymmetric anatomical guidance while reducing cross-attention computational complexity from quadratic to linear relative to spatial resolution.

```
       [Text L (N x C)] ──> Text KAN Projections ──> S_0 (Text-Anchored State, d x d)
                                                               │
                                                               ▼
[Visual Features V (P x C)] ──> Visual KAN Projections ──> [Spatial Scan / Chunk Scan]
                                                               │
                     ┌─────────────────────────────────────────┴─────────────────────────────────────────┐
                     ▼                                                                                   ▼
            [Readout Phase]                                                                     [Delta State Update]
       q_p = γ_p ⊙ KAN_q(v_p)                                                             \tilde{v}_p = v_p - k_p S_{p-1}
       F_v[p] = q_p · S_{p-1}                                                             S_p = (I - k_p^T k_p)S_{p-1} + k_p^T \tilde{v}_p
                     │                                                                                   │
                     ▼                                                                                   ▼
       F_v: Image Conditioned on Text                                                      F_l: Differential Spatial Mask
                     └─────────────────────────────────────────┬─────────────────────────────────────────┘
                                                               ▼
                                                 [K-Gate Bilateral Suppression]
```

---

## 2. Theoretical Motivation: The "Semantic Leakage" Defect in Softmax Attention
In text-guided referring segmentation, dense Softmax Cross-Attention generates feature representations through weighted sums across token vocabularies:

$$F_{\text{out}}[p] = \sum_{j=1}^N \frac{\exp(q_p k_j^\top / \sqrt{d})}{\sum_{m=1}^N \exp(q_p k_m^\top / \sqrt{d})} v_j$$

### The Concrete Failure Case (Bilateral Entity vs. Unilateral Directive)
Consider an image showing bilateral structures (e.g., both left and right lungs, or both hands) paired with a clinical text prompt specifying a unilateral lesion (e.g., `"consolidation in left lower lobe"`):
1. **Entity Token Activation**: The anatomical noun token (`"lobe"` or `"hand"`) exhibits high visual-semantic affinity with both sides of the patient body. Consequently, key-query similarity scores spike symmetrically across both left and right regions.
2. **Localization Token Attenuation**: The spatial modifier token (`"left"`) focuses attention on the left hemisphere. However, in the weighted sum calculation over the token dimension, the right hemisphere continues to accumulate substantial projection magnitude from the noun token (`"lobe"`).
3. **Semantic Leakage / False Positives**: Softmax normalization fails to subtract or zero out the erroneous entity activation in non-target regions. The decoder receives non-zero lesion representations at the contralateral site, yielding spurious false-positive masks or boundary confusion.

### The Delta Rule Solution
The Widrow-Hoff Delta rule frames memory updates as an orthogonal projection contraction:

$$S_t = (\mathbf{I} - k_t^\top k_t) S_{t-1} + k_t^\top v_t$$

When an anatomical key vector $k_t$ is processed under a conflicting spatial constraint, the operator $(\mathbf{I} - k_t^\top k_t)$ explicitly erases prior correlated memory energy along that directional subspace before writing updated residual innovations.

---

## 3. Mathematical Formulation of Delta-BCAM

Delta-BCAM takes two inputs:
* Visual features: $V \in \mathbb{R}^{B \times P \times C}$, where $P = H \times W$ from the multi-scale visual backbone.
* Clinical text representations: $L \in \mathbb{R}^{B \times N \times C}$, extracted from biomedical text encoders.

### Step 1: Text-Anchored Associative Initialization ($S_0$)
Because medical prompts contain compact token sequences ($N \ll P$, typically $N \in [15, 45]$), linguistic tokens are compiled into a compact state matrix $S_0 \in \mathbb{R}^{B \times d \times d}$:

$$K_l = \text{KAN}_k(L) \in \mathbb{R}^{B \times N \times d}, \quad V_l = \text{KAN}_v(L) \in \mathbb{R}^{B \times N \times d}$$

Normalize key vectors under Euclidean norm:

$$\bar{k}_j = \frac{K_{l, j}}{\|K_{l, j}\|_2 + \epsilon}$$

Accumulate linguistic concepts into the initial associative state:

$$S_0 = \sum_{j=1}^N \bar{k}_j^\top V_{l, j} \in \mathbb{R}^{B \times d \times d}$$

### Step 2: Matched-Filter Readout ($F_v$)
Pixels are traversed sequentially or in 2D spatial chunks. For spatial coordinate $p \in [1, P]$:

$$q_p = \text{KAN}_q(V_p) \in \mathbb{R}^{B \times 1 \times d}$$

To prevent slow-decaying or high-norm associative channels from dominating low-frequency clinical clues, apply a matched-filter dynamic gate $\gamma_p$:

$$\gamma_p = \sigma(W_\gamma V_p) \in \mathbb{R}^{B \times 1 \times d}$$

$$\hat{q}_p = \gamma_p \odot q_p$$

Extract language-steered visual representation:

$$F_v[p] = \hat{q}_p \cdot S_{p-1} \in \mathbb{R}^{B \times 1 \times d}$$

### Step 3: Progressive Delta State Update ($F_l$)
Visual features are projected to construct instantaneous pixel-level keys and values:

$$k_p = \frac{\text{KAN}_{k,\text{img}}(V_p)}{\|\text{KAN}_{k,\text{img}}(V_p)\|_2 + \epsilon}, \quad v_p = \text{KAN}_{v,\text{img}}(V_p)$$

Compute residual innovation (unaccounted visual variance):

$$\tilde{v}_p = v_p - k_p S_{p-1} \in \mathbb{R}^{B \times 1 \times d}$$

Update associative state matrix via rank-1 orthogonal erasure and selective write:

$$S_p = (\mathbf{I} - k_p^\top k_p) S_{p-1} + k_p^\top \tilde{v}_p \in \mathbb{R}^{B \times d \times d}$$

The spatial localization map reflects innovation magnitudes:

$$F_l[p] = \tilde{v}_p \in \mathbb{R}^{B \times 1 \times d}$$

---

## 4. Integration with C2Seg Decoder & K-Gate
Delta-BCAM preserves strict tensor interface compatibility with standard C2Seg pipelines. Outputs $F_v, F_l \in \mathbb{R}^{B \times P \times d}$ feed into Kolmogorov-Arnold Network Attention Gates:

$$g_v = \tanh(\text{KAN}_g(F_v)), \quad g_l = \tanh(\text{KAN}_g(F_l))$$

$$F_{\text{fused}} = \text{Conv}_{1 \times 1}\big(\text{concat}(F_v \odot g_v, \, F_l \odot g_l)\big)$$

---

## 5. Dataset Exploration Checklist
Before benchmark execution, verify target dataset characteristics across two benchmark corpora:

| Dataset | Modality | Primary Evaluation Focus | Key Exploration Target |
| :--- | :--- | :--- | :--- |
| **QaTa-COV19** | Chest X-ray (2D) | Ground-glass & bilateral consolidation | Proportion of unilateral prompts (`left`, `right`, `lower`, `upper`) |
| **MosMedData+** | CT Slices (2D/3D) | Multi-lobe viral pneumonia lesions | Cross-talk between symmetrical pulmonary segments |

**Target Verification Script**: Extract regex-based clinical tags from annotation files (`left`, `right`, `bilateral`, `single`, `multiple`). Compute false-positive lesion mask rates in contralateral non-target lung lobes comparing standard BCAM versus Delta-BCAM.

---

## 6. Implementation Specification for Coding Agents

### PyTorch Module Blueprint
```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class DeltaBCAM(nn.Module):
    def __init__(self, in_channels: int, state_dim: int = 128):
        super().__init__()
        self.state_dim = state_dim
        
        # Text Projections
        self.kan_text_k = nn.Linear(in_channels, state_dim)
        self.kan_text_v = nn.Linear(in_channels, state_dim)
        
        # Visual Projections
        self.kan_vis_q = nn.Linear(in_channels, state_dim)
        self.kan_vis_k = nn.Linear(in_channels, state_dim)
        self.kan_vis_v = nn.Linear(in_channels, state_dim)
        
        # Matched-Filter Readout Projection
        self.gamma_proj = nn.Linear(in_channels, state_dim)
        nn.init.zeros_(self.gamma_proj.weight)
        nn.init.ones_(self.gamma_proj.bias)

    def forward(self, V: torch.Tensor, L: torch.Tensor):
        # V: [B, P, C], L: [B, N, C]
        B, P, C = V.shape
        N = L.shape[1]
        
        # Step 1: Text-Anchored Memory Initialization
        Kl = F.normalize(self.kan_text_k(L), p=2, dim=-1) # [B, N, d]
        Vl = self.kan_text_v(L)                            # [B, N, d]
        S = torch.bmm(Kl.transpose(1, 2), Vl)              # [B, d, d]
        
        # Visual Projections
        Qv = self.kan_vis_q(V)                             # [B, P, d]
        Kv = F.normalize(self.kan_vis_k(V), p=2, dim=-1)   # [B, P, d]
        Vv = self.kan_vis_v(V)                             # [B, P, d]
        Gamma = torch.sigmoid(self.gamma_proj(V))          # [B, P, d]
        
        F_v = []
        F_l = []
        
        # Step 2 & 3: Sequential or Chunkwise Associative Recurrence
        for p in range(P):
            q_p = (Gamma[:, p:p+1, :] * Qv[:, p:p+1, :])  # [B, 1, d]
            k_p = Kv[:, p:p+1, :]                          # [B, 1, d]
            v_p = Vv[:, p:p+1, :]                          # [B, 1, d]
            
            # Readout
            f_v_p = torch.bmm(q_p, S)                      # [B, 1, d]
            F_v.append(f_v_p)
            
            # Delta Residual Innovation
            pred_v = torch.bmm(k_p, S)                     # [B, 1, d]
            v_tilde = v_p - pred_v                         # [B, 1, d]
            F_l.append(v_tilde)
            
            # Orthogonal Erasure & Write
            S = S - torch.bmm(k_p.transpose(1, 2), pred_v) + torch.bmm(k_p.transpose(1, 2), v_p)
            
        F_v = torch.cat(F_v, dim=1) # [B, P, d]
        F_l = torch.cat(F_l, dim=1) # [B, P, d]
        
        return F_v, F_l
```
```

### `models/__init__.py`
```python
from .iris import IRIS, build_iris
from .losses import DeepSupervisionLoss, DiceBCELoss, CaCLLoss, get_loss_function

__all__ = [
    'IRIS',
    'build_iris',
    'DeepSupervisionLoss',
    'DiceBCELoss',
    'CaCLLoss',
    'get_loss_function',
]
```

### `models/iris.py`
```python
"""
IRIS: Unified Medical Image Segmentation Model

All encoder/decoder options in one class:
  - Visual: "cnn" (5-level Conv) | "resnet" (MedKLIP ResNet50)
  - Text: "clip" | "pubmedbert" | "clinicalbert"
  - Fusion: "bcam" (default) | "bifmd"
  - Adapters: None | "bottleneck" | "spatial" | "multiscale"
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
from transformers import (
    CLIPTextModel, CLIPTokenizer,
    AutoModel, AutoTokenizer,
)
from typing import List, Tuple, Optional, Dict


# =============================================================================
# Building Blocks
# =============================================================================

class MLPGate(nn.Module):
    """MLP gating with expansion (Transformer FFN style)."""
    def __init__(self, in_dim: int, out_dim: int, expansion: int = 4, dropout: float = 0.0):
        super().__init__()
        hidden = in_dim * expansion
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, out_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 3:
            B, N, C = x.shape
            return self.mlp(x.reshape(B * N, C)).reshape(B, N, -1)
        return self.mlp(x)


class Sinusoidal2DPositionEmbedding(nn.Module):
    """2D sinusoidal position embedding."""
    def __init__(self, channels: int, height: int, width: int):
        super().__init__()
        assert channels % 4 == 0
        self.register_buffer("pe", self._build(channels, height, width))

    def _build(self, C, H, W) -> torch.Tensor:
        pe = torch.zeros(C, H, W)
        y = torch.arange(H, dtype=torch.float32).unsqueeze(1).repeat(1, W)
        x = torch.arange(W, dtype=torch.float32).unsqueeze(0).repeat(H, 1)
        div = torch.exp(torch.arange(0, C // 2, 2).float() * -(math.log(10000.0) / (C // 2)))
        pe[0::4] = torch.sin(y[None] * div[:, None, None])
        pe[1::4] = torch.cos(y[None] * div[:, None, None])
        pe[2::4] = torch.sin(x[None] * div[:, None, None])
        pe[3::4] = torch.cos(x[None] * div[:, None, None])
        return pe.unsqueeze(0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe


class PixLevelModule(nn.Module):
    """Pixel-level attention for skip connections."""
    def __init__(self, channels: int, reduction: int = 2):
        super().__init__()
        self.conv_avg = nn.Sequential(
            nn.Conv2d(channels, channels, 1, bias=False),
            nn.BatchNorm2d(channels), nn.ReLU(True)
        )
        self.conv_max = nn.Sequential(
            nn.Conv2d(channels, channels, 1, bias=False),
            nn.BatchNorm2d(channels), nn.ReLU(True)
        )
        self.bottleneck = nn.Sequential(
            nn.Linear(3, 3 * reduction), nn.ReLU(True), nn.Linear(3 * reduction, 1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg = torch.mean(self.conv_avg(x), dim=1, keepdim=True)
        mx = torch.max(self.conv_max(x), dim=1, keepdim=True).values
        combined = torch.cat([avg, mx, avg + mx], dim=1).permute(0, 2, 3, 1)
        out = self.bottleneck(combined).permute(0, 3, 1, 2)
        return x * out


class ChannelGate(nn.Module):
    """Channel gating with tanh activation."""
    def __init__(self, channels: int, expansion: int = 4, dropout: float = 0.0):
        super().__init__()
        self.g1 = MLPGate(channels, channels, expansion, dropout)
        self.g2 = MLPGate(channels, channels, expansion, dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.tanh(self.g2(F.relu(self.g1(x))))


class GateModule(nn.Module):
    """Dual-path gating for vision-language fusion."""
    def __init__(self, channels: int, expansion: int = 4, dropout: float = 0.0):
        super().__init__()
        self.gate_l = ChannelGate(channels, expansion, dropout)
        self.gate_v = ChannelGate(channels, expansion, dropout)
        self.fuse = nn.Sequential(
            nn.Conv1d(channels * 2, channels, 1),
            nn.InstanceNorm1d(channels), nn.GELU(), nn.Dropout(dropout)
        )

    def forward(self, f_l: torch.Tensor, f_v: torch.Tensor) -> torch.Tensor:
        a_l, a_v = self.gate_l(f_l), self.gate_v(f_v)
        return self.fuse(torch.cat([a_l, a_v], dim=-1).permute(0, 2, 1))


# =============================================================================
# Fusion Modules
# =============================================================================

class BCAModule(nn.Module):
    """Bidirectional Cross Attention Module."""
    def __init__(self, img_size: int, channels: int, text_dim: int = 512,
                 num_heads: int = 8, dropout: float = 0.0, expansion: int = 4,
                 attn_dropout: float = 0.0):
        super().__init__()
        self.channels = channels
        self.num_heads = num_heads
        self.pos = Sinusoidal2DPositionEmbedding(channels, img_size, img_size)
        
        # Pre-attention LayerNorm for stability
        self.v_norm = nn.LayerNorm(channels)
        self.l_norm = nn.LayerNorm(text_dim)
        
        self.v_key = nn.Sequential(nn.Conv1d(channels, channels, 1), nn.InstanceNorm1d(channels))
        self.v_val = nn.Sequential(nn.Conv1d(channels, channels, 1), nn.InstanceNorm1d(channels))
        self.l_key = nn.Sequential(nn.Conv1d(text_dim, channels, 1), nn.InstanceNorm1d(channels))
        self.l_val = nn.Sequential(nn.Conv1d(text_dim, channels, 1), nn.InstanceNorm1d(channels))
        
        self.attn_drop = nn.Dropout(attn_dropout)
        self.gate = GateModule(channels, expansion, dropout)
        self.proj = nn.Sequential(
            nn.Conv1d(channels, channels, 1), nn.InstanceNorm1d(channels),
            nn.GELU(), nn.Dropout(dropout)
        )

    def forward(self, img: torch.Tensor, text: torch.Tensor) -> torch.Tensor:
        B, C, H, W = img.shape
        HW, N = H * W, text.size(1)
        
        img_flat = img.flatten(2)
        v = self.pos(img).flatten(2)
        
        # Apply LayerNorm before attention
        v = self.v_norm(v.transpose(1, 2)).transpose(1, 2)  # (B, C, HW)
        l = self.l_norm(text).transpose(1, 2)  # (B, text_dim, N)
        
        v_k, v_v = self.v_key(v), self.v_val(v)
        l_k, l_v = self.l_key(l), self.l_val(l)
        
        hd = C // self.num_heads
        def reshape_v(t): return t.view(B, self.num_heads, hd, HW).permute(0, 1, 3, 2)
        def reshape_l(t): return t.view(B, self.num_heads, hd, N)
        
        v_k, v_v = reshape_v(v_k), reshape_v(v_v)
        l_k = reshape_l(l_k)
        l_v = reshape_l(l_v).permute(0, 1, 3, 2)
        
        sim = (v_k @ l_k) * (C ** -0.5)
        attn_v2l = self.attn_drop(F.softmax(sim, dim=-1))
        attn_l2v = self.attn_drop(F.softmax(sim.transpose(-1, -2), dim=-1))
        
        f_v = (attn_v2l @ l_v).permute(0, 2, 1, 3).reshape(B, HW, C)
        f_l = torch.einsum("bhij,bhjk->bhjk", attn_l2v, v_v).permute(0, 2, 1, 3).reshape(B, HW, C)
        
        fused = self.gate(f_l, f_v)
        return self.proj(img_flat + fused).view(B, C, H, W)


class LinearMemoryAttention(nn.Module):
    """
    Linear Attention with Read-Write Memory mechanism.
    
    Interprets attention as associative memory:
    - Write: M = φ(K)^T @ V  (text → memory)
    - Read: O = φ(Q) @ M     (visual queries memory)
    
    Model learns what to store in memory slots automatically.
    memory_size controls capacity (like hidden dim in a neural net).
    """
    def __init__(self, visual_dim: int, text_dim: int, memory_size: int = 64, dropout: float = 0.0):
        super().__init__()
        self.memory_size = memory_size
        self.visual_dim = visual_dim
        
        # Projections for write operation (text → memory)
        self.write_key = nn.Linear(text_dim, memory_size)
        self.write_value = nn.Linear(text_dim, visual_dim)
        
        # Projection for read operation (visual queries)
        self.read_query = nn.Linear(visual_dim, memory_size)
        
        # Feature map φ: elu(x) + 1 (ensures positive, smooth)
        self.feature_map = lambda x: F.elu(x) + 1
        
        # Output projection with residual scale
        self.out_proj = nn.Linear(visual_dim, visual_dim)
        self.scale = nn.Parameter(torch.ones(1) * 0.1)  # Small init for residual
        self.dropout = nn.Dropout(dropout)
        
        # LayerNorm for stability
        self.norm = nn.LayerNorm(visual_dim)
    
    def forward(self, visual_feat: torch.Tensor, text_feat: torch.Tensor) -> torch.Tensor:
        """
        Args:
            visual_feat: [B, P, C] visual features (P = H*W pixels)
            text_feat: [B, N, D] text token embeddings
        Returns:
            memory_out: [B, P, C] memory-enhanced visual features
        """
        B, P, C = visual_feat.shape
        
        # Write: text → memory
        K = self.feature_map(self.write_key(text_feat))    # [B, N, M]
        V = self.write_value(text_feat)                     # [B, N, C]
        
        # Memory matrix M = K^T @ V: [B, M, C]
        M = torch.bmm(K.transpose(1, 2), V)  # [B, M, C]
        
        # Normalize by sum of keys for numerical stability
        K_sum = K.sum(dim=1, keepdim=True).clamp(min=1e-6)  # [B, 1, M]
        M = M / K_sum.transpose(1, 2)  # [B, M, C]
        
        # Read: visual queries → memory
        Q = self.feature_map(self.read_query(visual_feat))  # [B, P, M]
        
        # Output O = Q @ M: [B, P, C]
        out = torch.bmm(Q, M)  # [B, P, C]
        
        # Normalize by query sum
        Q_sum = Q.sum(dim=-1, keepdim=True).clamp(min=1e-6)  # [B, P, 1]
        out = out / Q_sum
        
        # Project and apply residual connection
        out = self.dropout(self.out_proj(out))
        out = self.norm(visual_feat + self.scale * out)
        
        return out


class BiFMD(nn.Module):
    """Bidirectional FiLM-Modulated Decoder with optional Linear Memory."""
    def __init__(self, channels: int, text_dim: int, num_heads: int = 4, 
                 expansion_ratio: int = 4, attn_dropout: float = 0.0,
                 memory_size: int = 0):
        """
        Args:
            memory_size: Size of linear memory (0 = disabled, >0 = enabled)
        """
        super().__init__()
        self.channels, self.text_dim = channels, text_dim
        self.num_heads = num_heads
        self.use_memory = memory_size > 0
        hd = channels // num_heads
        
        # Pre-attention LayerNorm for stability
        self.img_norm = nn.LayerNorm(channels)
        self.txt_norm = nn.LayerNorm(text_dim)
        
        # Learnable temperature (init to 1/sqrt(d))
        self.temperature = nn.Parameter(torch.ones(1) * math.sqrt(hd))
        
        self.t2i = nn.Linear(text_dim, 2 * channels)
        self.i2t = nn.Linear(channels, 2 * text_dim)
        nn.init.zeros_(self.t2i.weight); nn.init.zeros_(self.t2i.bias)
        nn.init.zeros_(self.i2t.weight); nn.init.zeros_(self.i2t.bias)
        
        self.img_q = nn.Conv2d(channels, channels, 1)
        self.img_v = nn.Conv2d(channels, channels, 1)
        self.txt_k = nn.Linear(text_dim, channels)
        self.txt_v = nn.Linear(text_dim, channels)
        
        self.attn_drop = nn.Dropout(attn_dropout)
        self.v_proj = nn.Conv2d(channels, channels, 1)
        self.l_proj = nn.Conv2d(channels, channels, 1)
        self.gate = nn.Conv2d(2 * channels, channels, 3, padding=1)
        self.fuse = nn.Conv2d(channels, channels, 1)
        self.norm = nn.GroupNorm(1, channels)
        
        # Linear Memory Attention (optional)
        if self.use_memory:
            self.memory = LinearMemoryAttention(channels, text_dim, memory_size, attn_dropout)
            # Gate to blend memory output with attention output
            self.memory_gate = nn.Sequential(
                nn.Conv2d(channels * 2, channels, 1),
                nn.Sigmoid()
            )
        
        hidden = channels * expansion_ratio
        self.refine = nn.Sequential(
            nn.Conv2d(channels, hidden, 1),
            nn.Conv2d(hidden, hidden, 3, padding=1, groups=hidden),
            nn.GELU(),
            nn.Conv2d(hidden, channels, 1),
        )
        nn.init.zeros_(self.refine[-1].weight); nn.init.zeros_(self.refine[-1].bias)

    def forward(self, img: torch.Tensor, text: torch.Tensor) -> torch.Tensor:
        B, C, H, W = img.shape
        N = text.size(1)
        P = H * W
        h, d = self.num_heads, C // self.num_heads
        
        # Apply LayerNorm before FiLM modulation
        img_ln = self.img_norm(img.flatten(2).transpose(1, 2))  # (B, P, C)
        img_ln = img_ln.transpose(1, 2).reshape(B, C, H, W)
        text_ln = self.txt_norm(text)  # (B, N, text_dim)
        
        pooled_t = text_ln.mean(1)
        pooled_i = img_ln.mean(dim=(2, 3))
        
        dg, beta = self.t2i(pooled_t).chunk(2, dim=-1)
        img_mod = img_ln * (1 + dg[..., None, None]) + beta[..., None, None]
        
        dg2, beta2 = self.i2t(pooled_i).chunk(2, dim=-1)
        text_mod = text_ln * (1 + dg2[:, None]) + beta2[:, None]
        
        q = self.img_q(img_mod).flatten(2).transpose(1, 2).reshape(B, P, h, d).transpose(1, 2)
        v_img = self.img_v(img_mod).flatten(2).transpose(1, 2).reshape(B, P, h, d).transpose(1, 2)
        k_txt = self.txt_k(text_mod).reshape(B, N, h, d).transpose(1, 2)
        v_txt = self.txt_v(text_mod).reshape(B, N, h, d).transpose(1, 2)
        
        scores = (q @ k_txt.transpose(-2, -1)) / self.temperature.clamp(min=0.1)
        alpha_t = self.attn_drop(F.softmax(scores, dim=-1))
        alpha_s = self.attn_drop(F.softmax(scores, dim=-2)).sum(dim=-1) / N
        
        f_v = (alpha_t @ v_txt).transpose(1, 2).reshape(B, P, C).transpose(1, 2).reshape(B, C, H, W)
        f_l = (v_img * alpha_s.unsqueeze(-1) * P).transpose(1, 2).reshape(B, P, C).transpose(1, 2).reshape(B, C, H, W)
        
        fv, fl = self.v_proj(f_v), self.l_proj(f_l)
        g = torch.sigmoid(self.gate(torch.cat([fv, fl], dim=1)))
        mix = self.fuse(g * fv + (1 - g) * fl)
        
        # Apply linear memory if enabled
        if self.use_memory:
            img_flat = img_mod.flatten(2).transpose(1, 2)  # [B, P, C]
            mem_out = self.memory(img_flat, text_mod)       # [B, P, C]
            mem_out = mem_out.transpose(1, 2).reshape(B, C, H, W)
            
            # Blend memory output with attention output
            mg = self.memory_gate(torch.cat([mix, mem_out], dim=1))
            mix = mg * mem_out + (1 - mg) * mix
        
        fused = self.norm(mix + img_mod)
        return fused + self.refine(fused)


# =============================================================================
# Encoder/Decoder Blocks
# =============================================================================

class ConvBNReLU(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.op = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch), nn.ReLU(True)
        )
    def forward(self, x): return self.op(x)


class DownBlock(nn.Module):
    """CNN encoder block."""
    def __init__(self, in_ch: int, out_ch: int, num_layers: int = 2):
        super().__init__()
        layers = [ConvBNReLU(in_ch, out_ch)]
        layers += [ConvBNReLU(out_ch, out_ch) for _ in range(num_layers - 1)]
        self.convs = nn.Sequential(*layers)
    def forward(self, x): return self.convs(x)


class UpBlock(nn.Module):
    """Decoder block with PixLevelModule."""
    def __init__(self, skip_ch: int, up_ch: int, out_ch: int, num_layers: int = 2):
        super().__init__()
        self.att = PixLevelModule(skip_ch)
        self.up = nn.ConvTranspose2d(up_ch, up_ch, 2, stride=2)
        layers = [ConvBNReLU(skip_ch + up_ch, out_ch)]
        layers += [ConvBNReLU(out_ch, out_ch) for _ in range(num_layers - 1)]
        self.convs = nn.Sequential(*layers)

    def forward(self, skip: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        skip_att = self.att(skip)
        up_x = self.up(x)
        if up_x.shape[2:] != skip_att.shape[2:]:
            up_x = F.interpolate(up_x, skip_att.shape[2:], mode='bilinear', align_corners=False)
        return self.convs(torch.cat([skip_att, up_x], dim=1))


# =============================================================================
# Adapter
# =============================================================================

class MultiScaleAdapter(nn.Module):
    """Multi-branch adapter for frozen encoders."""
    def __init__(self, channels: int, reduction: int = 4, scale: float = 0.1):
        super().__init__()
        mid = max(channels // reduction, 64)
        self.local = nn.Sequential(
            nn.Conv2d(channels, mid, 1, bias=False), nn.BatchNorm2d(mid), nn.ReLU(True)
        )
        self.spatial = nn.Sequential(
            nn.Conv2d(channels, mid, 3, padding=1, bias=False), nn.BatchNorm2d(mid), nn.ReLU(True)
        )
        self.fuse = nn.Sequential(
            nn.Conv2d(mid * 2, channels, 1, bias=False), nn.BatchNorm2d(channels)
        )
        self.scale = nn.Parameter(torch.ones(1) * scale)

    def forward(self, x):
        return x + self.scale * self.fuse(torch.cat([self.local(x), self.spatial(x)], dim=1))


def get_adapter(channels: int, reduction: int = 4, scale: float = 0.1):
    """Create MultiScaleAdapter for feature adaptation."""
    return MultiScaleAdapter(channels, reduction, scale)


# =============================================================================
# Text Encoders
# =============================================================================

class CLIPTextEncoder(nn.Module):
    """CLIP text encoder (frozen)."""
    def __init__(self, model: str = "openai/clip-vit-base-patch32", max_len: int = 18):
        super().__init__()
        self.tokenizer = CLIPTokenizer.from_pretrained(model)
        self.encoder = CLIPTextModel.from_pretrained(model)
        self.max_len = max_len
        self.hidden_size = 512
        for p in self.encoder.parameters():
            p.requires_grad_(False)

    def forward(self, texts: List[str], device) -> Tuple[torch.Tensor, torch.Tensor]:
        tokens = self.tokenizer(texts, padding="max_length", truncation=True,
                                max_length=self.max_len, return_tensors="pt").to(device)
        out = self.encoder(**tokens)
        return out.last_hidden_state, out.pooler_output


class BERTTextEncoder(nn.Module):
    """BERT-based text encoder (ClinicalBERT, PubMedBERT)."""
    def __init__(self, model: str = "emilyalsentzer/Bio_ClinicalBERT", max_len: int = 18):
        super().__init__()
        self.tokenizer = AutoTokenizer.from_pretrained(model)
        self.encoder = AutoModel.from_pretrained(model)
        self.max_len = max_len
        self.hidden_size = self.encoder.config.hidden_size  # 768
        for p in self.encoder.parameters():
            p.requires_grad_(False)

    def forward(self, texts: List[str], device) -> Tuple[torch.Tensor, torch.Tensor]:
        tokens = self.tokenizer(texts, padding="max_length", truncation=True,
                                max_length=self.max_len, return_tensors="pt").to(device)
        out = self.encoder(**tokens)
        # Use last non-padding token as sentence embedding (like MedKLIP)
        mask_sum = tokens.attention_mask.sum(1) - 1
        sent_emb = out.last_hidden_state[torch.arange(len(texts)), mask_sum]
        return out.last_hidden_state, sent_emb


# =============================================================================
# Visual Encoders
# =============================================================================

class CNNEncoder(nn.Module):
    """5-level CNN encoder (original IRIS)."""
    def __init__(self, base_ch: int = 64):
        super().__init__()
        self.pool = nn.MaxPool2d(2)
        self.down0 = DownBlock(3, base_ch)
        self.down1 = DownBlock(base_ch, base_ch * 2)
        self.down2 = DownBlock(base_ch * 2, base_ch * 4)
        self.down3 = DownBlock(base_ch * 4, base_ch * 8)
        self.down4 = DownBlock(base_ch * 8, base_ch * 8)
        self.channels = [base_ch, base_ch * 2, base_ch * 4, base_ch * 8, base_ch * 8]

    def forward(self, x) -> List[torch.Tensor]:
        v0 = self.down0(x)
        v1 = self.down1(self.pool(v0))
        v2 = self.down2(self.pool(v1))
        v3 = self.down3(self.pool(v2))
        v4 = self.down4(self.pool(v3))
        return [v0, v1, v2, v3, v4]


class ResNetEncoder(nn.Module):
    """ResNet50 encoder (MedKLIP style)."""
    def __init__(self, pretrained_path: Optional[str] = None, freeze: bool = False):
        super().__init__()
        resnet = models.resnet50(pretrained=False)
        self.conv1 = resnet.conv1
        self.bn1 = resnet.bn1
        self.relu = resnet.relu
        self.maxpool = resnet.maxpool
        self.layer1 = resnet.layer1
        self.layer2 = resnet.layer2
        self.layer3 = resnet.layer3
        # channels: stem=64, l1=256, l2=512, l3=1024
        self.channels = [64, 256, 512, 1024]
        
        if pretrained_path:
            self._load_weights(pretrained_path)
        if freeze:
            for p in self.parameters():
                p.requires_grad_(False)

    def _load_weights(self, path: str):
        ckpt = torch.load(path, map_location='cpu')
        state = ckpt.get('model', ckpt)
        new_state = {}
        for k, v in state.items():
            if k.startswith('module.'):
                k = k[7:]
            if k.startswith('res_features.'):
                idx = int(k.split('.')[1])
                rest = '.'.join(k.split('.')[2:])
                mapping = {0: 'conv1', 1: 'bn1', 4: 'layer1', 5: 'layer2', 6: 'layer3'}
                if idx in mapping and rest:
                    new_state[f'{mapping[idx]}.{rest}'] = v
        self.load_state_dict(new_state, strict=False)
        print(f"Loaded ResNet weights from {path}")

    def forward(self, x) -> List[torch.Tensor]:
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        stem = x  # 64, H/2
        x = self.maxpool(x)
        l1 = self.layer1(x)   # 256, H/4
        l2 = self.layer2(l1)  # 512, H/8
        l3 = self.layer3(l2)  # 1024, H/16
        return [stem, l1, l2, l3]


# =============================================================================
# IRIS: Unified Model
# =============================================================================

class IRIS(nn.Module):
    """
    IRIS: Unified Medical Image Segmentation.
    
    Args:
        visual_encoder: "cnn" (5-level) | "resnet" (MedKLIP ResNet50)
        text_encoder: "clip" | "pubmedbert" | "clinicalbert"
        fusion: "bcam" | "bifmd"
        adapter: None | "bottleneck" | "spatial" | "multiscale"
        num_classes: Output classes
        img_size: Input image size
        base_channel: Base channel width
        max_token_len: Max text token length
        num_heads: Attention heads
        dropout: Dropout rate
        expansion: MLP expansion ratio
        deep_supervision: Enable auxiliary outputs
        freeze_visual: Freeze visual encoder
        visual_pretrained: Path to pretrained visual weights
        text_mask_rate: Text masking during training
        img_mask_rate: Image masking during training
    """
    
    # Text encoder configs
    TEXT_ENCODERS = {
        "clip": ("openai/clip-vit-base-patch32", CLIPTextEncoder, 512),
        "pubmedbert": ("microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract-fulltext", BERTTextEncoder, 768),
        "clinicalbert": ("emilyalsentzer/Bio_ClinicalBERT", BERTTextEncoder, 768),
    }

    def __init__(
        self,
        # Encoder selection
        visual_encoder: str = "cnn",
        text_encoder: str = "clip",
        fusion: str = "bcam",
        # Architecture
        num_classes: int = 1,
        img_size: int = 224,
        base_channel: int = 64,
        max_token_len: int = 18,
        num_heads: int = 8,
        dropout: float = 0.5,
        attn_dropout: float = 0.0,
        expansion: int = 4,
        deep_supervision: bool = True,
        # Training
        freeze_visual: bool = False,
        visual_pretrained: Optional[str] = None,
        text_mask_rate: float = 0.3,
        img_mask_rate: float = 0.3,
        adapter_reduction: int = 4,
        adapter_scale: float = 0.1,
        memory_size: int = 0,  # Linear memory size (0 = disabled)
    ):
        super().__init__()
        
        self.visual_encoder_type = visual_encoder
        self.text_encoder_type = text_encoder
        self.fusion = fusion
        self.deep_supervision = deep_supervision
        self.text_mask_rate = text_mask_rate
        self.img_mask_rate = img_mask_rate
        self.base_ch = base_channel
        self.img_size = img_size
        
        # =====================================================================
        # Visual Encoder
        # =====================================================================
        if visual_encoder == "resnet":
            self.v_enc = ResNetEncoder(visual_pretrained, freeze_visual)
            v_ch = self.v_enc.channels  # [64, 256, 512, 1024]
            self.num_levels = 4
            # Channel adapters to base_channel scale
            self.ch_adapt = nn.ModuleList([
                nn.Conv2d(v_ch[0], base_channel, 1),
                nn.Conv2d(v_ch[1], base_channel * 2, 1),
                nn.Conv2d(v_ch[2], base_channel * 4, 1),
                nn.Conv2d(v_ch[3], base_channel * 8, 1),
            ])
            # MultiScale adapters (always used for ResNet)
            self.v_adapters = nn.ModuleList([
                get_adapter(v_ch[i], adapter_reduction, adapter_scale)
                for i in range(4)
            ])
        else:  # cnn
            self.v_enc = CNNEncoder(base_channel)
            self.num_levels = 5
            self.ch_adapt = None
            self.v_adapters = None
            if freeze_visual:
                for p in self.v_enc.parameters():
                    p.requires_grad_(False)

        # =====================================================================
        # Text Encoder
        # =====================================================================
        model_name, encoder_cls, text_dim = self.TEXT_ENCODERS[text_encoder]
        self.t_enc = encoder_cls(model_name, max_token_len)
        
        # Project text to 512 for fusion (BCAM expects 512)
        if text_dim != 512:
            self.text_proj = nn.Linear(text_dim, 512)
        else:
            self.text_proj = None
        self._text_dim = 512  # Fusion always uses 512

        # =====================================================================
        # Fusion Modules
        # =====================================================================
        scales = [img_size // (2 ** i) for i in range(5)]  # [224, 112, 56, 28, 14]
        
        if fusion == "bifmd":
            # BiFMD: (channels, text_dim, num_heads, expansion_ratio, attn_dropout, memory_size)
            if self.num_levels == 5:
                self.fuse1 = BiFMD(base_channel, self._text_dim, num_heads, expansion, attn_dropout, memory_size)
                self.fuse2 = BiFMD(base_channel * 2, self._text_dim, num_heads, expansion, attn_dropout, memory_size)
                self.fuse3 = BiFMD(base_channel * 4, self._text_dim, num_heads, expansion, attn_dropout, memory_size)
                self.fuse4 = BiFMD(base_channel * 8, self._text_dim, num_heads, expansion, attn_dropout, memory_size)
            else:
                self.fuse1 = BiFMD(base_channel * 2, self._text_dim, num_heads, expansion, attn_dropout, memory_size)
                self.fuse2 = BiFMD(base_channel * 4, self._text_dim, num_heads, expansion, attn_dropout, memory_size)
                self.fuse3 = BiFMD(base_channel * 8, self._text_dim, num_heads, expansion, attn_dropout, memory_size)
        else:
            # BCAM: (img_size, channels, text_dim, num_heads, dropout, expansion, attn_dropout)
            if self.num_levels == 5:
                self.fuse1 = BCAModule(scales[1], base_channel, self._text_dim, num_heads, dropout, expansion, attn_dropout)
                self.fuse2 = BCAModule(scales[2], base_channel * 2, self._text_dim, num_heads, dropout, expansion, attn_dropout)
                self.fuse3 = BCAModule(scales[3], base_channel * 4, self._text_dim, num_heads, dropout, expansion, attn_dropout)
                self.fuse4 = BCAModule(scales[4], base_channel * 8, self._text_dim, num_heads, dropout, expansion, attn_dropout)
            else:
                self.fuse1 = BCAModule(scales[2], base_channel * 2, self._text_dim, num_heads, dropout, expansion, attn_dropout)
                self.fuse2 = BCAModule(scales[3], base_channel * 4, self._text_dim, num_heads, dropout, expansion, attn_dropout)
                self.fuse3 = BCAModule(scales[4], base_channel * 8, self._text_dim, num_heads, dropout, expansion, attn_dropout)

        # =====================================================================
        # Decoder
        # =====================================================================
        if self.num_levels == 5:
            # CNN: up3(28x28), up2(56x56), up1(112x112), up0(224x224)
            self.up3 = UpBlock(base_channel * 8, base_channel * 8, base_channel * 4)
            self.up2 = UpBlock(base_channel * 4, base_channel * 4, base_channel * 2)
            self.up1 = UpBlock(base_channel * 2, base_channel * 2, base_channel)
            self.up0 = UpBlock(base_channel, base_channel, base_channel)
        else:
            # ResNet: up2(28x28), up1(56x56), up0(112x112)
            self.up2 = UpBlock(base_channel * 4, base_channel * 8, base_channel * 4)
            self.up1 = UpBlock(base_channel * 2, base_channel * 4, base_channel * 2)
            self.up0 = UpBlock(base_channel, base_channel * 2, base_channel)
            self.final_up = nn.Sequential(
                nn.ConvTranspose2d(base_channel, base_channel, 2, stride=2),
                ConvBNReLU(base_channel, base_channel),
            )

        # =====================================================================
        # Output Heads
        # =====================================================================
        self.out0 = nn.Conv2d(base_channel, num_classes, 1)
        
        if deep_supervision:
            if self.num_levels == 5:
                self.out1 = nn.Conv2d(base_channel, num_classes, 1)
                self.out2 = nn.Conv2d(base_channel * 2, num_classes, 1)
                self.out3 = nn.Conv2d(base_channel * 4, num_classes, 1)
                self.out4 = nn.Conv2d(base_channel * 8, num_classes, 1)
            else:
                self.out1 = nn.Conv2d(base_channel, num_classes, 1)
                self.out2 = nn.Conv2d(base_channel * 2, num_classes, 1)
                self.out3 = nn.Conv2d(base_channel * 4, num_classes, 1)

        # Contrastive projections
        self.img_proj = nn.Linear(base_channel * 8, 256)
        self.text_proj_cl = nn.Linear(512, 256)

    def _encode_visual(self, x: torch.Tensor) -> List[torch.Tensor]:
        """Encode image to multi-scale features."""
        feats = self.v_enc(x)
        
        if self.v_adapters:
            feats = [adapter(f) for adapter, f in zip(self.v_adapters, feats)]
        
        if self.ch_adapt:
            feats = [adapt(f) for adapt, f in zip(self.ch_adapt, feats)]
        
        return feats

    def _encode_text(self, texts: List[str], device) -> torch.Tensor:
        """Encode text to token embeddings."""
        token_emb, _ = self.t_enc(texts, device)
        if self.text_proj:
            token_emb = self.text_proj(token_emb)
        return token_emb

    def _apply_text_mask(self, emb: torch.Tensor) -> torch.Tensor:
        if not self.training or self.text_mask_rate <= 0:
            return emb
        B, N, D = emb.shape
        mask = torch.rand(B, N, device=emb.device) > self.text_mask_rate
        mask[:, 0] = True  # Keep first token
        return emb * mask.unsqueeze(-1).float()

    def _apply_img_mask(self, feat: torch.Tensor) -> torch.Tensor:
        if not self.training or self.img_mask_rate <= 0:
            return feat
        B, C, H, W = feat.shape
        ps = max(1, H // 7)
        pH, pW = H // ps, W // ps
        mask = torch.rand(B, 1, pH, pW, device=feat.device) > self.img_mask_rate
        mask = F.interpolate(mask.float(), (H, W), mode='nearest')
        return feat * mask

    def forward(self, images: torch.Tensor, texts: Optional[List[str]] = None) -> Dict[str, torch.Tensor]:
        """Forward pass."""
        device = images.device
        
        # Encode
        v = self._encode_visual(images)
        l = self._encode_text(texts, device) if texts else None
        if l is not None:
            l = self._apply_text_mask(l)
        
        # Apply image mask to deepest level
        v[-1] = self._apply_img_mask(v[-1])
        
        # Fusion + Decode
        if self.num_levels == 5:
            # CNN: 5 levels [v0, v1, v2, v3, v4]
            if l is not None:
                f4 = self.fuse4(v[4], l)
                up3 = self.up3(v[3], f4)
                f3 = self.fuse3(up3, l)
                up2 = self.up2(v[2], f3)
                f2 = self.fuse2(up2, l)
                up1 = self.up1(v[1], f2)
                f1 = self.fuse1(up1, l)
                up0 = self.up0(v[0], f1)
            else:
                up3 = self.up3(v[3], v[4])
                up2 = self.up2(v[2], up3)
                up1 = self.up1(v[1], up2)
                up0 = self.up0(v[0], up1)
                f1, f2, f3, f4 = up1, up2, up3, v[4]
            
            pred = self.out0(up0)
            outputs = {'pred': pred}
            
            if self.deep_supervision and self.training:
                outputs['aux_preds'] = [self.out1(f1), self.out2(f2), self.out3(f3), self.out4(f4)]
        else:
            # ResNet: 4 levels [stem, l1, l2, l3]
            if l is not None:
                f3 = self.fuse3(v[3], l)
                up2 = self.up2(v[2], f3)
                f2 = self.fuse2(up2, l)
                up1 = self.up1(v[1], f2)
                f1 = self.fuse1(up1, l)
                up0 = self.up0(v[0], f1)
            else:
                up2 = self.up2(v[2], v[3])
                up1 = self.up1(v[1], up2)
                up0 = self.up0(v[0], up1)
                f1, f2, f3 = up1, up2, v[3]
            
            final = self.final_up(up0)
            pred = self.out0(final)
            outputs = {'pred': pred}
            
            if self.deep_supervision and self.training:
                outputs['aux_preds'] = [self.out1(up0), self.out2(f1), self.out3(f2)]
        
        return outputs

    def get_contrastive_embeddings(self, images: torch.Tensor, texts: List[str]):
        """For CaCL pretraining."""
        v = self._encode_visual(images)
        v_global = F.adaptive_avg_pool2d(v[-1], 1).flatten(1)
        
        with torch.no_grad():
            _, sent_emb = self.t_enc(texts, images.device)
            if self.text_proj:
                sent_emb = self.text_proj(sent_emb)
        
        v_out = F.normalize(self.img_proj(v_global), dim=-1)
        l_out = F.normalize(self.text_proj_cl(sent_emb), dim=-1)
        l_raw = F.normalize(sent_emb.detach().float(), dim=-1)
        
        return v_out, l_out, l_raw


# =============================================================================
# Build Function
# =============================================================================

def build_iris(config) -> IRIS:
    """Build IRIS model from config."""
    mcfg = config.get('model', config)
    dcfg = config.get('data', {})
    
    return IRIS(
        visual_encoder=mcfg.get('visual_encoder', 'cnn'),
        text_encoder=mcfg.get('text_encoder', 'clip'),
        fusion=mcfg.get('fusion', 'bcam'),
        num_classes=mcfg.get('num_classes', 1),
        img_size=dcfg.get('image_size', 224),
        base_channel=mcfg.get('base_channel', 64),
        max_token_len=mcfg.get('max_token_len', 18),
        num_heads=mcfg.get('num_heads', 8),
        dropout=mcfg.get('dropout', 0.5),
        attn_dropout=mcfg.get('attn_dropout', 0.0),
        expansion=mcfg.get('expansion', 4),
        deep_supervision=mcfg.get('deep_supervision', True),
        # Training
        freeze_visual=mcfg.get('freeze_visual', False),
        visual_pretrained=mcfg.get('visual_pretrained', None),
        text_mask_rate=mcfg.get('text_mask_rate', 0.3),
        img_mask_rate=mcfg.get('img_mask_rate', 0.3),
        adapter_reduction=mcfg.get('adapter_reduction', 4),
        adapter_scale=mcfg.get('adapter_scale', 0.1),
        memory_size=mcfg.get('memory_size', 0),
    )
```

### `models/losses.py`
```python
"""
Loss Functions for IRIS
- CaCL Loss (Stage I - Pretraining)
- Deep Supervision Loss (Stage II - Training)
- Dice + BCE Loss
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple


class DiceLoss(nn.Module):
    """Dice loss for binary segmentation."""
    
    def __init__(self, smooth: float = 1e-6):
        super().__init__()
        self.smooth = smooth
    
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred = torch.sigmoid(pred)
        
        pred_flat = pred.flatten(1)
        target_flat = target.flatten(1)
        
        intersection = (pred_flat * target_flat).sum(1)
        union = pred_flat.sum(1) + target_flat.sum(1)
        
        dice = (2 * intersection + self.smooth) / (union + self.smooth)
        
        return 1 - dice.mean()


class DiceBCELoss(nn.Module):
    """Combined Dice + BCE loss."""
    
    def __init__(self, dice_weight: float = 1.0, bce_weight: float = 0.5):
        super().__init__()
        
        self.dice_weight = dice_weight
        self.bce_weight = bce_weight
        
        self.dice = DiceLoss()
        self.bce = nn.BCEWithLogitsLoss()
    
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        dice_loss = self.dice(pred, target)
        bce_loss = self.bce(pred, target)
        
        return self.dice_weight * dice_loss + self.bce_weight * bce_loss


class PatchMaskGenerator(nn.Module):
    """Generate coarse ground truth masks for deep supervision."""
    
    def __init__(self, patch_sizes: List[int] = [2, 4, 8, 16]):
        super().__init__()
        self.patch_sizes = patch_sizes
    
    def forward(self, mask: torch.Tensor) -> List[torch.Tensor]:
        """
        Generate multi-scale GT masks.
        
        Args:
            mask: Full resolution mask [B, 1, H, W]
        
        Returns:
            List of coarse masks at different scales
        """
        coarse_masks = []
        
        for patch_size in self.patch_sizes:
            # Average pooling to get patch-level mask
            pooled = F.avg_pool2d(mask, kernel_size=patch_size, stride=patch_size)
            # Binarize: if any pixel in patch is positive, patch is positive
            coarse = (pooled > 0).float()
            coarse_masks.append(coarse)
        
        return coarse_masks


class DeepSupervisionLoss(nn.Module):
    """
    Deep supervision loss with asymmetric weights.
    
    Computes loss at multiple scales with decreasing weights
    for coarser predictions.
    """
    
    def __init__(
        self,
        loss_weights: List[float] = [0.5, 0.2, 0.15, 0.1, 0.05],
        asymmetric_weights: List[Tuple[float, float]] = None,
        bce_weight: float = 0.5,
    ):
        super().__init__()
        
        self.loss_weights = loss_weights
        self.asymmetric_weights = asymmetric_weights or [
            (0.5, 0.5),   # Scale 0: balanced
            (0.4, 0.6),   # Scale 1: slight positive bias
            (0.3, 0.7),   # Scale 2: moderate positive bias
            (0.2, 0.8),   # Scale 3: strong positive bias
            (0.1, 0.9),   # Scale 4: very strong positive bias
        ]
        self.bce_weight = bce_weight
        
        self.dice = DiceLoss()
        self.patch_generator = PatchMaskGenerator([2, 4, 8, 16])
    
    def _weighted_bce(
        self, 
        pred: torch.Tensor, 
        target: torch.Tensor, 
        neg_weight: float, 
        pos_weight: float
    ) -> torch.Tensor:
        """BCE with asymmetric class weights."""
        weights = torch.where(target > 0.5, pos_weight, neg_weight)
        bce = F.binary_cross_entropy_with_logits(pred, target, weight=weights)
        return bce
    
    def forward(
        self,
        pred: torch.Tensor,
        aux_preds: List[torch.Tensor],
        target: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute deep supervision loss.
        
        Args:
            pred: Main prediction [B, C, H, W]
            aux_preds: List of auxiliary predictions [f1, f2, f3, f4]
            target: Ground truth mask [B, C, H, W]
        
        Returns:
            Weighted sum of losses
        """
        # Main loss at full resolution
        neg_w, pos_w = self.asymmetric_weights[0]
        main_loss = self.dice(pred, target) + self.bce_weight * self._weighted_bce(pred, target, neg_w, pos_w)
        total_loss = self.loss_weights[0] * main_loss
        
        # Generate coarse GT masks
        coarse_targets = self.patch_generator(target)
        
        # Auxiliary losses
        for i, aux_pred in enumerate(aux_preds):
            coarse_target = coarse_targets[i]
            
            # Resize prediction to match coarse target
            if aux_pred.shape[2:] != coarse_target.shape[2:]:
                aux_pred = F.interpolate(
                    aux_pred, 
                    size=coarse_target.shape[2:], 
                    mode='bilinear', 
                    align_corners=True
                )
            
            neg_w, pos_w = self.asymmetric_weights[i + 1]
            aux_loss = self.dice(aux_pred, coarse_target) + self.bce_weight * self._weighted_bce(aux_pred, coarse_target, neg_w, pos_w)
            total_loss = total_loss + self.loss_weights[i + 1] * aux_loss
        
        return total_loss


class CaCLLoss(nn.Module):
    """
    Category-aware Contrastive Learning Loss (Stage I).
    
    Aligns image and text embeddings with temperature scaling
    and epsilon smoothing.
    """
    
    def __init__(self, temperature: float = 0.07, eps: float = 0.8):
        super().__init__()
        self.temperature = temperature
        self.eps = eps
    
    def forward(
        self, 
        v: torch.Tensor, 
        l: torch.Tensor, 
        l_raw: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute CaCL loss.
        
        Args:
            v: Image embeddings [B, D] (normalized)
            l: Text embeddings [B, D] (normalized, from learned projection)
            l_raw: Raw text embeddings [B, D] (normalized, from CLIP)
        
        Returns:
            Contrastive loss
        """
        B = v.size(0)
        device = v.device
        
        # Similarity matrices
        sim_v2l = v @ l.T / self.temperature      # [B, B]
        sim_l2v = l @ v.T / self.temperature      # [B, B]
        
        # Soft labels from raw CLIP text similarities
        raw_sim = l_raw @ l_raw.T                 # [B, B]
        soft_labels = F.softmax(raw_sim / self.temperature, dim=-1)
        
        # Epsilon smoothing
        hard_labels = torch.eye(B, device=device)
        labels = self.eps * soft_labels + (1 - self.eps) * hard_labels
        
        # Cross entropy losses
        loss_v2l = -torch.sum(labels * F.log_softmax(sim_v2l, dim=-1), dim=-1).mean()
        loss_l2v = -torch.sum(labels * F.log_softmax(sim_l2v, dim=-1), dim=-1).mean()
        
        return (loss_v2l + loss_l2v) / 2


def get_loss_function(name: str, **kwargs) -> nn.Module:
    """Get loss function by name."""
    if name == "deep_supervision":
        return DeepSupervisionLoss(**kwargs)
    elif name == "dice_bce":
        return DiceBCELoss(**kwargs)
    elif name == "cacl":
        return CaCLLoss(**kwargs)
    else:
        raise ValueError(f"Unknown loss: {name}")
```

### `README.md`
```markdown
# IRIS - Medical Image Segmentation

Text-guided medical image segmentation with MLP-only baseline (no KAN).

## Summary

| Dataset | Our Best | C2Seg Paper | MedLangViT | Model |
|---------|----------|-------------|------------|-------|
| QaTa-COV19 | **84.61%** Dice | 85.25% | 84.27% | `fusion_h8_e4` (MedKLIP+ClinicalBERT+BiFMD) |
| MosMedData+ | **75.45%** Dice | 77.81% | 75.95% | `mosmed_pretrain_mix` |

Note: All results use **Macro Dice** (per-sample average) for fair comparison with published papers.

## Experiment Results

### Configuration Legend

| Column | Values | Description |
|--------|--------|-------------|
| Pretrain | Yes/No | CaCL contrastive learning stage |
| Visual | CNN, Mix, MedKLIP | Visual encoder type |
| Text | CLIP, MedKLIP | Text encoder (frozen) |
| Fusion | BCAM, BiFMD | Fusion module type |

### QaTa-COV19 Dataset (Chest X-ray)

| Tag | Pretrain | Visual | Text | Fusion | Dice (%) | IoU (%) |
|-----|----------|--------|------|--------|----------|---------|
| `nopretrain_cnn` | No | CNN | CLIP | BCAM | 84.25 | 75.61 |
| `nopretrain_mix` | No | Mix | CLIP | BCAM | 84.16 | 75.53 |
| `pretrain_mix` | Yes | Mix | CLIP | BCAM | 84.00 | 75.20 |
| `pretrain_cnn` | Yes | CNN | CLIP | BCAM | 83.72 | 74.85 |
| `baseline_medklip_clip_bcam` | No | MedKLIP | CLIP | BCAM | 81.59 | 72.06 |
| `baseline_medklip_medklip_bcam` | No | MedKLIP | MedKLIP | BCAM | 80.78 | 71.11 |
| `baseline_medklip_clip_bifmd` | No | MedKLIP | CLIP | BiFMD | 80.28 | 70.41 |
| `baseline_medklip_medklip_bifmd` | No | MedKLIP | MedKLIP | BiFMD | 79.07 | 69.39 |
| **`fusion_h8_e4`** | No | MedKLIP | ClinicalBERT | BiFMD | **84.61** | **76.16** |
| `fusion_h4_e8` | No | MedKLIP | ClinicalBERT | BiFMD | <ins>84.29</ins> | <ins>75.81</ins> |
| `fusion_h8_e2` | No | MedKLIP | ClinicalBERT | BiFMD | <ins>84.29</ins> | 75.62 |
| `fusion_h4_e4` | No | MedKLIP | ClinicalBERT | BiFMD | 84.28 | 75.67 |
| `fusion_h4_e2` | No | MedKLIP | ClinicalBERT | BiFMD | 84.18 | 75.63 |
| `fusion_h4_e6` | No | MedKLIP | ClinicalBERT | BiFMD | 84.12 | 75.51 |
| `fusion_h8_e6` | No | MedKLIP | ClinicalBERT | BiFMD | 84.05 | 75.47 |
| `fusion_h8_e8` | No | MedKLIP | ClinicalBERT | BiFMD | 83.87 | 75.16 |
| MedLangViT | - | - | - | - | *84.27* | *75.93* |
| ARSeg | - | - | - | - | 84.09 | 72.64 |
| C2Seg (Paper) | - | - | - | - | **85.25** | **76.97** |

**Legend:** **Bold** = 1st, <ins>Underline</ins> = 2nd, *Italic* = 3rd

### MosMedData+ Dataset (CT Scan)

| Tag | Pretrain | Visual | Text | Fusion | Dice (%) | IoU (%) |
|-----|----------|--------|------|--------|----------|---------|
| **`pretrain_mix`** | Yes | Mix | CLIP | BCAM | **75.45** | **62.33** |
| `nopretrain_mix` | No | Mix | CLIP | BCAM | 73.08 | 59.29 |
| `nopretrain_cnn` | No | CNN | CLIP | BCAM | 73.03 | 59.30 |
| `pretrain_cnn` | Yes | CNN | CLIP | BCAM | 72.92 | 59.45 |
| `fusion_h8_e4` | No | MedKLIP | ClinicalBERT | BiFMD | 72.31 | 58.74 |
| MedLangViT | - | - | - | - | 75.95 | 63.17 |
| ARSeg | - | - | - | - | 73.24 | 59.82 |
| **C2Seg (Paper)** | - | - | - | - | **77.81** | **65.17** |

### Key Findings

**Visual Encoder:**
- CNN/Mix (custom) outperform MedKLIP visual encoder on QaTa
- Best: CNN without pretrain (84.25%) vs MedKLIP+CLIP+BCAM (81.59%)

**Text Encoder:**
- CLIP text encoder outperforms MedKLIP text encoder
- With MedKLIP visual + BCAM: CLIP +0.81% Dice (81.59% vs 80.78%)

**Fusion Module:**
- BCAM outperforms BiFMD consistently (~1.3-1.7% Dice improvement)

**Pretrain (CaCL):**
- Hurts QaTa slightly (84.25% vs 83.72% for CNN)
- Helps MosMed significantly (75.45% vs 73.08% for Mix)

**MedKLIP Domain:**
- MedKLIP pretrained on X-ray → works well on QaTa (X-ray)
- MedKLIP on MosMed (CT slices) → domain mismatch, underperforms CNN

**Best Configurations:**
- QaTa (X-ray): MedKLIP + ClinicalBERT + BiFMD + h8_e4 = **84.61%** Dice
- MosMed (CT): Mix + Pretrain + CLIP + BCAM = **75.45%** Dice

### Fusion Tuning Results (MedKLIP + ClinicalBERT + BiFMD + MultiScale)

Grid search over num_heads and expansion_ratio with:
- Visual: MedKLIP ResNet50 (pretrained, lr_scale=0.01)
- Text: ClinicalBERT
- Fusion: BiFMD with improvements (MLP projection, LayerNorm, learnable temperature)
- Adapter: MultiScale
- Patience: 30 epochs

| Config | num_heads | expansion | Test Dice | Test IoU |
|--------|-----------|-----------|-----------|----------|
| h4_e2 | 4 | 2 | 84.18% | 75.63% |
| h4_e4 | 4 | 4 | 84.28% | 75.67% |
| h4_e6 | 4 | 6 | 84.12% | 75.51% |
| <ins>h4_e8</ins> | 4 | 8 | <ins>84.29%</ins> | <ins>75.81%</ins> |
| <ins>h8_e2</ins> | 8 | 2 | <ins>84.29%</ins> | 75.62% |
| **h8_e4** | **8** | **4** | **84.61%** | **76.16%** |
| h8_e6 | 8 | 6 | 84.05% | 75.47% |
| h8_e8 | 8 | 8 | 83.87% | 75.16% |

**Legend:** **Bold** = 1st, <ins>Underline</ins> = 2nd

**Observations:**
- **Best config: h8_e4** achieves **84.61% Test Dice** - highest among all IRIS experiments
- Sweet spot: 8 heads with moderate expansion (4) performs best
- Too large expansion (6, 8) with 8 heads causes overfitting
- 4 heads with larger expansion (8) also works well (84.29%)

### Ablation Study Runs (Server Logs)

| Log File | Visual | Text | Notes |
|----------|--------|------|-------|
| `qata_ablation_cnn_clinicalbert_18.log` | CNN (4-level) | ClinicalBERT | max_len=18, Dice=81.30% |
| `qata_ablation_cnn_clinicalbert_bcam.log` | CNN (4-level) | ClinicalBERT | max_len=77, Dice=81.01% |
| `qata_ablation_cnn_medklip_bcam.log` | CNN (4-level) | PubMedBERT | MedKLIP text encoder, Dice=80.91% |
| `qata_ablation_medklip_clinicalbert.log` | MedKLIP ResNet50 | ClinicalBERT | Both medical encoders, Dice=79.83% |
| `qata_ablation_medklip_frozen.log` | MedKLIP ResNet50 (frozen) | CLIP | Freeze visual, Dice=78.87% |
| `qata_ablation_native_medklip_clip_bcam.log` | MedKLIP ResNet50 (native channels) | CLIP | Native ResNet channels (64/256/512/1024), Dice=79.57% |
| `qata_adapter_bottleneck.log` | MedKLIP ResNet50 (frozen+adapter) | CLIP | Bottleneck adapter, Dice=77.98% |
| `qata_adapter_spatial.log` | MedKLIP ResNet50 (frozen+adapter) | CLIP | Spatial adapter, Dice=78.84% |
| `qata_baseline_temp.log` | CNN (5-level) | CLIP | Baseline test run |
| `qata_clinicalbert_5level.log` | CNN (5-level) | ClinicalBERT | Full IRIS + BERT text, Dice=81.43% |

**Ablation Summary:**
- CLIP text encoder > ClinicalBERT > PubMedBERT
- max_token_len=18 > max_token_len=77 for short medical prompts
- CNN visual > MedKLIP ResNet50 (domain mismatch: MedKLIP trained on X-ray, QaTa is CT)
- Channel adapters help MedKLIP encoder performance

### Running Ablation

```bash
# Run all ablation experiments (MedKLIP visual)
./scripts/run_ablation.sh

# Quick test (2 epochs)
./scripts/run_ablation_test.sh
```

### Ablation Config

See `configs/qata_ablation.yaml` and `configs/mosmed_ablation.yaml` for ablation configurations.

## Usage

```bash
# Full pipeline: pretrain -> train -> eval
python run.py --config configs/qata.yaml --tag pretrain_cnn

# Skip pretrain
python run.py --config configs/qata.yaml --tag nopretrain_cnn --no_pretrain

# Use Mix encoder
python run.py --config configs/qata.yaml --tag pretrain_mix --encoder_type mix

# Eval only (appends to existing log)
python run.py --config configs/qata.yaml --tag pretrain_cnn --mode eval
```

## CLI Arguments

### Core Arguments

| Argument | Required | Default | Description |
|----------|----------|---------|-------------|
| `--config` | Yes | - | Config file path |
| `--tag` | Yes | - | Experiment tag (used for logs/checkpoints naming) |
| `--mode` | No | train | `train` (train + eval) or `eval` only |
| `--output_dir` | No | output | Output directory for logs and checkpoints |
| `--checkpoint` | No | - | Override checkpoint path for eval |

### Encoder Selection

| Argument | Default | Options | Description |
|----------|---------|---------|-------------|
| `--visual` | cnn | `cnn`, `resnet` | Visual encoder type |
| `--text` | clip | `clip`, `pubmedbert`, `clinicalbert` | Text encoder (frozen) |
| `--fusion` | bcam | `bcam`, `bifmd` | Fusion module type |
| `--pretrained` | None | path | Path to pretrained visual weights |
| `--freeze` | False | flag | Freeze visual encoder weights |

### Fusion Tuning

| Argument | Default | Description |
|----------|---------|-------------|
| `--num_heads` | 8 | Attention heads in fusion |
| `--expansion` | 4 | MLP expansion ratio |

### Training Options

| Argument | Default | Description |
|----------|---------|-------------|
| `--lr` | config | Learning rate |
| `--epochs` | config | Training epochs |
| `--patience` | 20 | Early stopping patience |
| `--batch_size` | config | Batch size |

### Example Commands

```bash
# Baseline: CNN + CLIP (best for QaTa)
python run.py --config configs/qata.yaml --tag baseline

# CNN + ClinicalBERT
python run.py --config configs/qata.yaml --tag cnn_clinical --text clinicalbert

# ResNet (MedKLIP) + CLIP
python run.py --config configs/qata.yaml --tag resnet_clip \
    --visual resnet --pretrained /path/to/medklip.pth

# Frozen ResNet + Adapter (auto-enabled for ResNet)
python run.py --config configs/qata.yaml --tag resnet_adapter \
    --visual resnet --freeze --pretrained /path/to/medklip.pth

# Tune fusion params
python run.py --config configs/qata.yaml --tag tuned --num_heads 4 --expansion 2

# Best config (84.61% Dice)
python run.py --config configs/qata.yaml --tag best \
    --visual resnet \
    --pretrained /path/to/medklip.pth \
    --text clinicalbert \
    --fusion bifmd \
    --num_heads 8 --expansion 4
```

## Output Structure

```
output/
├── logs/
│   ├── qata_pretrain_cnn.log
│   └── mosmed_nopretrain_mix.log
└── checkpoints/
    ├── qata_pretrain_cnn/
    │   ├── pretrain.pth
    │   └── best.pth
    └── mosmed_nopretrain_mix/
        └── best.pth
```

## Project Structure

```
iris/
├── run.py              # Training/eval script
├── configs/            # YAML configs (qata.yaml, mosmed.yaml)
├── datasets/           # Dataset loading
├── models/
│   ├── iris.py         # Main IRIS model
│   └── losses.py       # CaCL, DeepSupervision, DiceBCE
├── utils/              # Metrics, utilities
└── output/             # Logs, checkpoints
```

## Training Details

| Parameter | QaTa | MosMed |
|-----------|------|--------|
| Pretrain epochs | 100 | 100 |
| Train epochs | 300 | 300 |
| Batch size | 32 | 32 |
| Learning rate | 0.001 | 0.0003 |
| Early stopping | 20 epochs | 20 epochs |
| Optimizer | Adam (0.1x LR for encoder) | Adam |
| Scheduler | CosineAnnealingWarmRestarts | CosineAnnealingWarmRestarts |

## Model Architecture

### Encoder Types

- **CNN**: Pure convolutional DownBlocks (Conv -> BN -> ReLU -> MaxPool)
- **Mix**: DownBlocks with MLP residual (CNN output + MLP(CNN output))

### Text Encoder Options

| Encoder | Model | Output Dim | Best For |
|---------|-------|------------|----------|
| **CLIP** | openai/clip-vit-base-patch32 | 512 | Cross-modal alignment |
| **ClinicalBERT** | emilyalsentzer/Bio_ClinicalBERT | 768 | Medical domain knowledge |
| **PubMedBERT** | microsoft/BiomedNLP-PubMedBERT | 768 | Biomedical literature |

Note: MedKLIP uses ClinicalBERT for pretraining. When using MedKLIP visual encoder, ClinicalBERT text encoder provides native alignment.

### Fusion Modules

- **BCAM**: Bidirectional Cross Attention Module
- **BiFMD**: Bidirectional FiLM-Modulated Decoder (improved version)

### BiFMD Improvements

BiFMD includes several architectural improvements for fusion tuning:

| Improvement | Description |
|-------------|-------------|
| **MLP Text Projection** | 2-layer MLP (768->768->512) with LayerNorm and GELU instead of single linear, preserves semantic info from BERT encoders |
| **Pre-Attention LayerNorm** | LayerNorm on visual and text features before FiLM modulation, stabilizes training |
| **Learnable Temperature** | Learnable attention temperature instead of fixed 1/sqrt(d), allows model to adjust attention sharpness |

### Fusion Tuning Parameters

| Parameter | CLI Arg | Default | Description |
|-----------|---------|---------|-------------|
| **num_heads** | `--num_heads` | 8 | Number of attention heads in fusion |
| **expansion** | `--expansion` | 4 | MLP expansion ratio in fusion |

```bash
# Example: Tune fusion with fewer heads and dropout
python run.py --config configs/qata.yaml --tag fusion_tuned \
    --fusion bifmd \
    --num_heads 4 \
     \
    --expansion 2
```

### Visual Adapter

When using ResNet encoder (e.g., MedKLIP pretrained), IRIS automatically applies **MultiScale adapter** to each encoder level:

| Component | Description |
|-----------|-------------|
| **MultiScale Adapter** | Parallel 1x1 + 3x3 branches (~80K params/level) |

The adapter captures both local (1x1) and spatial (3x3) context, enabling effective fine-tuning of pretrained features for segmentation.

```bash
# ResNet encoder automatically uses MultiScale adapter
python run.py --config configs/qata.yaml --tag fusion_tune \
    --visual resnet \
    --pretrained /path/to/medklip.pth
```

### Differential Learning Rate

When using pretrained visual encoders (e.g., MedKLIP), different components use different learning rates:

| Component | LR Scale | Rationale |
|-----------|----------|-----------|
| Visual encoder | 0.01-0.1x | Preserve pretrained features |
| Visual adapters | 1x | New trainable module |
| Text projection | 1x | New trainable module |
| Fusion modules | 1x | New trainable module |
| Decoder | 1x | New trainable module |

```bash
# Example: MedKLIP with automatic MultiScale adapter
python run.py --config configs/qata.yaml --tag fusion_tune \
    --visual resnet \
    --pretrained /path/to/medklip.pth \
    --text clinicalbert \
    --fusion bifmd \
    --freeze
```

### MLP Design

Transformer FFN style with expansion factor:
```
Input (C) -> Linear (C -> 4C) -> GELU -> Dropout -> Linear (4C -> C) -> Output
```

### Training Stages

1. **Stage I (Pretrain)**: Category-aware Contrastive Learning (CaCL)
   - Learns visual-language alignment
   - Only visual encoder + projections trained (CLIP frozen)

2. **Stage II (Train)**: Segmentation with Deep Supervision
   - Multi-scale auxiliary outputs
   - Asymmetric loss weighting for class imbalance

## Metrics

All results use **Macro Dice** (per-sample average):
```python
dice_per_sample = [dice(sample_i) for i in range(N)]
macro_dice = mean(dice_per_sample)
```

This is the standard approach used in medical imaging papers, ensuring fair comparison regardless of image sizes or batch configurations.

## References

- C2Seg: "Towards Text-Mask Consistency in Medical Image Segmentation" (ICLR 2026)
- MedLangViT: Wang et al., 2025
- ARSeg: Wang et al., 2026
- Datasets:
  - [QaTa-COV19](https://www.kaggle.com/datasets/aysendegerli/qatacov19-dataset) - Chest X-ray COVID-19 segmentation
  - [MosMedData+](https://mosmed.ai/) - CT scan COVID-19 segmentation

---

Last updated: October 2026
```

### `run.py`
```python
"""
IRIS - Training and Evaluation Script
"""
import argparse
import os
import logging
import time
from datetime import datetime
from pathlib import Path

os.environ["TOKENIZERS_PARALLELISM"] = "false"

import torch
import torch.nn as nn
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts, CosineAnnealingLR
from torch.utils.data import DataLoader
from tqdm import tqdm

from models import IRIS, build_iris, DeepSupervisionLoss, DiceBCELoss
from datasets import get_dataloader
from utils import (
    compute_metrics_per_sample, set_seed, load_config, get_device, 
    save_checkpoint, load_checkpoint
)


# -----------------------------------------------------------------------------
# Utilities
# -----------------------------------------------------------------------------
class AverageMeter:
    """Computes and stores the average and current value."""
    def __init__(self):
        self.reset()
    
    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0
    
    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


def setup_logger(log_file: str, append: bool = False) -> logging.Logger:
    """Setup logging to file and console."""
    os.makedirs(os.path.dirname(log_file), exist_ok=True)
    
    logger = logging.getLogger('iris')
    logger.setLevel(logging.INFO)
    logger.handlers = []
    
    console = logging.StreamHandler()
    console.setLevel(logging.INFO)
    console.setFormatter(logging.Formatter('%(asctime)s - %(message)s', '%H:%M:%S'))
    logger.addHandler(console)
    
    file_handler = logging.FileHandler(log_file, mode='a' if append else 'w')
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
    logger.addHandler(file_handler)
    
    logger.info("")
    logger.info("=" * 60)
    logger.info(f"IRIS")
    logger.info(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    logger.info("=" * 60)
    logger.info("")
    
    return logger


def build_model(cfg: dict, device: torch.device) -> nn.Module:
    """Build IRIS model from config."""
    model = build_iris(cfg)
    return model.to(device)


# -----------------------------------------------------------------------------
# Training
# -----------------------------------------------------------------------------
def train(cfg: dict, model: nn.Module, device: torch.device, logger: logging.Logger):
    """Segmentation Training."""
    tcfg = cfg['train']
    mcfg = cfg['model']
    
    logger.info("=" * 60)
    logger.info("CONFIGURATION")
    logger.info("=" * 60)
    for section, values in cfg.items():
        if isinstance(values, dict):
            logger.info(f"[{section}]")
            for k, v in values.items():
                logger.info(f"  {k}: {v}")
    logger.info("=" * 60)
    
    train_loader = get_dataloader(
        cfg['data']['train_dir'],
        batch_size=tcfg['batch_size'],
        image_size=cfg['data']['image_size'],
        augment=True,
        shuffle=True,
        num_workers=cfg['data']['num_workers'],
    )
    
    val_loader = get_dataloader(
        cfg['data']['val_dir'],
        batch_size=tcfg['batch_size'],
        image_size=cfg['data']['image_size'],
        augment=False,
        shuffle=False,
        num_workers=cfg['data']['num_workers'],
    )
    
    # Loss
    if mcfg.get('deep_supervision', True):
        criterion = DeepSupervisionLoss(
            loss_weights=tcfg['loss_weights'],
            bce_weight=tcfg['bce_weight'],
        )
    else:
        criterion = DiceBCELoss(bce_weight=tcfg['bce_weight'])
    
    # Optimizer - differential LR for visual encoder
    visual_lr_scale = tcfg.get('visual_lr_scale', 0.1)
    base_lr = tcfg['lr']
    visual_lr = base_lr * visual_lr_scale
    
    visual_params = []
    adapter_params = []
    other_params = []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if 't_enc' in n:
            continue  # frozen
        if 'v_enc' in n or 'ch_adapt' in n:
            visual_params.append(p)
        elif 'v_adapters' in n:
            adapter_params.append(p)  # Adapters get full LR
        else:
            other_params.append(p)
    
    param_groups = [
        {'params': visual_params, 'lr': visual_lr, 'name': 'visual'},
        {'params': adapter_params, 'lr': base_lr, 'name': 'adapter'},
        {'params': other_params, 'lr': base_lr, 'name': 'other'},
    ]
    # Remove empty groups
    param_groups = [g for g in param_groups if len(g['params']) > 0]
    
    optimizer = torch.optim.Adam(param_groups, weight_decay=tcfg['weight_decay'])
    
    logger.info(f"LR: visual={visual_lr:.1e} ({visual_lr_scale}x), adapter/other={base_lr:.1e}")
    logger.info(f"Visual params: {sum(p.numel() for p in visual_params):,}")
    logger.info(f"Adapter params: {sum(p.numel() for p in adapter_params):,}")
    logger.info(f"Other params: {sum(p.numel() for p in other_params):,}")
    
    if tcfg.get('cosine_lr', True):
        scheduler = CosineAnnealingWarmRestarts(optimizer, T_0=10, T_mult=1, eta_min=1e-4)
    else:
        scheduler = CosineAnnealingLR(optimizer, T_max=tcfg['epochs'])
    
    ckpt_dir = Path(cfg['checkpoint_dir'])
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    
    logger.info(f"Train: {len(train_loader.dataset)} | Val: {len(val_loader.dataset)}")
    logger.info("-" * 60)
    
    best_dice = 0.0
    no_improve = 0
    
    for epoch in range(tcfg['epochs']):
        model.train()
        loss_meter = AverageMeter()
        epoch_start = time.time()
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{tcfg['epochs']}", leave=False)
        for batch in pbar:
            images = batch['image'].to(device)
            masks = batch['mask'].to(device)
            texts = batch['text']
            
            outputs = model(images, texts)
            
            if mcfg.get('deep_supervision', True) and 'aux_preds' in outputs:
                loss = criterion(outputs['pred'], outputs['aux_preds'], masks)
            else:
                loss = criterion(outputs['pred'], masks)
            
            optimizer.zero_grad()
            loss.backward()
            
            if tcfg.get('grad_clip', 0) > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), tcfg['grad_clip'])
            
            optimizer.step()
            
            loss_meter.update(loss.item(), images.size(0))
            pbar.set_postfix({'loss': f'{loss.item():.4f}'})
        
        scheduler.step()
        epoch_time = time.time() - epoch_start
        
        metrics = evaluate(model, val_loader, device, 0.5)
        
        logger.info(
            f"Epoch [{epoch+1}/{tcfg['epochs']}] Loss: {loss_meter.avg:.4f} | "
            f"Dice: {metrics['dice']:.2f}% | IoU: {metrics['iou']:.2f}% | "
            f"Time: {epoch_time:.1f}s"
        )
        
        if metrics['dice'] > best_dice:
            best_dice = metrics['dice']
            no_improve = 0
            save_checkpoint(
                {'epoch': epoch+1, 'model': model.state_dict(), 'best_dice': best_dice},
                str(ckpt_dir / 'best.pth')
            )
        else:
            no_improve += 1
        
        if no_improve >= tcfg.get('patience', 20):
            logger.info(f"Early stopping at epoch {epoch+1}")
            break
    
    logger.info(f"Training done. Best Dice: {best_dice:.2f}%")
    return model


# -----------------------------------------------------------------------------
# Evaluation
# -----------------------------------------------------------------------------
@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device, threshold: float = 0.5) -> dict:
    """Evaluate model with proper Macro averaging."""
    model.eval()
    
    all_dice = []
    all_iou = []
    
    for batch in loader:
        images = batch['image'].to(device)
        masks = batch['mask'].to(device)
        texts = batch['text']
        
        outputs = model(images, texts)
        pred = outputs['pred']
        
        # Get per-sample metrics
        metrics = compute_metrics_per_sample(pred, masks.unsqueeze(1), threshold)
        all_dice.append(metrics['dice'])  # [B]
        all_iou.append(metrics['iou'])    # [B]
    
    # Concat all samples and compute true Macro mean
    all_dice = torch.cat(all_dice)  # [N_total]
    all_iou = torch.cat(all_iou)    # [N_total]
    
    return {
        'dice': all_dice.mean().item() * 100,
        'iou': all_iou.mean().item() * 100,
    }


def full_evaluate(cfg: dict, model: nn.Module, device: torch.device, logger: logging.Logger):
    """Full evaluation on test set."""
    logger.info("=" * 60)
    logger.info("EVALUATION")
    logger.info("=" * 60)
    
    ckpt_path = cfg['checkpoint_path']
    if Path(ckpt_path).exists():
        ckpt = load_checkpoint(ckpt_path, model)
        logger.info(f"Loaded: {ckpt_path}")
    
    test_loader = get_dataloader(
        cfg['data']['test_dir'],
        batch_size=cfg['train']['batch_size'],
        image_size=cfg['data']['image_size'],
        augment=False,
        shuffle=False,
        num_workers=cfg['data']['num_workers'],
    )
    
    metrics = evaluate(model, test_loader, device, 0.5)
    
    logger.info(f"Test | Dice: {metrics['dice']:.2f}% | IoU: {metrics['iou']:.2f}%")
    return metrics


# -----------------------------------------------------------------------------
# CLI & Main
# -----------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser(description='IRIS Training')
    p.add_argument('--config', required=True, help='Config file')
    p.add_argument('--tag', required=True, help='Experiment tag')
    p.add_argument('--mode', default='train', choices=['train', 'eval'])
    
    # Model options
    p.add_argument('--visual', choices=['cnn', 'resnet'], help='Visual encoder')
    p.add_argument('--text', choices=['clip', 'pubmedbert', 'clinicalbert'], help='Text encoder')
    p.add_argument('--fusion', choices=['bcam', 'bifmd'], help='Fusion module')
    p.add_argument('--pretrained', help='Pretrained visual weights path')
    p.add_argument('--freeze', action='store_true', help='Freeze visual encoder')
    
    # Fusion tuning
    p.add_argument('--num_heads', type=int, help='Attention heads')
    p.add_argument('--expansion', type=int, help='MLP expansion ratio')
    p.add_argument('--memory_size', type=int, help='Linear memory size (0=disabled)')
    
    # Training options
    p.add_argument('--lr', type=float, help='Learning rate')
    p.add_argument('--epochs', type=int, help='Training epochs')
    p.add_argument('--patience', type=int, help='Early stopping patience')
    p.add_argument('--batch_size', type=int, help='Batch size')
    p.add_argument('--checkpoint', help='Checkpoint for eval')
    p.add_argument('--output_dir', default='output', help='Output directory')
    
    return p.parse_args()


def main():
    args = parse_args()
    cfg = load_config(args.config)
    
    # Apply CLI overrides
    if args.visual:
        cfg['model']['visual_encoder'] = args.visual
    if args.text:
        cfg['model']['text_encoder'] = args.text
    if args.fusion:
        cfg['model']['fusion'] = args.fusion
    if args.pretrained:
        cfg['model']['visual_pretrained'] = args.pretrained
    if args.freeze:
        cfg['model']['freeze_visual'] = True
    
    # Fusion tuning overrides
    if args.num_heads:
        cfg['model']['num_heads'] = args.num_heads
    if args.expansion:
        cfg['model']['expansion'] = args.expansion
    if args.memory_size is not None:
        cfg['model']['memory_size'] = args.memory_size
    
    # Training overrides
    if args.lr:
        cfg['train']['lr'] = args.lr
    if args.epochs:
        cfg['train']['epochs'] = args.epochs
    if args.patience:
        cfg['train']['patience'] = args.patience
    if args.batch_size:
        cfg['train']['batch_size'] = args.batch_size
    
    # Set paths
    dataset = cfg['project']['dataset']
    exp_name = f"{dataset}_{args.tag}"
    cfg['exp_name'] = exp_name
    
    output_dir = args.output_dir
    log_file = f"{output_dir}/logs/{exp_name}.log"
    cfg['checkpoint_dir'] = f"{output_dir}/checkpoints/{exp_name}"
    cfg['checkpoint_path'] = args.checkpoint or f"{cfg['checkpoint_dir']}/best.pth"
    
    # Setup
    set_seed(cfg['project']['seed'])
    device = get_device()
    
    os.makedirs(cfg['checkpoint_dir'], exist_ok=True)
    
    append_log = (args.mode == 'eval')
    logger = setup_logger(log_file, append=append_log)
    
    logger.info(f"Experiment: {cfg['exp_name']}")
    logger.info(f"Device: {device}")
    if torch.cuda.is_available():
        logger.info(f"GPU: {torch.cuda.get_device_name(0)}")
    
    # Build model
    model = build_model(cfg, device)
    num_params = sum(p.numel() for p in model.parameters())
    logger.info(f"Model: visual={cfg['model'].get('visual_encoder', 'cnn')}, "
                f"text={cfg['model'].get('text_encoder', 'clip')}, "
                f"fusion={cfg['model'].get('fusion', 'bcam')}")
    logger.info(f"Parameters: {num_params:,}")
    logger.info("")
    
    # Run
    if args.mode == 'train':
        train(cfg, model, device, logger)
        full_evaluate(cfg, model, device, logger)
    elif args.mode == 'eval':
        full_evaluate(cfg, model, device, logger)
    
    logger.info("")
    logger.info("=" * 60)
    logger.info(f"Finished: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    logger.info("=" * 60)


if __name__ == '__main__':
    main()
```

### `scripts/ablation_text.py`
```python
#!/usr/bin/env python3
"""
Text ablation study: How important is text for segmentation?

Experiments:
1. Correct text (baseline)
2. Random text (shuffle between samples)
3. Fixed text ("pulmonary infection")
4. Empty text ("")

Usage:
    python scripts/ablation_text.py \
        --config configs/qata.yaml \
        --checkpoint output/checkpoints/qata_fusion_h8_e4/best.pth \
        --visual resnet --text clinicalbert --fusion bifmd \
        --num_heads 8 --expansion 4
"""

import argparse
import os
import sys
import random
from pathlib import Path

import torch
import numpy as np
import yaml
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))

from models.iris import IRIS
from datasets.dataset import IRISDataset


def compute_dice(pred, target):
    """Compute Dice score."""
    pred_bin = (torch.sigmoid(pred) > 0.5).float()
    intersection = (pred_bin * target).sum()
    union = pred_bin.sum() + target.sum()
    dice = (2 * intersection / (union + 1e-8)).item()
    return dice


def evaluate_with_texts(model, dataset, text_fn, device, desc="Evaluating"):
    """
    Evaluate model with custom text function.
    
    Args:
        text_fn: Function(idx, original_text, all_texts) -> text to use
    """
    model.eval()
    all_texts = [dataset[i]['text'] for i in range(len(dataset))]
    
    dice_scores = []
    with torch.no_grad():
        for idx in tqdm(range(len(dataset)), desc=desc):
            sample = dataset[idx]
            img = sample['image'].unsqueeze(0).to(device)
            mask = sample['mask'].to(device)
            
            # Ensure mask is [1, H, W]
            if mask.dim() == 2:
                mask = mask.unsqueeze(0)
            elif mask.dim() == 3 and mask.shape[0] != 1:
                mask = mask.unsqueeze(0)
            
            original_text = sample['text']
            
            # Get text to use
            text = text_fn(idx, original_text, all_texts)
            
            # Forward
            pred = model(img, [text])
            if isinstance(pred, dict):
                pred = pred['pred']
            
            dice = compute_dice(pred, mask)
            dice_scores.append(dice)
            
            # Debug first sample
            if idx == 0:
                pred_sig = torch.sigmoid(pred)
                print(f"\n[DEBUG] First sample:")
                print(f"  Image shape: {img.shape}, range: [{img.min():.3f}, {img.max():.3f}]")
                print(f"  Mask shape: {mask.shape}, sum: {mask.sum().item():.0f}")
                print(f"  Pred shape: {pred.shape}, range: [{pred.min():.3f}, {pred.max():.3f}]")
                print(f"  Pred sigmoid range: [{pred_sig.min():.3f}, {pred_sig.max():.3f}]")
                print(f"  Pred > 0.5 sum: {(pred_sig > 0.5).sum().item()}")
                print(f"  Dice: {dice:.4f}")
    
    return dice_scores


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, required=True)
    parser.add_argument('--checkpoint', type=str, required=True)
    parser.add_argument('--visual', type=str, default='resnet')
    parser.add_argument('--text', type=str, default='clinicalbert')
    parser.add_argument('--fusion', type=str, default='bifmd')
    parser.add_argument('--num_heads', type=int, default=8)
    parser.add_argument('--expansion', type=int, default=4)
    parser.add_argument('--memory_size', type=int, default=0)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Load config
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    
    # Create model
    model = IRIS(
        visual_encoder=args.visual,
        text_encoder=args.text,
        fusion=args.fusion,
        num_classes=cfg.get('model', {}).get('num_classes', 1),
        img_size=cfg['data']['image_size'],
        base_channel=cfg.get('model', {}).get('base_channel', 64),
        num_heads=args.num_heads,
        expansion=args.expansion,
        memory_size=args.memory_size,
    ).to(device)
    
    # Load checkpoint
    ckpt = torch.load(args.checkpoint, map_location=device)
    
    # Check what's in checkpoint
    print(f"\nCheckpoint keys: {list(ckpt.keys())}")
    
    # Get state dict - try different keys
    if 'model_state_dict' in ckpt:
        state = ckpt['model_state_dict']
    elif 'model' in ckpt:
        state = ckpt['model']
    elif 'state_dict' in ckpt:
        state = ckpt['state_dict']
    else:
        state = ckpt
    
    # Load with strict to see missing/unexpected keys
    missing, unexpected = model.load_state_dict(state, strict=False)
    print(f"Missing keys: {len(missing)}")
    if missing:
        print(f"  First 5: {missing[:5]}")
    print(f"Unexpected keys: {len(unexpected)}")
    if unexpected:
        print(f"  First 5: {unexpected[:5]}")
    
    print(f"Loaded: {args.checkpoint}")
    
    # Load test dataset
    dataset = IRISDataset(
        root_dir=cfg['data']['test_dir'],
        image_size=cfg['data']['image_size'],
        augment=False,
    )
    print(f"Test samples: {len(dataset)}")
    
    # Prepare shuffled indices for random text
    shuffled_indices = list(range(len(dataset)))
    random.shuffle(shuffled_indices)
    
    # Define text functions
    text_fns = {
        'correct': lambda idx, orig, all_t: orig,
        'random': lambda idx, orig, all_t: all_t[shuffled_indices[idx]],
        'fixed': lambda idx, orig, all_t: "pulmonary infection",
        'empty': lambda idx, orig, all_t: "",
    }
    
    # Run ablations
    print("\n" + "="*60)
    print("TEXT ABLATION STUDY")
    print("="*60)
    
    results = {}
    for name, text_fn in text_fns.items():
        scores = evaluate_with_texts(model, dataset, text_fn, device, f"[{name}]")
        mean_dice = np.mean(scores) * 100
        std_dice = np.std(scores) * 100
        results[name] = (mean_dice, std_dice)
        print(f"\n{name:>10}: Dice = {mean_dice:.2f}% ± {std_dice:.2f}%")
    
    # Summary
    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)
    baseline = results['correct'][0]
    for name, (mean, std) in results.items():
        diff = mean - baseline
        print(f"{name:>10}: {mean:.2f}% (Δ = {diff:+.2f}%)")
    
    # Interpretation
    print("\n" + "="*60)
    print("INTERPRETATION")
    print("="*60)
    
    random_drop = baseline - results['random'][0]
    fixed_drop = baseline - results['fixed'][0]
    empty_drop = baseline - results['empty'][0]
    
    if random_drop < 1.0:
        print("⚠️  Random text ≈ Correct text")
        print("   → Text provides LITTLE discriminative information")
        print("   → Model relies mostly on visual features")
    else:
        print(f"✓  Random text drops {random_drop:.1f}%")
        print("   → Text IS important for segmentation")
    
    if fixed_drop < 2.0:
        print(f"⚠️  Fixed text ≈ Correct text (drop {fixed_drop:.1f}%)")
        print("   → Specific text content doesn't matter much")
    
    if empty_drop > 5.0:
        print(f"✓  Empty text drops {empty_drop:.1f}%")
        print("   → Model needs SOME text signal")


if __name__ == '__main__':
    main()
```

### `scripts/analyze_dice_distribution.py`
```python
#!/usr/bin/env python3
"""
Analyze Dice score distribution on test set.

Output:
- Histogram of Dice scores
- Statistics (mean, median, percentiles)
- Breakdown by Dice ranges
- Worst samples analysis

Usage:
    python scripts/analyze_dice_distribution.py \
        --config configs/qata.yaml \
        --checkpoint output/checkpoints/qata_fusion_h8_e4/best.pth \
        --visual resnet --text clinicalbert --fusion bifmd \
        --num_heads 8 --expansion 4
"""

import argparse
import os
import sys
import json
from pathlib import Path

import torch
import numpy as np
import yaml
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))

from models.iris import IRIS
from datasets.dataset import IRISDataset


def compute_dice(pred, target):
    """Compute Dice score."""
    pred_bin = (torch.sigmoid(pred) > 0.5).float()
    intersection = (pred_bin * target).sum()
    union = pred_bin.sum() + target.sum()
    return (2 * intersection / (union + 1e-8)).item()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, required=True)
    parser.add_argument('--checkpoint', type=str, required=True)
    parser.add_argument('--visual', type=str, default='resnet')
    parser.add_argument('--text', type=str, default='clinicalbert')
    parser.add_argument('--fusion', type=str, default='bifmd')
    parser.add_argument('--num_heads', type=int, default=8)
    parser.add_argument('--expansion', type=int, default=4)
    parser.add_argument('--memory_size', type=int, default=0)
    parser.add_argument('--output_dir', type=str, default='output/analysis/dice_distribution')
    args = parser.parse_args()
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Load config
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    
    # Create model
    model = IRIS(
        visual_encoder=args.visual,
        text_encoder=args.text,
        fusion=args.fusion,
        num_classes=cfg.get('model', {}).get('num_classes', 1),
        img_size=cfg['data']['image_size'],
        base_channel=cfg.get('model', {}).get('base_channel', 64),
        num_heads=args.num_heads,
        expansion=args.expansion,
        memory_size=args.memory_size,
    ).to(device)
    
    # Load checkpoint
    ckpt = torch.load(args.checkpoint, map_location=device)
    if 'model' in ckpt:
        state = ckpt['model']
    elif 'model_state_dict' in ckpt:
        state = ckpt['model_state_dict']
    else:
        state = ckpt
    model.load_state_dict(state, strict=False)
    model.eval()
    print(f"Loaded: {args.checkpoint}")
    
    # Load test dataset
    dataset = IRISDataset(
        root_dir=cfg['data']['test_dir'],
        image_size=cfg['data']['image_size'],
        augment=False,
    )
    print(f"Test samples: {len(dataset)}")
    
    # Compute Dice for all samples
    results = []
    with torch.no_grad():
        for idx in tqdm(range(len(dataset)), desc="Computing Dice"):
            sample = dataset[idx]
            img = sample['image'].unsqueeze(0).to(device)
            mask = sample['mask'].to(device)
            text = sample['text']
            path = sample['path']
            
            if mask.dim() == 2:
                mask = mask.unsqueeze(0)
            
            pred = model(img, [text])
            if isinstance(pred, dict):
                pred = pred['pred']
            
            dice = compute_dice(pred, mask)
            
            results.append({
                'idx': idx,
                'image_id': os.path.basename(path),
                'text': text,
                'dice': dice,
                'mask_size': mask.sum().item(),
            })
    
    # Convert to numpy for analysis
    dice_scores = np.array([r['dice'] for r in results]) * 100
    
    # Print statistics
    print("\n" + "="*60)
    print("DICE SCORE DISTRIBUTION")
    print("="*60)
    
    print(f"\n=== Basic Statistics ===")
    print(f"  Samples: {len(dice_scores)}")
    print(f"  Mean: {np.mean(dice_scores):.2f}%")
    print(f"  Std: {np.std(dice_scores):.2f}%")
    print(f"  Median: {np.median(dice_scores):.2f}%")
    print(f"  Min: {np.min(dice_scores):.2f}%")
    print(f"  Max: {np.max(dice_scores):.2f}%")
    
    print(f"\n=== Percentiles ===")
    for p in [5, 10, 25, 50, 75, 90, 95]:
        print(f"  {p}th: {np.percentile(dice_scores, p):.2f}%")
    
    print(f"\n=== Distribution by Range ===")
    ranges = [
        (0, 10, "Failed (0-10%)"),
        (10, 30, "Very Poor (10-30%)"),
        (30, 50, "Poor (30-50%)"),
        (50, 70, "Below Avg (50-70%)"),
        (70, 85, "Average (70-85%)"),
        (85, 95, "Good (85-95%)"),
        (95, 100.1, "Excellent (95-100%)"),
    ]
    
    for low, high, label in ranges:
        count = np.sum((dice_scores >= low) & (dice_scores < high))
        pct = count / len(dice_scores) * 100
        bar = '#' * int(pct / 2)
        print(f"  {label:22s}: {count:5d} ({pct:5.1f}%) {bar}")
    
    # Worst samples
    print(f"\n=== Worst 10 Samples ===")
    sorted_results = sorted(results, key=lambda x: x['dice'])
    for r in sorted_results[:10]:
        print(f"  [{r['dice']*100:5.1f}%] {r['image_id'][:40]}")
        print(f"         Text: '{r['text'][:60]}...'")
    
    # Best samples
    print(f"\n=== Best 10 Samples ===")
    for r in sorted_results[-10:]:
        print(f"  [{r['dice']*100:5.1f}%] {r['image_id'][:40]}")
    
    # Save results
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Save detailed results as JSON
    output_file = os.path.join(args.output_dir, 'dice_results.json')
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved detailed results to: {output_file}")
    
    # Save summary
    summary = {
        'n_samples': len(dice_scores),
        'mean': float(np.mean(dice_scores)),
        'std': float(np.std(dice_scores)),
        'median': float(np.median(dice_scores)),
        'min': float(np.min(dice_scores)),
        'max': float(np.max(dice_scores)),
        'percentiles': {str(p): float(np.percentile(dice_scores, p)) for p in [5, 10, 25, 50, 75, 90, 95]},
        'distribution': {label: int(np.sum((dice_scores >= low) & (dice_scores < high))) 
                        for low, high, label in ranges},
    }
    
    summary_file = os.path.join(args.output_dir, 'summary.json')
    with open(summary_file, 'w') as f:
        json.dump(summary, f, indent=2)
    print(f"Saved summary to: {summary_file}")


if __name__ == '__main__':
    main()
```

### `scripts/analyze_dice.py`
```python
"""
IRIS - Per-Text Dice Analysis
Group test samples by text, compute avg model Dice for each text group.
"""
import argparse
import os
from pathlib import Path
from collections import defaultdict

import torch
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm

from models import build_iris
from datasets import get_dataloader
from utils import load_config, get_device, load_checkpoint


def analyze_per_text(
    model, 
    dataloader, 
    device, 
    output_dir: str,
    threshold: float = 0.5
):
    """
    Group samples by text, compute avg model Dice for each group.
    """
    model.eval()
    
    # Collect results per text
    text_results = defaultdict(list)
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Running inference"):
            images = batch['image'].to(device)
            masks = batch['mask'].to(device)
            texts = batch['text']
            
            # Forward
            outputs = model(images, texts)
            preds = outputs['pred'] if isinstance(outputs, dict) else outputs
            preds = torch.sigmoid(preds)
            
            for i in range(len(images)):
                pred = preds[i, 0].cpu().numpy()
                mask = masks[i, 0].cpu().numpy()
                text = texts[i]
                
                # Compute Dice
                pred_bin = (pred > threshold).astype(np.float32)
                intersection = (pred_bin * mask).sum()
                dice = (2 * intersection + 1e-6) / (pred_bin.sum() + mask.sum() + 1e-6) * 100
                
                text_results[text].append(dice)
    
    # Aggregate per text
    results = []
    for text, dices in text_results.items():
        results.append({
            'text': text,
            'count': len(dices),
            'mean_dice': np.mean(dices),
            'std_dice': np.std(dices),
            'min_dice': np.min(dices),
            'max_dice': np.max(dices),
        })
    
    # Sort by mean_dice
    results.sort(key=lambda x: x['mean_dice'])
    
    # Print statistics
    print("\n" + "=" * 80)
    print("PER-TEXT DICE ANALYSIS")
    print("=" * 80)
    
    print(f"\nTotal unique texts: {len(results)}")
    print(f"Total samples: {sum(r['count'] for r in results)}")
    
    all_mean_dices = [r['mean_dice'] for r in results]
    all_counts = [r['count'] for r in results]
    
    print(f"\nOverall stats:")
    print(f"  Mean of text means: {np.mean(all_mean_dices):.2f}%")
    print(f"  Std of text means: {np.std(all_mean_dices):.2f}%")
    print(f"  Min text mean: {np.min(all_mean_dices):.2f}%")
    print(f"  Max text mean: {np.max(all_mean_dices):.2f}%")
    
    # Worst 10 texts
    print("\n" + "-" * 80)
    print("WORST 10 TEXTS (lowest Dice):")
    print("-" * 80)
    for r in results[:10]:
        text_short = r['text'][:50] + "..." if len(r['text']) > 50 else r['text']
        print(f"  [{r['count']:3d}] Dice: {r['mean_dice']:5.1f}% ± {r['std_dice']:4.1f}%  | {text_short}")
    
    # Best 10 texts
    print("\n" + "-" * 80)
    print("BEST 10 TEXTS (highest Dice):")
    print("-" * 80)
    for r in results[-10:]:
        text_short = r['text'][:50] + "..." if len(r['text']) > 50 else r['text']
        print(f"  [{r['count']:3d}] Dice: {r['mean_dice']:5.1f}% ± {r['std_dice']:4.1f}%  | {text_short}")
    
    # Correlation: count vs dice
    correlation = np.corrcoef(all_counts, all_mean_dices)[0, 1]
    print(f"\nCorrelation (count vs dice): {correlation:.3f}")
    
    # Create plots
    os.makedirs(output_dir, exist_ok=True)
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    
    # Histogram of mean dice per text
    axes[0, 0].hist(all_mean_dices, bins=30, edgecolor='black', alpha=0.7)
    axes[0, 0].axvline(np.mean(all_mean_dices), color='red', linestyle='--', 
                        label=f'Mean: {np.mean(all_mean_dices):.1f}%')
    axes[0, 0].set_xlabel('Mean Dice per Text (%)')
    axes[0, 0].set_ylabel('Number of Texts')
    axes[0, 0].set_title('Distribution of Per-Text Dice')
    axes[0, 0].legend()
    
    # Count vs Dice scatter
    axes[0, 1].scatter(all_counts, all_mean_dices, alpha=0.5)
    axes[0, 1].set_xlabel('Sample Count per Text')
    axes[0, 1].set_ylabel('Mean Dice (%)')
    axes[0, 1].set_title(f'Count vs Dice (r={correlation:.3f})')
    
    # Worst 20 texts bar
    worst_20 = results[:20]
    y_pos = np.arange(len(worst_20))
    axes[1, 0].barh(y_pos, [r['mean_dice'] for r in worst_20], 
                     xerr=[r['std_dice'] for r in worst_20], color='salmon')
    axes[1, 0].set_yticks(y_pos)
    labels = [r['text'][:30] + "..." if len(r['text']) > 30 else r['text'] for r in worst_20]
    axes[1, 0].set_yticklabels(labels, fontsize=7)
    axes[1, 0].set_xlabel('Mean Dice (%)')
    axes[1, 0].set_title('WORST 20 Texts')
    axes[1, 0].invert_yaxis()
    
    # Best 20 texts bar
    best_20 = results[-20:]
    y_pos = np.arange(len(best_20))
    axes[1, 1].barh(y_pos, [r['mean_dice'] for r in best_20],
                     xerr=[r['std_dice'] for r in best_20], color='lightgreen')
    axes[1, 1].set_yticks(y_pos)
    labels = [r['text'][:30] + "..." if len(r['text']) > 30 else r['text'] for r in best_20]
    axes[1, 1].set_yticklabels(labels, fontsize=7)
    axes[1, 1].set_xlabel('Mean Dice (%)')
    axes[1, 1].set_title('BEST 20 Texts')
    axes[1, 1].invert_yaxis()
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'per_text_dice.png'), dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"\nPlot saved to: {os.path.join(output_dir, 'per_text_dice.png')}")
    
    # Save CSV
    csv_path = os.path.join(output_dir, 'per_text_dice.csv')
    with open(csv_path, 'w') as f:
        f.write("count,mean_dice,std_dice,min_dice,max_dice,text\n")
        for r in results:
            text_escaped = r['text'].replace('"', '""')
            f.write(f"{r['count']},{r['mean_dice']:.2f},{r['std_dice']:.2f},{r['min_dice']:.2f},{r['max_dice']:.2f},\"{text_escaped}\"\n")
    
    print(f"CSV saved to: {csv_path}")
    
    return results


def main():
    parser = argparse.ArgumentParser(description='Per-Text Dice Analysis')
    parser.add_argument('--config', required=True, help='Config file')
    parser.add_argument('--checkpoint', required=True, help='Model checkpoint')
    parser.add_argument('--output_dir', default='output/analysis/per_text_dice', help='Output directory')
    parser.add_argument('--split', default='test', choices=['train', 'val', 'test'])
    # Model overrides
    parser.add_argument('--visual', choices=['cnn', 'resnet'], help='Visual encoder')
    parser.add_argument('--text', choices=['clip', 'pubmedbert', 'clinicalbert'], help='Text encoder')
    parser.add_argument('--fusion', choices=['bcam', 'bifmd'], help='Fusion module')
    parser.add_argument('--num_heads', type=int, help='Attention heads')
    parser.add_argument('--expansion', type=int, help='MLP expansion')
    args = parser.parse_args()
    
    # Load config
    cfg = load_config(args.config)
    
    # Apply overrides
    if args.visual:
        cfg['model']['visual_encoder'] = args.visual
    if args.text:
        cfg['model']['text_encoder'] = args.text
    if args.fusion:
        cfg['model']['fusion'] = args.fusion
    if args.num_heads:
        cfg['model']['num_heads'] = args.num_heads
    if args.expansion:
        cfg['model']['expansion'] = args.expansion
    
    device = get_device()
    
    # Build model
    model = build_iris(cfg)
    model = model.to(device)
    
    # Load checkpoint
    if os.path.exists(args.checkpoint):
        load_checkpoint(args.checkpoint, model)
        print(f"Loaded checkpoint: {args.checkpoint}")
    else:
        print(f"Checkpoint not found: {args.checkpoint}")
        return
    
    # Get dataloader
    split_dir = cfg['data'][f'{args.split}_dir']
    dataloader = get_dataloader(
        split_dir,
        batch_size=32,
        image_size=cfg['data']['image_size'],
        num_workers=cfg['data']['num_workers'],
        augment=False,
        shuffle=False
    )
    
    # Analyze
    exp_name = Path(args.checkpoint).parent.name
    output_dir = os.path.join(args.output_dir, exp_name)
    
    analyze_per_text(model, dataloader, device, output_dir)


if __name__ == '__main__':
    main()
```

### `scripts/analyze_laterality.py`
```python
"""
IRIS - Laterality Analysis Script
Analyze samples with "left"/"right" in text to check if model confuses sides.
"""
import argparse
import os
from pathlib import Path

import torch
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

from models import build_iris
from datasets import get_dataloader
from utils import load_config, get_device, load_checkpoint


def analyze_laterality(
    model, 
    dataloader, 
    device, 
    output_dir: str,
    threshold: float = 0.5
):
    """
    Analyze samples with laterality keywords (left/right).
    Check if model correctly segments the specified side.
    """
    model.eval()
    
    # Keywords to look for
    left_keywords = ['left', 'left lung', 'left lobe']
    right_keywords = ['right', 'right lung', 'right lobe']
    bilateral_keywords = ['bilateral', 'both']
    
    # Collect samples with laterality info
    left_samples = []
    right_samples = []
    bilateral_samples = []
    unilateral_samples = []  # Has left/right but NOT bilateral
    
    with torch.no_grad():
        for batch in dataloader:
            images = batch['image'].to(device)
            masks = batch['mask'].to(device)
            texts = batch['text']
            paths = batch.get('path', [''] * len(images))
            
            # Forward
            outputs = model(images, texts)
            preds = outputs['pred'] if isinstance(outputs, dict) else outputs
            preds = torch.sigmoid(preds)
            
            for i in range(len(images)):
                text_lower = texts[i].lower()
                
                # Check keywords
                has_left = any(kw in text_lower for kw in left_keywords)
                has_right = any(kw in text_lower for kw in right_keywords)
                has_bilateral = any(kw in text_lower for kw in bilateral_keywords)
                
                if not (has_left or has_right or has_bilateral):
                    continue  # Skip samples without laterality info
                
                pred = preds[i, 0].cpu().numpy()
                mask = masks[i, 0].cpu().numpy()
                img = images[i].cpu().numpy().transpose(1, 2, 0)
                img = np.clip(img, 0, 1)
                
                pred_bin = (pred > threshold).astype(np.float32)
                
                # Compute Dice
                intersection = (pred_bin * mask).sum()
                dice = (2 * intersection + 1e-6) / (pred_bin.sum() + mask.sum() + 1e-6) * 100
                
                # Compute left/right distribution
                h, w = mask.shape
                mid = w // 2
                
                gt_left = mask[:, :mid].sum()
                gt_right = mask[:, mid:].sum()
                gt_total = mask.sum() + 1e-6
                gt_left_ratio = gt_left / gt_total * 100
                gt_right_ratio = gt_right / gt_total * 100
                
                pred_left = pred_bin[:, :mid].sum()
                pred_right = pred_bin[:, mid:].sum()
                pred_total = pred_bin.sum() + 1e-6
                pred_left_ratio = pred_left / pred_total * 100
                pred_right_ratio = pred_right / pred_total * 100
                
                sample = {
                    'image': img,
                    'mask': mask,
                    'pred': pred,
                    'pred_bin': pred_bin,
                    'text': texts[i],
                    'dice': dice,
                    'path': paths[i],
                    'gt_left_ratio': gt_left_ratio,
                    'gt_right_ratio': gt_right_ratio,
                    'pred_left_ratio': pred_left_ratio,
                    'pred_right_ratio': pred_right_ratio,
                    'has_left': has_left,
                    'has_right': has_right,
                    'has_bilateral': has_bilateral,
                }
                
                if has_bilateral:
                    bilateral_samples.append(sample)
                elif has_left and not has_right:
                    left_samples.append(sample)
                    unilateral_samples.append(sample)
                elif has_right and not has_left:
                    right_samples.append(sample)
                    unilateral_samples.append(sample)
    
    # Print statistics
    print("\n" + "=" * 60)
    print("LATERALITY ANALYSIS")
    print("=" * 60)
    
    print(f"\nSample counts:")
    print(f"  'left' only: {len(left_samples)}")
    print(f"  'right' only: {len(right_samples)}")
    print(f"  'bilateral': {len(bilateral_samples)}")
    print(f"  Unilateral (left OR right, not bilateral): {len(unilateral_samples)}")
    
    # Analyze unilateral samples - are predictions on correct side?
    if unilateral_samples:
        print("\n" + "-" * 40)
        print("UNILATERAL SAMPLES ANALYSIS")
        print("-" * 40)
        
        correct_side = 0
        wrong_side = 0
        
        for s in unilateral_samples:
            # For "left" samples, prediction should be mostly on left
            # For "right" samples, prediction should be mostly on right
            if s['has_left']:
                expected_dominant = 'left'
                actual_dominant = 'left' if s['pred_left_ratio'] > s['pred_right_ratio'] else 'right'
            else:
                expected_dominant = 'right'
                actual_dominant = 'left' if s['pred_left_ratio'] > s['pred_right_ratio'] else 'right'
            
            if expected_dominant == actual_dominant:
                correct_side += 1
            else:
                wrong_side += 1
        
        print(f"  Prediction on correct side: {correct_side}/{len(unilateral_samples)} ({100*correct_side/len(unilateral_samples):.1f}%)")
        print(f"  Prediction on WRONG side: {wrong_side}/{len(unilateral_samples)} ({100*wrong_side/len(unilateral_samples):.1f}%)")
        
        # Average Dice
        avg_dice = np.mean([s['dice'] for s in unilateral_samples])
        print(f"  Average Dice: {avg_dice:.2f}%")
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Visualize worst cases (wrong side or low dice)
    print("\n" + "-" * 40)
    print("VISUALIZING SAMPLES")
    print("-" * 40)
    
    # Sort by dice (worst first)
    all_laterality = left_samples + right_samples + bilateral_samples
    all_laterality.sort(key=lambda x: x['dice'])
    
    # Take worst N samples
    n_visualize = min(20, len(all_laterality))
    worst_samples = all_laterality[:n_visualize]
    
    # Create visualization
    for idx, sample in enumerate(worst_samples):
        fig, axes = plt.subplots(1, 4, figsize=(20, 5))
        
        # Determine label
        if sample['has_bilateral']:
            label = "Bilateral"
            color = "purple"
        elif sample['has_left']:
            label = "LEFT"
            color = "blue"
        else:
            label = "RIGHT"
            color = "green"
        
        # Image with center line
        axes[0].imshow(sample['image'])
        h, w, _ = sample['image'].shape
        axes[0].axvline(x=w//2, color='yellow', linestyle='--', linewidth=2, label='Center')
        axes[0].set_title(f"{label} | Dice: {sample['dice']:.1f}%", color=color, fontweight='bold', fontsize=14)
        axes[0].axis('off')
        
        # Ground truth with ratio
        axes[1].imshow(sample['mask'], cmap='gray')
        axes[1].axvline(x=w//2, color='yellow', linestyle='--', linewidth=2)
        axes[1].set_title(f"GT (L:{sample['gt_left_ratio']:.0f}% | R:{sample['gt_right_ratio']:.0f}%)", fontsize=12)
        axes[1].axis('off')
        
        # Prediction with ratio
        axes[2].imshow(sample['pred_bin'], cmap='gray')
        axes[2].axvline(x=w//2, color='yellow', linestyle='--', linewidth=2)
        axes[2].set_title(f"Pred (L:{sample['pred_left_ratio']:.0f}% | R:{sample['pred_right_ratio']:.0f}%)", fontsize=12)
        axes[2].axis('off')
        
        # Overlay
        overlay = sample['image'].copy()
        tp = (sample['pred_bin'] == 1) & (sample['mask'] == 1)
        fp = (sample['pred_bin'] == 1) & (sample['mask'] == 0)
        fn = (sample['pred_bin'] == 0) & (sample['mask'] == 1)
        overlay[tp] = [0, 1, 0]  # Green
        overlay[fp] = [1, 0, 0]  # Red
        overlay[fn] = [0, 0, 1]  # Blue
        axes[3].imshow(overlay)
        axes[3].axvline(x=w//2, color='yellow', linestyle='--', linewidth=2)
        axes[3].set_title("Overlay (G=TP, R=FP, B=FN)", fontsize=12)
        axes[3].axis('off')
        
        # Text as suptitle
        text = sample['text']
        if len(text) > 80:
            text = text[:77] + "..."
        plt.suptitle(f'Text: "{text}"', fontsize=11, y=1.02)
        
        plt.tight_layout()
        
        save_name = f"{idx:02d}_{label.lower()}_dice{sample['dice']:.0f}.png"
        plt.savefig(os.path.join(output_dir, save_name), dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"  Saved: {save_name}")
    
    # Summary figure
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    # Dice distribution by category
    if left_samples:
        axes[0, 0].hist([s['dice'] for s in left_samples], bins=20, alpha=0.7, label=f'Left (n={len(left_samples)})')
    if right_samples:
        axes[0, 0].hist([s['dice'] for s in right_samples], bins=20, alpha=0.7, label=f'Right (n={len(right_samples)})')
    if bilateral_samples:
        axes[0, 0].hist([s['dice'] for s in bilateral_samples], bins=20, alpha=0.7, label=f'Bilateral (n={len(bilateral_samples)})')
    axes[0, 0].set_xlabel('Dice Score (%)')
    axes[0, 0].set_ylabel('Count')
    axes[0, 0].set_title('Dice Distribution by Laterality')
    axes[0, 0].legend()
    
    # GT vs Pred left ratio for "left" samples
    if left_samples:
        gt_left = [s['gt_left_ratio'] for s in left_samples]
        pred_left = [s['pred_left_ratio'] for s in left_samples]
        axes[0, 1].scatter(gt_left, pred_left, alpha=0.5)
        axes[0, 1].plot([0, 100], [0, 100], 'r--', label='Perfect')
        axes[0, 1].set_xlabel('GT Left Ratio (%)')
        axes[0, 1].set_ylabel('Pred Left Ratio (%)')
        axes[0, 1].set_title('"LEFT" Samples: GT vs Pred Left Ratio')
        axes[0, 1].legend()
    
    # GT vs Pred right ratio for "right" samples
    if right_samples:
        gt_right = [s['gt_right_ratio'] for s in right_samples]
        pred_right = [s['pred_right_ratio'] for s in right_samples]
        axes[1, 0].scatter(gt_right, pred_right, alpha=0.5)
        axes[1, 0].plot([0, 100], [0, 100], 'r--', label='Perfect')
        axes[1, 0].set_xlabel('GT Right Ratio (%)')
        axes[1, 0].set_ylabel('Pred Right Ratio (%)')
        axes[1, 0].set_title('"RIGHT" Samples: GT vs Pred Right Ratio')
        axes[1, 0].legend()
    
    # Summary stats
    ax_text = axes[1, 1]
    ax_text.axis('off')
    
    stats_text = "SUMMARY STATISTICS\n\n"
    if left_samples:
        stats_text += f"LEFT samples (n={len(left_samples)}):\n"
        stats_text += f"  Avg Dice: {np.mean([s['dice'] for s in left_samples]):.1f}%\n"
        stats_text += f"  Avg GT Left Ratio: {np.mean([s['gt_left_ratio'] for s in left_samples]):.1f}%\n"
        stats_text += f"  Avg Pred Left Ratio: {np.mean([s['pred_left_ratio'] for s in left_samples]):.1f}%\n\n"
    
    if right_samples:
        stats_text += f"RIGHT samples (n={len(right_samples)}):\n"
        stats_text += f"  Avg Dice: {np.mean([s['dice'] for s in right_samples]):.1f}%\n"
        stats_text += f"  Avg GT Right Ratio: {np.mean([s['gt_right_ratio'] for s in right_samples]):.1f}%\n"
        stats_text += f"  Avg Pred Right Ratio: {np.mean([s['pred_right_ratio'] for s in right_samples]):.1f}%\n\n"
    
    if bilateral_samples:
        stats_text += f"BILATERAL samples (n={len(bilateral_samples)}):\n"
        stats_text += f"  Avg Dice: {np.mean([s['dice'] for s in bilateral_samples]):.1f}%\n"
    
    ax_text.text(0.1, 0.9, stats_text, transform=ax_text.transAxes, fontsize=11,
                 verticalalignment='top', fontfamily='monospace')
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "summary.png"), dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"\nSummary saved to: {os.path.join(output_dir, 'summary.png')}")
    
    return {
        'left': left_samples,
        'right': right_samples,
        'bilateral': bilateral_samples,
    }


def main():
    parser = argparse.ArgumentParser(description='IRIS Laterality Analysis')
    parser.add_argument('--config', required=True, help='Config file')
    parser.add_argument('--checkpoint', required=True, help='Model checkpoint')
    parser.add_argument('--output_dir', default='output/analysis/laterality', help='Output directory')
    parser.add_argument('--split', default='test', choices=['train', 'val', 'test'])
    # Model overrides
    parser.add_argument('--visual', choices=['cnn', 'resnet'], help='Visual encoder')
    parser.add_argument('--text', choices=['clip', 'pubmedbert', 'clinicalbert'], help='Text encoder')
    parser.add_argument('--fusion', choices=['bcam', 'bifmd'], help='Fusion module')
    parser.add_argument('--num_heads', type=int, help='Attention heads')
    parser.add_argument('--expansion', type=int, help='MLP expansion')
    args = parser.parse_args()
    
    # Load config
    cfg = load_config(args.config)
    
    # Apply overrides
    if args.visual:
        cfg['model']['visual_encoder'] = args.visual
    if args.text:
        cfg['model']['text_encoder'] = args.text
    if args.fusion:
        cfg['model']['fusion'] = args.fusion
    if args.num_heads:
        cfg['model']['num_heads'] = args.num_heads
    if args.expansion:
        cfg['model']['expansion'] = args.expansion
    
    device = get_device()
    
    # Build model
    model = build_iris(cfg)
    model = model.to(device)
    
    # Load checkpoint
    if os.path.exists(args.checkpoint):
        load_checkpoint(args.checkpoint, model)
        print(f"Loaded checkpoint: {args.checkpoint}")
    else:
        print(f"Checkpoint not found: {args.checkpoint}")
        return
    
    # Get dataloader
    split_dir = cfg['data'][f'{args.split}_dir']
    dataloader = get_dataloader(
        split_dir,
        batch_size=16,
        image_size=cfg['data']['image_size'],
        num_workers=cfg['data']['num_workers'],
        augment=False,
        shuffle=False
    )
    
    # Analyze
    exp_name = Path(args.checkpoint).parent.name
    output_dir = os.path.join(args.output_dir, exp_name)
    
    analyze_laterality(model, dataloader, device, output_dir)


if __name__ == '__main__':
    main()
```

### `scripts/analyze_prediction_confusion.py`
```python
#!/usr/bin/env python3
"""
Analyze what model predictions are confused about:
- left/right confusion
- one/two area confusion (predicts bilateral when text says unilateral)
- upper/middle/lower confusion

Compares PREDICTION vs GT (not text vs GT).

Output: output/analysis/prediction_confusion/
"""

import sys
import json
from pathlib import Path
from collections import defaultdict, Counter

import torch
import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from datasets.dataset import IRISDataset
from models.iris import IRIS


def get_mask_side(mask: np.ndarray, threshold: float = 0.7) -> str:
    """Determine which side mask is on."""
    h, w = mask.shape
    mid_x = w // 2
    
    left_sum = mask[:, :mid_x].sum()
    right_sum = mask[:, mid_x:].sum()
    total = left_sum + right_sum
    
    if total == 0:
        return 'empty'
    
    left_ratio = left_sum / total
    if left_ratio > threshold:
        return 'left'
    elif left_ratio < (1 - threshold):
        return 'right'
    else:
        return 'both'


def get_mask_vertical(mask: np.ndarray, threshold: float = 0.6) -> str:
    """Determine vertical position of mask."""
    h, w = mask.shape
    third = h // 3
    
    upper_sum = mask[:third, :].sum()
    middle_sum = mask[third:2*third, :].sum()
    lower_sum = mask[2*third:, :].sum()
    total = upper_sum + middle_sum + lower_sum
    
    if total == 0:
        return 'empty'
    
    upper_r = upper_sum / total
    middle_r = middle_sum / total
    lower_r = lower_sum / total
    
    if upper_r > threshold:
        return 'upper'
    elif middle_r > threshold:
        return 'middle'
    elif lower_r > threshold:
        return 'lower'
    else:
        return 'multi'


def count_regions(mask: np.ndarray, min_area: int = 100) -> int:
    """Count number of separate regions in mask."""
    import cv2
    mask_uint8 = (mask > 0.5).astype(np.uint8)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask_uint8)
    
    # Filter by area (exclude background label 0)
    count = 0
    for i in range(1, num_labels):
        if stats[i, cv2.CC_STAT_AREA] >= min_area:
            count += 1
    return count


def extract_text_attrs(text: str) -> dict:
    """Extract attributes from text."""
    text_lower = text.lower()
    
    # Laterality
    if 'bilateral' in text_lower:
        laterality = 'bilateral'
    elif 'unilateral' in text_lower:
        laterality = 'unilateral'
    else:
        laterality = 'unknown'
    
    # Side
    has_left = 'left' in text_lower
    has_right = 'right' in text_lower
    if has_left and has_right:
        side = 'both'
    elif has_left:
        side = 'left'
    elif has_right:
        side = 'right'
    else:
        side = 'none'
    
    return {'text_laterality': laterality, 'text_side': side}


def main():
    # Paths
    config_path = PROJECT_ROOT / 'configs/qata.yaml'
    checkpoint_path = PROJECT_ROOT / 'output/checkpoints/qata_fusion_h8_e4/best.pth'
    dice_results_path = PROJECT_ROOT / 'output/analysis/dice_distribution/dice_results.json'
    output_dir = PROJECT_ROOT / 'output/analysis/prediction_confusion'
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load config
    with open(config_path) as f:
        cfg = yaml.safe_load(f)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    
    # Load dataset
    test_dir = (PROJECT_ROOT / cfg['data']['test_dir']).resolve()
    dataset = IRISDataset(str(test_dir), cfg['data']['image_size'], augment=False)
    print(f"Dataset: {len(dataset)} samples")
    
    # Load model
    print("Loading model...")
    model = IRIS(
        visual_encoder='resnet',
        text_encoder='clinicalbert',
        fusion='bifmd',
        num_classes=1,
        img_size=cfg['data']['image_size'],
        base_channel=64,
        num_heads=8,
        expansion=4,
    ).to(device)
    
    ckpt = torch.load(checkpoint_path, map_location=device)
    state = ckpt.get('model', ckpt.get('model_state_dict', ckpt))
    model.load_state_dict(state, strict=False)
    model.eval()
    print("Model loaded!")
    
    # Load dice results for filtering
    with open(dice_results_path) as f:
        dice_results = json.load(f)
    
    # Filter worst samples
    worst = [r for r in dice_results if r['dice'] < 0.5]
    worst_idx = {r['idx'] for r in worst}
    print(f"Analyzing {len(worst)} worst samples (Dice < 50%)")
    
    # Analyze confusion
    results = []
    
    confusion_counts = {
        'side': {'correct': 0, 'confused': 0, 'na': 0},
        'vertical': {'correct': 0, 'confused': 0, 'na': 0},
        'num_regions': {'correct': 0, 'fewer': 0, 'more': 0, 'na': 0},
    }
    
    confused_samples = {
        'side': [],
        'vertical': [],
        'num_regions': [],
    }
    
    for i, r in enumerate(worst):
        idx = r['idx']
        sample = dataset[idx]
        img = sample['image']
        mask_gt = sample['mask'].squeeze().numpy()
        text = sample['text']
        
        # Get prediction
        with torch.no_grad():
            img_tensor = img.unsqueeze(0).to(device)
            pred = model(img_tensor, [text])
            if isinstance(pred, dict):
                pred = pred['pred']
            mask_pred = (torch.sigmoid(pred) > 0.5).float().cpu()[0, 0].numpy()
        
        # Analyze GT
        gt_side = get_mask_side(mask_gt)
        gt_vert = get_mask_vertical(mask_gt)
        gt_regions = count_regions(mask_gt)
        
        # Analyze Prediction
        pred_side = get_mask_side(mask_pred)
        pred_vert = get_mask_vertical(mask_pred)
        pred_regions = count_regions(mask_pred)
        
        # Text attributes
        text_attrs = extract_text_attrs(text)
        
        result = {
            'idx': idx,
            'image_id': r['image_id'],
            'dice': r['dice'],
            'text': text,
            'gt_side': gt_side,
            'pred_side': pred_side,
            'gt_vert': gt_vert,
            'pred_vert': pred_vert,
            'gt_regions': gt_regions,
            'pred_regions': pred_regions,
            **text_attrs,
        }
        results.append(result)
        
        # Count side confusion
        if gt_side in ['left', 'right'] and pred_side in ['left', 'right']:
            if gt_side == pred_side:
                confusion_counts['side']['correct'] += 1
            else:
                confusion_counts['side']['confused'] += 1
                confused_samples['side'].append(result)
        else:
            confusion_counts['side']['na'] += 1
        
        # Count vertical confusion
        if gt_vert in ['upper', 'middle', 'lower'] and pred_vert in ['upper', 'middle', 'lower']:
            if gt_vert == pred_vert:
                confusion_counts['vertical']['correct'] += 1
            else:
                confusion_counts['vertical']['confused'] += 1
                confused_samples['vertical'].append(result)
        else:
            confusion_counts['vertical']['na'] += 1
        
        # Count region confusion
        if gt_regions > 0:
            if pred_regions == gt_regions:
                confusion_counts['num_regions']['correct'] += 1
            elif pred_regions < gt_regions:
                confusion_counts['num_regions']['fewer'] += 1
                confused_samples['num_regions'].append(result)
            else:
                confusion_counts['num_regions']['more'] += 1
                confused_samples['num_regions'].append(result)
        else:
            confusion_counts['num_regions']['na'] += 1
    
    # Print summary
    print("\n" + "=" * 70)
    print("PREDICTION CONFUSION ANALYSIS (Worst samples, Dice < 50%)")
    print("=" * 70)
    
    print(f"\n--- SIDE (Left/Right) Confusion ---")
    s = confusion_counts['side']
    total_s = s['correct'] + s['confused']
    if total_s > 0:
        print(f"  Correct:  {s['correct']:3d} ({s['correct']/total_s*100:.1f}%)")
        print(f"  Confused: {s['confused']:3d} ({s['confused']/total_s*100:.1f}%)")
    print(f"  N/A:      {s['na']:3d}")
    
    print(f"\n--- VERTICAL (Upper/Middle/Lower) Confusion ---")
    v = confusion_counts['vertical']
    total_v = v['correct'] + v['confused']
    if total_v > 0:
        print(f"  Correct:  {v['correct']:3d} ({v['correct']/total_v*100:.1f}%)")
        print(f"  Confused: {v['confused']:3d} ({v['confused']/total_v*100:.1f}%)")
    print(f"  N/A:      {v['na']:3d}")
    
    print(f"\n--- NUM REGIONS Confusion ---")
    n = confusion_counts['num_regions']
    total_n = n['correct'] + n['fewer'] + n['more']
    if total_n > 0:
        print(f"  Correct:       {n['correct']:3d} ({n['correct']/total_n*100:.1f}%)")
        print(f"  Predicts fewer:{n['fewer']:3d} ({n['fewer']/total_n*100:.1f}%)")
        print(f"  Predicts more: {n['more']:3d} ({n['more']/total_n*100:.1f}%)")
    print(f"  N/A:           {n['na']:3d}")
    
    # Detailed confused samples
    print(f"\n--- Side Confused Samples ({len(confused_samples['side'])}) ---")
    for r in confused_samples['side'][:10]:
        print(f"  [{r['dice']*100:5.1f}%] GT={r['gt_side']:5s} Pred={r['pred_side']:5s} | {r['image_id'][:40]}")
    
    print(f"\n--- Vertical Confused Samples ({len(confused_samples['vertical'])}) ---")
    for r in confused_samples['vertical'][:10]:
        print(f"  [{r['dice']*100:5.1f}%] GT={r['gt_vert']:6s} Pred={r['pred_vert']:6s} | {r['image_id'][:40]}")
    
    print(f"\n--- Region Confused Samples ({len(confused_samples['num_regions'])}) ---")
    for r in confused_samples['num_regions'][:10]:
        print(f"  [{r['dice']*100:5.1f}%] GT={r['gt_regions']} regions, Pred={r['pred_regions']} | {r['image_id'][:40]}")
    
    # Save
    with open(output_dir / 'summary.json', 'w') as f:
        json.dump({
            'total_worst': len(worst),
            'confusion_counts': confusion_counts,
        }, f, indent=2)
    
    with open(output_dir / 'all_results.json', 'w') as f:
        json.dump(results, f, indent=2)
    
    for key in confused_samples:
        with open(output_dir / f'{key}_confused.json', 'w') as f:
            json.dump(confused_samples[key], f, indent=2)
    
    print(f"\n\nResults saved to: {output_dir}")


if __name__ == '__main__':
    main()
```

### `scripts/analyze_prediction_errors.py`
```python
#!/usr/bin/env python3
"""
Analyze prediction errors by text attributes:
- one/two/three infected areas
- unilateral/bilateral
- left/right
- upper/middle/lower

Output: output/analysis/prediction_errors/
"""

import sys
import json
import re
from pathlib import Path
from collections import defaultdict

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def extract_attributes(text: str) -> dict:
    """Extract attributes from text description."""
    text_lower = text.lower()
    
    # Laterality
    if 'bilateral' in text_lower:
        laterality = 'bilateral'
    elif 'unilateral' in text_lower:
        laterality = 'unilateral'
    else:
        laterality = 'unknown'
    
    # Number of infected areas
    if 'one infected' in text_lower:
        num_areas = 'one'
    elif 'two infected' in text_lower:
        num_areas = 'two'
    elif 'three infected' in text_lower:
        num_areas = 'three'
    elif 'four infected' in text_lower:
        num_areas = 'four'
    else:
        num_areas = 'unknown'
    
    # Side (left/right)
    has_left = 'left' in text_lower
    has_right = 'right' in text_lower
    if has_left and has_right:
        side = 'both'
    elif has_left:
        side = 'left'
    elif has_right:
        side = 'right'
    else:
        side = 'none'
    
    # Vertical position
    has_upper = 'upper' in text_lower
    has_middle = 'middle' in text_lower
    has_lower = 'lower' in text_lower
    
    positions = []
    if has_upper: positions.append('upper')
    if has_middle: positions.append('middle')
    if has_lower: positions.append('lower')
    
    if len(positions) == 0:
        vertical = 'none'
    elif len(positions) == 1:
        vertical = positions[0]
    else:
        vertical = 'multi'
    
    return {
        'laterality': laterality,
        'num_areas': num_areas,
        'side': side,
        'vertical': vertical,
    }


def main():
    # Load dice results
    dice_path = PROJECT_ROOT / 'output/analysis/dice_distribution/dice_results.json'
    with open(dice_path) as f:
        dice_results = json.load(f)
    
    print(f"Total test samples: {len(dice_results)}")
    
    # Extract attributes for all samples
    for r in dice_results:
        attrs = extract_attributes(r['text'])
        r.update(attrs)
    
    # Analyze by each attribute
    output_dir = PROJECT_ROOT / 'output/analysis/prediction_errors'
    output_dir.mkdir(parents=True, exist_ok=True)
    
    attributes = ['laterality', 'num_areas', 'side', 'vertical']
    
    print("\n" + "=" * 70)
    print("PREDICTION ERROR ANALYSIS BY TEXT ATTRIBUTES")
    print("=" * 70)
    
    summary = {}
    
    for attr in attributes:
        print(f"\n{'='*70}")
        print(f"BY {attr.upper()}")
        print(f"{'='*70}")
        
        # Group by attribute value
        groups = defaultdict(list)
        for r in dice_results:
            groups[r[attr]].append(r)
        
        attr_summary = {}
        
        for value in sorted(groups.keys()):
            samples = groups[value]
            n = len(samples)
            
            # Calculate stats
            dices = [s['dice'] for s in samples]
            mean_dice = sum(dices) / len(dices)
            
            # Count by dice ranges
            n_excellent = sum(1 for d in dices if d >= 0.85)
            n_good = sum(1 for d in dices if 0.70 <= d < 0.85)
            n_poor = sum(1 for d in dices if 0.50 <= d < 0.70)
            n_worst = sum(1 for d in dices if d < 0.50)
            
            print(f"\n{value:12s}: {n:4d} samples, mean Dice = {mean_dice*100:.1f}%")
            print(f"  Excellent (≥85%): {n_excellent:4d} ({n_excellent/n*100:5.1f}%)")
            print(f"  Good (70-85%):    {n_good:4d} ({n_good/n*100:5.1f}%)")
            print(f"  Poor (50-70%):    {n_poor:4d} ({n_poor/n*100:5.1f}%)")
            print(f"  Worst (<50%):     {n_worst:4d} ({n_worst/n*100:5.1f}%)")
            
            attr_summary[value] = {
                'count': n,
                'mean_dice': mean_dice,
                'excellent': n_excellent,
                'good': n_good,
                'poor': n_poor,
                'worst': n_worst,
                'worst_pct': n_worst / n * 100,
            }
        
        summary[attr] = attr_summary
    
    # Cross analysis: laterality x num_areas
    print(f"\n{'='*70}")
    print("CROSS ANALYSIS: LATERALITY x NUM_AREAS")
    print(f"{'='*70}")
    
    cross = defaultdict(list)
    for r in dice_results:
        key = f"{r['laterality']}_{r['num_areas']}"
        cross[key].append(r)
    
    print(f"\n{'Category':<25s} {'N':>6s} {'Mean':>8s} {'<50%':>8s} {'%Worst':>8s}")
    print("-" * 60)
    
    cross_summary = {}
    for key in sorted(cross.keys()):
        samples = cross[key]
        n = len(samples)
        dices = [s['dice'] for s in samples]
        mean_dice = sum(dices) / len(dices)
        n_worst = sum(1 for d in dices if d < 0.50)
        
        print(f"{key:<25s} {n:>6d} {mean_dice*100:>7.1f}% {n_worst:>8d} {n_worst/n*100:>7.1f}%")
        
        cross_summary[key] = {
            'count': n,
            'mean_dice': mean_dice,
            'worst': n_worst,
            'worst_pct': n_worst / n * 100,
        }
    
    summary['cross_laterality_num_areas'] = cross_summary
    
    # Save summary
    with open(output_dir / 'summary.json', 'w') as f:
        json.dump(summary, f, indent=2)
    
    # Save detailed results
    with open(output_dir / 'all_results.json', 'w') as f:
        json.dump(dice_results, f, indent=2)
    
    print(f"\n\nResults saved to: {output_dir}")


if __name__ == '__main__':
    main()
```

### `scripts/analyze_text_gt_consistency.py`
```python
#!/usr/bin/env python3
"""
Analyze text-GT consistency: check if "left/right" in text matches GT mask position.

Output: output/analysis/text_gt_consistency/
"""

import sys
import json
import re
from pathlib import Path
from collections import Counter

import torch
import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from datasets.dataset import IRISDataset


def get_text_side(text: str) -> str:
    """Extract left/right from text. Returns 'left', 'right', 'both', or 'none'."""
    text_lower = text.lower()
    has_left = 'left' in text_lower
    has_right = 'right' in text_lower
    
    if has_left and has_right:
        return 'both'
    elif has_left:
        return 'left'
    elif has_right:
        return 'right'
    else:
        return 'none'


def get_text_vertical(text: str) -> str:
    """Extract upper/middle/lower from text."""
    text_lower = text.lower()
    has_upper = 'upper' in text_lower
    has_middle = 'middle' in text_lower
    has_lower = 'lower' in text_lower
    
    positions = []
    if has_upper: positions.append('upper')
    if has_middle: positions.append('middle')
    if has_lower: positions.append('lower')
    
    if len(positions) == 0:
        return 'none'
    elif len(positions) == 1:
        return positions[0]
    else:
        return 'multi'


def get_gt_side(mask: np.ndarray, threshold: float = 0.7) -> str:
    """Determine which side GT mask is on. Returns 'left', 'right', 'both', or 'empty'."""
    h, w = mask.shape
    mid_x = w // 2
    
    left_sum = mask[:, :mid_x].sum()
    right_sum = mask[:, mid_x:].sum()
    total = left_sum + right_sum
    
    if total == 0:
        return 'empty'
    
    left_ratio = left_sum / total
    right_ratio = right_sum / total
    
    if left_ratio > threshold:
        return 'left'
    elif right_ratio > threshold:
        return 'right'
    else:
        return 'both'


def get_gt_vertical(mask: np.ndarray, threshold: float = 0.6) -> str:
    """Determine vertical position of GT mask. Returns 'upper', 'middle', 'lower', 'multi', or 'empty'."""
    h, w = mask.shape
    third = h // 3
    
    upper_sum = mask[:third, :].sum()
    middle_sum = mask[third:2*third, :].sum()
    lower_sum = mask[2*third:, :].sum()
    total = upper_sum + middle_sum + lower_sum
    
    if total == 0:
        return 'empty'
    
    upper_ratio = upper_sum / total
    middle_ratio = middle_sum / total
    lower_ratio = lower_sum / total
    
    # Check if concentrated in one region
    if upper_ratio > threshold:
        return 'upper'
    elif middle_ratio > threshold:
        return 'middle'
    elif lower_ratio > threshold:
        return 'lower'
    else:
        return 'multi'


def get_view_type(filename: str) -> str:
    """Extract view type from filename."""
    if 'vp-ap' in filename:
        return 'AP'
    elif 'vp-pa' in filename:
        return 'PA'
    elif 'vp-ll' in filename:
        return 'LL'
    else:
        return 'unknown'


def main():
    # Paths
    config_path = PROJECT_ROOT / 'configs/qata.yaml'
    output_dir = PROJECT_ROOT / 'output/analysis/text_gt_consistency'
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load config
    with open(config_path) as f:
        cfg = yaml.safe_load(f)
    
    # Resolve test dir
    test_dir = (PROJECT_ROOT / cfg['data']['test_dir']).resolve()
    print(f"Test dir: {test_dir}")
    
    # Load dataset
    dataset = IRISDataset(
        root_dir=str(test_dir),
        image_size=cfg['data']['image_size'],
        augment=False,
    )
    print(f"Dataset: {len(dataset)} samples\n")
    
    # Analyze each sample
    results = []
    
    for idx in range(len(dataset)):
        sample = dataset[idx]
        mask = sample['mask'].squeeze().numpy()
        text = sample['text']
        image_id = Path(sample['path']).name
        
        text_side = get_text_side(text)
        text_vert = get_text_vertical(text)
        gt_side = get_gt_side(mask)
        gt_vert = get_gt_vertical(mask)
        view_type = get_view_type(image_id)
        
        # Check horizontal consistency (only for unilateral cases)
        if text_side in ['left', 'right'] and gt_side in ['left', 'right']:
            h_consistent = (text_side == gt_side)
        else:
            h_consistent = None
        
        # Check vertical consistency
        if text_vert in ['upper', 'middle', 'lower'] and gt_vert in ['upper', 'middle', 'lower']:
            v_consistent = (text_vert == gt_vert)
        else:
            v_consistent = None
        
        results.append({
            'idx': idx,
            'image_id': image_id,
            'text': text,
            'text_side': text_side,
            'text_vert': text_vert,
            'gt_side': gt_side,
            'gt_vert': gt_vert,
            'view_type': view_type,
            'h_consistent': h_consistent,
            'v_consistent': v_consistent,
        })
    
    # Summary statistics
    print("=" * 60)
    print("TEXT-GT CONSISTENCY ANALYSIS")
    print("=" * 60)
    
    # Count text side distribution
    text_sides = Counter(r['text_side'] for r in results)
    print(f"\nText HORIZONTAL distribution:")
    for side, count in text_sides.most_common():
        print(f"  {side:6s}: {count:4d} ({count/len(results)*100:.1f}%)")
    
    # Count text vertical distribution
    text_verts = Counter(r['text_vert'] for r in results)
    print(f"\nText VERTICAL distribution:")
    for vert, count in text_verts.most_common():
        print(f"  {vert:6s}: {count:4d} ({count/len(results)*100:.1f}%)")
    
    # Count GT side distribution
    gt_sides = Counter(r['gt_side'] for r in results)
    print(f"\nGT HORIZONTAL distribution:")
    for side, count in gt_sides.most_common():
        print(f"  {side:6s}: {count:4d} ({count/len(results)*100:.1f}%)")
    
    # Count GT vertical distribution
    gt_verts = Counter(r['gt_vert'] for r in results)
    print(f"\nGT VERTICAL distribution:")
    for vert, count in gt_verts.most_common():
        print(f"  {vert:6s}: {count:4d} ({count/len(results)*100:.1f}%)")
    
    # Horizontal consistency analysis
    h_unilateral = [r for r in results if r['h_consistent'] is not None]
    h_consistent_count = sum(1 for r in h_unilateral if r['h_consistent'])
    h_inconsistent_count = len(h_unilateral) - h_consistent_count
    
    print(f"\n{'='*60}")
    print("HORIZONTAL (left/right) CONSISTENCY")
    print(f"{'='*60}")
    print(f"Unilateral samples: {len(h_unilateral)}")
    print(f"  Consistent: {h_consistent_count} ({h_consistent_count/len(h_unilateral)*100:.1f}%)")
    print(f"  Inconsistent: {h_inconsistent_count} ({h_inconsistent_count/len(h_unilateral)*100:.1f}%)")
    
    # Vertical consistency analysis
    v_single = [r for r in results if r['v_consistent'] is not None]
    v_consistent_count = sum(1 for r in v_single if r['v_consistent'])
    v_inconsistent_count = len(v_single) - v_consistent_count
    
    print(f"\n{'='*60}")
    print("VERTICAL (upper/middle/lower) CONSISTENCY")
    print(f"{'='*60}")
    print(f"Single-region samples: {len(v_single)}")
    print(f"  Consistent: {v_consistent_count} ({v_consistent_count/len(v_single)*100:.1f}%)")
    print(f"  Inconsistent: {v_inconsistent_count} ({v_inconsistent_count/len(v_single)*100:.1f}%)")
    
    # List inconsistent samples
    h_inconsistent = [r for r in h_unilateral if not r['h_consistent']]
    v_inconsistent = [r for r in v_single if not r['v_consistent']]
    
    print(f"\nHorizontal inconsistent samples ({len(h_inconsistent)}):")
    for r in h_inconsistent[:10]:
        print(f"  text={r['text_side']:5s} GT={r['gt_side']:5s} | {r['image_id'][:50]}")
    
    print(f"\nVertical inconsistent samples ({len(v_inconsistent)}):")
    for r in v_inconsistent[:10]:
        print(f"  text={r['text_vert']:6s} GT={r['gt_vert']:6s} | {r['image_id'][:50]}")
    if len(v_inconsistent) > 10:
        print(f"  ... and {len(v_inconsistent) - 10} more")
    
    # Save results
    summary = {
        'total_samples': len(results),
        'text_side_distribution': dict(text_sides),
        'text_vert_distribution': dict(text_verts),
        'gt_side_distribution': dict(gt_sides),
        'gt_vert_distribution': dict(gt_verts),
        'h_unilateral_samples': len(h_unilateral),
        'h_consistent_count': h_consistent_count,
        'h_inconsistent_count': h_inconsistent_count,
        'v_single_samples': len(v_single),
        'v_consistent_count': v_consistent_count,
        'v_inconsistent_count': v_inconsistent_count,
    }
    
    with open(output_dir / 'summary.json', 'w') as f:
        json.dump(summary, f, indent=2)
    
    with open(output_dir / 'all_results.json', 'w') as f:
        json.dump(results, f, indent=2)
    
    with open(output_dir / 'h_inconsistent_samples.json', 'w') as f:
        json.dump(h_inconsistent, f, indent=2)
    
    with open(output_dir / 'v_inconsistent_samples.json', 'w') as f:
        json.dump(v_inconsistent, f, indent=2)
    
    print(f"\nResults saved to: {output_dir}")


if __name__ == '__main__':
    main()
```

### `scripts/analyze_text.py`
```python
"""
IRIS - Text Pattern Analysis
Parse templated texts and count component frequencies.

Template format:
"{Bilateral/Unilateral} pulmonary infection, {N} infected area(s), {locations}."
"""
import argparse
import json
import os
import re
from collections import Counter, defaultdict

import matplotlib.pyplot as plt
import numpy as np


def parse_text(text: str) -> dict:
    """Parse a templated text into components."""
    result = {
        'laterality': None,      # Bilateral / Unilateral
        'num_areas': None,       # 1, 2, 3, ...
        'locations': [],         # List of location strings
        'left_locations': [],    # Locations on left
        'right_locations': [],   # Locations on right
    }
    
    text_lower = text.lower()
    
    # Laterality
    if 'bilateral' in text_lower:
        result['laterality'] = 'Bilateral'
    elif 'unilateral' in text_lower:
        result['laterality'] = 'Unilateral'
    
    # Number of areas
    num_match = re.search(r'(\w+) infected area', text_lower)
    if num_match:
        num_str = num_match.group(1)
        num_map = {'one': 1, 'two': 2, 'three': 3, 'four': 4, 'five': 5, 'six': 6}
        result['num_areas'] = num_map.get(num_str, num_str)
    
    # Parse locations - everything after "area(s),"
    loc_match = re.search(r'infected areas?,\s*(.+?)\.?$', text, re.IGNORECASE)
    if loc_match:
        loc_str = loc_match.group(1).strip().rstrip('.')
        
        # Split by " and " to separate left/right parts
        parts = re.split(r'\s+and\s+', loc_str)
        
        for part in parts:
            part = part.strip()
            if not part:
                continue
            
            # Determine if left or right
            if 'left' in part.lower():
                result['left_locations'].append(part)
            elif 'right' in part.lower():
                result['right_locations'].append(part)
            
            result['locations'].append(part)
    
    return result


def analyze_patterns(data_dir: str, output_dir: str):
    """Analyze text patterns in dataset."""
    texts_json = os.path.join(data_dir, 'texts.json')
    
    with open(texts_json, 'r') as f:
        texts_data = json.load(f)
    
    print(f"Total samples: {len(texts_data)}")
    
    # Get unique texts
    unique_texts = list(set(texts_data.values()))
    print(f"Unique texts: {len(unique_texts)}")
    
    # Count frequencies
    text_counts = Counter(texts_data.values())
    
    # Parse all texts
    parsed = [parse_text(t) for t in unique_texts]
    
    # Aggregate statistics
    laterality_counts = Counter(p['laterality'] for p in parsed)
    num_areas_counts = Counter(p['num_areas'] for p in parsed)
    
    # Location analysis
    all_left_locs = []
    all_right_locs = []
    for p in parsed:
        all_left_locs.extend(p['left_locations'])
        all_right_locs.extend(p['right_locations'])
    
    left_loc_counts = Counter(all_left_locs)
    right_loc_counts = Counter(all_right_locs)
    
    # Position keywords
    position_keywords = ['upper', 'middle', 'lower', 'all']
    left_positions = Counter()
    right_positions = Counter()
    
    for loc in all_left_locs:
        loc_lower = loc.lower()
        for pos in position_keywords:
            if pos in loc_lower:
                left_positions[pos] += 1
    
    for loc in all_right_locs:
        loc_lower = loc.lower()
        for pos in position_keywords:
            if pos in loc_lower:
                right_positions[pos] += 1
    
    # Print results
    print("\n" + "=" * 60)
    print("TEXT PATTERN ANALYSIS")
    print("=" * 60)
    
    print("\n--- LATERALITY ---")
    for lat, count in laterality_counts.most_common():
        print(f"  {lat}: {count} unique texts")
    
    print("\n--- NUMBER OF AREAS ---")
    for num, count in num_areas_counts.most_common():
        print(f"  {num} area(s): {count} unique texts")
    
    print("\n--- LEFT LUNG LOCATIONS ---")
    for loc, count in left_loc_counts.most_common(15):
        print(f"  [{count:3d}] {loc}")
    
    print("\n--- RIGHT LUNG LOCATIONS ---")
    for loc, count in right_loc_counts.most_common(15):
        print(f"  [{count:3d}] {loc}")
    
    print("\n--- LEFT POSITION KEYWORDS ---")
    for pos, count in left_positions.most_common():
        print(f"  {pos}: {count}")
    
    print("\n--- RIGHT POSITION KEYWORDS ---")
    for pos, count in right_positions.most_common():
        print(f"  {pos}: {count}")
    
    # Most/least common texts
    print("\n--- TOP 10 MOST COMMON TEXTS ---")
    for text, count in text_counts.most_common(10):
        text_short = text[:60] + "..." if len(text) > 60 else text
        print(f"  [{count:4d}] {text_short}")
    
    print("\n--- TOP 10 LEAST COMMON TEXTS ---")
    for text, count in text_counts.most_common()[-10:]:
        text_short = text[:60] + "..." if len(text) > 60 else text
        print(f"  [{count:4d}] {text_short}")
    
    # Create visualizations
    os.makedirs(output_dir, exist_ok=True)
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    
    # Laterality pie
    axes[0, 0].pie(laterality_counts.values(), labels=laterality_counts.keys(), 
                   autopct='%1.1f%%', colors=['steelblue', 'coral'])
    axes[0, 0].set_title('Laterality Distribution')
    
    # Number of areas bar
    nums = list(num_areas_counts.keys())
    counts = list(num_areas_counts.values())
    axes[0, 1].bar(range(len(nums)), counts, tick_label=[str(n) for n in nums])
    axes[0, 1].set_xlabel('Number of Infected Areas')
    axes[0, 1].set_ylabel('Count (unique texts)')
    axes[0, 1].set_title('Number of Areas Distribution')
    
    # Text frequency histogram
    freq_values = list(text_counts.values())
    axes[0, 2].hist(freq_values, bins=30, edgecolor='black', alpha=0.7)
    axes[0, 2].set_xlabel('Sample Count per Text')
    axes[0, 2].set_ylabel('Number of Texts')
    axes[0, 2].set_title(f'Text Frequency Distribution (n={len(unique_texts)})')
    axes[0, 2].axvline(np.mean(freq_values), color='red', linestyle='--', 
                        label=f'Mean: {np.mean(freq_values):.1f}')
    axes[0, 2].legend()
    
    # Left positions
    left_pos_names = [p for p, _ in left_positions.most_common()]
    left_pos_counts = [c for _, c in left_positions.most_common()]
    axes[1, 0].bar(range(len(left_pos_names)), left_pos_counts, tick_label=left_pos_names, color='steelblue')
    axes[1, 0].set_title('Left Lung Position Keywords')
    axes[1, 0].set_ylabel('Count')
    
    # Right positions
    right_pos_names = [p for p, _ in right_positions.most_common()]
    right_pos_counts = [c for _, c in right_positions.most_common()]
    axes[1, 1].bar(range(len(right_pos_names)), right_pos_counts, tick_label=right_pos_names, color='coral')
    axes[1, 1].set_title('Right Lung Position Keywords')
    axes[1, 1].set_ylabel('Count')
    
    # Top 15 most frequent texts
    top_15 = text_counts.most_common(15)
    y_pos = np.arange(len(top_15))
    labels = [t[:35] + "..." if len(t) > 35 else t for t, _ in top_15]
    counts = [c for _, c in top_15]
    axes[1, 2].barh(y_pos, counts, color='lightgreen')
    axes[1, 2].set_yticks(y_pos)
    axes[1, 2].set_yticklabels(labels, fontsize=7)
    axes[1, 2].set_xlabel('Sample Count')
    axes[1, 2].set_title('Top 15 Most Frequent Texts')
    axes[1, 2].invert_yaxis()
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'text_patterns.png'), dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"\nPlot saved to: {os.path.join(output_dir, 'text_patterns.png')}")
    
    # Save summary
    summary_path = os.path.join(output_dir, 'text_patterns_summary.txt')
    with open(summary_path, 'w') as f:
        f.write("TEXT PATTERN SUMMARY\n")
        f.write("=" * 60 + "\n\n")
        f.write(f"Total samples: {len(texts_data)}\n")
        f.write(f"Unique texts: {len(unique_texts)}\n")
        f.write(f"Avg samples per text: {len(texts_data)/len(unique_texts):.1f}\n\n")
        
        f.write("LATERALITY:\n")
        for lat, count in laterality_counts.most_common():
            f.write(f"  {lat}: {count}\n")
        
        f.write("\nNUMBER OF AREAS:\n")
        for num, count in num_areas_counts.most_common():
            f.write(f"  {num}: {count}\n")
        
        f.write("\nALL UNIQUE TEXTS:\n")
        for text, count in text_counts.most_common():
            f.write(f"[{count:4d}] {text}\n")
    
    print(f"Summary saved to: {summary_path}")


def main():
    parser = argparse.ArgumentParser(description='Text Pattern Analysis')
    parser.add_argument('--data_dir', required=True, help='Dataset directory')
    parser.add_argument('--output_dir', default='output/analysis/text_patterns', help='Output directory')
    args = parser.parse_args()
    
    analyze_patterns(args.data_dir, args.output_dir)


if __name__ == '__main__':
    main()
```

### `scripts/analyze_tokens.py`
```python
#!/usr/bin/env python3
"""
Analyze token distribution in QaTa dataset.

Statistics:
- Token count per text (words and ClinicalBERT tokens)
- Distribution histogram
- Max token length check vs model's max_token_len

Usage:
    python scripts/analyze_tokens.py --data_dir ../../../dataset/QaTa-COV19/QaTa-COV19-v2/c2seg/train
"""

import argparse
import json
from pathlib import Path
from collections import Counter
import numpy as np

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', type=str, required=True, help='Path to dataset folder with texts.json')
    parser.add_argument('--max_token_len', type=int, default=18, help='Model max token length')
    args = parser.parse_args()
    
    # Load texts
    texts_path = Path(args.data_dir) / 'texts.json'
    with open(texts_path) as f:
        texts = json.load(f)
    
    print(f"Dataset: {args.data_dir}")
    print(f"Total samples: {len(texts)}")
    print(f"Model max_token_len: {args.max_token_len}")
    
    # Word-level stats (simple split)
    word_counts = [len(t.split()) for t in texts.values()]
    
    print(f"\n=== Word-level Statistics ===")
    print(f"Min words: {min(word_counts)}")
    print(f"Max words: {max(word_counts)}")
    print(f"Mean words: {np.mean(word_counts):.1f}")
    print(f"Median words: {np.median(word_counts):.1f}")
    
    # Distribution
    word_dist = Counter(word_counts)
    print(f"\nWord count distribution:")
    for count in sorted(word_dist.keys()):
        pct = word_dist[count] / len(texts) * 100
        bar = '#' * int(pct / 2)
        print(f"  {count:2d} words: {word_dist[count]:5d} ({pct:5.1f}%) {bar}")
    
    # ClinicalBERT tokenization
    print(f"\n=== ClinicalBERT Token Statistics ===")
    try:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained("emilyalsentzer/Bio_ClinicalBERT")
        
        token_counts = []
        truncated = []
        
        for text in texts.values():
            tokens = tokenizer.tokenize(text)
            token_counts.append(len(tokens))
            if len(tokens) + 2 > args.max_token_len:  # +2 for [CLS] and [SEP]
                truncated.append((text, len(tokens)))
        
        print(f"Min tokens: {min(token_counts)}")
        print(f"Max tokens: {max(token_counts)}")
        print(f"Mean tokens: {np.mean(token_counts):.1f}")
        print(f"Median tokens: {np.median(token_counts):.1f}")
        
        # Check truncation
        effective_max = args.max_token_len - 2  # Remove [CLS] and [SEP]
        n_truncated = sum(1 for c in token_counts if c > effective_max)
        print(f"\nTruncation analysis (max_token_len={args.max_token_len}, effective={effective_max}):")
        print(f"  Samples truncated: {n_truncated} ({n_truncated/len(texts)*100:.1f}%)")
        
        if truncated:
            print(f"\nSample truncated texts (showing first 5):")
            for text, count in sorted(truncated, key=lambda x: -x[1])[:5]:
                print(f"  [{count} tokens] '{text[:80]}...'")
        
        # Token distribution
        token_dist = Counter(token_counts)
        print(f"\nToken count distribution:")
        for count in sorted(token_dist.keys()):
            pct = token_dist[count] / len(texts) * 100
            bar = '#' * int(pct / 2)
            truncate_mark = ' [TRUNCATED]' if count > effective_max else ''
            print(f"  {count:2d} tokens: {token_dist[count]:5d} ({pct:5.1f}%) {bar}{truncate_mark}")
            
    except ImportError:
        print("transformers not installed, skipping ClinicalBERT analysis")
    
    # Unique texts
    unique_texts = set(texts.values())
    print(f"\n=== Unique Text Analysis ===")
    print(f"Unique texts: {len(unique_texts)}")
    print(f"Duplication rate: {(1 - len(unique_texts)/len(texts))*100:.1f}%")


if __name__ == '__main__':
    main()
```

### `scripts/eval_with_pa_flip.py`
```python
"""
Evaluate IRIS with PA images flipped to AP orientation.

Hypothesis: PA view images are horizontally mirrored compared to AP.
By flipping PA images before inference and flipping predictions back,
model should perform better on PA cases.

Usage:
    python scripts/eval_with_pa_flip.py --config configs/qata.yaml --tag fusion_h8_e4
"""

import argparse
import os
import sys
from pathlib import Path

os.environ["TOKENIZERS_PARALLELISM"] = "false"

import torch
import numpy as np
from tqdm import tqdm

# Add parent to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from models import build_iris
from datasets import IRISDataset
from utils import load_config, get_device, compute_metrics_per_sample


def is_pa_view(filename: str) -> bool:
    """Check if image is PA view based on filename."""
    fname = filename.lower()
    # QaTa naming: vp-pa or vp-ap in filename
    return 'vp-pa' in fname or '_pa_' in fname


@torch.no_grad()
def evaluate_with_pa_flip(model, dataset, device, threshold=0.5):
    """Evaluate with PA images flipped to AP orientation."""
    model.eval()
    
    results = {
        'all': {'dice': [], 'iou': []},
        'ap': {'dice': [], 'iou': [], 'count': 0},
        'pa': {'dice': [], 'iou': [], 'count': 0},
        'pa_flipped': 0,
    }
    
    for idx in tqdm(range(len(dataset)), desc="Evaluating"):
        sample = dataset[idx]
        image = sample['image'].unsqueeze(0).to(device)  # [1, 3, H, W]
        mask = sample['mask'].to(device)  # [1, H, W]
        text = sample['text']
        filepath = sample['path']
        filename = Path(filepath).name
        
        is_pa = is_pa_view(filename)
        
        # Flip PA images to AP orientation
        if is_pa:
            image = torch.flip(image, dims=[3])  # Horizontal flip
            results['pa_flipped'] += 1
        
        # Forward pass
        outputs = model(image, [text])
        pred = outputs['pred']  # [1, 1, H, W]
        
        # Flip prediction back for PA images
        if is_pa:
            pred = torch.flip(pred, dims=[3])
        
        # Compute metrics
        metrics = compute_metrics_per_sample(pred, mask.unsqueeze(0).unsqueeze(0), threshold)
        dice = metrics['dice'].item()
        iou = metrics['iou'].item()
        
        results['all']['dice'].append(dice)
        results['all']['iou'].append(iou)
        
        if is_pa:
            results['pa']['dice'].append(dice)
            results['pa']['iou'].append(iou)
            results['pa']['count'] += 1
        else:
            results['ap']['dice'].append(dice)
            results['ap']['iou'].append(iou)
            results['ap']['count'] += 1
    
    return results


@torch.no_grad()
def evaluate_baseline(model, dataset, device, threshold=0.5):
    """Evaluate without PA flip (baseline)."""
    model.eval()
    
    results = {
        'all': {'dice': [], 'iou': []},
        'ap': {'dice': [], 'iou': [], 'count': 0},
        'pa': {'dice': [], 'iou': [], 'count': 0},
    }
    
    for idx in tqdm(range(len(dataset)), desc="Baseline"):
        sample = dataset[idx]
        image = sample['image'].unsqueeze(0).to(device)
        mask = sample['mask'].to(device)
        text = sample['text']
        filepath = sample['path']
        filename = Path(filepath).name
        
        is_pa = is_pa_view(filename)
        
        # No flip
        outputs = model(image, [text])
        pred = outputs['pred']
        
        metrics = compute_metrics_per_sample(pred, mask.unsqueeze(0).unsqueeze(0), threshold)
        dice = metrics['dice'].item()
        iou = metrics['iou'].item()
        
        results['all']['dice'].append(dice)
        results['all']['iou'].append(iou)
        
        if is_pa:
            results['pa']['dice'].append(dice)
            results['pa']['iou'].append(iou)
            results['pa']['count'] += 1
        else:
            results['ap']['dice'].append(dice)
            results['ap']['iou'].append(iou)
            results['ap']['count'] += 1
    
    return results


def print_results(results, title):
    """Print evaluation results."""
    print(f"\n{'='*60}")
    print(f"{title}")
    print(f"{'='*60}")
    
    all_dice = np.array(results['all']['dice']) * 100
    all_iou = np.array(results['all']['iou']) * 100
    
    print(f"\nOverall ({len(all_dice)} samples):")
    print(f"  Dice: {all_dice.mean():.2f}% ± {all_dice.std():.2f}%")
    print(f"  IoU:  {all_iou.mean():.2f}% ± {all_iou.std():.2f}%")
    
    # Worst rate (<50% Dice)
    worst = (all_dice < 50).sum()
    print(f"  Worst (<50%): {worst} ({worst/len(all_dice)*100:.1f}%)")
    
    # AP breakdown
    if results['ap']['count'] > 0:
        ap_dice = np.array(results['ap']['dice']) * 100
        ap_iou = np.array(results['ap']['iou']) * 100
        ap_worst = (ap_dice < 50).sum()
        print(f"\nAP view ({results['ap']['count']} samples):")
        print(f"  Dice: {ap_dice.mean():.2f}% ± {ap_dice.std():.2f}%")
        print(f"  IoU:  {ap_iou.mean():.2f}% ± {ap_iou.std():.2f}%")
        print(f"  Worst (<50%): {ap_worst} ({ap_worst/len(ap_dice)*100:.1f}%)")
    
    # PA breakdown
    if results['pa']['count'] > 0:
        pa_dice = np.array(results['pa']['dice']) * 100
        pa_iou = np.array(results['pa']['iou']) * 100
        pa_worst = (pa_dice < 50).sum()
        print(f"\nPA view ({results['pa']['count']} samples):")
        print(f"  Dice: {pa_dice.mean():.2f}% ± {pa_dice.std():.2f}%")
        print(f"  IoU:  {pa_iou.mean():.2f}% ± {pa_iou.std():.2f}%")
        print(f"  Worst (<50%): {pa_worst} ({pa_worst/len(pa_dice)*100:.1f}%)")
    
    if 'pa_flipped' in results:
        print(f"\nPA images flipped: {results['pa_flipped']}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True, help='Config file')
    parser.add_argument('--tag', required=True, help='Experiment tag')
    parser.add_argument('--output_dir', default='output', help='Output directory')
    # Model overrides
    parser.add_argument('--visual', help='Visual encoder (cnn/resnet)')
    parser.add_argument('--text', help='Text encoder (clip/clinicalbert/pubmedbert)')
    parser.add_argument('--fusion', help='Fusion type (bcam/bifmd)')
    parser.add_argument('--adapter', help='Adapter type')
    parser.add_argument('--base_channel', type=int, help='Base channel')
    parser.add_argument('--num_heads', type=int, help='Num heads')
    parser.add_argument('--expansion', type=int, help='Expansion')
    args = parser.parse_args()
    
    # Load config
    cfg = load_config(args.config)
    
    # Apply overrides
    if args.visual:
        cfg['model']['visual_encoder'] = args.visual
    if args.text:
        cfg['model']['text_encoder'] = args.text
    if args.fusion:
        cfg['model']['fusion'] = args.fusion
        cfg['model']['fusion_type'] = args.fusion
    if args.adapter:
        cfg['model']['adapter'] = args.adapter
    if args.base_channel:
        cfg['model']['base_channel'] = args.base_channel
    if args.num_heads:
        cfg['model']['num_heads'] = args.num_heads
    if args.expansion:
        cfg['model']['expansion'] = args.expansion
    
    # Checkpoint path
    dataset = cfg['project']['dataset']
    exp_name = f"{dataset}_{args.tag}"
    ckpt_path = f"{args.output_dir}/checkpoints/{exp_name}/best.pth"
    
    if not Path(ckpt_path).exists():
        print(f"ERROR: Checkpoint not found: {ckpt_path}")
        return
    
    # Build model
    device = get_device()
    model = build_iris(cfg).to(device)
    
    # Load checkpoint
    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt['model'])
    print(f"Loaded checkpoint: {ckpt_path}")
    
    # Load test dataset
    test_dataset = IRISDataset(
        root_dir=cfg['data']['test_dir'],
        image_size=cfg['data']['image_size'],
        augment=False,
    )
    print(f"Test samples: {len(test_dataset)}")
    
    # Count AP/PA
    ap_count = sum(1 for i in range(len(test_dataset)) 
                   if not is_pa_view(Path(test_dataset.samples[i][0]).name))
    pa_count = len(test_dataset) - ap_count
    print(f"AP: {ap_count}, PA: {pa_count}")
    
    # Baseline evaluation (no flip)
    print("\n" + "="*60)
    print("Running BASELINE (no PA flip)...")
    print("="*60)
    baseline_results = evaluate_baseline(model, test_dataset, device)
    print_results(baseline_results, "BASELINE (No PA Flip)")
    
    # Evaluation with PA flip
    print("\n" + "="*60)
    print("Running WITH PA FLIP...")
    print("="*60)
    flip_results = evaluate_with_pa_flip(model, test_dataset, device)
    print_results(flip_results, "WITH PA FLIP (PA -> AP orientation)")
    
    # Comparison
    print("\n" + "="*60)
    print("COMPARISON")
    print("="*60)
    
    baseline_dice = np.mean(baseline_results['all']['dice']) * 100
    flip_dice = np.mean(flip_results['all']['dice']) * 100
    diff = flip_dice - baseline_dice
    
    print(f"\nOverall Dice:")
    print(f"  Baseline:  {baseline_dice:.2f}%")
    print(f"  With flip: {flip_dice:.2f}%")
    print(f"  Diff:      {diff:+.2f}%")
    
    if pa_count > 0:
        baseline_pa = np.mean(baseline_results['pa']['dice']) * 100
        flip_pa = np.mean(flip_results['pa']['dice']) * 100
        pa_diff = flip_pa - baseline_pa
        
        print(f"\nPA view Dice:")
        print(f"  Baseline:  {baseline_pa:.2f}%")
        print(f"  With flip: {flip_pa:.2f}%")
        print(f"  Diff:      {pa_diff:+.2f}%")


if __name__ == '__main__':
    main()
```

### `scripts/example.sh`
```bash
#!/bin/bash
# IRIS - Example Training Script

# =============================================================================
# BASIC USAGE
# =============================================================================

# Minimal - just config and tag
python run.py --config configs/qata.yaml --tag baseline

# =============================================================================
# FULL EXAMPLE
# =============================================================================

MEDKLIP_WEIGHTS="medklip_checkpoints/MedKLIP/checkpoint_final.pth"

python run.py \
    --config configs/qata.yaml \
    --tag my_experiment \
    --mode train \
    --visual resnet \
    --text clinicalbert \
    --fusion bifmd \
    --pretrained $MEDKLIP_WEIGHTS \
    --freeze \
    --num_heads 8 \
    --expansion 4 \
    --lr 0.001 \
    --epochs 300 \
    --patience 30 \
    --batch_size 32 \
    --output_dir output

# =============================================================================
# ARGUMENT REFERENCE
# =============================================================================
#
# CORE:
#   --config      Config file (required)
#   --tag         Experiment tag (required)
#   --mode        train | eval
#   --output_dir  Output directory
#   --checkpoint  Checkpoint for eval
#
# MODEL:
#   --visual      cnn | resnet
#   --text        clip | pubmedbert | clinicalbert
#   --fusion      bcam | bifmd
#   --pretrained  Pretrained visual weights path
#   --freeze      Freeze visual encoder
#
# FUSION:
#   --num_heads    Attention heads (default: 8)
#   --expansion    MLP expansion (default: 4)
#   --memory_size  Linear memory size (0=disabled, try 32/64/128)
#
# TRAINING:
#   --lr          Learning rate
#   --epochs      Training epochs
#   --patience    Early stopping patience
#   --batch_size  Batch size
#
# =============================================================================
# BEST CONFIGS (QaTa-COV19)
# =============================================================================
#
# 1. Best (84.61% Dice):
#    --visual resnet --text clinicalbert --fusion bifmd --num_heads 8 --expansion 4
#
# 2. Baseline (84.25% Dice):
#    --visual cnn --text clip --fusion bcam
#
# =============================================================================
# EXPERIMENTS - Linear Memory
# =============================================================================
#
# Test with memory_size 64:
# python run.py --config configs/qata.yaml --tag memory_m64 \
#   --visual resnet --text clinicalbert --fusion bifmd \
#   --pretrained $MEDKLIP_WEIGHTS --freeze \
#   --num_heads 8 --expansion 4 --memory_size 64

# =============================================================================
# ANALYSIS SCRIPTS
# =============================================================================
#
# All analysis outputs go to output/analysis/
#
# 1. Text pattern analysis (no model needed):
#    python scripts/analyze_text.py --data_dir $DATA_DIR/train
#    Output: output/analysis/text_patterns/
#
# 2. Per-text Dice analysis (requires model):
#    python scripts/analyze_dice.py --config configs/qata.yaml \
#      --checkpoint output/checkpoints/EXP_NAME/best.pth \
#      --visual resnet --text clinicalbert --fusion bifmd --num_heads 8 --expansion 4
#    Output: output/analysis/per_text_dice/EXP_NAME/
#
# 3. Laterality analysis (requires model):
#    python scripts/analyze_laterality.py --config configs/qata.yaml \
#      --checkpoint output/checkpoints/EXP_NAME/best.pth \
#      --visual resnet --text clinicalbert --fusion bifmd --num_heads 8 --expansion 4
#    Output: output/analysis/laterality/EXP_NAME/
#
# 4. Visualization (requires model):
#    python scripts/visualize.py --config configs/qata.yaml \
#      --checkpoint output/checkpoints/EXP_NAME/best.pth \
#      --visual resnet --text clinicalbert --fusion bifmd --num_heads 8 --expansion 4
#    Output: output/analysis/visualizations/EXP_NAME/
```

### `scripts/visualize_attention.py`
```python
#!/usr/bin/env python3
"""
Visualize per-token attention maps.

Shows which spatial regions each text token attends to.
Example: "left lung infection" → 3 heatmaps for "left", "lung", "infection"

Usage:
    python scripts/visualize_attention.py \
        --config configs/qata.yaml \
        --checkpoint output/checkpoints/qata_fusion_h8_e4/best.pth \
        --sample_idx 0 \
        --output_dir output/analysis/attention_maps

Output:
    - {sample_id}_attention.png: Grid of per-token attention maps
    - {sample_id}_overlay.png: Attention overlaid on original image
"""

import argparse
import os
import sys
import json
from pathlib import Path

import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import yaml

# Add parent dir to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from models.iris import IRIS
from datasets.dataset import IRISDataset
from torch.utils.data import DataLoader


class AttentionExtractor:
    """Hook to extract attention weights from BiFMD layers."""
    
    def __init__(self):
        self.attentions = {}
        self.hooks = []
    
    def hook_fn(self, name):
        def fn(module, input, output):
            # Store the attention weights
            # We need to modify BiFMD to return attention, or compute it here
            self.attentions[name] = {
                'input': [x.detach() if torch.is_tensor(x) else x for x in input],
                'output': output.detach() if torch.is_tensor(output) else output
            }
        return fn
    
    def register(self, model):
        """Register hooks on fusion layers."""
        for name, module in model.named_modules():
            if 'fuse' in name and hasattr(module, 'img_q'):
                # This is a BiFMD layer
                hook = module.register_forward_hook(self.hook_fn(name))
                self.hooks.append(hook)
    
    def remove(self):
        for hook in self.hooks:
            hook.remove()
        self.hooks = []


def compute_attention_maps(model, img, text, tokenizer, device):
    """
    Compute per-token attention maps.
    
    Returns:
        tokens: List of token strings
        attn_maps: Dict[layer_name -> Tensor[N_tokens, H, W]]
    """
    model.eval()
    
    # Get text tokens for display
    tokens_enc = tokenizer(
        [text], 
        padding="max_length", 
        truncation=True, 
        max_length=18, 
        return_tensors="pt"
    )
    token_ids = tokens_enc['input_ids'][0]
    attention_mask = tokens_enc['attention_mask'][0]
    
    # Decode tokens
    tokens = tokenizer.convert_ids_to_tokens(token_ids)
    # Filter to actual tokens (not padding)
    valid_len = attention_mask.sum().item()
    tokens = tokens[:valid_len]
    
    # Forward pass with attention extraction
    img = img.unsqueeze(0).to(device)
    
    with torch.no_grad():
        # Get text embeddings
        text_emb, _ = model.t_enc([text], device)  # [1, N, D]
        if model.text_proj is not None:
            text_emb = model.text_proj(text_emb)
        
        # Get visual features
        v_feats = model.v_enc(img)
        
        # Apply adapters if ResNet
        if model.v_adapters is not None:
            v_feats = [adapter(f) for adapter, f in zip(model.v_adapters, v_feats)]
        
        # Apply channel adaptation if ResNet
        if model.ch_adapt is not None:
            v_feats = [adapt(f) for adapt, f in zip(model.ch_adapt, v_feats)]
        
        # Compute attention at each fusion layer
        attn_maps = {}
        
        if model.num_levels == 5:
            fuse_layers = [
                ('fuse1', model.fuse1, v_feats[0]),
                ('fuse2', model.fuse2, v_feats[1]),
                ('fuse3', model.fuse3, v_feats[2]),
                ('fuse4', model.fuse4, v_feats[3]),
            ]
        else:
            fuse_layers = [
                ('fuse1', model.fuse1, v_feats[1]),
                ('fuse2', model.fuse2, v_feats[2]),
                ('fuse3', model.fuse3, v_feats[3]),
            ]
        
        for name, fuse, v_feat in fuse_layers:
            if hasattr(fuse, 'img_q'):  # BiFMD
                attn = compute_bifmd_attention(fuse, v_feat, text_emb, device)
                attn_maps[name] = attn[:valid_len]  # Only valid tokens
    
    return tokens, attn_maps


def compute_bifmd_attention(fuse, img, text, device):
    """
    Extract attention weights from BiFMD layer.
    
    Returns:
        attn: Tensor[N_tokens, H, W] - attention from each token to spatial locations
    """
    B, C, H, W = img.shape
    N = text.size(1)
    P = H * W
    h = fuse.num_heads
    d = C // h
    
    # Apply LayerNorm
    img_ln = fuse.img_norm(img.flatten(2).transpose(1, 2))
    img_ln = img_ln.transpose(1, 2).reshape(B, C, H, W)
    text_ln = fuse.txt_norm(text)
    
    # FiLM modulation
    pooled_t = text_ln.mean(1)
    pooled_i = img_ln.mean(dim=(2, 3))
    
    dg, beta = fuse.t2i(pooled_t).chunk(2, dim=-1)
    img_mod = img_ln * (1 + dg[..., None, None]) + beta[..., None, None]
    
    dg2, beta2 = fuse.i2t(pooled_i).chunk(2, dim=-1)
    text_mod = text_ln * (1 + dg2[:, None]) + beta2[:, None]
    
    # Compute Q, K
    q = fuse.img_q(img_mod).flatten(2).transpose(1, 2)  # [B, P, C]
    q = q.reshape(B, P, h, d).transpose(1, 2)  # [B, h, P, d]
    
    k_txt = fuse.txt_k(text_mod).reshape(B, N, h, d).transpose(1, 2)  # [B, h, N, d]
    
    # Attention scores
    scores = (q @ k_txt.transpose(-2, -1)) / fuse.temperature.clamp(min=0.1)
    
    # Softmax over text tokens (which text token does each pixel attend to)
    # But we want: which pixels does each token attend to
    # So transpose and softmax over pixels
    attn_t2v = F.softmax(scores.transpose(-1, -2), dim=-1)  # [B, h, N, P]
    
    # Average over heads
    attn_t2v = attn_t2v.mean(dim=1)  # [B, N, P]
    
    # Reshape to spatial
    attn_maps = attn_t2v[0].reshape(N, H, W)  # [N, H, W]
    
    return attn_maps


def visualize_token_attention(
    image: np.ndarray,
    tokens: list,
    attn_maps: dict,
    output_path: str,
    sample_id: str,
    gt_mask: np.ndarray = None
):
    """
    Create visualization of per-token attention.
    
    Args:
        image: Original image [H, W, 3]
        tokens: List of token strings
        attn_maps: Dict[layer_name -> Tensor[N, H, W]]
        output_path: Output directory
        sample_id: Sample identifier
    """
    os.makedirs(output_path, exist_ok=True)
    
    # Filter special tokens
    skip_tokens = {'[CLS]', '[SEP]', '[PAD]', '<|startoftext|>', '<|endoftext|>'}
    valid_indices = [i for i, t in enumerate(tokens) if t not in skip_tokens]
    valid_tokens = [tokens[i] for i in valid_indices]
    
    if len(valid_tokens) == 0:
        print(f"No valid tokens for {sample_id}")
        return
    
    # Use the deepest layer (highest resolution attention patterns)
    layer_names = sorted(attn_maps.keys())
    deepest_layer = layer_names[-1]
    attn = attn_maps[deepest_layer]
    
    # Upsample attention to image size
    H_img = image.shape[0]
    attn_up = F.interpolate(
        attn[valid_indices].unsqueeze(0),
        size=(H_img, H_img),
        mode='bilinear',
        align_corners=False
    )[0].cpu().numpy()
    
    n_tokens = len(valid_tokens)
    
    # =========================================================================
    # Plot 1: Grid of attention maps per token
    # =========================================================================
    n_cols = min(4, n_tokens)
    n_rows = (n_tokens + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4 * n_cols, 4 * n_rows))
    if n_rows == 1 and n_cols == 1:
        axes = np.array([[axes]])
    elif n_rows == 1:
        axes = axes[np.newaxis, :]
    elif n_cols == 1:
        axes = axes[:, np.newaxis]
    
    for idx, (token, attn_map) in enumerate(zip(valid_tokens, attn_up)):
        row, col = idx // n_cols, idx % n_cols
        ax = axes[row, col]
        
        # Normalize attention for visualization
        attn_norm = (attn_map - attn_map.min()) / (attn_map.max() - attn_map.min() + 1e-8)
        
        ax.imshow(image)
        ax.imshow(attn_norm, cmap='jet', alpha=0.5)
        ax.set_title(f'"{token}"', fontsize=14)
        ax.axis('off')
    
    # Hide empty subplots
    for idx in range(n_tokens, n_rows * n_cols):
        row, col = idx // n_cols, idx % n_cols
        axes[row, col].axis('off')
    
    plt.suptitle(f'Per-Token Attention Maps ({deepest_layer})', fontsize=16)
    plt.tight_layout()
    plt.savefig(os.path.join(output_path, f'{sample_id}_attention.png'), dpi=150, bbox_inches='tight')
    plt.close()
    
    # =========================================================================
    # Plot 1.5: Summary with GT mask
    # =========================================================================
    if gt_mask is not None:
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        # Original image
        axes[0].imshow(image)
        axes[0].set_title('Input Image', fontsize=12)
        axes[0].axis('off')
        
        # GT mask overlay
        axes[1].imshow(image)
        axes[1].imshow(gt_mask, cmap='Reds', alpha=0.5)
        axes[1].set_title('Ground Truth Mask', fontsize=12)
        axes[1].axis('off')
        
        # Combined attention (average of all tokens)
        combined_attn = np.mean(attn_up, axis=0)
        combined_attn = (combined_attn - combined_attn.min()) / (combined_attn.max() - combined_attn.min() + 1e-8)
        axes[2].imshow(image)
        axes[2].imshow(combined_attn, cmap='jet', alpha=0.5)
        axes[2].set_title('Combined Attention', fontsize=12)
        axes[2].axis('off')
        
        plt.suptitle(f'Sample: {sample_id}', fontsize=14)
        plt.tight_layout()
        plt.savefig(os.path.join(output_path, f'{sample_id}_summary.png'), dpi=150, bbox_inches='tight')
        plt.close()
    
    # =========================================================================
    # Plot 2: Attention across all layers
    # =========================================================================
    n_layers = len(layer_names)
    fig, axes = plt.subplots(n_layers, n_tokens, figsize=(3 * n_tokens, 3 * n_layers))
    
    if n_layers == 1:
        axes = axes[np.newaxis, :]
    if n_tokens == 1:
        axes = axes[:, np.newaxis]
    
    for layer_idx, layer_name in enumerate(layer_names):
        attn = attn_maps[layer_name]
        attn_up = F.interpolate(
            attn[valid_indices].unsqueeze(0),
            size=(H_img, H_img),
            mode='bilinear',
            align_corners=False
        )[0].cpu().numpy()
        
        for token_idx, (token, attn_map) in enumerate(zip(valid_tokens, attn_up)):
            ax = axes[layer_idx, token_idx]
            attn_norm = (attn_map - attn_map.min()) / (attn_map.max() - attn_map.min() + 1e-8)
            
            ax.imshow(image)
            ax.imshow(attn_norm, cmap='jet', alpha=0.5)
            
            if layer_idx == 0:
                ax.set_title(f'"{token}"', fontsize=10)
            if token_idx == 0:
                ax.set_ylabel(layer_name, fontsize=10)
            ax.axis('off')
    
    plt.suptitle(f'Attention Across Layers', fontsize=14)
    plt.tight_layout()
    plt.savefig(os.path.join(output_path, f'{sample_id}_layers.png'), dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"Saved: {sample_id}_attention.png, {sample_id}_layers.png")


def compute_all_dice_scores(model, dataset, device):
    """Compute Dice scores for all samples in dataset."""
    from tqdm import tqdm
    
    model.eval()
    scores = []
    
    with torch.no_grad():
        for idx in tqdm(range(len(dataset)), desc="Computing Dice scores"):
            sample = dataset[idx]
            img = sample['image'].unsqueeze(0).to(device)
            mask = sample['mask'].unsqueeze(0).to(device)
            text = sample['text']
            
            pred = model(img, [text])
            # Handle dict output (deep supervision mode)
            if isinstance(pred, dict):
                pred = pred['pred']
            pred_bin = (torch.sigmoid(pred) > 0.5).float()
            
            # Dice score
            intersection = (pred_bin * mask).sum()
            union = pred_bin.sum() + mask.sum()
            dice = (2 * intersection / (union + 1e-8)).item()
            
            # Extract image_id from path
            img_path = sample['path']
            image_id = os.path.basename(img_path)
            
            scores.append({
                'idx': idx,
                'image_id': image_id,
                'text': text,
                'dice': dice
            })
    
    return scores


def select_diverse_samples(scores, num_per_group=3):
    """
    Select samples with diverse Dice scores.
    
    Returns samples from:
    - Worst (< 50%)
    - Below average (50-70%)
    - Average (70-85%)
    - Good (85-95%)
    - Best (> 95%)
    """
    groups = {
        'worst': [],      # < 50%
        'poor': [],       # 50-70%
        'average': [],    # 70-85%
        'good': [],       # 85-95%
        'best': []        # > 95%
    }
    
    for s in scores:
        dice = s['dice'] * 100
        if dice < 50:
            groups['worst'].append(s)
        elif dice < 70:
            groups['poor'].append(s)
        elif dice < 85:
            groups['average'].append(s)
        elif dice < 95:
            groups['good'].append(s)
        else:
            groups['best'].append(s)
    
    # Print distribution
    print(f"\nDice score distribution:")
    for group_name, samples in groups.items():
        print(f"  {group_name:>8}: {len(samples)} samples")
    
    selected = []
    for group_name, samples in groups.items():
        # Sort by dice within group
        samples_sorted = sorted(samples, key=lambda x: x['dice'])
        # Take first, middle, last
        n = len(samples_sorted)
        if n == 0:
            continue
        elif n <= num_per_group:
            selected.extend([(group_name, s) for s in samples_sorted])
        else:
            indices = [0, n // 2, n - 1][:num_per_group]
            selected.extend([(group_name, samples_sorted[i]) for i in indices])
    
    return selected


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, required=True)
    parser.add_argument('--checkpoint', type=str, required=True)
    parser.add_argument('--sample_idx', type=int, default=None, help='Specific sample index')
    parser.add_argument('--sample_id', type=str, default=None, help='Specific sample ID')
    parser.add_argument('--num_samples', type=int, default=1, help='Number of samples (if using sample_idx)')
    parser.add_argument('--diverse', action='store_true', help='Select diverse samples by Dice score')
    parser.add_argument('--num_per_group', type=int, default=2, help='Samples per Dice group (with --diverse)')
    parser.add_argument('--output_dir', type=str, default='output/analysis/attention_maps')
    # Model args
    parser.add_argument('--visual', type=str, default='resnet')
    parser.add_argument('--text', type=str, default='clinicalbert')
    parser.add_argument('--fusion', type=str, default='bifmd')
    parser.add_argument('--num_heads', type=int, default=8)
    parser.add_argument('--expansion', type=int, default=4)
    parser.add_argument('--memory_size', type=int, default=0)
    args = parser.parse_args()
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Load config
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    
    # Create model
    model = IRIS(
        visual_encoder=args.visual,
        text_encoder=args.text,
        fusion=args.fusion,
        num_classes=cfg.get('model', {}).get('num_classes', 1),
        img_size=cfg['data']['image_size'],
        base_channel=cfg.get('model', {}).get('base_channel', 64),
        num_heads=args.num_heads,
        expansion=args.expansion,
        memory_size=args.memory_size,
    ).to(device)
    
    # Load checkpoint
    ckpt = torch.load(args.checkpoint, map_location=device)
    state = ckpt.get('model_state_dict', ckpt)
    model.load_state_dict(state, strict=False)
    model.eval()
    print(f"Loaded checkpoint: {args.checkpoint}")
    
    # Load dataset (test split)
    dataset = IRISDataset(
        root_dir=cfg['data']['test_dir'],
        image_size=cfg['data']['image_size'],
        augment=False,
    )
    
    # Get tokenizer for token display
    tokenizer = model.t_enc.tokenizer
    
    # Visualize samples
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Determine which samples to visualize
    if args.diverse:
        print("\n=== Computing Dice scores for diverse sample selection ===")
        scores = compute_all_dice_scores(model, dataset, device)
        selected = select_diverse_samples(scores, args.num_per_group)
        
        print(f"\nSelected {len(selected)} samples across Dice groups:")
        for group, s in selected:
            print(f"  [{group:>8}] {s['image_id']}: Dice={s['dice']*100:.1f}% - '{s['text'][:50]}...'")
        
        samples_to_viz = [(s['idx'], group, s['dice']) for group, s in selected]
    elif args.sample_id:
        # Find sample by ID
        found_idx = None
        for i in range(len(dataset)):
            sample_path = dataset.samples[i][0]
            sample_name = os.path.basename(str(sample_path))
            if sample_name == args.sample_id or sample_name == args.sample_id + '.png':
                found_idx = i
                break
        if found_idx is None:
            print(f"Sample ID {args.sample_id} not found")
            return
        samples_to_viz = [(found_idx, None, None)]
    elif args.sample_idx is not None:
        samples_to_viz = [(i, None, None) for i in range(args.sample_idx, min(args.sample_idx + args.num_samples, len(dataset)))]
    else:
        # Default: first 5 samples
        samples_to_viz = [(i, None, None) for i in range(min(5, len(dataset)))]
    
    # Visualize each sample
    print(f"\n=== Generating attention visualizations ===")
    for idx, group, dice in samples_to_viz:
        sample = dataset[idx]
        img = sample['image']
        text = sample['text']
        mask = sample['mask']
        sample_id = os.path.basename(sample['path']).replace('.png', '')
        
        # Add group prefix to output filename if diverse mode
        if group:
            output_prefix = f"{group}_{dice*100:.0f}pct_{sample_id}"
        else:
            output_prefix = sample_id
        
        if dice is not None:
            print(f"\n[{idx}] {output_prefix}: Dice={dice*100:.1f}%")
        else:
            print(f"\n[{idx}] {output_prefix}")
        print(f"  Text: '{text}'")
        
        # Compute attention
        tokens, attn_maps = compute_attention_maps(model, img, text, tokenizer, device)
        print(f"  Tokens: {tokens}")
        
        # Denormalize image for visualization
        mean = torch.tensor([0.485, 0.456, 0.406])
        std = torch.tensor([0.229, 0.224, 0.225])
        img_vis = img.permute(1, 2, 0) * std + mean
        img_vis = (img_vis.numpy() * 255).clip(0, 255).astype(np.uint8)
        
        # Also save GT mask overlay
        mask_np = mask.squeeze().numpy()
        
        # Visualize attention
        visualize_token_attention(img_vis, tokens, attn_maps, args.output_dir, output_prefix, mask_np)
    
    print(f"\nDone! Results saved to {args.output_dir}")


if __name__ == '__main__':
    main()
```

### `scripts/visualize_worst.py`
```python
#!/usr/bin/env python3
"""Visualize worst samples (Dice < 50%) with Image, GT, and Prediction."""

import sys
import json
from pathlib import Path

import torch
import numpy as np
import matplotlib.pyplot as plt
import yaml

# Project root
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from datasets.dataset import IRISDataset
from models.iris import IRIS


def main():
    # Paths
    config_path = PROJECT_ROOT / 'configs/qata.yaml'
    checkpoint_path = PROJECT_ROOT / 'output/checkpoints/qata_fusion_h8_e4/best.pth'
    dice_results_path = PROJECT_ROOT / 'output/analysis/dice_distribution/dice_results.json'
    output_dir = PROJECT_ROOT / 'output/analysis/worst_samples'
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load config
    with open(config_path) as f:
        cfg = yaml.safe_load(f)
    
    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    
    # Resolve test dir
    test_dir = (PROJECT_ROOT / cfg['data']['test_dir']).resolve()
    print(f"Test dir: {test_dir}")
    
    # Load dataset
    dataset = IRISDataset(
        root_dir=str(test_dir),
        image_size=cfg['data']['image_size'],
        augment=False,
    )
    print(f"Dataset: {len(dataset)} samples")
    
    # Load model
    print("Loading model...")
    model = IRIS(
        visual_encoder='resnet',
        text_encoder='clinicalbert',
        fusion='bifmd',
        num_classes=1,
        img_size=cfg['data']['image_size'],
        base_channel=64,
        num_heads=8,
        expansion=4,
    ).to(device)
    
    ckpt = torch.load(checkpoint_path, map_location=device)
    state = ckpt.get('model', ckpt.get('model_state_dict', ckpt))
    model.load_state_dict(state, strict=False)
    model.eval()
    print("Model loaded!")
    
    # Load dice results
    with open(dice_results_path) as f:
        dice_results = json.load(f)
    
    # Filter worst samples (< 50%)
    worst = [r for r in dice_results if r['dice'] < 0.5]
    worst = sorted(worst, key=lambda x: x['dice'])
    print(f"Samples with Dice < 50%: {len(worst)}")
    
    # Load consistency data to mark inconsistent samples
    consistency_path = PROJECT_ROOT / 'output/analysis/text_gt_consistency/all_results.json'
    cons_lookup = {}
    if consistency_path.exists():
        with open(consistency_path) as f:
            consistency = json.load(f)
        cons_lookup = {r['image_id']: r for r in consistency}
    
    if len(worst) == 0:
        print("No samples with Dice < 50%!")
        return
    
    # Save individual images: 3 columns (Image, GT, Prediction)
    print("\nGenerating visualizations...")
    for i, r in enumerate(worst):
        idx = r['idx']
        dice = r['dice']
        text = r['text']
        image_id = Path(dataset.samples[idx][0]).name
        
        sample = dataset[idx]
        img = sample['image']
        mask = sample['mask'].squeeze().numpy()
        
        # Get prediction
        with torch.no_grad():
            img_tensor = img.unsqueeze(0).to(device)
            pred = model(img_tensor, [text])
            if isinstance(pred, dict):
                pred = pred['pred']
            pred_mask = (torch.sigmoid(pred) > 0.5).float().cpu()[0, 0].numpy()
        
        # Convert image for display
        img_np = img.permute(1, 2, 0).numpy()
        
        # Check consistency
        tags = []
        if image_id in cons_lookup:
            c = cons_lookup[image_id]
            if c.get('h_consistent') == False:
                tags.append('H-INCONS')
            if c.get('v_consistent') == False:
                tags.append('V-INCONS')
        tag_str = f"_[{'_'.join(tags)}]" if tags else ""
        
        # Create figure: 3 columns
        fig, axes = plt.subplots(1, 3, figsize=(12, 4))
        
        # Column 1: Original image
        axes[0].imshow(img_np)
        axes[0].set_title('Input Image', fontsize=10)
        axes[0].axis('off')
        
        # Column 2: Ground Truth (red overlay)
        axes[1].imshow(img_np)
        axes[1].imshow(mask, cmap='Reds', alpha=0.5)
        axes[1].set_title(f'Ground Truth (area: {mask.sum():.0f}px)', fontsize=10)
        axes[1].axis('off')
        
        # Column 3: Prediction (blue overlay)
        axes[2].imshow(img_np)
        axes[2].imshow(pred_mask, cmap='Blues', alpha=0.5)
        axes[2].set_title(f'Prediction (area: {pred_mask.sum():.0f}px)', fontsize=10)
        axes[2].axis('off')
        
        # Main title with dice, text, and inconsistency tags
        title_tags = f" [{', '.join(tags)}]" if tags else ""
        fig.suptitle(f"Dice: {dice*100:.1f}%{title_tags} | {text}", fontsize=9, y=1.02)
        plt.tight_layout()
        
        # Save with tags in filename
        filename = f"{i+1:02d}_dice{dice*100:.0f}{tag_str}_{r['image_id']}.png"
        filepath = output_dir / filename
        plt.savefig(filepath, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"  [{i+1}/{len(worst)}] {filename}")
    
    # Analyze left-right confusion
    print("\n" + "="*60)
    print("LEFT-RIGHT CONFUSION ANALYSIS")
    print("="*60)
    
    n_confused = 0
    confused_samples = []
    
    for i, r in enumerate(worst):
        idx = r['idx']
        sample = dataset[idx]
        img = sample['image']
        mask = sample['mask'].squeeze().numpy()
        
        # Get prediction
        with torch.no_grad():
            img_tensor = img.unsqueeze(0).to(device)
            pred = model(img_tensor, [sample['text']])
            if isinstance(pred, dict):
                pred = pred['pred']
            pred_mask = (torch.sigmoid(pred) > 0.5).float().cpu()[0, 0].numpy()
        
        # Calculate center of mass for GT and Prediction
        h, w = mask.shape
        mid_x = w // 2
        
        # GT: which side has more pixels?
        gt_left = mask[:, :mid_x].sum()
        gt_right = mask[:, mid_x:].sum()
        gt_total = gt_left + gt_right
        
        # Pred: which side has more pixels?
        pred_left = pred_mask[:, :mid_x].sum()
        pred_right = pred_mask[:, mid_x:].sum()
        pred_total = pred_left + pred_right
        
        if gt_total > 0 and pred_total > 0:
            gt_side = 'left' if gt_left > gt_right else 'right'
            pred_side = 'left' if pred_left > pred_right else 'right'
            
            # Check if confused (predict opposite side)
            gt_ratio = max(gt_left, gt_right) / gt_total
            pred_ratio = max(pred_left, pred_right) / pred_total
            
            # Only count if GT is clearly one-sided (>70%) and pred is opposite
            if gt_ratio > 0.7 and pred_ratio > 0.7 and gt_side != pred_side:
                n_confused += 1
                confused_samples.append({
                    'idx': idx,
                    'dice': float(r['dice']),
                    'text': r['text'],
                    'image_id': r['image_id'],
                    'gt_side': gt_side,
                    'pred_side': pred_side,
                    'gt_ratio': float(gt_ratio),
                    'pred_ratio': float(pred_ratio),
                })
    
    print(f"\nTotal samples < 50% Dice: {len(worst)}")
    print(f"Left-right confused: {n_confused} ({n_confused/len(worst)*100:.1f}%)")
    
    if confused_samples:
        print("\nConfused samples:")
        for s in confused_samples:
            print(f"  [{s['dice']*100:.1f}%] {s['image_id']}")
            print(f"    GT: {s['gt_side']} ({s['gt_ratio']*100:.0f}%), Pred: {s['pred_side']} ({s['pred_ratio']*100:.0f}%)")
            print(f"    Text: {s['text'][:60]}...")
    
    # Save analysis
    analysis_path = output_dir / 'left_right_analysis.json'
    analysis = {
        'total_worst': len(worst),
        'n_confused': n_confused,
        'confused_ratio': n_confused / len(worst) if worst else 0,
        'confused_samples': confused_samples,
    }
    with open(analysis_path, 'w') as f:
        json.dump(analysis, f, indent=2)
    print(f"\nAnalysis saved: {analysis_path}")
    
    print(f"\nDone! Output: {output_dir}")


if __name__ == '__main__':
    main()
```

### `scripts/visualize.py`
```python
"""
IRIS - Visualization Script
Visualize (image, text, mask prediction) triplets at different difficulty levels.
"""
import argparse
import os
from pathlib import Path

import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

from models import build_iris
from datasets import get_dataloader
from utils import load_config, get_device, load_checkpoint, compute_metrics_per_sample


def visualize_samples(
    model, 
    dataloader, 
    device, 
    output_dir: str,
    num_samples: int = 12,
    threshold: float = 0.5
):
    """
    Visualize samples grouped by difficulty (Dice score).
    
    Groups:
    - Easy: Dice >= 90%
    - Medium: 70% <= Dice < 90%
    - Hard: Dice < 70%
    """
    model.eval()
    
    # Collect all predictions with metrics
    results = []
    
    with torch.no_grad():
        for batch in dataloader:
            images = batch['image'].to(device)
            masks = batch['mask'].to(device)
            texts = batch['text']
            paths = batch.get('path', [''] * len(images))
            
            # Forward
            outputs = model(images, texts)
            if isinstance(outputs, dict):
                preds = outputs['pred']
            else:
                preds = outputs[0] if isinstance(outputs, (list, tuple)) else outputs
            
            preds = torch.sigmoid(preds)
            
            # Process each sample
            for i in range(len(images)):
                pred = preds[i, 0].cpu().numpy()
                mask = masks[i, 0].cpu().numpy()
                img = images[i].cpu().numpy().transpose(1, 2, 0)
                
                # Image is already in [0, 1] range (no normalization)
                img = images[i].cpu().numpy().transpose(1, 2, 0)
                img = np.clip(img, 0, 1)
                
                # Compute Dice
                pred_bin = (pred > threshold).astype(np.float32)
                intersection = (pred_bin * mask).sum()
                dice = (2 * intersection + 1e-6) / (pred_bin.sum() + mask.sum() + 1e-6) * 100
                
                results.append({
                    'image': img,
                    'mask': mask,
                    'pred': pred,
                    'pred_bin': pred_bin,
                    'text': texts[i],
                    'dice': dice,
                    'path': paths[i] if isinstance(paths[i], str) else paths[i]
                })
    
    # Sort by Dice score
    results.sort(key=lambda x: x['dice'])
    
    # Group by difficulty
    easy = [r for r in results if r['dice'] >= 90]
    medium = [r for r in results if 70 <= r['dice'] < 90]
    hard = [r for r in results if r['dice'] < 70]
    
    print(f"\nSample distribution:")
    print(f"  Easy (Dice >= 90%): {len(easy)}")
    print(f"  Medium (70-90%): {len(medium)}")
    print(f"  Hard (< 70%): {len(hard)}")
    
    # Select samples for visualization
    n_per_group = num_samples // 3
    
    def select_samples(group, n):
        if len(group) <= n:
            return group
        # Select evenly spaced samples
        indices = np.linspace(0, len(group) - 1, n, dtype=int)
        return [group[i] for i in indices]
    
    selected = []
    selected.extend(select_samples(hard, n_per_group))  # Hard first
    selected.extend(select_samples(medium, n_per_group))
    selected.extend(select_samples(easy, n_per_group))
    
    # Create visualization
    os.makedirs(output_dir, exist_ok=True)
    
    # Plot grid
    n_cols = 4  # image, GT mask, pred mask, overlay
    n_rows = len(selected)
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(16, 4 * n_rows))
    if n_rows == 1:
        axes = axes.reshape(1, -1)
    
    for idx, sample in enumerate(selected):
        ax_img, ax_gt, ax_pred, ax_overlay = axes[idx]
        
        # Determine difficulty label
        if sample['dice'] >= 90:
            difficulty = "Easy"
            color = "green"
        elif sample['dice'] >= 70:
            difficulty = "Medium"
            color = "orange"
        else:
            difficulty = "Hard"
            color = "red"
        
        # Image
        ax_img.imshow(sample['image'])
        ax_img.set_title(f"{difficulty} | Dice: {sample['dice']:.1f}%", color=color, fontweight='bold')
        ax_img.axis('off')
        
        # Wrap text
        text = sample['text']
        if len(text) > 40:
            text = text[:37] + "..."
        ax_img.set_xlabel(f'"{text}"', fontsize=9)
        
        # Ground truth mask
        ax_gt.imshow(sample['mask'], cmap='gray')
        ax_gt.set_title("Ground Truth")
        ax_gt.axis('off')
        
        # Predicted mask
        ax_pred.imshow(sample['pred_bin'], cmap='gray')
        ax_pred.set_title("Prediction")
        ax_pred.axis('off')
        
        # Overlay
        overlay = sample['image'].copy()
        # Red for false positive, Green for true positive, Blue for false negative
        tp = (sample['pred_bin'] == 1) & (sample['mask'] == 1)
        fp = (sample['pred_bin'] == 1) & (sample['mask'] == 0)
        fn = (sample['pred_bin'] == 0) & (sample['mask'] == 1)
        
        overlay[tp] = [0, 1, 0]  # Green - correct
        overlay[fp] = [1, 0, 0]  # Red - false positive
        overlay[fn] = [0, 0, 1]  # Blue - false negative
        
        ax_overlay.imshow(overlay)
        ax_overlay.set_title("Overlay (G=TP, R=FP, B=FN)")
        ax_overlay.axis('off')
    
    plt.tight_layout()
    
    # Save
    save_path = os.path.join(output_dir, "visualization.png")
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"\nVisualization saved to: {save_path}")
    
    # Also save individual samples
    individual_dir = os.path.join(output_dir, "samples")
    os.makedirs(individual_dir, exist_ok=True)
    
    for idx, sample in enumerate(selected):
        if sample['dice'] >= 90:
            prefix = f"{idx:02d}_easy"
        elif sample['dice'] >= 70:
            prefix = f"{idx:02d}_medium"
        else:
            prefix = f"{idx:02d}_hard"
        
        fig, axes = plt.subplots(1, 4, figsize=(16, 4))
        
        axes[0].imshow(sample['image'])
        axes[0].set_title(f"Dice: {sample['dice']:.1f}%")
        axes[0].axis('off')
        
        axes[1].imshow(sample['mask'], cmap='gray')
        axes[1].set_title("Ground Truth")
        axes[1].axis('off')
        
        axes[2].imshow(sample['pred_bin'], cmap='gray')
        axes[2].set_title("Prediction")
        axes[2].axis('off')
        
        # Overlay
        overlay = sample['image'].copy()
        tp = (sample['pred_bin'] == 1) & (sample['mask'] == 1)
        fp = (sample['pred_bin'] == 1) & (sample['mask'] == 0)
        fn = (sample['pred_bin'] == 0) & (sample['mask'] == 1)
        overlay[tp] = [0, 1, 0]
        overlay[fp] = [1, 0, 0]
        overlay[fn] = [0, 0, 1]
        axes[3].imshow(overlay)
        axes[3].set_title("Overlay")
        axes[3].axis('off')
        
        plt.suptitle(f'Text: "{sample["text"]}"', fontsize=10)
        plt.tight_layout()
        plt.savefig(os.path.join(individual_dir, f"{prefix}_dice{sample['dice']:.0f}.png"), 
                    dpi=150, bbox_inches='tight')
        plt.close()
    
    print(f"Individual samples saved to: {individual_dir}/")
    
    return results


def main():
    parser = argparse.ArgumentParser(description='IRIS Visualization')
    parser.add_argument('--config', required=True, help='Config file')
    parser.add_argument('--checkpoint', required=True, help='Model checkpoint')
    parser.add_argument('--output_dir', default='output/analysis/visualizations', help='Output directory')
    parser.add_argument('--num_samples', type=int, default=12, help='Number of samples to visualize')
    parser.add_argument('--split', default='test', choices=['train', 'val', 'test'])
    # Model overrides (must match checkpoint)
    parser.add_argument('--visual', choices=['cnn', 'resnet'], help='Visual encoder')
    parser.add_argument('--text', choices=['clip', 'pubmedbert', 'clinicalbert'], help='Text encoder')
    parser.add_argument('--fusion', choices=['bcam', 'bifmd'], help='Fusion module')
    parser.add_argument('--num_heads', type=int, help='Attention heads')
    parser.add_argument('--expansion', type=int, help='MLP expansion')
    args = parser.parse_args()
    
    # Load config
    cfg = load_config(args.config)
    
    # Apply model overrides
    if args.visual:
        cfg['model']['visual_encoder'] = args.visual
    if args.text:
        cfg['model']['text_encoder'] = args.text
    if args.fusion:
        cfg['model']['fusion'] = args.fusion
    if args.num_heads:
        cfg['model']['num_heads'] = args.num_heads
    if args.expansion:
        cfg['model']['expansion'] = args.expansion
    
    device = get_device()
    
    # Build model
    model = build_iris(cfg)
    model = model.to(device)
    
    # Load checkpoint
    if os.path.exists(args.checkpoint):
        load_checkpoint(args.checkpoint, model)
        print(f"Loaded checkpoint: {args.checkpoint}")
    else:
        print(f"Checkpoint not found: {args.checkpoint}")
        return
    
    # Get dataloader
    split_dir = cfg['data'][f'{args.split}_dir']
    dataloader = get_dataloader(
        split_dir,
        batch_size=16,
        image_size=cfg['data']['image_size'],
        num_workers=cfg['data']['num_workers'],
        augment=False,
        shuffle=False
    )
    
    # Visualize
    exp_name = Path(args.checkpoint).parent.name
    output_dir = os.path.join(args.output_dir, exp_name)
    
    visualize_samples(
        model, 
        dataloader, 
        device, 
        output_dir,
        num_samples=args.num_samples
    )


if __name__ == '__main__':
    main()
```

### `utils/__init__.py`
```python
import random
import numpy as np
import torch
import yaml
from pathlib import Path

from .metrics import compute_metrics, compute_metrics_per_sample, dice_score, iou_score


def set_seed(seed: int):
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def load_config(path: str) -> dict:
    """Load YAML config file."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    with open(p, 'r') as f:
        return yaml.safe_load(f)


def get_device() -> torch.device:
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def save_checkpoint(state: dict, path: str):
    """Save model checkpoint."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, path)


def load_checkpoint(path: str, model, strict: bool = False):
    """Load model checkpoint."""
    ckpt = torch.load(path, map_location='cpu')
    if 'model_state_dict' in ckpt:
        model.load_state_dict(ckpt['model_state_dict'], strict=strict)
    elif 'model' in ckpt:
        model.load_state_dict(ckpt['model'], strict=strict)
    else:
        model.load_state_dict(ckpt, strict=strict)
    return ckpt


__all__ = [
    'compute_metrics', 'compute_metrics_per_sample', 'dice_score', 'iou_score',
    'set_seed', 'load_config', 'get_device', 'save_checkpoint', 'load_checkpoint',
]
```

### `utils/logger.py`
```python
"""
Logging utilities
"""
import logging
import os
from datetime import datetime


def setup_logger(name: str, log_dir: str, exp_name: str) -> logging.Logger:
    """Setup logger with file and console handlers."""
    
    os.makedirs(log_dir, exist_ok=True)
    
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    
    # Clear existing handlers
    logger.handlers = []
    
    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_format = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    console_handler.setFormatter(console_format)
    logger.addHandler(console_handler)
    
    # File handler
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    log_file = os.path.join(log_dir, f'{exp_name}_{timestamp}.log')
    file_handler = logging.FileHandler(log_file)
    file_handler.setLevel(logging.INFO)
    file_format = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    file_handler.setFormatter(file_format)
    logger.addHandler(file_handler)
    
    return logger
```

### `utils/metrics.py`
```python
"""
Evaluation Metrics
"""
import torch
import numpy as np
from typing import Dict, Union


def dice_score_per_sample(pred: torch.Tensor, target: torch.Tensor, threshold: float = 0.5, smooth: float = 1e-6) -> torch.Tensor:
    """
    Compute Dice score per sample.
    pred: [B, 1, H, W] raw logits
    target: [B, 1, H, W] binary mask
    Returns: [B] tensor of per-sample Dice scores
    """
    pred = (torch.sigmoid(pred) > threshold).float()
    
    # Flatten spatial dims, keep batch dim
    flat_p = pred.flatten(1)  # [B, H*W]
    flat_t = target.flatten(1)  # [B, H*W]
    
    intersection = (flat_p * flat_t).sum(1)  # [B]
    union = flat_p.sum(1) + flat_t.sum(1)  # [B]
    
    dice = (2 * intersection + smooth) / (union + smooth)  # [B]
    
    return dice


def iou_score_per_sample(pred: torch.Tensor, target: torch.Tensor, threshold: float = 0.5, smooth: float = 1e-6) -> torch.Tensor:
    """
    Compute IoU (Jaccard) score per sample.
    pred: [B, 1, H, W] raw logits
    target: [B, 1, H, W] binary mask
    Returns: [B] tensor of per-sample IoU scores
    """
    pred = (torch.sigmoid(pred) > threshold).float()
    
    # Flatten spatial dims, keep batch dim
    flat_p = pred.flatten(1)  # [B, H*W]
    flat_t = target.flatten(1)  # [B, H*W]
    
    intersection = (flat_p * flat_t).sum(1)  # [B]
    union = flat_p.sum(1) + flat_t.sum(1) - intersection  # [B]
    
    iou = (intersection + smooth) / (union + smooth)  # [B]
    
    return iou


def compute_metrics_per_sample(pred: torch.Tensor, target: torch.Tensor, threshold: float = 0.5) -> Dict[str, torch.Tensor]:
    """
    Compute per-sample metrics for proper Macro averaging.
    Returns dict with 'dice' and 'iou' tensors of shape [B].
    """
    return {
        'dice': dice_score_per_sample(pred, target, threshold),
        'iou': iou_score_per_sample(pred, target, threshold),
    }


# Legacy functions for backward compatibility
def dice_score(pred: torch.Tensor, target: torch.Tensor, threshold: float = 0.5, smooth: float = 1e-6) -> float:
    """Compute Dice score (batch mean). Use dice_score_per_sample for proper Macro."""
    return dice_score_per_sample(pred, target, threshold, smooth).mean().item()


def iou_score(pred: torch.Tensor, target: torch.Tensor, threshold: float = 0.5, smooth: float = 1e-6) -> float:
    """Compute IoU score (batch mean). Use iou_score_per_sample for proper Macro."""
    return iou_score_per_sample(pred, target, threshold, smooth).mean().item()


def compute_metrics(pred: torch.Tensor, target: torch.Tensor, threshold: float = 0.5) -> Dict[str, float]:
    """Compute all metrics (batch mean). Use compute_metrics_per_sample for proper Macro."""
    return {
        'dice': dice_score(pred, target, threshold),
        'iou': iou_score(pred, target, threshold),
    }
```