# Prism

**Prism** is a modular, dynamic-resolution **Dual-Domain Cross-Modal U-Shape** architecture for clinical text-guided 2D medical image segmentation, extending DD-CMD with 6 architectural upgrades.

## Key Upgrades over DD-CMD
1. **Masked Text Handling (`attention_mask`):** Replaces linear token interpolation and unmasked pooling with `key_padding_mask` in Cross-Attention and `masked_mean_pool` everywhere so `[PAD]` tokens never dilute clinical keywords.
2. **Bidirectional `V ↔ L` Cross-Attention (`BidirectionalTextGuidedAttention`):** Adds a zero-initialized reverse `L ← V` cross-attention branch so each decoder stage passes progressively visually-grounded text features (`txt_16 → txt_8 → txt_4`) to the next stage while keeping `BiomedBERT` frozen.
3. **Dynamic 3-Band 2D DCT + Direct Spectral Filtering / 2D IDCT (`DynamicFrequencyTextModulation`):** Partitions the orthonormal 2D DCT-II spectrum into radial `Low / Mid / High` bands, routes band weights `[w_L, w_M, w_H]` dynamically from the clinical text, applies a **direct spectral filter + 2D IDCT residual** (`D_Hᵀ · (freq ⊙ M_spec) · D_W`), and modulates channels via FiLM (`×(1+γ) + β`).
4. **Text-Guided Skip Gating (`TextGuidedSkipGate`):** Filters ConvNeXt encoder skip channels (`skip * (0.5 + σ(MLP(txt)))`) before concatenation to suppress text-irrelevant background features.
5. **Multi-Scale Deep Supervision + Bottleneck Vision–Language Alignment (`PrismLoss`):** Supervises intermediate decoder stages (`14×14`, `28×28`, `56×56`, weights `[1.0, 0.4, 0.2, 0.1]`) and aligns bottleneck vision/text embeddings via symmetric `InfoNCEAlignmentLoss` (`align_weight=0.1`, training-only).
6. **Dynamic Spatial Resolution:** Caches orthonormal DCT matrices and radial band masks dynamically per `(H, W)`, supporting `224×224`, `384×384`, `512×512`, etc. without hardcoded spatial sizes.

## Repository Structure
```text
prism/
├── configs/qata.yaml         # Hyperparameters, Deep Supervision & Alignment weights
├── datasets/dataset.py       # 2D medical image + mask dataset
├── models/
│   ├── encoders.py           # ConvNeXt-Tiny + Shallow 112/224 skips + Frozen BiomedBERT
│   ├── decoder.py            # BidirectionalTextGuidedAttention, DynamicFrequencyTextModulation, TextGuidedSkipGate
│   ├── unet.py               # PrismUNet, HighResRefinementBlock, LightweightTextModulation
│   └── losses.py             # DiceBCELoss, InfoNCEAlignmentLoss, PrismLoss
├── utils/metrics.py          # Dice & IoU metrics
├── prism-interactive.html    # Interactive 4-tab atomic architecture diagram (Export SVG / Draw.io)
└── run.py                    # Training & --dry-run verification (224x224 & 384x384)
```

## Quick Verification
```bash
cd prism
python3 run.py --config configs/qata.yaml --dry-run
```
