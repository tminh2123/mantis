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
├── utils/surface_metrics.py  # Pooled 2D HD95 & BF1@2px evaluation protocol
├── diagrams/index.html       # Interactive HTML+SVG architecture diagrams (v3 → v13.3)
├── PRISM_ARCHITECTURE_HISTORY.md  # Full architecture & experiment history (v1 → v13.3)
├── V12_9_LIMITATIONS.md      # Diagnostic breakdown of v12.9 bottlenecks on MosMedData+
└── run.py                    # Training & --dry-run verification (224x224 & 384x384)
```

## Quick Verification
```bash
cd prism
python3 run.py --config configs/qata.yaml --dry-run
```

## Versions
- **v1**: Initial Dual-Domain PrismUNet (`ConvNeXt-Tiny` + frozen `BiomedBERT`, `Bi-Attn`, `Dynamic 2D DCT + IDCT`, `SkipGate`, `Deep Supervision`, `InfoNCE`).
- **v2**: Added dropout (`0.15`), random text token masking (`0.15`), intensity augmentation, warmup + cosine LR, and dual Macro / Global (`gDice`/`gIoU`) metrics.
- **v3**: Added `ModelEMA` (`0.995`), text-consistent flip/affine augmentation (`swap_left_right`), composite checkpoint score (`0.5*(dice+gdice)`), and flip+text TTA.
- **v4**: Added paired left/right side-query supervision (`paired_queries`), `RegionSelectionHead` after `decoder8`, spatial skip gate on `f0` at `decoder4`, coarse region loss (`region_loss_weight=0.2`), and `v4 FT` (fine-tuned from `v3` with `lr=1e-4`, `paired_full_weight` `0.5` / `0.7`).
- **v5**: Tested `v4` fine-tuning matrix (`A: off`, `B: raw`, `C: guided`) initialized from `qata_prism_v4_best.pth` (`paired_full_weight=0.5`, `lr=1e-4`); did not surpass `v4` base (`82.94%` Val Macro Dice).
- **v6 (M2 Oracle Gate)**: Tested oracle-seed `SeedSegModel` (`O1: cnn`, `O2: affinity` 8-neighbor propagation); stopped before M3 as both oracle decoders trailed `v4` on Val Macro Dice (`80.94%` / `80.25%` vs `82.94%`).
- **v7 (`RoutedPrismUNet`)**: Replaced multi-stage `Bi-Attn + DCT/IDCT + SkipGate` and `text-FiLM` with a continuous image U-decoder + single 1/4 spatial text router + 3 bottleneck-32 adapters (`Image`, `Image–Text`, `Detail`); reduced trainable params (`53.24M → 35.40M`) and inference latency (`52.36ms → 34.90ms`) but trailed `v3` on both QaTa (`-3.18` pp Test Macro Dice) and MosMed (`-1.68` pp Test Macro Dice).
- **v8 (`LoG × PRISM`)**: Fine-tuned from `v3` using averaged `1/8` (`aux8`) and `1/4` (`aux4`) region maps `G4` to modulate `f0` skip (`d4 + Conv1x1(f0)*(2*G4-1)`); improved over `v3 FT control` on MosMed Test (`+0.50` pp Macro Dice) and QaTa Val (`+0.33` pp) but tied on QaTa Test (`84.79%` vs `84.82%`) and remained at `2.70%` (`16/592`) side-swap accuracy.
- **v9 (`Logit Refiner z0 + dz`)**: Added a `961`-param `logit_refiner` head (`r1, skip224, P4, P8 → dz`) on top of `v3` fine-tuning; `dz` had near-zero effect on QaTa (`z0` bypass `84.88%` vs `v9` `84.88%`) and acted as a uniform negative shift (`mean(dz) ≈ -2.77`) on MosMed where `z0` alone (`71.68%`) beat `z0+dz` (`71.46%`).
- **v10 (`Local Visual–Text Gate`)**: Added `1,344`-param per-location agreement gate (`s[p] = w · (LN(Vp) * LN(Tp))`) inside `decoder16/8/4`; tied `v3 FT control` on both QaTa (`84.79%` vs `84.82%`) and MosMed (`70.99%` vs `71.05%`), with `gate-off` (`w=0`) matching or outperforming `gate-on`.
- **v10.x / v11.0 / v11.1**: 16-cell router ablation (`Bit8 enc_text` was the only consistent gain, `+1.36 pp` avg, `8/8` wins) and paired `P8` gate (`99.83%` Both-OK, `0%` opp leakage), though router decoders trailed U-Net by ~2 pp.
- **v12.1 – v12.4 (`Minimalist U-Net`)**: Dropped DCT/router/deep-supervision/InfoNCE for a clean bilinear U-Net + `SkipTextCrossAttention` at `14×14` & `28×28` (`36.15M` trainable); QaTa Test jumped to `91.47% gDice` (matching DD-CMD).
- **v12.5 – v12.8 (`Text→Image G14→G28`)**: Added Text→Image localization cascade (`G14→G28`) and tested local 8×8 DCT (`v12.7`). `v12.6`/`v12.8` regex span parsers were retired to preserve free-form clinical text generality.
- **v12.9 (`Pure-Token BiFusion`, balanced baseline)**: Bidirectional `V→L` (`U`) + pure-token `L→V` (`L, G`) right after `dec_d16` and `dec_d8` (`36.73M`, zero parser, `99.83%` G28 Both-OK). With clean recipe (`v12_9_full_s2`, seed 2, no paired/hflip swap, no TTA): **QaTa Test `91.71% gDice / 85.21% mDice / 13.45 px HD95`** and **MosMed Test `80.43% gDice / 73.55% mDice / 85.13% BF1 / 17.13 px HD95`**.
- **v12.10 – v12.11**: Tested multiplicative `skip112` gating (`v12.10`, lowered MosMed HD95 to `16.26 px` but hurt recall) and `GuidedBilinearUpsample2x` `56→112` (`v12.11`, minimal weight shift `mean|w−w0| ≤ 0.013`).
- **v13.0 (`Parallel 112² Stream`, `pre` vs `post`)**: Added parallel `112×112` visual stream `H0→H1→H2` exchanging `r28/r56` with `28×28` and `56×56` (`+145.6K` params). **`v13.0-C (pre)`** set the PRISM record on QaTa Test for **`gDice (91.93%)`**, **`gIoU (85.06%)`**, and **`HD95 (12.67 px)`** (beating DD-CMD `91.46% / 12.76 px`), and reached `80.53% gDice` on MosMed Test (`18.26 px HD95`).
- **v13.1 (`Overlapping 6×6 Stride-4 Stem`)**: Expanded ConvNeXt `4×4` patchify stem to `6×6` (`pad=1`, zero-init border, `+5,760` params); cut MosMed Test HD95 by `-0.98 px` paired (`16.14 px`) but dropped MosMed `gDice` (`80.06%`) and stayed flat on QaTa (`91.73%`).
- **v13.2 (`8-Neighbor Detail Filters 56²/112²`, `static` vs `caption`)**: Built on `v13.1` (`+14,480` params); improved QaTa Test (`91.83% gDice / 78.20% BF1 / 13.29 px`) and rescued small MosMed Val components (`+29/−3` in `static`), but trailed `v13.1` on MosMed Test `gDice` (`79.76%–79.93%`) and shallow caption conditioning proved effectively caption-invariant (`|ΔgDice| ≤ 0.004 pp` under caption swap on both datasets).
- **v13.3 (`5-Level DualSourceGatedFusion + Tiered Text`, `fixed / visual / full`)**: Built on `v13.1` (`+47.6K–120.8K` params) with `BottleneckTextFiLM (7²)`, `PixelTokenTextGate56`, and global text gates at `112²/224²`. **`v13.3-D (full)`** set the PRISM record on QaTa Test for **`mDice (85.68%)`**, **`mIoU (77.56%)`**, and **`BF1@2px (78.39%)`** (`91.85% gDice`, `13.24 px HD95`, `0` empty). On MosMed Val it beat `v13.1` on both `gDice` and `BF1` (triggering Round 2 `fixed`), and reached the lowest finite MosMed Test HD95 (`15.94 px`, `2` empty), but traded recall for precision (`gDice 79.51%`). Causal ablations confirmed `BottleneckTextFiLM (7²)` helps consistently on both datasets.

See [PRISM_ARCHITECTURE_HISTORY.md](./PRISM_ARCHITECTURE_HISTORY.md) for the full technical chronicle and [diagrams/index.html](./diagrams/index.html) for interactive architecture diagrams.

## Results

### QaTa-COV19 (`Val = 1,429`, `Test = 2,113`, `Val Side-Selection = 592 pairs`)
| Version / Model | Val Macro Dice / gDice (no TTA) | Test Macro Dice / IoU | Test Global gDice / gIoU | Val Small-Target Dice | Val Leakage | Val Correct Swap |
|---|---|---|---|---|---|---|
| **Prism v1** | `82.93%` / — | `84.65%` / `76.33%` *(no TTA)* | — | — | — | — |
| **Prism v2** | `82.79%` / `89.04%` | `85.09%` / `76.73%` *(no TTA)* | `91.37%` / `84.11%` *(no TTA)* | — | — | — |
| **Prism v3** | **`83.21%`** / **`89.32%`** | **`85.36%`** / **`77.24%`** *(no TTA: `85.09%`/`76.89%`)* | **`91.72%`** / **`84.70%`** *(no TTA: `91.57%`/`84.44%`)* | `34.71%` | `74.33%` | `2.70%` (`16/592`) |
| **Prism v4** (scratch) | `82.94%` / `89.11%` | `84.99%` / `76.78%` *(no TTA: `84.83%`/`76.52%`)* | `91.55%` / `84.42%` *(no TTA: `91.39%`/`84.15%`)* | **`76.29%`** | **`0.00%`** | `98.65%` (`584/592`) |
| **Prism v4 FT w05** (`0.5/0.25/0.25`) | — | `84.89%` / `76.69%` *(+TTA)* | `91.56%` / `84.43%` *(+TTA)* | `76.18%` | `0.01%` | **`98.82%`** (`585/592`) |
| **Prism v4 FT w07** (`0.7/0.15/0.15`) | — | `84.99%` / `76.80%` *(+TTA)* | `91.59%` / `84.48%` *(+TTA)* | `76.05%` | `0.03%` | `98.65%` (`584/592`) |
| **Prism v5 (`A / B / C`)** | `82.83%`–`82.88%` / `89.10%`–`89.12%` | — *(Val gate)* | — | `76.12%`–`76.38%` | `0.00%` | `98.99%` (`586/592`) |
| **Prism v6 M2 (`O1 cnn / O2 aff`, oracle)** | `80.94%` / `86.75%` · `80.25%` / `86.51%` | — *(M2 oracle gate)* | — | `44.44%` · `76.69%` | `80.68%` · `0.00%` | `79.73%` · `100.00%` |
| **Prism v7 (`RoutedPrismUNet`)** | `79.80%` / `87.70%` | `82.10%` / `73.43%` *(no TTA: `81.92%`/`73.19%`)* | `90.07%` / `81.93%` *(no TTA: `89.89%`/`81.64%`)* | — | — | — |
| **Prism v8 (`LoG × PRISM`)** | `83.24%` / `89.30%` | `85.12%` / `76.95%` *(no TTA: `84.79%`/`76.48%`)* | `91.57%` / `84.45%` *(no TTA: `91.30%`/`83.99%`)* | `51.50%` *(all side)* | — | `2.70%` (`16/592`) |
| **Prism v9 (`Logit Refiner`)** | `83.07%` / `89.31%` | `85.05%` / `76.88%` *(no TTA: `84.88%`/`76.61%`)* | `91.61%` / `84.52%` *(no TTA: `91.44%`/`84.23%`)* | `38.18%` / `51.02%` | — | `1.86%` (`11/592`) |
| **Prism v10 (`Local Text Gate`)** | `82.94%` / `89.35%` | `85.04%` / `76.84%` *(no TTA: `84.79%`/`76.47%`)* | `91.63%` / `84.56%` *(no TTA: `91.42%`/`84.19%`)* | `36.34%` / `49.95%` | — | `1.35%` (`8/592`) |
| *IRIS (`qata_fusion_h8_e4`)* | `82.49%` / `88.97%` | `84.61%` / `76.16%` *(no TTA)* | `91.11%` / `83.68%` *(no TTA)* | — | — | — |
| *DD-CMD (`qata.ckpt`)* | — | `83.71%` / `75.35%` | `90.99%` / `83.48%` | — | — | — |

### QaTa-COV19 v2 (`Test = 2,113`, `224×224`, `logit > 0`, no TTA · v12.1 → v13.3)
| Version / Model | Seed | Test gDice / gIoU | Test mDice / mIoU | Test BF1@2px | Test HD95 (px) | Empty |
|---|---:|---:|---:|---:|---:|---:|
| *DD-CMD (paper ref)*\* | — | `91.46%` / `84.26%` | — | — | `12.76` | — |
| **Prism v12.1** | 922 | `91.47%` / `84.28%` | `84.68%` / `76.29%` | — | `15.05` | `0` |
| **Prism v12.9 (`v12_9_full_s2`)** | 2 | `91.71%` / `84.69%` | `85.21%` / `76.92%` | `77.89%` | `13.45` | `0` |
| **Prism v12.10** | 2 | `91.65%` / `84.59%` | `85.14%` / `76.84%` | `77.79%` | `13.68` | `0` |
| **Prism v12.11** | 2 | `91.72%` / `84.70%` | `85.23%` / `76.95%` | `77.90%` | `13.24` | `1` |
| **Prism v13.0-C (`pre`)** | 2 | **`91.93%`** / **`85.06%`** | `85.56%` / `77.43%` | `77.80%` | **`12.67`** | `1` |
| **Prism v13.0-D (`post`)** | 2 | `91.84%` / `84.91%` | `85.43%` / `77.26%` | `77.96%` | `13.11` | `0` |
| **Prism v13.1 (`Stem 6×6`)** | 2 | `91.73%` / `84.73%` | `85.36%` / `77.11%` | `77.95%` | `13.63` | `0` |
| **Prism v13.2-B (`static`)** | 2 | `91.81%` / `84.86%` | `85.50%` / `77.31%` | `77.88%` | `13.02` | `0` |
| **Prism v13.2-C (`caption`)** | 2 | `91.83%` / `84.89%` | `85.41%` / `77.22%` | `78.20%` | `13.29` | `0` |
| **Prism v13.3-B (`fixed`)** | 2 | `91.85%` / `84.92%` | `85.62%` / `77.43%` | `78.20%` | `13.43` | `0` |
| **Prism v13.3-C (`visual`)** | 2 | `91.76%` / `84.78%` | `85.42%` / `77.23%` | `77.90%` | `13.13` | `1` |
| **Prism v13.3-D (`full`)** | 2 | `91.85%` / `84.94%` | **`85.68%`** / **`77.56%`** | **`78.39%`** | `13.24` | `0` |

### MosMedData+ (`Test = 273`)
| Version / Model | Test Macro Dice / IoU | Test Global gDice / gIoU |
|---|---|---|
| **Prism v3** (80 ep) | **`71.92%`** / **`58.47%`** *(no TTA: `71.75%`/`58.21%`)* | **`80.77%`** / **`67.74%`** *(no TTA: `80.62%`/`67.53%`)* |
| **Prism v3** (200 ep) | `71.48%` / `58.04%` *(+TTA)* | `80.29%` / `67.07%` *(+TTA)* |
| **Prism v7 (`RoutedPrismUNet`, 80 ep)** | `70.33%` / `56.59%` *(no TTA: `70.07%`/`56.30%`)* | `79.87%` / `66.49%` *(no TTA: `79.73%`/`66.28%`)* |
| **Prism v8 (`LoG × PRISM`, 80 ep)** | `71.83%` / `58.39%` *(no TTA: `71.56%`/`57.99%`)* | `80.72%` / `67.67%` *(no TTA: `80.46%`/`67.31%`)* |
| **Prism v9 (`Logit Refiner`, 80 ep)** | `72.00%` / `58.71%` *(no TTA: `71.46%`/`58.02%`)* | `80.52%` / `67.39%` *(no TTA: `80.35%`/`67.15%`)* |
| **Prism v10 (`Local Text Gate`, 80 ep)** | `71.46%` / `57.97%` *(no TTA: `70.99%`/`57.37%`)* | `80.43%` / `67.27%` *(no TTA: `80.23%`/`66.98%`)* |
| *IRIS (`mosmed_fusion_h8_e4`)* | `72.31%` / `58.74%` *(no TTA)* | `79.81%` / `66.41%` *(no TTA)* |

### MosMedData+ (`Test = 273`, `224×224`, `logit > 0`, no TTA · v12.1 → v13.3)
| Version / Model | Seed | Test gDice / gIoU | Test mDice / mIoU | Test BF1@2px | Test HD95 (px) | Empty |
|---|---:|---:|---:|---:|---:|---:|
| *DD-CMD (paper ref)*\* | — | **`81.95%`** / **`69.42%`** | — | — | **`13.94`** | — |
| **Prism v12.1** | 922 | `79.84%` / `66.44%` | `71.28%` / `57.94%` | — | — | — |
| **Prism v12.9 (`v12_9_full_s2`)** | 2 | `80.43%` / `67.26%` | **`73.55%`** / **`60.29%`** | **`85.13%`** | `17.13` | `1` |
| **Prism v12.10** | 2 | `79.91%` / `66.55%` | `72.47%` / `59.09%` | `84.60%` | `16.26` | `1` |
| **Prism v12.11** | 2 | `80.22%` / `66.97%` | `72.44%` / `59.10%` | `82.89%` | `17.00` | `1` |
| **Prism v13.0-C (`pre`)** | 2 | **`80.53%`** / **`67.40%`** | `73.28%` / `60.03%` | `84.26%` | `18.26` | `0` |
| **Prism v13.0-D (`post`)** | 2 | `80.15%` / `66.87%` | `72.48%` / `59.10%` | `83.48%` | `17.65` | `1` |
| **Prism v13.1 (`Stem 6×6`)** | 2 | `80.06%` / `66.75%` | `73.39%` / `60.20%` | `84.30%` | `16.14` | `1` |
| **Prism v13.2-B (`static`)** | 2 | `79.76%` / `66.34%` | `73.49%` / `60.27%` | `84.56%` | `16.52` | `0` |
| **Prism v13.2-C (`caption`)** | 2 | `79.93%` / `66.57%` | `72.95%` / `59.61%` | `84.44%` | `16.86` | `1` |
| **Prism v13.3-B (`fixed`)** | 2 | `79.84%` / `66.44%` | `73.18%` / `59.94%` | `84.66%` | `17.25` | `1` |
| **Prism v13.3-C (`visual`)** | 2 | `79.89%` / `66.51%` | `72.06%` / `58.82%` | `83.84%` | `16.43` | `2` |
| **Prism v13.3-D (`full`)** | 2 | `79.51%` / `65.99%` | `72.07%` / `58.77%` | `83.31%` | **`15.94`** | `2` |

*\*DD-CMD paper HD95 aggregation/empty-handling protocol is unverified against PRISM's pooled 2D P95 protocol.*
