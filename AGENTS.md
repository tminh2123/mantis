# Project Agent Guidelines (`mantis`)

These rules apply to all AI coding agents (Antigravity, Codex, Claude, etc.) working in this repository.

## 1. Python Environments
- **Default workspace venv** (`prism`, `iris`, `c2seg`, `MRSeg`, etc.):
  `/dscilab_hvch261_tuanminh/workspace/code/.venv/bin/python`
- **`DD-CMD` venv**:
  `DD-CMD/.venv_ddcmd/bin/python`
- Always verify the target subproject's environment before running scripts (system `python` may lack `torch`/`tqdm`/etc.).

## 2. GPU & Parallel Execution
- This machine has **3× NVIDIA A100-PCIE-40GB** (`0`, `1`, `2`).
- Always run `nvidia-smi` before starting training or evaluation and explicitly set `CUDA_VISIBLE_DEVICES=<id>` to pick idle GPUs or distribute parallel experiments across GPUs.

## 3. Datasets & Fair Metric Comparison
- **QaTa-COV19 v2** (`c2seg` split): `Train=5,716 | Val=1,429 | Test=2,113`
- **MosMedData+**: `Train=2,183 | Val=273 | Test=273` (small lesions, ~1.15%–1.58% mean foreground)
- **Always distinguish Macro vs. Global (Micro) metrics** when evaluating or comparing models:
  - **Macro (`dice`, `iou`)**: per-sample average across images (used by `prism`, `iris`, `c2seg`, `MRSeg`).
  - **Global / Micro (`gdice`, `giou`)**: dataset-wide pixel accumulation `2*TP / (2*TP + FP + FN)` (e.g., `torchmetrics.Dice()` with default `average='micro', mdmc_average='global'` in `DD-CMD`).
  - Never compare a Macro Dice score directly against a Global/Micro Dice score without noting or computing both.

## 4. Training & Logging Standards
- Run a quick verification (e.g., `python run.py --config configs/qata.yaml --dry-run` in `prism/`) after modifying training/model code before launching full training.
- Format all segmentation metrics in percentages (`%`) and keep `tqdm` progress bars clean (`tqdm.write` / `TqdmLoggingHandler`) so logs do not collide.
- Log training outputs to `output/logs/<dataset>_<tag>.log`; for interactive/attachable long runs, prefer `tmux` when requested.

## 5. Knowledge Graph
- Keep `graphify-out/` up to date: run `graphify update .` after modifying code files (see `.agents/rules/graphify.md`).

## 6. File Organization & Cleanliness
- **No unnecessary files**: Prefer editing existing files or running inline/one-off checks without leaving behind temporary scripts, scratch markdowns, or duplicate configs.
- **Clear, consistent folder structure**: Keep subprojects self-contained and uniform:
  - `configs/` — YAML experiment configs (`<dataset>.yaml`, `<dataset>_<variant>.yaml`)
  - `datasets/` — Data loaders & dataset transforms
  - `models/` — Model architectures & losses
  - `utils/` — Metrics & shared helpers
  - `output/logs/` — Training/eval logs (`<dataset>_<tag>.log`)
  - `output/checkpoints/` — Saved weights (`<dataset>_<tag>_best.pth`)
- **Naming & tracking**: Use consistent `<dataset>_<tag>` naming across configs, logs, and checkpoints so every run is immediately traceable. Remove or clean up obsolete temporary artifacts if created during debugging.
