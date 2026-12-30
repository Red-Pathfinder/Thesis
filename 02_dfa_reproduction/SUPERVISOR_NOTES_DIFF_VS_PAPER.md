# Supervisory Notes: Our CRAG Reproduction Codebase vs. DFA Paper & Official Repo

**Prepared for:** Dr. Partha Pratim Sarangi & Dr. Deepak Ranjan Nayak (NIT Patna)  
**Target Paper:** *Learning Class Difficulty via Dynamic Focal Attention for Histopathology Segmentation* (MICCAI 2026, `manuscript/chapters/6050_paper.pdf`)  
**Official Upstream Repo:** [`lakmali240/DFA-Imbalance`](https://github.com/lakmali240/DFA-Imbalance) (commit `392f7e5`)  
**Our Reproduction Suite:** `02_dfa_reproduction/` (commits `a079fcf`, `9a77bb7`, `f8cc7d5`)

---

## 1. What Is 100% Identical to the Paper & Official Repo

- **Model, Attention & Loss Source Code:** All 12 core vendored files (`focal_transformer.py`, `focal_mask_decoder.py`, `sam_network.py`, `sam_network_focal.py`, `get_network.py`, `losses.py`, `dataset_cfg/CRAG_cv.csv`, and remaining `segment_anything/` & `network/` modules) are **byte-for-byte identical** to upstream commit `392f7e5`.
- **Only 2 Compatibility Lines Touched in Vendored Code:** Added a PyTorch ≥ 2.6 `weights_only=False` fallback to `torch.load(...)` inside `segment_anything/build_sam.py` and `network/hipt/hipt_prompt.py` so the official pretrained `.pth` checkpoints load without unpickling errors.
- **Exact Paper Sec. 3.1 Hyperparameters (CRAG):**
  - Architecture: Frozen `SAM ViT-B` (`sam_vit_b_01ec64.pth`, 375 MB) + frozen `HIPT ViT-256` (`vit256_small_dino.pth`, 704 MB) + trainable late-fusion neck (`1152→256`) + `FocalMaskDecoder`.
  - Resolution & Split: `1536 × 1536`, official `CRAG_cv.csv` split (`train = 138`, `val = 35`, `test = 40`, zero overlap).
  - Training: `60` epochs, effective batch size `4` (`4 × 1` on A100; `2 × 2` on L4/T4), `AdamW` (`η = 1e-4`, `wd = 1e-2`), `cosine` LR schedule for regular params.
  - DFA & Loss: `γ = 2.0`, `β = 0.8`, `use_prior_in_forward = False` ($b_c = \delta_c$), `η_b = 1e-2` (`100×` multiplier, `wd = 0`, constant LR, grad clip `0.5`), `λ = 1e-4`, `α = 0.125` (focal), `0.875` (Dice), `μ = 0.0` (MSE-IoU), `f_c = (0.460, 0.540)`, 3 random seeds (`42`, `123`, `2026`).
- **Pre-Verified Execution:** Real `1536 × 1536` forward/backward pass confirmed on SAM ViT-B + HIPT + DFA (`+3` scalar $\delta_c$ parameters; `0` BatchNorm / `0` Dropout layers in frozen encoders).

---

## 2. Engineering Fixes Added Over Upstream Repo (Zero Change to DFA Math)

| Area | Upstream Repo (`392f7e5`) Issue | Our Fix | Impact on Paper Math |
| :--- | :--- | :--- | :--- |
| **Dataset Loader** | `main_save_best.py` hardcoded `BCSSImageMaskDataset`, which remaps BDSA grayscale values `{191:0, 31:1, 63:2, 95:3, 127:4, 0:5}` and **wipes CRAG/BCSS integer masks to `0`**. | Clean `CRAGImageMaskDataset` (`0=Ignored, 1=Non-gland, 2=Gland`) with defensive binarization of raw instance IDs. | None (fixes silent bug). |
| **Evaluation Metrics** | `get_metrics` passed `num_classes + 1` (phantom empty class), and `CRAG_DFA.py` set `ignored_classes_metric = 1` (masking out `Non-gland`). | Exact global pixel confusion matrix over `{1: Non-gland, 2: Gland}` only, strictly separating `val` and `test`. | None (matches Table 1 reporting). |
| **Checkpointing & Resume** | `main_save_best.py` had no `ModelCheckpoint`, pickled `cfg` (`box.Box`), and risked PyTorch 2.6 resume crashes. | Added `ModelCheckpoint(monitor="val_mDice")` (slash-free flat filenames), `last.ckpt` auto-resume, `resolve_best_checkpoint`, and `save_hyperparameters(ignore=["sam_model", "cfg"])`. | None. |
| **Logging & CSV Order** | Required W&B (`log_model=True`). Epoch CSV broke when Lightning ran `on_validation_epoch_end` before `on_train_epoch_end`. | Offline `CSVLogger` (W&B optional via `--use-wandb`), fixed hook order, and epoch-keyed preload/upsert for `history.csv` and `bias_history.csv`. | None. |
| **Library Compatibility** | Conda-frozen `requirements.txt` with local Linux paths; unconditional `jpeg4py` import; Albumentations 1.x signature only. | Clean `requirements.txt` (prevents `segment-anything` shadowing), optional `jpeg4py` guard, and Albumentations 1.x/2.x auto-detection. | None. |
| **Data Prep & Smoke Test** | No layout validator or smoke-test isolation. | `prepare_crag.py` handles SAM-Path (`img/`+`mask/`) and Warwick CRAG (`train/` + `valid/` or `test/`, `Annotation/` or `Annotations/`), verifies `138/35/40` split + empirical $f_c$. `--smoke-test` writes nothing to real `OUT_DIR`/`CKPT_DIR`. | None. |

---

## 3. Paper Sec. 3.1 vs. Upstream `configs/CRAG_DFA.py` Conflicts

Where the published paper and the repo's config file disagreed, our defaults follow **Paper Sec. 3.1** (and provide CLI flags to test the repo preset if needed):

| Hyperparameter | Paper (Sec. 3.1) — **Our Default** | Upstream `configs/CRAG_DFA.py` | CLI Override Flag |
| :--- | :---: | :---: | :--- |
| **Batch size** | `4` (single A100) | `12 × 2 = 24` / GPU (4 GPUs) | `--batch-size` / `--accum` |
| **LR scheduler** | `cosine` annealing | Step decay (`warmup → 1.0 → 0.1 → 0.01`) | `--scheduler step` |
| **Warm-start $\beta$ (`delta_init_scale`)** | `0.8` | `0.1` | `--delta-init-scale 0.1` |
| **Forward formula (`use_prior_in_forward`)** | `False` ($b_c = \delta_c$) | Omitted → silently defaults to `True` | `--use-prior-in-forward true` |
| **CRAG pixel frequencies $f_c$** | `Non-gland: 0.460, Gland: 0.540` (Fig. 2) | `1: 0.460, 2: 0.390` | Audited live by `prepare_crag.py` |
| **Other 4 baselines** | `Base w/o FL`, `Base w/ FL`, `CFFA`, `HCFA` | Only `*_DFA.py` committed | All 5 configs included |

---

## 4. Subtle Upstream Decoder Findings (Preserved for First-Pass Reproduction)

We deliberately **did not modify** these behaviors yet so our first run faithfully tests whether the published code reproduces Table 1; we can ablate them afterward:

1. **Query-side vs. Key-side Bias in `FocalAttention`:** `softmax(attn, dim=-1)` cancels the `token → image` query-side bias (`[1, 1, N_q, 1]`). Only `image → token` key-side bias (`[1, 1, 1, N_k]`) affects the attention output, which matches Eq. (1)'s class-wise softmax at each spatial location, and gradients still flow to all 3 $\delta_c$ scalars.
2. **Off-by-One Token Index Alignment:** `output_tokens` is `[iou_token, mask_token_0, ..., mask_token_C]` and `FocalMaskDecoder.forward` slices `masks[:, 1:, :, :]` (dropping `mask_token_0`). However, `FocalAttention` places `focal_bias[0:C]` on indices `1 : 1 + C`, shifting the bias index by 1 relative to the kept mask tokens.
3. **Fresh Decoder Initialization:** `_build_focal_decoder` instantiates a fresh `FocalMaskDecoder` without copying pretrained SAM mask-decoder weights.
4. **Dec 15 Meeting Check — Dimension Reduction Module `R`:** Verified in `network/sam_network_focal.py` (`PromptSAMLateFusionFocalAttention`) that `self.fusion_neck` (`Conv2d(768+384 → 256, 1×1) → LayerNorm2d → Conv2d(256 → 256, 3×3) → LayerNorm2d`) sits **directly after** SAM + HIPT concatenation before entering the decoder.
5. **Minor Harmless Warning in `losses.py:47`:** `iou_pred[:, 1:]` (`[B, 2]`) vs. `iou_true[:, 1:]` (`[B, 2, 1]`) triggers a PyTorch broadcasting `UserWarning`. Zero effect on CRAG because `iou_cof = 0.0` (worth noting before running BCSS where `iou_cof = 0.0625`).
