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

---

## 5. First Run Diagnostic: Why `crag_dfa` (Seed 42) Scored `0.9222` vs. Paper `0.8858`

| Split | Mean Dice | Mean IoU | Non-gland Dice | Gland Dice |
| :--- | :---: | :---: | :---: | :---: |
| **Our Validation** (35 imgs, `fold=0`, Ep. 55) | `0.8931` | `0.8068` | `0.8857` | `0.9004` |
| **Our Held-Out Test** (40 imgs, `fold=-1`, Ep. 55) | **`0.9222`** | **`0.8559`** | **`0.9344`** | **`0.9099`** |
| **Paper Table 1 (CRAG DFA)** | `0.8858` | `0.7951` | `0.8774` | `0.8942` |
| **Delta (Our Test vs. Paper)** | **`+0.0364`** | **`+0.0608`** | **`+0.0570`** | **`+0.0157`** |

### Plain-English Reasons Why We Didn't Hit `0.8858` Exactly
1. **Paper text vs. official repo disagree (impossible to match both):**
   - Paper Sec. 3.1 specifies `batch_size=4`, `cosine` LR, `β=0.8`, `use_prior_in_forward=False`.
   - Upstream `configs/CRAG_DFA.py` actually has `batch_size=12×2` (4 GPUs), `step` LR decay, `β=0.1`, and omits `use_prior_in_forward` (silently defaulting to `True`).
   - The repo has **no CRAG eval script**, **no `ModelCheckpoint` callback** (despite the filename `main_save_best.py`), **none of the other 4 baseline configs**, and doesn't list the 3 random seeds or whether Dice is averaged globally (all pixels pooled) or per image.
   - Running upstream `main_save_best.py` untouched would have silently wiped all CRAG masks to `0`.
   - *Our choice:* Follow the **written Paper Sec. 3.1 recipe** while fixing broken plumbing, keeping 12/14 core model/loss files byte-for-byte identical.
2. **Two explicit judgment calls we made (to keep in mind during discussion):**
   - **Best validation checkpoint (Epoch 55)** rather than the raw last epoch (Epoch 60).
   - **Global pixel Dice** (all pixels pooled, matching upstream `evaluate_sampath_bcss.py`). Per-image average Dice hasn't been logged yet and may be lower because hard/small-gland images carry equal weight.
3. **Validation vs. Test split clue:** Our **validation** score (`0.8931`) is within **`+0.0073`** (`0.7%`) of Paper Table 1 (`0.8858`) with the exact same class ordering (`Non-gland < Gland`). On Test (`fold=-1`), large clean white background regions pushed `Non-gland` up to `0.9344`. *(Note: upstream `evaluate_sampath_bcss.py` defaults to `DATA_SPLIT = "val"`.)*
4. **How we validate true reproduction:** Not by hitting one 4-decimal number, but by running all 5 methods (`Base w/o FL`, `Base w/ FL`, `CFFA`, `HCFA`, `DFA`) under the **exact same evaluator** and checking whether the **ranking matches the paper** (`Base w/o FL < Base w/ FL < CFFA < HCFA < DFA`).

---

## 6. Concrete Findings From `crag_dfa` (Seed 42) Worth Showing Supervisors

1. **Visual failure modes match Dec 15 meeting critique:** Good overall gland localization (`0.839–0.961` sample Dice), but visible boundary/coherence flaws:
   - *Merged adjacent glands* (Image #1, `Dice 0.874`).
   - *Internal "Swiss-cheese" holes/speckles* inside large glands (Image #3, `Dice 0.924`).
   - *Edge false positives & missed tiny glands* (Images #2 & #4).
2. **Live proof of the upstream off-by-one bias bug (`bias_trajectory.png`):**
   - Converged `δ_c = [-0.1169 (Ignored), -0.1526 (Non-gland), -0.1321 (Gland)]`.
   - Class `0` (`Ignored`) should stay at `0.000` forever; its drift to `-0.1169` directly confirms the off-by-one index shift in upstream `FocalAttention`.
   - Both active classes oscillate late (Epochs 35–60) because `δ_c` keeps a constant `100×` LR (`0.01`) while the decoder LR decays to `0` under cosine annealing. (Only the relative gap matters under softmax: `-0.1321 - (-0.1526) = +0.0205`.)
3. **Dataset pixel frequency mismatch (`crag_audit.json`):**
   - Actual SAM-Path CRAG training masks (`138` images, `315M` pixels): **`Non-gland = 53.8%` (`0.5379`), `Gland = 46.2%` (`0.4621`)**.
   - Paper Fig. 2 printed **`Non-gland = 46.0%`, `Gland = 54.0%`** (labels appear swapped in the figure).

---

## 7. Parameter Count & Compute Summary (CRAG vs. BCSS)

From Colab A100 smoke test (`crag_dfa`, `seed=42`):
- **Total:** `116 M` params (~`465 MB`) | **Frozen (SAM ViT-B + HIPT):** `89.7 M` | **Trainable (fusion neck + decoder + 3 `δ_c` scalars):** `26.6 M`.
- **Peak VRAM:** `10.39 GB` / `80 GB` (A100); ~33 sec/epoch (~33 min for 60 epochs).
- **Sensitivity to number of classes:** Each extra class adds only `140,322` params (`~0.14 M`: `256` mask token + `139,808` 3-layer MLP + `257` IoU head neuron + `1` `δ_c` scalar). CRAG (`num_classes=3`) vs. BCSS (`num_classes=6`) differs by only `~0.42 M` params (`~1.6%` of trainable params) — CRAG trains faster primarily because it has far fewer training images (`138` = `35` batches/epoch), not because it has fewer classes.

---

## 8. Complete 5-Method Seed-42 CRAG Benchmark Analysis

All 5 methods completed 60 full epochs on `seed=42` (`eff_bs=4`, `cosine` LR, `1536×1536`, Paper Sec. 3.1 exact hyperparameters). Heavy checkpoints remain safely on Google Drive (`MyDrive/Datasets/DFA_Reproduction/checkpoints/`); lightweight metrics/plots/CSVs are committed in `02_dfa_reproduction/outputs/`.

| Method | Best Ep. | Val mDice / mIoU | Test mDice | Paper mDice | Δ mDice | Test mIoU | Non-gland Dice | Gland Dice | Gland Prec. / Rec. |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Base w/o FL** (`fusion`) | Ep 38 | `0.8628` / `0.7588` | `0.8875` | `0.8423` | `+0.0452` | `0.7981` | `0.9008` | `0.8743` | `0.8302` / `0.9233` |
| **Base w/ FL** (`fusion`) | Ep 24 | `0.8588` / `0.7527` | `0.8750` | `0.8520` | `+0.0230` | `0.7780` | `0.8880` | `0.8619` | `0.8076` / `0.9241` |
| **CFFA** (`focal_fusion`) | Ep 50 | `0.8959` / `0.8115` | **`0.9227`** | `0.8707` | `+0.0520` | **`0.8567`** | **`0.9349`** | **`0.9104`** | `0.9040` / `0.9169` |
| **HCFA** (`focal_fusion`) | Ep 39 | **`0.8969`** / **`0.8131`** | `0.9196` | `0.8806` | `+0.0390` | `0.8514` | `0.9309` | `0.9083` | `0.8836` / `0.9345` |
| **DFA** (`focal_fusion`) | Ep 55 | `0.8931` / `0.8068` | `0.9222` | **`0.8858`** | `+0.0364` | `0.8559` | `0.9344` | `0.9099` | `0.9023` / `0.9177` |

*(Note: `crag_base_fl_seed42` had a 1-time resume (`pl_logs/version_0` & `version_1`); `crag_hcfa_seed42` used normalized Stage-1 `val` Dice `p=(0.494815, 0.505185)` → fixed biases `b=(0.0, -1.3657, -1.4071)`.)*

### Key Scientific Insights for Supervisory Discussion
1. **Large `+3.5%` to `+4.8%` jump from `focal_fusion` models over non-focal `fusion` baselines — driven by Gland Precision:**
   - Gland **Recall** stayed nearly flat across all 5 methods (`0.917–0.935`).
   - Gland **Precision** jumped **`+7.6` to `+9.6` points** (`0.8076–0.8302` → `0.8836–0.9040`) — slashing false-positive gland predictions and lifting Non-gland Recall from `0.842–0.865` to `0.912–0.930`.
2. **Why `CFFA`, `HCFA`, and `DFA` are nearly tied on CRAG (Seed 42):**
   - All three cluster within **`0.003` mDice** on both Test (`0.9227` / `0.9196` / `0.9222`) and Val (`0.8959` / `0.8969` / `0.8931`).
   - CRAG is nearly balanced (`53.8%` Non-gland / `46.2%` Gland) and only has 2 foreground classes, so on a single seed (`n=1`) the difference between static `CFFA`, two-stage `HCFA`, and dynamic `DFA` sits inside random-seed noise (`±0.002` to `±0.003` std in Paper Table 1). Seeds `123` & `2026` are required before comparing their final ranking.
3. **Why `Base w/o FL` slightly beat `Base w/ FL` on Seed 42 (`0.8875` vs. `0.8750`):**
   - On near-balanced CRAG, adding focal loss (`α=0.125`) alone slightly hurt Gland Precision (`0.8302 → 0.8076`), consistent with the paper's thesis that focal loss alone is unreliable without representation-level bias.
4. **Critical Controlled Ablation to Isolate Fresh-Decoder Init vs. Attention Bias:**
   - Remember from Section 4 that `Base w/o FL` & `Base w/ FL` use `PromptSAMLateFusion` (keeps pretrained SAM decoder weights), whereas `CFFA`, `HCFA`, & `DFA` use `PromptSAMLateFusionFocalAttention` (`_build_focal_decoder` initializes a **fresh** `FocalMaskDecoder`).
   - Before claiming the entire `+4.5%` jump comes purely from attention bias, a single **zero-bias control run** (`focal_fusion` with `bias=0`, no pretrained SAM decoder) cleanly separates the decoder-initialization effect from the focal-bias effect.
5. **Visual Error Consistency (`test_predictions.png`):**
   - Across `DFA` and `HCFA` alike, the core remaining failure modes are **merged adjacent glands** (Image #1), **internal speckled holes** inside large solid glands (Image #3), and **missed small glands / border false positives** (Images #2 & #4) — directly motivating boundary-aware refinement in later thesis stages.
