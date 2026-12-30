"""Unit tests for Phase 2 CRAG exact DFA reproduction suite (CPU, no weights required)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

SUITE_DIR = Path(__file__).resolve().parents[1]
if str(SUITE_DIR) not in sys.path:
    sys.path.insert(0, str(SUITE_DIR))

from configs.crag_common import PAPER_CRAG_TARGETS
from data_prep.prepare_crag import prepare_crag, verify_crag_csv
from datasets.crag_dataset import CRAGImageMaskDataset, get_crag_augmentations
from losses import SAMLoss
from pl_module_sam_seg import ConfusionMatrixAccumulator
from segment_anything.modeling.focal_mask_decoder import FocalMaskDecoder
from segment_anything.modeling.focal_transformer import FocalTwoWayTransformer
from train_crag import apply_hcfa_from_metrics, load_config


def test_crag_cv_csv_contract():
    csv_path = SUITE_DIR / "dataset_cfg" / "CRAG_cv.csv"
    df, split_ids = verify_crag_csv(csv_path, val_fold_id=0)
    assert len(df) == 213
    assert {k: len(v) for k, v in split_ids.items()} == {"train": 138, "val": 35, "test": 40}
    assert not (set(split_ids["train"]) & set(split_ids["val"]))
    assert not (set(split_ids["train"]) & set(split_ids["test"]))
    assert not (set(split_ids["val"]) & set(split_ids["test"]))


def test_prepare_crag_mode_a_and_b(tmp_path: Path):
    csv_path = tmp_path / "mini_cv.csv"
    # Build tiny synthetic CSV matching verify_crag_csv? Bypass by checking helper directly via patch.
    import data_prep.prepare_crag as pc
    orig_counts = pc.EXPECTED_SPLIT_COUNTS
    pc.EXPECTED_SPLIT_COUNTS = {"train": 2, "val": 1, "test": 1}
    try:
        csv_path.write_text("img_id,fold\ntrain_1,1\ntrain_2,2\ntrain_3,0\ntest_1,-1\n")

        # Mode A: preprocessed img/ + mask/
        src_a = tmp_path / "src_a"
        (src_a / "img").mkdir(parents=True)
        (src_a / "mask").mkdir(parents=True)
        for name in ("train_1", "train_2", "train_3", "test_1"):
            img = np.full((16, 16, 3), 120, dtype=np.uint8)
            mask = np.zeros((16, 16), dtype=np.uint8)
            mask[:8, :] = 1
            cv2.imwrite(str(src_a / "img" / f"{name}.png"), img)
            cv2.imwrite(str(src_a / "mask" / f"{name}.png"), mask)

        out_a = tmp_path / "out_a"
        audit_a = prepare_crag(src_a, out_a, csv_path=csv_path)
        assert audit_a["mode"] == "preprocessed"
        assert audit_a["prepared_mask_unique_values"] == [0, 1]
        assert pytest.approx(audit_a["train_pixel_frequencies"]["gland"], abs=1e-4) == 0.5
        assert pytest.approx(audit_a["train_pixel_frequencies"]["non_gland"], abs=1e-4) == 0.5

        # Mode B: Warwick raw layout with instance IDs > 1
        src_b = tmp_path / "src_b"
        for sub in ("train/Images", "train/Annotation", "valid/Images", "valid/Annotation"):
            (src_b / sub).mkdir(parents=True)
        for name in ("train_1", "train_2", "train_3"):
            cv2.imwrite(str(src_b / "train/Images" / f"{name}.png"), np.full((16, 16, 3), 90, dtype=np.uint8))
            m = np.zeros((16, 16), dtype=np.uint8)
            m[:4, :] = 1
            m[4:12, :] = 7  # instance ID > 1 -> must binarize to 1
            cv2.imwrite(str(src_b / "train/Annotation" / f"{name}.png"), m)
        cv2.imwrite(str(src_b / "valid/Images" / "test_1.png"), np.full((16, 16, 3), 90, dtype=np.uint8))
        cv2.imwrite(str(src_b / "valid/Annotation" / "test_1.png"), np.zeros((16, 16), dtype=np.uint8))

        out_b = tmp_path / "out_b"
        audit_b = prepare_crag(src_b, out_b, csv_path=csv_path)
        assert audit_b["mode"] == "warwick_raw"
        assert audit_b["prepared_mask_unique_values"] == [0, 1]
        assert audit_b["masks_binarized_from_instances"] == 3
        assert pytest.approx(audit_b["train_pixel_frequencies"]["gland"], abs=1e-4) == 0.75

        # Mode B2: Warwick raw layout using test/ + Annotations/ (plural)
        src_c = tmp_path / "src_c"
        for sub in ("train/Images", "train/Annotations", "test/Images", "test/Annotations"):
            (src_c / sub).mkdir(parents=True)
        for name in ("train_1", "train_2", "train_3"):
            cv2.imwrite(str(src_c / "train/Images" / f"{name}.png"), np.full((16, 16, 3), 90, dtype=np.uint8))
            m = np.zeros((16, 16), dtype=np.uint8)
            m[:8, :] = 5  # instance ID > 1
            cv2.imwrite(str(src_c / "train/Annotations" / f"{name}.png"), m)
        cv2.imwrite(str(src_c / "test/Images" / "test_1.png"), np.full((16, 16, 3), 90, dtype=np.uint8))
        cv2.imwrite(str(src_c / "test/Annotations" / "test_1.png"), np.zeros((16, 16), dtype=np.uint8))

        out_c = tmp_path / "out_c"
        audit_c = prepare_crag(src_c, out_c, csv_path=csv_path)
        assert audit_c["mode"] == "warwick_raw"
        assert audit_c["prepared_mask_unique_values"] == [0, 1]
        assert pytest.approx(audit_c["train_pixel_frequencies"]["gland"], abs=1e-4) == 0.5
    finally:
        pc.EXPECTED_SPLIT_COUNTS = orig_counts


def test_crag_dataset_no_mask_wipe(tmp_path: Path):
    (tmp_path / "img").mkdir()
    (tmp_path / "mask").mkdir()
    csv_path = tmp_path / "cv.csv"
    csv_path.write_text("img_id,fold\ntrain_1,1\ntrain_2,0\ntest_1,-1\n")

    for name in ("train_1", "train_2", "test_1"):
        cv2.imwrite(str(tmp_path / "img" / f"{name}.png"), np.full((32, 32, 3), 150, dtype=np.uint8))
        m = np.zeros((32, 32), dtype=np.uint8)
        m[:, 16:] = 3  # raw instance ID -> binarized to 1 -> shifted to 2
        cv2.imwrite(str(tmp_path / "mask" / f"{name}.png"), m)

    aug_train, aug_eval = get_crag_augmentations((64, 64))
    ds_train = CRAGImageMaskDataset(str(tmp_path), str(csv_path), "train", val_fold_id=0, augmentation=aug_train)
    ds_test = CRAGImageMaskDataset(str(tmp_path), str(csv_path), "test", val_fold_id=0, augmentation=aug_eval)

    img, mask = ds_train[0]
    assert img.shape == (3, 64, 64)
    assert mask.shape == (64, 64)
    assert set(torch.unique(mask).tolist()).issubset({1, 2})
    assert 1 in torch.unique(mask).tolist() and 2 in torch.unique(mask).tolist()

    t_img, t_mask = ds_test[0]
    assert t_img.shape == (3, 64, 64)
    assert set(torch.unique(t_mask).tolist()) == {1, 2}


def test_focal_mask_decoder_dfa_eq6_and_cffa():
    freqs = {0: 0.0, 1: 0.460, 2: 0.540}
    tr = FocalTwoWayTransformer(depth=1, embedding_dim=64, num_heads=4, mlp_dim=128)
    dec = FocalMaskDecoder(
        transformer_dim=64,
        transformer=tr,
        num_multimask_outputs=3,
        num_classes=3,
        focal_gamma=2.0,
        class_pixel_frequencies=freqs,
        learnable_bias=True,
        delta_init_scale=0.8,
        use_prior_in_forward=False,
    )
    # Check Eq. 6 warm-start: class 0 == 0, active classes zero-mean centered.
    lp1 = 2.0 * np.log(1.0 - 0.460)
    lp2 = 2.0 * np.log(1.0 - 0.540)
    active_mean = 0.5 * (lp1 + lp2)
    expected = torch.tensor([0.0, 0.8 * (lp1 - active_mean), 0.8 * (lp2 - active_mean)], dtype=torch.float32)

    assert torch.allclose(dec.bias_param.detach(), expected, atol=1e-5)
    # use_prior_in_forward=False -> get_focal_bias() returns delta_c directly
    assert torch.allclose(dec.get_focal_bias(), dec.bias_param, atol=1e-6)
    assert torch.isclose(dec.bias_param[1] + dec.bias_param[2], torch.tensor(0.0), atol=1e-5)

    # CFFA mode: fixed b_c = gamma * log(1 - f_c), no learnable bias_param
    tr_cffa = FocalTwoWayTransformer(depth=1, embedding_dim=64, num_heads=4, mlp_dim=128)
    dec_cffa = FocalMaskDecoder(
        transformer_dim=64,
        transformer=tr_cffa,
        num_classes=3,
        focal_gamma=2.0,
        class_pixel_frequencies=freqs,
        learnable_bias=False,
    )
    assert dec_cffa.bias_param is None
    assert torch.allclose(
        dec_cffa.get_focal_bias(),
        torch.tensor([0.0, lp1, lp2], dtype=torch.float32),
        atol=1e-5,
    )


def test_focal_decoder_forward_backward_and_delta_grad():
    import copy
    tr = FocalTwoWayTransformer(depth=2, embedding_dim=64, num_heads=4, mlp_dim=128)
    dec = FocalMaskDecoder(
        transformer_dim=64,
        transformer=tr,
        num_classes=3,
        focal_gamma=2.0,
        class_pixel_frequencies={0: 0.0, 1: 0.460, 2: 0.540},
        learnable_bias=True,
        delta_init_scale=0.8,
        use_prior_in_forward=False,
    )
    dec.mask_tokens = torch.nn.Embedding(4, 64)
    dec.num_mask_tokens = 4
    dec.output_hypernetworks_mlps = torch.nn.ModuleList([
        copy.deepcopy(dec.output_hypernetworks_mlps[0]) for _ in range(4)
    ])
    dec.iou_prediction_head.layers[-1] = torch.nn.Linear(256, 4)

    img_emb = torch.randn(1, 64, 8, 8)
    img_pe = torch.randn(1, 64, 8, 8)
    sparse_pe = torch.zeros(1, 0, 64)
    dense_pe = torch.zeros(1, 64, 8, 8)

    masks, iou_pred = dec(img_emb, img_pe, sparse_pe, dense_pe, multimask_output=True)
    assert masks.shape == (1, 3, 32, 32)
    assert iou_pred.shape == (1, 3)

    gt = torch.randint(1, 3, (1, 32, 32))
    ign = torch.zeros(1, 1, 32, 32, dtype=torch.long)
    loss_fn = SAMLoss(focal_cof=0.125, dice_cof=0.875, ce_cof=0.0, iou_cof=0.0)
    loss_dict = loss_fn(masks, gt, iou_pred, ignored_masks=ign)
    total = loss_dict["loss"] + 1e-4 * (dec.bias_param ** 2).sum()
    assert torch.isfinite(total)
    total.backward()
    assert dec.bias_param.grad is not None
    assert torch.isfinite(dec.bias_param.grad).all()
    assert dec.bias_param.grad.abs().sum().item() > 0.0


def test_confusion_matrix_exact_math():
    cm = ConfusionMatrixAccumulator(num_classes=3, class_names={0: "Ignored", 1: "Non-gland", 2: "Gland"})
    # Class 0 pixels are ignored; class 1 has TP=2, FP=1, FN=0; class 2 has TP=1, FP=0, FN=1
    gt = torch.tensor([0, 0, 1, 1, 2, 2])
    pred = torch.tensor([2, 1, 1, 1, 2, 1])
    cm.update(pred, gt)
    m = cm.compute()
    assert pytest.approx(m["dice_Non-gland"], abs=1e-6) == 4.0 / 5.0
    assert pytest.approx(m["dice_Gland"], abs=1e-6) == 2.0 / 3.0
    assert pytest.approx(m["iou_Non-gland"], abs=1e-6) == 2.0 / 3.0
    assert pytest.approx(m["iou_Gland"], abs=1e-6) == 1.0 / 2.0
    assert pytest.approx(m["mDice"], abs=1e-6) == 0.5 * (4.0 / 5.0 + 2.0 / 3.0)
    assert pytest.approx(m["mIoU"], abs=1e-6) == 0.5 * (2.0 / 3.0 + 1.0 / 2.0)


@pytest.mark.parametrize("cfg_name", list(PAPER_CRAG_TARGETS.keys()))
def test_all_five_crag_configs_load(cfg_name: str, tmp_path: Path):
    cfg = load_config(cfg_name)
    assert cfg.method_name == cfg_name
    assert cfg.dataset.num_classes == 3
    assert cfg.dataset.ignored_classes is None
    assert cfg.dataset.ignored_classes_metric is None
    assert tuple(cfg.dataset.image_hw) == (1536, 1536)
    assert cfg.batch_size == 4
    assert cfg.opt.num_epochs == 60
    assert cfg.opt.scheduler == "cosine"

    if cfg_name == "crag_dfa":
        assert cfg.focal_attention.learnable_bias is True
        assert cfg.focal_attention.delta_init_scale == 0.8
        assert cfg.focal_attention.use_prior_in_forward is False
        assert cfg.loss.delta_lr_multiplier == 100.0
        assert cfg.loss.bias_l2_lambda == 1e-4

    if cfg_name == "crag_hcfa":
        dummy_val = tmp_path / "val_metrics.json"
        dummy_val.write_text(json.dumps({
            "per_class": {"Non-gland": {"dice": 0.80}, "Gland": {"dice": 0.84}}
        }))
        apply_hcfa_from_metrics(cfg, dummy_val)
        p1 = cfg.focal_attention.class_pixel_frequencies[1]
        p2 = cfg.focal_attention.class_pixel_frequencies[2]
        assert pytest.approx(p1 + p2, abs=1e-5) == 1.0
        assert pytest.approx(p1, abs=1e-4) == 0.80 / 1.64


def test_multiepoch_checkpoint_reload_resume_eval_and_compare(tmp_path: Path):
    import csv
    from pytorch_lightning import Trainer
    from pytorch_lightning.callbacks import ModelCheckpoint
    from torch.utils.data import DataLoader, TensorDataset
    from compare_crag_runs import summarize
    from eval_crag import evaluate_model
    from pl_module_sam_seg import SamSegCRAG

    class _DummyDecoder(torch.nn.Module):
        def __init__(self, bp: torch.nn.Parameter):
            super().__init__()
            self.bp = bp

        def get_bias_decomposition(self):
            return {
                "log_prior": torch.tensor([0.0, -1.23, -1.55]),
                "delta_c": self.bp.detach().cpu(),
                "total_bias": self.bp.detach().cpu(),
            }

    class _DummySAM(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = torch.nn.Conv2d(3, 3, kernel_size=1)
            self.bias_param = torch.nn.Parameter(torch.tensor([0.0, 0.128, -0.128]))
            self.model = torch.nn.Module()
            self.model.mask_decoder = _DummyDecoder(self.bias_param)

        def get_bias_param(self):
            return self.bias_param

        def forward(self, x):
            out = self.conv(x)
            b = x.shape[0]
            return [out[i] for i in range(b)], [torch.zeros(3, 1, device=x.device) for _ in range(b)]

    cfg = load_config("crag_dfa")
    out_dir = tmp_path / "outputs" / "crag_dfa_seed42"
    ckpt_dir = tmp_path / "checkpoints" / "crag_dfa_seed42"
    out_dir.mkdir(parents=True)
    ckpt_dir.mkdir(parents=True)

    ds = TensorDataset(torch.randn(4, 3, 32, 32), torch.randint(1, 3, (4, 32, 32)))
    dl = DataLoader(ds, batch_size=2)

    ckpt_cb = ModelCheckpoint(
        dirpath=str(ckpt_dir),
        filename="best-ep{epoch:02d}-mdice{val_mDice:.4f}",
        monitor="val_mDice",
        mode="max",
        save_top_k=1,
        save_last=True,
        auto_insert_metric_name=False,
    )
    mod1 = SamSegCRAG(sam_model=_DummySAM(), cfg=cfg, num_classes=3, out_dir=str(out_dir))
    tr1 = Trainer(
        max_epochs=2,
        accelerator="cpu",
        logger=False,
        callbacks=[ckpt_cb],
        num_sanity_val_steps=0,
        enable_progress_bar=False,
    )
    tr1.fit(mod1, dl, dl)

    best_path = Path(ckpt_cb.best_model_path)
    last_path = ckpt_dir / "last.ckpt"
    assert best_path.exists()
    assert best_path.parent == ckpt_dir, f"Expected flat checkpoint in {ckpt_dir}, got {best_path}"
    assert last_path.exists()

    with open(out_dir / "history.csv") as f:
        rows_2ep = list(csv.DictReader(f))
    assert len(rows_2ep) == 2
    assert {"epoch", "train_loss", "train_mDice", "val_loss", "val_mDice"}.issubset(rows_2ep[0].keys())
    with open(out_dir / "bias_history.csv") as f:
        bias_2ep = list(csv.DictReader(f))
    assert len(bias_2ep) == 2

    # Verify load_from_checkpoint succeeds under PyTorch >= 2.6 weights_only=True default.
    reloaded = SamSegCRAG.load_from_checkpoint(str(best_path), cfg=cfg, sam_model=_DummySAM(), strict=False)
    assert reloaded is not None

    # Verify --resume continues cleanly to epoch 3 and preserves epochs 1-3 in CSVs.
    ckpt_cb2 = ModelCheckpoint(
        dirpath=str(ckpt_dir),
        filename="best-ep{epoch:02d}-mdice{val_mDice:.4f}",
        monitor="val_mDice",
        mode="max",
        save_top_k=1,
        save_last=True,
        auto_insert_metric_name=False,
    )
    mod2 = SamSegCRAG(sam_model=_DummySAM(), cfg=cfg, num_classes=3, out_dir=str(out_dir))
    tr2 = Trainer(
        max_epochs=3,
        accelerator="cpu",
        logger=False,
        callbacks=[ckpt_cb2],
        num_sanity_val_steps=0,
        enable_progress_bar=False,
    )
    tr2.fit(mod2, dl, dl, ckpt_path=str(last_path))

    with open(out_dir / "history.csv") as f:
        rows_3ep = list(csv.DictReader(f))
    assert [int(r["epoch"]) for r in rows_3ep] == [1, 2, 3]
    with open(out_dir / "bias_history.csv") as f:
        bias_3ep = list(csv.DictReader(f))
    assert [int(r["epoch"]) for r in bias_3ep] == [1, 2, 3]

    # Verify evaluate_model and compare_crag_runs end-to-end.
    res = evaluate_model(
        reloaded.model, dl, torch.device("cpu"),
        num_classes=3, class_names={0: "Ignored", 1: "Non-gland", 2: "Gland"},
        out_dir=out_dir, split="test", method_name="crag_dfa", seed=42, save_grid=True, max_grid_samples=2,
    )
    assert (out_dir / "test_metrics.json").exists()
    assert (out_dir / "test_predictions.png").exists()
    assert (out_dir / "bias_trajectory.png").exists()
    assert "paper_target" in res

    summarize(tmp_path / "outputs")
    assert (tmp_path / "outputs" / "crag_reproduction_summary.csv").exists()


def test_late_fusion_model_instantiation():
    from network.get_network import get_hipt
    from network.sam_network import PromptSAMLateFusion

    hipt = get_hipt(pretrained="", neck=False)
    model = PromptSAMLateFusion(
        model_type="vit_b",
        checkpoint=None,
        prompt_dim=256,
        num_classes=3,
        extra_encoder=hipt,
        mask_HW=(1536, 1536),
    )
    total = sum(p.numel() for p in model.parameters())
    assert total > 100_000_000

