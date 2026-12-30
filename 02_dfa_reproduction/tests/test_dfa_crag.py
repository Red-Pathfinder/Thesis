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
