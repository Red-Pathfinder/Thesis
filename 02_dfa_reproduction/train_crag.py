"""Training entry point for Phase 2 CRAG exact DFA reproduction (Paper Table 1).

Fixes upstream lakmali240/DFA-Imbalance training issues:
  - Uses CRAGImageMaskDataset (never the buggy BCSSImageMaskDataset grayscale remapper).
  - Adds ModelCheckpoint saving best val/mDice + last.ckpt for Colab auto-resume.
  - Uses offline CSVLogger by default (WandB optional via --use-wandb).
  - Evaluates best checkpoint on BOTH val (feeds HCFA Stage 2) and test (Table 1 diff).
"""

from __future__ import annotations

import argparse
import importlib
import json
import re
import sys
from pathlib import Path

import torch
from pytorch_lightning import Trainer, seed_everything
from pytorch_lightning.callbacks import LearningRateMonitor, ModelCheckpoint
from pytorch_lightning.loggers import CSVLogger

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from datasets.crag_dataset import CRAGDataModule
from eval_crag import evaluate_model, print_comparison
from network.sam_network import PromptSAM, PromptSAMLateFusion
from network.sam_network_focal import (
    PromptSAMFocalAttention,
    PromptSAMLateFusionFocalAttention,
)
from pl_module_sam_seg import SamSegCRAG


def load_config(config_name: str):
    module_name = config_name if config_name.startswith("configs.") else f"configs.{config_name}"
    mod = importlib.import_module(module_name)
    return mod.cfg


def build_model(cfg):
    extra_encoder = None
    if cfg.model.extra_encoder is not None:
        neck = cfg.model.extra_type == "plus"
        if cfg.model.extra_encoder == "hipt":
            from network.get_network import get_hipt
            extra_encoder = get_hipt(cfg.model.extra_checkpoint, neck=neck)
        else:
            raise NotImplementedError(f"Unsupported extra_encoder: {cfg.model.extra_encoder}")

    model_map = {
        "plus": PromptSAM,
        "fusion": PromptSAMLateFusion,
        "focal": PromptSAMFocalAttention,
        "focal_fusion": PromptSAMLateFusionFocalAttention,
    }
    if cfg.model.extra_type not in model_map:
        raise NotImplementedError(f"Unsupported extra_type: {cfg.model.extra_type}")
    model_cls = model_map[cfg.model.extra_type]

    focal_kwargs = {}
    if "focal_attention" in cfg and cfg.focal_attention.enabled:
        focal_kwargs["focal_gamma"] = float(cfg.focal_attention.gamma)
        focal_kwargs["class_pixel_frequencies"] = {
            int(k): float(v) for k, v in dict(cfg.focal_attention.class_pixel_frequencies).items()
        }
        focal_kwargs["learnable_bias"] = bool(cfg.focal_attention.get("learnable_bias", True))
        focal_kwargs["delta_init_scale"] = float(cfg.focal_attention.get("delta_init_scale", 0.8))
        focal_kwargs["use_prior_in_forward"] = bool(cfg.focal_attention.get("use_prior_in_forward", False))
        focal_kwargs["warm_start"] = False

    return model_cls(
        model_type=cfg.model.type,
        checkpoint=cfg.model.checkpoint,
        prompt_dim=cfg.model.prompt_dim,
        num_classes=cfg.dataset.num_classes,
        extra_encoder=extra_encoder,
        freeze_image_encoder=cfg.model.freeze.image_encoder,
        freeze_prompt_encoder=cfg.model.freeze.prompt_encoder,
        freeze_mask_decoder=cfg.model.freeze.mask_decoder,
        mask_HW=tuple(cfg.dataset.image_hw),
        feature_input=cfg.dataset.feature_input,
        prompt_decoder=cfg.model.prompt_decoder,
        dense_prompt_decoder=cfg.model.dense_prompt_decoder,
        **focal_kwargs,
    )


def apply_hcfa_from_metrics(cfg, metrics_json: Path) -> None:
    """Compute Eq. 3 normalized difficulty proxy p_c = Dice_c / sum(Dice_c') from Stage 1 val metrics."""
    with open(metrics_json) as f:
        data = json.load(f)
    per_cls = data["per_class"]
    d_ng = float(per_cls["Non-gland"]["dice"])
    d_g = float(per_cls["Gland"]["dice"])
    denom = d_ng + d_g
    if denom <= 0:
        raise ValueError(f"Invalid Base w/ FL validation Dice values: {d_ng}, {d_g}")
    p1 = round(d_ng / denom, 6)
    p2 = round(d_g / denom, 6)
    cfg.focal_attention.class_pixel_frequencies = {0: 0.0, 1: p1, 2: p2}
    print(f"[HCFA] Loaded Stage 1 val Dice from {metrics_json}: Non-gland={d_ng:.4f}, Gland={d_g:.4f} -> p=({p1:.4f}, {p2:.4f})")


def resolve_best_checkpoint(ckpt_cb: ModelCheckpoint, ckpt_dir: Path, last_ckpt: Path) -> str:
    """Resolve the best checkpoint path even when resuming after training already ended."""
    if ckpt_cb.best_model_path and Path(ckpt_cb.best_model_path).exists():
        return ckpt_cb.best_model_path
    candidates = list(ckpt_dir.glob("best-*.ckpt"))
    if candidates:
        def _score(p: Path):
            m = re.search(r"mdice([0-9]*\.?[0-9]+)", p.stem)
            return (float(m.group(1)) if m else -1.0, p.stat().st_mtime)
        return str(max(candidates, key=_score))
    return str(last_ckpt)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train SAM-Path / DFA on CRAG.")
    parser.add_argument("--config", required=True, help="e.g. crag_dfa, crag_cffa, crag_base_fl")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dataset-root", type=Path, default=None)
    parser.add_argument("--csv-path", type=Path, default=None)
    parser.add_argument("--sam-ckpt", type=Path, default=None)
    parser.add_argument("--hipt-ckpt", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--ckpt-dir", type=Path, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--accum", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--precision", type=str, default=None)
    parser.add_argument("--scheduler", choices=["cosine", "step"], default=None)
    parser.add_argument("--delta-init-scale", type=float, default=None)
    parser.add_argument("--use-prior-in-forward", choices=["true", "false"], default=None)
    parser.add_argument("--hcfa-from-metrics", type=Path, default=None)
    parser.add_argument("--use-wandb", action="store_true")
    parser.add_argument("--wandb-project", type=str, default="DFA-CRAG-Reproduction")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke-test", action="store_true", help="Run 2-batch train/val check and exit.")
    parser.add_argument(
        "--no-progress-bar",
        action="store_true",
        help="Disable Lightning progress bar (prevents Colab/Zen browser freezes).",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.dataset_root is not None:
        cfg.dataset.dataset_root = str(args.dataset_root)
    if args.csv_path is not None:
        cfg.dataset.dataset_csv_path = str(args.csv_path)
    if args.sam_ckpt is not None:
        cfg.model.checkpoint = str(args.sam_ckpt)
    if args.hipt_ckpt is not None:
        cfg.model.extra_checkpoint = str(args.hipt_ckpt)
    if args.batch_size is not None:
        cfg.batch_size = args.batch_size
    if args.accum is not None:
        cfg.accumulate_grad_batches = args.accum
    if args.num_workers is not None:
        cfg.num_workers = args.num_workers
    if args.epochs is not None:
        cfg.opt.num_epochs = args.epochs
    if args.precision is not None:
        cfg.opt.precision = args.precision
    if args.scheduler is not None:
        cfg.opt.scheduler = args.scheduler
    if args.delta_init_scale is not None:
        cfg.focal_attention.delta_init_scale = args.delta_init_scale
    if args.use_prior_in_forward is not None:
        cfg.focal_attention.use_prior_in_forward = args.use_prior_in_forward == "true"

    if args.hcfa_from_metrics is not None:
        apply_hcfa_from_metrics(cfg, args.hcfa_from_metrics)

    run_tag = f"{cfg.method_name}_seed{args.seed}"
    out_dir = args.out_dir if args.out_dir is not None else THIS_DIR / "outputs" / run_tag
    ckpt_dir = args.ckpt_dir if args.ckpt_dir is not None else THIS_DIR / "checkpoints" / run_tag
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # Save resolved run config for full reproducibility.
    with open(out_dir / "resolved_config.json", "w") as f:
        json.dump(cfg.to_dict(), f, indent=2)

    seed_everything(args.seed, workers=True)

    dm = CRAGDataModule(
        common_cfg={
            "dataset_root": cfg.dataset.dataset_root,
            "dataset_csv_path": cfg.dataset.dataset_csv_path,
            "val_fold_id": cfg.dataset.val_fold_id,
            "data_ext": cfg.dataset.data_ext,
            "dataset_mean": cfg.dataset.dataset_mean,
            "dataset_std": cfg.dataset.dataset_std,
            "ignored_classes": cfg.dataset.ignored_classes,
        },
        image_hw=tuple(cfg.dataset.image_hw),
        batch_size=cfg.batch_size,
        num_workers=cfg.num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    sam_model = build_model(cfg)
    pl_module = SamSegCRAG(
        cfg=cfg,
        sam_model=sam_model,
        num_classes=cfg.dataset.num_classes,
        class_names={int(k): v for k, v in dict(cfg.class_names).items()},
        focal_cof=float(cfg.loss.focal_cof),
        dice_cof=float(cfg.loss.dice_cof),
        ce_cof=float(cfg.loss.ce_cof),
        iou_cof=float(cfg.loss.iou_cof),
        lr=float(cfg.opt.learning_rate),
        weight_decay=float(cfg.opt.weight_decay),
        scheduler_type=str(cfg.opt.scheduler),
        lr_steps=tuple(cfg.opt.steps),
        warmup_steps=int(cfg.opt.warmup_steps),
        delta_lr_multiplier=float(cfg.loss.get("delta_lr_multiplier", 100.0)),
        bias_l2_lambda=float(cfg.loss.get("bias_l2_lambda", 1e-4)),
        out_dir=None if args.smoke_test else str(out_dir),
    )

    if args.smoke_test:
        logger = False
        callbacks = []
        enable_checkpointing = False
    else:
        if args.use_wandb:
            from pytorch_lightning.loggers import WandbLogger
            logger = WandbLogger(project=args.wandb_project, name=run_tag, save_dir=str(out_dir), log_model=False)
        else:
            logger = CSVLogger(save_dir=str(out_dir), name="pl_logs")
        ckpt_cb = ModelCheckpoint(
            dirpath=str(ckpt_dir),
            filename="best-ep{epoch:02d}-mdice{val_mDice:.4f}",
            monitor="val_mDice",
            mode="max",
            save_top_k=1,
            save_last=True,
            auto_insert_metric_name=False,
        )
        lr_cb = LearningRateMonitor(logging_interval="epoch")
        callbacks = [ckpt_cb, lr_cb]
        enable_checkpointing = True

    trainer = Trainer(
        default_root_dir=str(out_dir),
        logger=logger,
        accelerator="gpu" if torch.cuda.is_available() else "cpu",
        devices=1,
        max_epochs=1 if args.smoke_test else int(cfg.opt.num_epochs),
        precision=str(cfg.opt.precision),
        accumulate_grad_batches=int(cfg.accumulate_grad_batches),
        callbacks=callbacks,
        enable_checkpointing=enable_checkpointing,
        enable_progress_bar=not args.no_progress_bar,
        log_every_n_steps=10,
        num_sanity_val_steps=0,
        fast_dev_run=2 if args.smoke_test else False,
    )

    resume_path = None
    last_ckpt = ckpt_dir / "last.ckpt"
    if args.resume and not args.smoke_test and last_ckpt.exists():
        resume_path = str(last_ckpt)
        print(f"[Resume] Resuming training from {resume_path}")

    trainer.fit(pl_module, datamodule=dm, ckpt_path=resume_path)

    if args.smoke_test:
        if torch.cuda.is_available():
            peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
            print(f"[Smoke Test] Passed! Peak CUDA VRAM = {peak_gb:.2f} GB")
        else:
            print("[Smoke Test] Passed on CPU!")
        return

    best_path = resolve_best_checkpoint(ckpt_cb, ckpt_dir, last_ckpt)
    print(f"\n[Eval] Loading best checkpoint: {best_path}")
    best_mod = SamSegCRAG.load_from_checkpoint(best_path, cfg=cfg, sam_model=sam_model, strict=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    val_res = evaluate_model(
        best_mod.model, dm.val_dataloader(), device,
        num_classes=cfg.dataset.num_classes,
        class_names={int(k): v for k, v in dict(cfg.class_names).items()},
        mean=cfg.dataset.dataset_mean,
        std=cfg.dataset.dataset_std,
        out_dir=out_dir,
        split="val",
        method_name=cfg.method_name,
        seed=args.seed,
        save_grid=False,
    )
    print_comparison(val_res)

    test_res = evaluate_model(
        best_mod.model, dm.test_dataloader(), device,
        num_classes=cfg.dataset.num_classes,
        class_names={int(k): v for k, v in dict(cfg.class_names).items()},
        mean=cfg.dataset.dataset_mean,
        std=cfg.dataset.dataset_std,
        out_dir=out_dir,
        split="test",
        method_name=cfg.method_name,
        seed=args.seed,
        save_grid=True,
    )
    print_comparison(test_res)


if __name__ == "__main__":
    main()
