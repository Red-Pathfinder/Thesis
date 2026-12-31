"""Clean LightningModule for Phase 2 CRAG DFA reproduction.

Preserves upstream lakmali240/DFA-Imbalance optimization mechanics:
  - SAMLoss (Dice + Focal + MSE-IoU) + lambda * ||delta_c||_2^2
  - Separate AdamW param group for delta_c (lr * delta_lr_multiplier, weight_decay=0.0)
  - Gradient norm clipping (max_norm=0.5) on delta_c before optimizer step
  - Constant LR schedule for delta_c; cosine (Paper Sec. 3.1) or step (upstream) for regular params

Fixes upstream evaluation & persistence bugs:
  - Uses exact global confusion-matrix TP/FP/FN over foreground classes 1..C-1 only
    (no phantom num_classes+1 class, never masks out Non-gland class 1).
  - Flushes history.csv and bias_history.csv to out_dir after every epoch.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Dict, List, Optional

import torch
from pytorch_lightning import LightningModule
from torch import nn

from losses import SAMLoss


class ConfusionMatrixAccumulator:
    """Exact pixel-level global TP/FP/FN accumulator for classes 1..num_classes-1."""

    def __init__(self, num_classes: int, class_names: Optional[Dict[int, str]] = None) -> None:
        self.num_classes = num_classes
        self.class_names = class_names or {i: f"Class{i}" for i in range(num_classes)}
        self.reset()

    def reset(self) -> None:
        self.tp = torch.zeros(self.num_classes, dtype=torch.float64)
        self.fp = torch.zeros(self.num_classes, dtype=torch.float64)
        self.fn = torch.zeros(self.num_classes, dtype=torch.float64)

    @torch.no_grad()
    def update(self, preds: torch.Tensor, targets: torch.Tensor) -> None:
        preds_cpu = preds.detach().cpu().view(-1)
        targets_cpu = targets.detach().cpu().view(-1)
        valid = targets_cpu > 0
        preds_cpu = preds_cpu[valid]
        targets_cpu = targets_cpu[valid]

        for cls in range(1, self.num_classes):
            p = preds_cpu == cls
            t = targets_cpu == cls
            self.tp[cls] += (p & t).sum().item()
            self.fp[cls] += (p & ~t).sum().item()
            self.fn[cls] += (~p & t).sum().item()

    def compute(self) -> Dict[str, float]:
        eps = 1e-8
        dices: List[float] = []
        ious: List[float] = []
        out: Dict[str, float] = {}

        for cls in range(1, self.num_classes):
            tp = self.tp[cls].item()
            fp = self.fp[cls].item()
            fn = self.fn[cls].item()
            dice = (2.0 * tp) / (2.0 * tp + fp + fn + eps)
            iou = tp / (tp + fp + fn + eps)
            precision = tp / (tp + fp + eps)
            recall = tp / (tp + fn + eps)
            cname = self.class_names.get(cls, f"Class{cls}")
            out[f"dice_{cname}"] = float(dice)
            out[f"iou_{cname}"] = float(iou)
            out[f"precision_{cname}"] = float(precision)
            out[f"recall_{cname}"] = float(recall)
            dices.append(dice)
            ious.append(iou)

        out["mDice"] = float(sum(dices) / max(len(dices), 1))
        out["mIoU"] = float(sum(ious) / max(len(ious), 1))
        return out


class SamSegCRAG(LightningModule):
    """LightningModule wrapping SAM-Path / DFA for CRAG exact reproduction."""

    def __init__(
        self,
        sam_model: nn.Module,
        cfg=None,
        num_classes: int = 3,
        class_names: Optional[Dict[int, str]] = None,
        focal_cof: float = 0.125,
        dice_cof: float = 0.875,
        ce_cof: float = 0.0,
        iou_cof: float = 0.0,
        lr: float = 1e-4,
        weight_decay: float = 1e-2,
        scheduler_type: str = "cosine",
        lr_steps: tuple = (1750, 1925),
        warmup_steps: int = 35,
        delta_lr_multiplier: float = 100.0,
        bias_l2_lambda: float = 1e-4,
        out_dir: Optional[str] = None,
    ) -> None:
        super().__init__()
        self.save_hyperparameters(ignore=["sam_model", "cfg"])

        self.cfg = cfg
        self.model = sam_model
        self.num_classes = num_classes
        self.class_names = class_names or {0: "Ignored", 1: "Non-gland", 2: "Gland"}
        self.loss = SAMLoss(focal_cof, dice_cof, ce_cof, iou_cof)

        self.lr = lr
        self.weight_decay = weight_decay
        self.scheduler_type = scheduler_type
        self.lr_steps = list(lr_steps)
        self.warmup_steps = warmup_steps
        self.delta_lr_multiplier = delta_lr_multiplier
        self.bias_l2_lambda = bias_l2_lambda
        self.out_dir = Path(out_dir) if out_dir is not None else None

        self.train_cm = ConfusionMatrixAccumulator(num_classes, self.class_names)
        self.val_cm = ConfusionMatrixAccumulator(num_classes, self.class_names)
        self._train_loss_sum = 0.0
        self._train_loss_n = 0
        self._val_loss_sum = 0.0
        self._val_loss_n = 0
        self._last_val_metrics: Dict[str, float] = {}
        self.history_rows: List[dict] = self._load_existing_csv("history.csv")
        self.bias_rows: List[dict] = self._load_existing_csv("bias_history.csv")

    def _get_decoder(self):
        for candidate in (
            getattr(getattr(self.model, "model", None), "mask_decoder", None),
            getattr(getattr(getattr(self.model, "module", None), "model", None), "mask_decoder", None),
            getattr(self.model, "mask_decoder", None),
        ):
            if candidate is not None and hasattr(candidate, "get_bias_decomposition"):
                return candidate
        for _, module in self.model.named_modules():
            if hasattr(module, "get_bias_decomposition"):
                return module
        return None

    def _get_bias_decomposition(self) -> Optional[dict]:
        decoder = self._get_decoder()
        return decoder.get_bias_decomposition() if decoder is not None else None

    def forward(self, images: torch.Tensor):
        pred_masks, iou_pred = self.model(images)
        return torch.stack(pred_masks, dim=0), torch.stack(iou_pred, dim=0)

    @torch.no_grad()
    def process_masks(self, gt_masks: torch.Tensor):
        gt_masks = gt_masks.clone()
        out_of_range = gt_masks >= self.num_classes
        if out_of_range.any():
            gt_masks[out_of_range] = 0
        ignored_masks = (gt_masks == 0).unsqueeze(1).long()
        return gt_masks, ignored_masks

    def predict_mask(self, pred_masks: torch.Tensor, ignored_masks: torch.Tensor) -> torch.Tensor:
        preds = torch.argmax(pred_masks[:, 1:, ...], dim=1) + 1
        return preds * (1 - ignored_masks.squeeze(1))

    def compute_bias_regularization(self) -> torch.Tensor:
        if hasattr(self.model, "get_bias_param"):
            bp = self.model.get_bias_param()
            if bp is not None:
                return self.bias_l2_lambda * torch.sum(bp ** 2)
        return torch.tensor(0.0, device=self.device)

    def training_step(self, batch, batch_idx: int):
        images, gt_masks = batch
        gt_masks, ign_masks = self.process_masks(gt_masks)
        pred_masks, iou_pred = self(images)

        losses = self.loss(pred_masks, gt_masks, iou_pred, ignored_masks=ign_masks)
        bias_l2 = self.compute_bias_regularization()
        total_loss = losses["loss"] + bias_l2

        self._train_loss_sum += float(total_loss.detach().item())
        self._train_loss_n += 1
        preds = self.predict_mask(pred_masks.detach(), ign_masks)
        self.train_cm.update(preds, gt_masks)

        self.log("train/loss", total_loss, on_step=True, on_epoch=True, prog_bar=True)
        self.log("train/dice_loss", losses["dice"], on_step=False, on_epoch=True)
        self.log("train/focal_loss", losses["focal"], on_step=False, on_epoch=True)
        self.log("train/bias_l2", bias_l2, on_step=False, on_epoch=True)
        return total_loss

    def on_before_optimizer_step(self, optimizer) -> None:
        if hasattr(self.model, "get_bias_param"):
            bp = self.model.get_bias_param()
            if bp is not None and bp.grad is not None:
                torch.nn.utils.clip_grad_norm_([bp], max_norm=0.5)

    def on_train_epoch_end(self) -> None:
        metrics = self.train_cm.compute()
        self.train_cm.reset()
        train_loss = self._train_loss_sum / max(self._train_loss_n, 1)
        self._train_loss_sum = 0.0
        self._train_loss_n = 0
        self.log("train/mDice", metrics["mDice"], on_step=False, on_epoch=True)
        self.log("train/mIoU", metrics["mIoU"], on_step=False, on_epoch=True)

        epoch = int(self.current_epoch + 1)
        # In Lightning, on_validation_epoch_end runs BEFORE on_train_epoch_end,
        # so self._last_val_metrics already holds this epoch's validation results.
        row = {
            "epoch": epoch,
            "train_loss": round(train_loss, 6),
            "train_mDice": round(metrics["mDice"], 6),
            "train_mIoU": round(metrics["mIoU"], 6),
        }
        row.update(self._last_val_metrics)
        self._upsert_row(self.history_rows, row)
        self._flush_csv("history.csv", self.history_rows)

        decomp = self._get_bias_decomposition()
        if decomp is not None:
            bias_row = {"epoch": epoch}
            tb = decomp.get("total_bias")
            dc = decomp.get("delta_c")
            lp = decomp.get("log_prior")
            for c in range(self.num_classes):
                cname = self.class_names.get(c, f"c{c}")
                if tb is not None and c < len(tb):
                    bias_row[f"b_{cname}"] = round(float(tb[c].item()), 6)
                if dc is not None and c < len(dc):
                    bias_row[f"delta_{cname}"] = round(float(dc[c].item()), 6)
                    self.log(f"DFA/delta_{cname}", float(dc[c].item()), on_epoch=True)
                if lp is not None and c < len(lp):
                    bias_row[f"log_prior_{cname}"] = round(float(lp[c].item()), 6)
            self._upsert_row(self.bias_rows, bias_row)
            self._flush_csv("bias_history.csv", self.bias_rows)

        # Compact single-line summary per epoch so Colab/Zen stays responsive with --no-progress-bar.
        max_ep = int(self.trainer.max_epochs) if self.trainer is not None and self.trainer.max_epochs else 0
        val_loss = self._last_val_metrics.get("val_loss", float("nan"))
        val_mdice = self._last_val_metrics.get("val_mDice", float("nan"))
        cls_parts = []
        for c in range(1, self.num_classes):
            cname = self.class_names.get(c, f"Class{c}")
            cdice = self._last_val_metrics.get(f"val_dice_{cname}", float("nan"))
            cls_parts.append(f"{cname}={cdice:.4f}")
        msg = (
            f"[Epoch {epoch:02d}/{max_ep:02d}] "
            f"train_loss={train_loss:.4f} train_mDice={metrics['mDice']:.4f} | "
            f"val_loss={val_loss:.4f} val_mDice={val_mdice:.4f} ({', '.join(cls_parts)})"
        )
        if decomp is not None and decomp.get("delta_c") is not None:
            dc_vals = [round(float(x), 4) for x in decomp["delta_c"].tolist()]
            msg += f" | delta_c={dc_vals}"
        print(msg, flush=True)

    def validation_step(self, batch, batch_idx: int) -> None:
        images, gt_masks = batch
        gt_masks, ign_masks = self.process_masks(gt_masks)
        pred_masks, iou_pred = self(images)
        losses = self.loss(pred_masks, gt_masks, iou_pred, ignored_masks=ign_masks)

        if not self.trainer.sanity_checking:
            self._val_loss_sum += float(losses["loss"].detach().item())
            self._val_loss_n += 1
            preds = self.predict_mask(pred_masks.detach(), ign_masks)
            self.val_cm.update(preds, gt_masks)

    def on_validation_epoch_end(self) -> None:
        if self.trainer.sanity_checking:
            self.val_cm.reset()
            self._val_loss_sum = 0.0
            self._val_loss_n = 0
            return

        metrics = self.val_cm.compute()
        self.val_cm.reset()
        val_loss = self._val_loss_sum / max(self._val_loss_n, 1)
        self._val_loss_sum = 0.0
        self._val_loss_n = 0

        self.log("val/loss", val_loss, on_epoch=True, prog_bar=True)
        self.log("val/mDice", metrics["mDice"], on_epoch=True, prog_bar=True)
        # Slash-free alias for ModelCheckpoint filenames (avoids creating nested subdirs).
        self.log("val_mDice", metrics["mDice"], on_epoch=True)
        self.log("val/mIoU", metrics["mIoU"], on_epoch=True)
        val_row = {
            "val_loss": round(val_loss, 6),
            "val_mDice": round(metrics["mDice"], 6),
            "val_mIoU": round(metrics["mIoU"], 6),
        }
        for cls in range(1, self.num_classes):
            cname = self.class_names.get(cls, f"Class{cls}")
            self.log(f"val/dice_{cname}", metrics[f"dice_{cname}"], on_epoch=True)
            self.log(f"val/iou_{cname}", metrics[f"iou_{cname}"], on_epoch=True)
            val_row[f"val_dice_{cname}"] = round(metrics[f"dice_{cname}"], 6)
            val_row[f"val_iou_{cname}"] = round(metrics[f"iou_{cname}"], 6)
        self._last_val_metrics = val_row

    def _load_existing_csv(self, filename: str) -> List[dict]:
        if self.out_dir is None:
            return []
        path = self.out_dir / filename
        if not path.exists():
            return []
        rows: List[dict] = []
        try:
            with open(path, newline="") as f:
                for raw in csv.DictReader(f):
                    parsed = {}
                    for k, v in raw.items():
                        if k == "epoch":
                            parsed[k] = int(float(v))
                        elif v != "":
                            try:
                                parsed[k] = float(v)
                            except ValueError:
                                parsed[k] = v
                    rows.append(parsed)
        except Exception:
            return []
        return rows

    @staticmethod
    def _upsert_row(rows: List[dict], new_row: dict) -> None:
        epoch = new_row.get("epoch")
        for idx, existing in enumerate(rows):
            if existing.get("epoch") == epoch:
                rows[idx] = new_row
                return
        rows.append(new_row)
        rows.sort(key=lambda r: r.get("epoch", 0))

    def _flush_csv(self, filename: str, rows: List[dict]) -> None:
        if self.out_dir is None or not rows:
            return
        self.out_dir.mkdir(parents=True, exist_ok=True)
        path = self.out_dir / filename
        fieldnames = list(dict.fromkeys(k for r in rows for k in r.keys()))
        with open(path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

    def configure_optimizers(self):
        bias_param_ids = set()
        if hasattr(self.model, "get_bias_param"):
            bp = self.model.get_bias_param()
            if bp is not None:
                bias_param_ids.add(id(bp))

        regular_params, bias_params = [], []
        for _, p in self.model.named_parameters():
            if not p.requires_grad:
                continue
            if id(p) in bias_param_ids:
                bias_params.append(p)
            else:
                regular_params.append(p)

        param_groups = [{"params": regular_params, "lr": self.lr, "name": "regular"}]
        if bias_params:
            delta_lr = self.lr * self.delta_lr_multiplier
            param_groups.append({
                "params": bias_params,
                "lr": delta_lr,
                "name": "delta_c",
                "weight_decay": 0.0,
            })

        optimizer = torch.optim.AdamW(param_groups, weight_decay=self.weight_decay)

        total_steps = 1
        if self.trainer is not None:
            try:
                total_steps = max(int(self.trainer.estimated_stepping_batches), 1)
            except Exception:
                total_steps = max(int(self.trainer.max_epochs or 60) * 35, 1)

        if self.scheduler_type == "cosine":
            def lr_lambda_regular(step: int) -> float:
                progress = min(max(step / max(total_steps, 1), 0.0), 1.0)
                return 0.5 * (1.0 + math.cos(math.pi * progress))
        elif self.scheduler_type == "step":
            ws = self.warmup_steps
            s0, s1 = self.lr_steps[0], self.lr_steps[1]
            def lr_lambda_regular(step: int) -> float:
                if step < ws:
                    return step / max(ws, 1)
                if step < s0:
                    return 1.0
                if step < s1:
                    return 0.1
                return 0.01
        else:
            raise ValueError(f"Unsupported scheduler_type: {self.scheduler_type}")

        lambdas = [lr_lambda_regular]
        if bias_params:
            lambdas.append(lambda _step: 1.0)

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambdas)
        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "interval": "step"},
        }
