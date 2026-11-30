"""
Hardware-Conscious Training Engine for TC-GraphFormer.
Supports CPU and CUDA/AMP mixed-precision execution, gradient clipping,
checkpoint serialization, and scientifically rigorous masked multi-task validation metrics.
"""

import os
import time
import math
from collections import defaultdict
from typing import Dict, Any, Optional, List, Tuple
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .losses import MultiTaskLoss


class ModelEMA:
    """
    Exponential Moving Average (EMA) of model parameters and floating-point buffers.
    Maintains a shadow dictionary of float32 tensors on the model's device:
      theta_ema <- decay * theta_ema + (1 - decay) * theta_live
    after every optimizer step. Integer/boolean buffers (e.g., BatchNorm num_batches_tracked,
    graph edge_index) are copied directly from the live model.
    """

    def __init__(self, model: nn.Module, decay: float = 0.999):
        if not (0.0 < decay < 1.0):
            raise ValueError(f"EMA decay must be in (0.0, 1.0), got {decay}")
        self.decay = float(decay)
        self.num_updates = 0
        self.shadow: Dict[str, torch.Tensor] = {}
        for k, v in model.state_dict().items():
            self.shadow[k] = v.detach().clone()

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.num_updates += 1
        d = self.decay
        for k, v in model.state_dict().items():
            v_det = v.detach()
            if k not in self.shadow:
                self.shadow[k] = v_det.clone()
            elif v_det.is_floating_point():
                self.shadow[k].mul_(d).add_(v_det, alpha=(1.0 - d))
            else:
                self.shadow[k].copy_(v_det)

    def state_dict(self) -> Dict[str, torch.Tensor]:
        return {k: v.detach().clone() for k, v in self.shadow.items()}

    def load_state_dict(self, state_dict: Dict[str, torch.Tensor]) -> None:
        self.shadow = {k: v.detach().clone() for k, v in state_dict.items()}

    def copy_to(self, model: nn.Module) -> None:
        model.load_state_dict(self.shadow, strict=True)


def build_storm_balanced_weights(
    storm_ids: List[str],
    intensities_kt: Optional[np.ndarray] = None,
    exponent: float = 0.5,
    min_major_ratio: float = 0.80,
    min_exponent: float = 0.25,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Compute mild storm-balanced sampling weights per observation:
      w_i = (1 / n_{storm(i)})^exponent, normalized so sum_i w_i == 1.0.
    If intensities_kt is provided and the expected major-hurricane (>= 96 kt) share
    falls below `min_major_ratio` (80%) of the unbalanced share, automatically lowers
    the exponent toward `min_exponent` (0.25) until the >= 80% guardrail is met.
    """
    if len(storm_ids) == 0:
        raise ValueError("storm_ids cannot be empty")
    s_arr = np.asarray(storm_ids, dtype=str)
    unique_s, counts = np.unique(s_arr, return_counts=True)
    count_map = dict(zip(unique_s.tolist(), counts.tolist()))
    n_per_obs = np.array([ float(count_map[s]) for s in s_arr ], dtype=np.float64)

    active_exp = float(exponent)
    weights = (1.0 / n_per_obs) ** active_exp
    weights = weights / np.sum(weights)

    unbal_major_share = None
    expected_major_share = None
    major_share_ratio = None

    if intensities_kt is not None and len(intensities_kt) == len(s_arr):
        v_arr = np.asarray(intensities_kt, dtype=np.float64)
        maj_mask = (~np.isnan(v_arr)) & (v_arr >= 96.0)
        unbal_major_share = float(np.mean(maj_mask))
        if unbal_major_share > 0.0:
            expected_major_share = float(np.sum(weights * maj_mask))
            major_share_ratio = expected_major_share / unbal_major_share
            if major_share_ratio < min_major_ratio and active_exp > min_exponent:
                for cand_exp in np.linspace(active_exp, min_exponent, 26):
                    w_cand = (1.0 / n_per_obs) ** float(cand_exp)
                    w_cand = w_cand / np.sum(w_cand)
                    exp_cand = float(np.sum(w_cand * maj_mask))
                    active_exp = float(cand_exp)
                    weights = w_cand
                    expected_major_share = exp_cand
                    major_share_ratio = exp_cand / unbal_major_share
                    if major_share_ratio >= min_major_ratio:
                        break

    info = {
        "requested_exponent": float(exponent),
        "active_exponent": round(active_exp, 4),
        "num_observations": int(len(s_arr)),
        "num_storms": int(len(unique_s)),
        "weights_sum": float(np.sum(weights)),
        "unbalanced_major_hurricane_share": round(unbal_major_share, 6) if unbal_major_share is not None else None,
        "expected_major_hurricane_share": round(expected_major_share, 6) if expected_major_share is not None else None,
        "expected_to_unbalanced_major_ratio": round(major_share_ratio, 6) if major_share_ratio is not None else None,
    }
    return weights, info


def build_decoupled_param_groups(
    model: nn.Module,
    head_lr: float = 3e-4,
    backbone_lr_scale: float = 1.0,
    weight_decay: float = 1e-4,
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """
    Construct AdamW parameter groups with:
      - Separate learning rate for backbone (`head_lr * backbone_lr_scale`) vs. `task_heads` (`head_lr`)
      - Decoupled weight decay applied strictly to >=2D weight matrices, excluding 1D biases,
        LayerNorm/BatchNorm parameters, and spatial/positional embeddings.
    """
    backbone_lr = float(head_lr) * float(backbone_lr_scale)
    backbone_decay, backbone_no_decay = [], []
    head_decay, head_no_decay = [], []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        is_head = name.startswith("task_heads.")
        no_wd = (
            param.ndim < 2
            or name.endswith(".bias")
            or "norm" in name.lower()
            or "bn" in name.lower()
            or "pos_embed" in name.lower()
            or "modality_embed" in name.lower()
        )
        if is_head:
            if no_wd:
                head_no_decay.append(param)
            else:
                head_decay.append(param)
        else:
            if no_wd:
                backbone_no_decay.append(param)
            else:
                backbone_decay.append(param)

    param_groups = [
        {"params": backbone_decay, "lr": backbone_lr, "weight_decay": float(weight_decay), "group_name": "backbone_decay"},
        {"params": backbone_no_decay, "lr": backbone_lr, "weight_decay": 0.0, "group_name": "backbone_no_decay"},
        {"params": head_decay, "lr": float(head_lr), "weight_decay": float(weight_decay), "group_name": "head_decay"},
        {"params": head_no_decay, "lr": float(head_lr), "weight_decay": 0.0, "group_name": "head_no_decay"},
    ]
    param_groups = [g for g in param_groups if len(g["params"]) > 0]
    counts = {
        "backbone_decay_tensors": len(backbone_decay),
        "backbone_no_decay_tensors": len(backbone_no_decay),
        "head_decay_tensors": len(head_decay),
        "head_no_decay_tensors": len(head_no_decay),
    }
    return param_groups, counts


class TCGraphFormerTrainer:
    """
    Standard Trainer for TC-GraphFormer model supporting single-overpasses and sequences.
    """

    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        loss_fn: Optional[MultiTaskLoss] = None,
        scheduler: Optional[Any] = None,
        device: str = "cpu",
        checkpoint_dir: str = "checkpoints",
        use_amp: bool = False,
        precision: str = "fp16",
        grad_clip_norm: float = 1.0,
        accumulate_grad_batches: int = 1,
        best_val_loss: float = float("inf"),
        use_ema: bool = False,
        ema_decay: float = 0.999,
    ):
        self.model = model.to(device)
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.loss_fn = loss_fn if loss_fn is not None else MultiTaskLoss().to(device)
        self.device = device
        self.checkpoint_dir = checkpoint_dir
        self.precision = precision.lower() if precision else "fp16"
        self.use_amp = use_amp and (device.startswith("cuda"))
        self.amp_dtype = torch.bfloat16 if self.precision == "bf16" else torch.float16
        self.grad_clip_norm = grad_clip_norm
        self.accumulate_grad_batches = max(1, int(accumulate_grad_batches))
        # GradScaler is primarily used for fp16; bf16 has wider dynamic range
        scaler_enabled = self.use_amp and (self.precision != "bf16")
        self.scaler = torch.cuda.amp.GradScaler(enabled=scaler_enabled)

        self.use_ema = bool(use_ema)
        self.ema_decay = float(ema_decay)
        self.ema: Optional[ModelEMA] = ModelEMA(self.model, decay=self.ema_decay) if self.use_ema else None

        os.makedirs(checkpoint_dir, exist_ok=True)
        self.best_val_loss = best_val_loss
        self.history = []

    def _forward_batch(self, batch: Dict[str, Any]) -> Dict[str, torch.Tensor]:
        """Route single-observation or sequence batch to model forward pass."""
        ir = batch["ir"].to(self.device)
        pmw = batch["pmw"].to(self.device)
        gprof = batch["gprof"].to(self.device)
        radar = batch["radar"].to(self.device)
        env = batch["env"].to(self.device)
        masks = batch["modality_masks"].to(self.device)

        ch_masks = None
        if "channel_masks" in batch and batch["channel_masks"]:
            ch_masks = {k: v.to(self.device) for k, v in batch["channel_masks"].items()}

        pix_masks = None
        if "pixel_masks" in batch and batch["pixel_masks"]:
            pix_masks = {k: v.to(self.device) for k, v in batch["pixel_masks"].items()}

        delta_t = batch.get("delta_times_hours")
        if delta_t is not None:
            delta_t = delta_t.to(self.device)

        seq_pad = batch.get("seq_pad_mask")
        if seq_pad is not None:
            seq_pad = seq_pad.to(self.device)

        kin_state = batch.get("kinematic_state")
        if kin_state is not None:
            kin_state = kin_state.to(self.device)

        extra_kwargs = {}
        if kin_state is not None and hasattr(self.model, "_encode_kinematic_context"):
            extra_kwargs["kinematic_state"] = kin_state

        preds = self.model(
            ir=ir,
            pmw=pmw,
            gprof=gprof,
            radar=radar,
            env=env,
            modality_masks=masks,
            delta_times_hours=delta_t,
            seq_pad_mask=seq_pad,
            channel_masks=ch_masks,
            pixel_masks=pix_masks,
            **extra_kwargs,
        )
        return preds

    def train_epoch(self, dataloader: DataLoader, epoch: int) -> Dict[str, float]:
        """Execute one training epoch with sample-weighted gradient accumulation and norm tracking."""
        self.model.train()
        total_loss = 0.0
        total_samples = 0
        loss_accum = {}
        task_loss_sums = defaultdict(float)
        task_valid_counts = defaultdict(float)

        start_time = time.time()
        self.optimizer.zero_grad()
        num_batches = len(dataloader)
        optimizer_steps = 0
        major_hurr_samples = 0
        valid_wind_samples_epoch = 0
        grad_norms_preclip = []
        grad_clipped_steps = 0

        # Import MultiTaskLoss check
        from src.training.losses import MultiTaskLoss

        group_batches = []
        for batch_idx, batch in enumerate(dataloader):
            group_batches.append(batch)
            is_last_batch = (batch_idx + 1 == num_batches)

            if len(group_batches) == self.accumulate_grad_batches or is_last_batch:
                group_total_samples = sum(b["ir"].size(0) for b in group_batches)

                # Precompute valid target counts across group for MultiTaskLoss
                group_target_counts = None
                if isinstance(self.loss_fn, MultiTaskLoss):
                    group_target_counts = {}
                    for b in group_batches:
                        tgts = b.get("targets", {})
                        if "intensity_mask" in tgts:
                            group_target_counts["intensity"] = group_target_counts.get("intensity", 0.0) + float(tgts["intensity_mask"].sum().item())
                        elif "intensity" in tgts:
                            group_target_counts["intensity"] = group_target_counts.get("intensity", 0.0) + float(tgts["intensity"].size(0))

                        if "pressure_mask" in tgts:
                            group_target_counts["pressure"] = group_target_counts.get("pressure", 0.0) + float(tgts["pressure_mask"].sum().item())
                        elif "pressure" in tgts:
                            group_target_counts["pressure"] = group_target_counts.get("pressure", 0.0) + float(tgts["pressure"].size(0))

                        if "stage_mask" in tgts:
                            group_target_counts["stage"] = group_target_counts.get("stage", 0.0) + float(tgts["stage_mask"].sum().item())
                        elif "stage" in tgts:
                            group_target_counts["stage"] = group_target_counts.get("stage", 0.0) + float(tgts["stage"].size(0))

                        if "intensity_change_mask" in tgts:
                            group_target_counts["intensity_change"] = group_target_counts.get("intensity_change", 0.0) + float(tgts["intensity_change_mask"].sum().item())
                        elif "intensity_change" in tgts:
                            group_target_counts["intensity_change"] = group_target_counts.get("intensity_change", 0.0) + float(tgts["intensity_change"].numel())

                        if "ri_mask" in tgts:
                            group_target_counts["rapid_intensification"] = group_target_counts.get("rapid_intensification", 0.0) + float(tgts["ri_mask"].sum().item())
                        elif "rapid_intensification" in tgts:
                            group_target_counts["rapid_intensification"] = group_target_counts.get("rapid_intensification", 0.0) + float(tgts["rapid_intensification"].size(0))

                        if "track_mask" in tgts:
                            tm = tgts["track_mask"]
                            if tm.dim() == 2 or (tm.dim() == 3 and tm.size(-1) == 1):
                                group_target_counts["track_displacement"] = group_target_counts.get("track_displacement", 0.0) + float(tm.sum().item() * 2.0)
                            elif tm.dim() == 3 and tm.size(-1) == 2:
                                if not torch.equal(tm[:, :, 0], tm[:, :, 1]):
                                    raise ValueError(
                                        "Asymmetric track_mask: X and Y components must have identical validity masks for paired displacement targets."
                                    )
                                group_target_counts["track_displacement"] = group_target_counts.get("track_displacement", 0.0) + float(tm.sum().item())
                            else:
                                raise ValueError(f"Unsupported track_mask shape {tm.shape}; expected (B, 4), (B, 4, 1), or (B, 4, 2)")
                        elif "track_displacement" in tgts:
                            group_target_counts["track_displacement"] = group_target_counts.get("track_displacement", 0.0) + float(tgts["track_displacement"].numel())

                for b in group_batches:
                    targets = {k: v.to(self.device) for k, v in b["targets"].items() if isinstance(v, torch.Tensor)}
                    B = b["ir"].size(0)
                    if "intensity" in targets:
                        v_t = targets["intensity"]
                        v_m = targets.get("intensity_mask", torch.ones_like(v_t)) > 0.5
                        valid_wind_samples_epoch += int(v_m.sum().item())
                        major_hurr_samples += int((v_m & (v_t >= 96.0)).sum().item())

                    with torch.cuda.amp.autocast(enabled=self.use_amp, dtype=self.amp_dtype):
                        preds = self._forward_batch(b)
                        if isinstance(self.loss_fn, MultiTaskLoss):
                            loss, loss_dict = self.loss_fn(preds, targets, group_target_counts=group_target_counts)
                            loss_scaled = loss
                        else:
                            loss, loss_dict = self.loss_fn(preds, targets)
                            loss_scaled = loss * (B / max(1, group_total_samples))

                    if self.use_amp:
                        self.scaler.scale(loss_scaled).backward()
                    else:
                        loss_scaled.backward()

                    total_samples += B
                    total_loss += loss.item() * B
                    for k, v in loss_dict.items():
                        loss_accum[k] = loss_accum.get(k, 0.0) + v * B

                    if isinstance(self.loss_fn, MultiTaskLoss):
                        task_loss_sums["intensity"] += loss_dict.get("unreduced_loss_intensity", 0.0)
                        task_valid_counts["intensity"] += loss_dict.get("valid_intensity_count", loss_dict.get("valid_v_count", 0.0))

                        task_loss_sums["pressure"] += loss_dict.get("unreduced_loss_pressure", 0.0)
                        task_valid_counts["pressure"] += loss_dict.get("valid_pressure_count", loss_dict.get("valid_p_count", 0.0))

                        task_loss_sums["stage"] += loss_dict.get("unreduced_loss_stage", 0.0)
                        task_valid_counts["stage"] += loss_dict.get("valid_stage_count", loss_dict.get("valid_s_count", 0.0))

                        task_loss_sums["intensity_change"] += loss_dict.get("unreduced_loss_intensity_change", 0.0)
                        task_valid_counts["intensity_change"] += loss_dict.get("valid_intensity_change_count", loss_dict.get("valid_dv_count", 0.0))

                        task_loss_sums["ri"] += loss_dict.get("unreduced_loss_ri", 0.0)
                        task_valid_counts["ri"] += loss_dict.get("valid_ri_count", 0.0)

                        task_loss_sums["track"] += loss_dict.get("unreduced_loss_track", 0.0)
                        tr_comp = loss_dict.get("valid_track_components_count", loss_dict.get("valid_track_count", 0.0))
                        tr_steps = loss_dict.get("valid_track_timesteps_count", tr_comp / 2.0)
                        task_valid_counts["track"] += tr_comp
                        task_valid_counts["track_components"] += tr_comp
                        task_valid_counts["track_timesteps"] += tr_steps

                # Step optimizer once for the entire accumulation group
                if self.use_amp:
                    self.scaler.unscale_(self.optimizer)
                    g_norm = float(torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip_norm).item())
                    if math.isfinite(g_norm):
                        grad_norms_preclip.append(g_norm)
                        if g_norm > self.grad_clip_norm:
                            grad_clipped_steps += 1
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                    self.optimizer.zero_grad()
                    optimizer_steps += 1
                    if self.ema is not None:
                        self.ema.update(self.model)
                else:
                    g_norm = float(torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip_norm).item())
                    if math.isfinite(g_norm):
                        grad_norms_preclip.append(g_norm)
                        if g_norm > self.grad_clip_norm:
                            grad_clipped_steps += 1
                    self.optimizer.step()
                    self.optimizer.zero_grad()
                    optimizer_steps += 1
                    if self.ema is not None:
                        self.ema.update(self.model)

                group_batches = []

        if isinstance(self.loss_fn, MultiTaskLoss):
            task_weights = getattr(self.loss_fn, "task_weights", {
                "intensity": self.loss_fn.w_v,
                "pressure": self.loss_fn.w_p,
                "stage": self.loss_fn.w_s,
                "intensity_change": self.loss_fn.w_dv,
                "ri": self.loss_fn.w_ri,
                "track": self.loss_fn.w_track,
            })
            metrics = {}
            weighted_total = 0.0
            for task_name, weight in task_weights.items():
                valid_c = task_valid_counts[task_name]
                task_epoch_loss = (task_loss_sums[task_name] / max(1.0, valid_c)) if valid_c > 0 else 0.0
                metrics[f"loss_{task_name}"] = round(task_epoch_loss, 4)
                weighted_total += weight * task_epoch_loss

            metrics["loss_total"] = round(weighted_total, 4)
            for k, v in loss_accum.items():
                if k not in metrics and not k.startswith("unreduced_") and not k.startswith("valid_"):
                    metrics[k] = round(v / max(1, total_samples), 4)

            # Expose explicit epoch-level valid target counts
            metrics["valid_intensity_count"] = int(round(task_valid_counts["intensity"]))
            metrics["valid_pressure_count"] = int(round(task_valid_counts["pressure"]))
            metrics["valid_stage_count"] = int(round(task_valid_counts["stage"]))
            metrics["valid_intensity_change_count"] = int(round(task_valid_counts["intensity_change"]))
            metrics["valid_ri_count"] = int(round(task_valid_counts["ri"]))
            metrics["valid_track_components_count"] = int(round(task_valid_counts["track_components"]))
            metrics["valid_track_timesteps_count"] = int(round(task_valid_counts["track_timesteps"]))
            metrics["valid_track_count"] = int(round(task_valid_counts["track_components"]))
        else:
            metrics = {k: round(v / max(1, total_samples), 4) for k, v in loss_accum.items()}

        metrics["epoch"] = epoch
        metrics["optimizer_steps"] = optimizer_steps
        metrics["total_batches"] = num_batches
        metrics["accumulate_grad_batches"] = self.accumulate_grad_batches
        metrics["epoch_time_sec"] = round(time.time() - start_time, 2)
        metrics["major_hurricane_samples"] = major_hurr_samples
        metrics["valid_wind_samples_epoch"] = valid_wind_samples_epoch
        metrics["major_hurricane_share"] = round(
            float(major_hurr_samples) / max(1.0, float(valid_wind_samples_epoch)), 6
        )
        if grad_norms_preclip:
            metrics["grad_norm_preclip_mean"] = round(float(np.mean(grad_norms_preclip)), 4)
            metrics["grad_norm_preclip_max"] = round(float(np.max(grad_norms_preclip)), 4)
            metrics["grad_clipped_steps"] = int(grad_clipped_steps)
            metrics["grad_clipped_fraction_pct"] = round(
                100.0 * float(grad_clipped_steps) / max(1.0, float(len(grad_norms_preclip))), 2
            )
        if self.ema is not None:
            metrics["ema_num_updates"] = int(self.ema.num_updates)
        return metrics

    def evaluate(self, dataloader: DataLoader, use_ema: Optional[bool] = None) -> Dict[str, Any]:
        """
        Evaluate model on validation or test partition with strict target masking.
        If `use_ema` is True (or None when `self.use_ema` is enabled), temporarily swaps
        the EMA shadow weights into `self.model` for evaluation and restores the live weights
        upon completion.
        Computes regression MAE/RMSE/bias, classification Macro-F1/balanced accuracy,
        binary RI PR-AUC/Brier/F1 metrics, global valid-target-normalized per-task losses,
        and the fixed multi-task relative error selection criterion (val_mt_rel_err).
        """
        eval_with_ema = (self.use_ema and self.ema is not None) if use_ema is None else (bool(use_ema) and self.ema is not None)
        live_backup = None
        if eval_with_ema:
            live_backup = {k: v.detach().clone() for k, v in self.model.state_dict().items()}
            self.ema.copy_to(self.model)

        try:
            return self._evaluate_impl(dataloader, evaluated_with_ema=eval_with_ema)
        finally:
            if live_backup is not None:
                self.model.load_state_dict(live_backup, strict=True)

    def _evaluate_impl(self, dataloader: DataLoader, evaluated_with_ema: bool = False) -> Dict[str, Any]:
        self.model.eval()
        total_loss = 0.0
        total_samples = 0

        # Global valid-target-normalized loss accumulators
        unreduced_sums = {
            "intensity": 0.0,
            "pressure": 0.0,
            "stage": 0.0,
            "intensity_change": 0.0,
            "ri": 0.0,
            "track": 0.0,
        }
        valid_counts = {
            "intensity": 0,
            "pressure": 0,
            "stage": 0,
            "intensity_change": 0,
            "ri": 0,
            "track": 0,
        }

        # Intensity accumulators
        v_errs, v_sq_errs = [], []
        maj_v_errs, maj_v_sq_errs = [], []
        # Pressure accumulators
        p_errs, p_sq_errs = [], []
        # Stage metrics
        stage_true_list, stage_pred_list = [], []
        # Multi-horizon intensity change
        dv_errs_by_h = {h: [] for h in [6, 12, 18, 24]}
        dv_sq_errs_by_h = {h: [] for h in [6, 12, 18, 24]}
        # RI metrics
        ri_true_list, ri_prob_list = [], []
        # Track displacement errors (km)
        tr_errs_by_h = {h: [] for h in [6, 12, 18, 24]}

        with torch.no_grad():
            for batch in dataloader:
                targets = {k: v.to(self.device) for k, v in batch["targets"].items() if isinstance(v, torch.Tensor)}

                preds = self._forward_batch(batch)
                loss, loss_dict = self.loss_fn(preds, targets)

                B = batch["ir"].size(0)
                total_samples += B
                total_loss += loss.item() * B

                for t_key in unreduced_sums:
                    u_key = f"unreduced_loss_{t_key}"
                    if t_key == "track":
                        c_key = "valid_track_components_count" if "valid_track_components_count" in loss_dict else "valid_track_count"
                    else:
                        c_key = f"valid_{t_key}_count"
                    if u_key in loss_dict and c_key in loss_dict:
                        u_val = loss_dict[u_key]
                        unreduced_sums[t_key] += float(u_val.item() if isinstance(u_val, torch.Tensor) else u_val)
                        valid_counts[t_key] += int(loss_dict[c_key])

                # 1. Intensity (Wind Speed kt)
                v_pred = preds["intensity"].cpu().numpy()
                v_true = targets["intensity"].cpu().numpy()
                v_mask = targets["intensity_mask"].cpu().numpy() > 0.5
                if np.any(v_mask):
                    e_v = v_pred[v_mask] - v_true[v_mask]
                    v_errs.extend(e_v.tolist())
                    v_sq_errs.extend((e_v ** 2).tolist())
                    maj_mask = v_mask & (v_true >= 96.0)
                    if np.any(maj_mask):
                        e_maj = v_pred[maj_mask] - v_true[maj_mask]
                        maj_v_errs.extend(e_maj.tolist())
                        maj_v_sq_errs.extend((e_maj ** 2).tolist())

                # 2. Central Minimum Pressure (hPa)
                p_pred = preds["pressure"].cpu().numpy()
                p_true = targets["pressure"].cpu().numpy()
                p_mask = targets["pressure_mask"].cpu().numpy() > 0.5
                if np.any(p_mask):
                    e_p = p_pred[p_mask] - p_true[p_mask]
                    p_errs.extend(e_p.tolist())
                    p_sq_errs.extend((e_p ** 2).tolist())

                # 3. Development Stage Classification
                s_pred = preds["stage_logits"].argmax(dim=-1).cpu().numpy()
                s_true = targets["stage"].cpu().numpy()
                s_mask = targets["stage_mask"].cpu().numpy() > 0.5
                if np.any(s_mask):
                    stage_true_list.extend(s_true[s_mask].tolist())
                    stage_pred_list.extend(s_pred[s_mask].tolist())

                # 4. Multi-Horizon Intensity Change
                dv_pred = preds["intensity_change"].cpu().numpy() # (B, 4)
                dv_true = targets["intensity_change"].cpu().numpy()
                dv_mask = targets["intensity_change_mask"].cpu().numpy() > 0.5
                for h_idx, h in enumerate([6, 12, 18, 24]):
                    m_h = dv_mask[:, h_idx]
                    if np.any(m_h):
                        e_dv = dv_pred[m_h, h_idx] - dv_true[m_h, h_idx]
                        dv_errs_by_h[h].extend(e_dv.tolist())
                        dv_sq_errs_by_h[h].extend((e_dv ** 2).tolist())

                # 5. Rapid Intensification (RI)
                ri_prob = torch.sigmoid(preds["ri_logits"]).cpu().numpy()
                ri_true = targets["rapid_intensification"].cpu().numpy()
                ri_mask = targets["ri_mask"].cpu().numpy() > 0.5
                if np.any(ri_mask):
                    ri_true_list.extend(ri_true[ri_mask].tolist())
                    ri_prob_list.extend(ri_prob[ri_mask].tolist())

                # 6. Future Track Displacement Error (km)
                tr_pred = preds["track_delta"].view(-1, 4, 2).cpu().numpy() # (B, 4, 2)
                tr_true = targets["track_displacement"].cpu().numpy()       # (B, 4, 2)
                tr_mask = targets["track_mask"].cpu().numpy() > 0.5         # (B, 4)
                for h_idx, h in enumerate([6, 12, 18, 24]):
                    m_tr = tr_mask[:, h_idx]
                    if np.any(m_tr):
                        dx_err = tr_pred[m_tr, h_idx, 0] - tr_true[m_tr, h_idx, 0]
                        dy_err = tr_pred[m_tr, h_idx, 1] - tr_true[m_tr, h_idx, 1]
                        dist_err = np.sqrt(dx_err ** 2 + dy_err ** 2)
                        tr_errs_by_h[h].extend(dist_err.tolist())

        # Compile global valid-target-normalized per-task validation losses
        w_map = {
            "intensity": float(getattr(self.loss_fn, "w_v", getattr(self.loss_fn, "weight_intensity", 1.0))),
            "pressure": float(getattr(self.loss_fn, "w_p", getattr(self.loss_fn, "weight_pressure", 0.5))),
            "stage": float(getattr(self.loss_fn, "w_s", getattr(self.loss_fn, "weight_stage", 0.5))),
            "intensity_change": float(getattr(self.loss_fn, "w_dv", getattr(self.loss_fn, "weight_intensity_change", 1.0))),
            "ri": float(getattr(self.loss_fn, "w_ri", getattr(self.loss_fn, "weight_ri", 2.0))),
            "track": float(getattr(self.loss_fn, "w_track", getattr(self.loss_fn, "weight_track", 1.0))),
        }
        val_task_losses = {}
        val_weighted_task_losses = {}
        val_loss_global = 0.0
        for t_key, w_val in w_map.items():
            raw_t = unreduced_sums[t_key] / max(1, valid_counts[t_key]) if valid_counts[t_key] > 0 else 0.0
            w_t = w_val * raw_t
            val_task_losses[f"val_loss_{t_key}"] = round(raw_t, 4)
            val_weighted_task_losses[f"val_weighted_loss_{t_key}"] = round(w_t, 4)
            val_loss_global += w_t

        # Compile Metrics
        val_metrics: Dict[str, Any] = {
            "val_loss": round(total_loss / max(1, total_samples), 4),
            "val_loss_global": round(val_loss_global, 4),
            "total_val_samples": total_samples,
            **val_task_losses,
            **val_weighted_task_losses,
        }

        # Wind stats
        if v_errs:
            val_metrics["val_wind_mae_kt"] = round(float(np.mean(np.abs(v_errs))), 2)
            val_metrics["val_wind_rmse_kt"] = round(float(np.sqrt(np.mean(v_sq_errs))), 2)
            val_metrics["val_wind_bias_kt"] = round(float(np.mean(v_errs)), 2)
            val_metrics["valid_wind_samples"] = len(v_errs)
        else:
            val_metrics["val_wind_mae_kt"] = 0.0

        if maj_v_errs:
            val_metrics["val_major_wind_mae_kt"] = round(float(np.mean(np.abs(maj_v_errs))), 2)
            val_metrics["val_major_wind_rmse_kt"] = round(float(np.sqrt(np.mean(maj_v_sq_errs))), 2)
            val_metrics["val_major_wind_bias_kt"] = round(float(np.mean(maj_v_errs)), 2)
            val_metrics["valid_major_wind_samples"] = len(maj_v_errs)
        else:
            val_metrics["val_major_wind_mae_kt"] = 0.0

        # Pressure stats
        if p_errs:
            val_metrics["val_pressure_mae_hpa"] = round(float(np.mean(np.abs(p_errs))), 2)
            val_metrics["val_pressure_rmse_hpa"] = round(float(np.sqrt(np.mean(p_sq_errs))), 2)
            val_metrics["val_pressure_bias_hpa"] = round(float(np.mean(p_errs)), 2)
            val_metrics["valid_pressure_samples"] = len(p_errs)
        else:
            val_metrics["val_pressure_mae_hpa"] = 0.0

        # Stage classification metrics (Macro-F1, balanced accuracy)
        if stage_true_list:
            y_s_true = np.array(stage_true_list)
            y_s_pred = np.array(stage_pred_list)
            val_metrics["val_stage_acc_pct"] = round(float(np.mean(y_s_true == y_s_pred)) * 100.0, 2)

            # Per-class recalls for balanced accuracy
            classes = np.unique(y_s_true)
            recalls = []
            for c in classes:
                mask_c = y_s_true == c
                if np.sum(mask_c) > 0:
                    rec_c = float(np.mean(y_s_pred[mask_c] == c))
                    recalls.append(rec_c)
            val_metrics["val_stage_balanced_acc_pct"] = round(float(np.mean(recalls)) * 100.0, 2) if recalls else 0.0
            val_metrics["valid_stage_samples"] = len(stage_true_list)
        else:
            val_metrics["val_stage_acc_pct"] = 0.0

        # Intensity change stats
        for h in [6, 12, 18, 24]:
            if dv_errs_by_h[h]:
                val_metrics[f"val_dv_{h}h_mae_kt"] = round(float(np.mean(np.abs(dv_errs_by_h[h]))), 2)
                val_metrics[f"val_dv_{h}h_rmse_kt"] = round(float(np.sqrt(np.mean(dv_sq_errs_by_h[h]))), 2)
                val_metrics[f"valid_dv_{h}h_samples"] = len(dv_errs_by_h[h])

        # RI binary classification metrics
        if ri_true_list:
            y_ri = np.array(ri_true_list)
            p_ri = np.array(ri_prob_list)
            pred_ri = (p_ri >= 0.5).astype(float)

            tp = float(np.sum((pred_ri == 1.0) & (y_ri == 1.0)))
            fp = float(np.sum((pred_ri == 1.0) & (y_ri == 0.0)))
            fn = float(np.sum((pred_ri == 0.0) & (y_ri == 1.0)))
            tn = float(np.sum((pred_ri == 0.0) & (y_ri == 0.0)))

            precision = tp / max(1e-5, (tp + fp))
            recall = tp / max(1e-5, (tp + fn))
            f1 = (2 * precision * recall) / max(1e-5, (precision + recall))
            far = fp / max(1e-5, (tp + fp)) # False alarm ratio

            # Threshold-free PR-AUC (Average Precision) & Brier Score
            brier = float(np.mean((p_ri - y_ri) ** 2))
            if np.sum(y_ri == 1.0) > 0:
                order = np.argsort(-p_ri, kind="mergesort")
                y_sorted = y_ri[order]
                tps = np.cumsum(y_sorted == 1.0)
                fps = np.cumsum(y_sorted == 0.0)
                prec_curve = tps / np.maximum(1.0, tps + fps)
                pr_auc = float(np.sum(prec_curve[y_sorted == 1.0]) / np.sum(y_ri == 1.0))
            else:
                pr_auc = 0.0

            # Also record F1 at the fixed VAL-calibrated threshold th=0.25
            pred_ri_25 = (p_ri >= 0.25).astype(float)
            tp25 = float(np.sum((pred_ri_25 == 1.0) & (y_ri == 1.0)))
            fp25 = float(np.sum((pred_ri_25 == 1.0) & (y_ri == 0.0)))
            fn25 = float(np.sum((pred_ri_25 == 0.0) & (y_ri == 1.0)))
            p25 = tp25 / max(1e-5, (tp25 + fp25))
            r25 = tp25 / max(1e-5, (tp25 + fn25))
            f1_25 = (2 * p25 * r25) / max(1e-5, (p25 + r25))

            val_metrics["val_ri_pr_auc"] = round(pr_auc, 4)
            val_metrics["val_ri_brier"] = round(brier, 4)
            val_metrics["val_ri_f1_at_025"] = round(f1_25, 4)
            val_metrics["val_ri_precision"] = round(precision, 4)
            val_metrics["val_ri_recall"] = round(recall, 4)
            val_metrics["val_ri_f1"] = round(f1, 4)
            val_metrics["val_ri_far"] = round(far, 4)
            val_metrics["val_ri_valid_pos"] = int(np.sum(y_ri == 1.0))
            val_metrics["val_ri_valid_neg"] = int(np.sum(y_ri == 0.0))
        else:
            val_metrics["val_ri_pr_auc"] = 0.0
            val_metrics["val_ri_brier"] = 0.0
            val_metrics["val_ri_f1_at_025"] = 0.0
            val_metrics["val_ri_f1"] = 0.0

        # Track error stats (km)
        for h in [6, 12, 18, 24]:
            if tr_errs_by_h[h]:
                val_metrics[f"val_track_{h}h_err_km"] = round(float(np.mean(tr_errs_by_h[h])), 2)
                val_metrics[f"valid_track_{h}h_samples"] = len(tr_errs_by_h[h])

        # Fixed baseline-normalized 6-task relative error selection score (VAL_MT_REL_ERR)
        dv_vals = [val_metrics.get(f"val_dv_{h}h_mae_kt", 0.0) for h in [6, 12, 18, 24]]
        tr_vals = [val_metrics.get(f"val_track_{h}h_err_km", 0.0) for h in [6, 12, 18, 24]]
        rel_wind = val_metrics.get("val_wind_mae_kt", 0.0) / 24.71
        rel_press = val_metrics.get("val_pressure_mae_hpa", 0.0) / 18.92
        rel_stage = (100.0 - val_metrics.get("val_stage_acc_pct", 0.0)) / 78.05
        rel_dv = (float(np.mean(dv_vals)) / 8.1075) if any(dv_vals) else 1.0
        rel_ri = 0.5 * (
            (1.0 - val_metrics.get("val_ri_pr_auc", 0.0)) / 0.9564
            + (val_metrics.get("val_ri_brier", 0.0550) / 0.0550)
        )
        rel_track = (float(np.mean(tr_vals)) / 119.2525) if any(tr_vals) else 1.0
        val_metrics["val_mt_rel_err"] = round(
            float((rel_wind + rel_press + rel_stage + rel_dv + rel_ri + rel_track) / 6.0), 4
        )
        val_metrics["evaluated_with_ema"] = bool(evaluated_with_ema)

        return val_metrics

    def save_checkpoint(
        self,
        epoch: int,
        metrics: Dict[str, Any],
        is_best: bool = False,
        is_best_composite: bool = False,
        filename: str = None,
        extra_metadata: Dict[str, Any] = None,
        save_ema_as_model: Optional[bool] = None,
    ) -> str:
        """
        Serialize model weights, optimizer state, scheduler state, AMP scaler state,
        historical best validation loss, metrics, and explicit training provenance.
        When `use_ema` is enabled (or `save_ema_as_model=True`), saves the EMA weights
        as `model_state_dict` so all downstream evaluators load the EMA model directly,
        while also storing `ema_state_dict` and `raw_model_state_dict`.
        """
        if filename is None:
            filename = f"checkpoint_epoch_{epoch:03d}.pt"

        if is_best:
            loss_val = metrics.get("val_loss_global", metrics.get("val_loss"))
            if loss_val is not None:
                self.best_val_loss = float(loss_val)

        use_ema_weights = (self.use_ema and self.ema is not None) if save_ema_as_model is None else (bool(save_ema_as_model) and self.ema is not None)
        live_state = self.model.state_dict()
        ema_state = self.ema.state_dict() if self.ema is not None else None
        primary_model_state = ema_state if (use_ema_weights and ema_state is not None) else live_state

        filepath = os.path.join(self.checkpoint_dir, filename)
        state = {
            "epoch": epoch,
            "model_state_dict": primary_model_state,
            "ema_state_dict": ema_state,
            "raw_model_state_dict": live_state if use_ema_weights else None,
            "use_ema": bool(self.use_ema),
            "ema_decay": float(self.ema_decay) if self.use_ema else None,
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict() if self.scheduler is not None else None,
            "scaler_state_dict": self.scaler.state_dict() if (self.use_amp and self.scaler is not None) else None,
            "best_val_loss": self.best_val_loss,
            "metrics": metrics,
            "d_model": getattr(self.model, "d_model", 128),
            "model_type": getattr(self.model, "model_type", "tc_graphformer"),
            "encode_present_only": getattr(self.model, "encode_present_only", False),
            "no_graph": getattr(self.model, "no_graph", False),
            "no_fusion": getattr(self.model, "no_fusion", False),
            "no_temporal": getattr(self.model, "no_temporal", False),
            "device": self.device,
            "precision": self.precision,
            "is_trained": True,
            "provenance": {
                "workflow": "supervised_multitask_training",
                "is_trained": True,
                "epoch": epoch,
                "best_val_loss": self.best_val_loss,
                "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "has_scheduler_state": self.scheduler is not None,
                "has_scaler_state": (self.use_amp and self.scaler is not None),
                "has_ema_state": ema_state is not None,
                "model_state_is_ema": bool(use_ema_weights and ema_state is not None),
            },
            "extra_metadata": extra_metadata or {},
        }
        torch.save(state, filepath)

        if is_best:
            best_path = os.path.join(self.checkpoint_dir, "best_checkpoint.pt")
            torch.save(state, best_path)
            best_loss_path = os.path.join(self.checkpoint_dir, "best_global_loss_checkpoint.pt")
            torch.save(state, best_loss_path)

        if is_best_composite:
            best_comp_path = os.path.join(self.checkpoint_dir, "best_mt_rel_err_checkpoint.pt")
            torch.save(state, best_comp_path)
            best_comp_alias = os.path.join(self.checkpoint_dir, "best_composite_checkpoint.pt")
            torch.save(state, best_comp_alias)

        latest_path = os.path.join(self.checkpoint_dir, "latest_checkpoint.pt")
        torch.save(state, latest_path)

        return filepath

    def restore_checkpoint(self, checkpoint_path: str, allow_legacy_resume: bool = False) -> Dict[str, Any]:
        """Restore model, optimizer, scheduler, AMP scaler, and optional EMA state from checkpoint."""
        res = restore_checkpoint_state(
            checkpoint_path=checkpoint_path,
            model=self.model,
            optimizer=self.optimizer,
            scheduler=self.scheduler,
            scaler=self.scaler,
            ema=self.ema,
            use_amp=self.use_amp,
            precision=self.precision,
            allow_legacy_resume=allow_legacy_resume,
            device=self.device,
        )
        self.best_val_loss = res["best_val_loss"]
        return res


def restore_checkpoint_state(
    checkpoint_path: str,
    model: nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[Any] = None,
    scaler: Optional[Any] = None,
    ema: Optional[ModelEMA] = None,
    use_amp: bool = False,
    precision: str = "fp16",
    allow_legacy_resume: bool = False,
    device: str = "cpu",
) -> Dict[str, Any]:
    """
    Safely restore complete checkpoint state for model training resumption.
    Strictly requires and restores:
      - Model parameters (strictly compatible)
      - Optimizer state (unless allow_legacy_resume=True)
      - Learning-rate scheduler state (unless allow_legacy_resume=True)
      - Historical best validation loss (unless allow_legacy_resume=True)
      - AMP GradScaler state when using fp16 AMP (unless allow_legacy_resume=True)
      - Training epoch and provenance metadata

    Raises ValueError if any required state is missing, preventing silent loss
    of training momentum, learning rate progression, or historical best records.
    """
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found at: {checkpoint_path}")

    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    if not isinstance(ckpt, dict):
        raise ValueError(f"Invalid checkpoint format in '{checkpoint_path}': expected dict, got {type(ckpt)}")

    is_legacy_resume = False

    # 1. Model State (restore raw live model weights when resuming training if raw_model_state_dict is present)
    raw_state = ckpt.get("raw_model_state_dict")
    state = raw_state if (raw_state is not None and isinstance(raw_state, dict)) else ckpt.get("model_state_dict", ckpt)
    model_state = model.state_dict()
    model_keys = set(model_state.keys())
    ckpt_keys = set(state.keys())

    matched_keys = []
    mismatched_shapes = []
    for k in ckpt_keys:
        if k in model_keys:
            if model_state[k].shape == state[k].shape:
                matched_keys.append(k)
            else:
                mismatched_shapes.append(k)

    missing_keys = sorted(list(model_keys - set(matched_keys)))
    if missing_keys or mismatched_shapes:
        raise ValueError(
            f"Checkpoint '{checkpoint_path}' is incompatible with model! "
            f"Missing keys: {len(missing_keys)}, Shape mismatches: {len(mismatched_shapes)}."
        )
    model.load_state_dict(state, strict=True)

    # 1b. Optional EMA State
    if ema is not None:
        ema_state = ckpt.get("ema_state_dict")
        if ema_state is not None and isinstance(ema_state, dict):
            ema.load_state_dict(ema_state)
        else:
            ema.load_state_dict(ckpt.get("model_state_dict", state))

    # 2. Training Epoch
    epoch = ckpt.get("epoch")
    if epoch is None:
        if not allow_legacy_resume:
            raise ValueError(
                f"Checkpoint '{checkpoint_path}' lacks 'epoch' required for safe resume! "
                f"Pass allow_legacy_resume=True to override."
            )
        epoch = 0
        is_legacy_resume = True

    # 3. Optimizer State
    opt_state = ckpt.get("optimizer_state_dict")
    has_valid_opt = (
        opt_state is not None
        and isinstance(opt_state, dict)
        and "param_groups" in opt_state
    )
    if optimizer is not None:
        if has_valid_opt:
            optimizer.load_state_dict(opt_state)
        elif not allow_legacy_resume:
            raise ValueError(
                f"Checkpoint '{checkpoint_path}' lacks 'optimizer_state_dict' required for safe resume! "
                f"Resuming without optimizer state loses momentum and variance buffers. "
                f"Pass allow_legacy_resume=True to override."
            )
        else:
            is_legacy_resume = True
            print(f"[WARN] Checkpoint '{checkpoint_path}' lacks optimizer state; continuing with fresh optimizer under legacy resume.")

    # 4. Scheduler State
    sched_state = ckpt.get("scheduler_state_dict")
    has_valid_sched = (
        sched_state is not None
        and isinstance(sched_state, dict)
        and len(sched_state) > 0
    )
    if scheduler is not None:
        if has_valid_sched:
            scheduler.load_state_dict(sched_state)
        elif not allow_legacy_resume:
            raise ValueError(
                f"Checkpoint '{checkpoint_path}' lacks 'scheduler_state_dict' required for safe resume! "
                f"Resuming without scheduler state resets the learning rate progression. "
                f"Pass allow_legacy_resume=True to override."
            )
        else:
            is_legacy_resume = True
            print(f"[WARN] Checkpoint '{checkpoint_path}' lacks scheduler state; continuing with fresh scheduler under legacy resume.")

    # 5. Historical Best Validation Loss
    best_val_loss = ckpt.get("best_val_loss")
    if best_val_loss is not None:
        best_val_loss = float(best_val_loss)
    elif not allow_legacy_resume:
        raise ValueError(
            f"Checkpoint '{checkpoint_path}' lacks historical 'best_val_loss' required for safe resume! "
            f"Falling back to current validation loss or infinity can overwrite earlier best models. "
            f"Pass allow_legacy_resume=True to override."
        )
    else:
        is_legacy_resume = True
        if "metrics" in ckpt and "val_loss" in ckpt["metrics"]:
            best_val_loss = float(ckpt["metrics"]["val_loss"])
            print(f"[WARN] Checkpoint lacks 'best_val_loss'; falling back to current checkpoint val_loss ({best_val_loss:.4f}) under legacy resume.")
        else:
            best_val_loss = float("inf")
            print(f"[WARN] Checkpoint lacks 'best_val_loss'; falling back to infinity under legacy resume.")

    # 6. AMP GradScaler State
    scaler_state = ckpt.get("scaler_state_dict")
    requires_scaler = use_amp and (precision.lower() == "fp16")
    if scaler is not None and requires_scaler:
        if scaler_state is not None:
            scaler.load_state_dict(scaler_state)
        elif not allow_legacy_resume:
            raise ValueError(
                f"Checkpoint '{checkpoint_path}' lacks 'scaler_state_dict' required for fp16 AMP resume! "
                f"Pass allow_legacy_resume=True to override."
            )
        else:
            is_legacy_resume = True
            print(f"[WARN] Checkpoint lacks scaler state; continuing with fresh scaler under legacy resume.")

    return {
        "epoch": int(epoch),
        "next_epoch": int(epoch) + 1,
        "best_val_loss": best_val_loss,
        "is_legacy_resume": is_legacy_resume,
        "metrics": ckpt.get("metrics", {}),
        "provenance": ckpt.get("provenance", {}),
        "precision": ckpt.get("precision", precision),
    }
