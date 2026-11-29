"""
Standard Deep Learning Baselines for TC-GraphFormer Multi-Task Tropical Cyclone Forecasting.

Implements two standard sequential/spatiotemporal architectures operating under
the exact same inputs, masks, targets, loss functions, and task prediction heads:

1. CNNLSTM:
   - Reuses the 5 per-sensor encoders (IR, PMW, GPROF, Radar, Env).
   - Global-average-pools each 2D feature map to 128-d.
   - Concatenates present modalities (zero for absent, plus 5 presence flags = 645-d).
   - Projects 645-d -> 128-d with LayerNorm.
   - Processes sequence with a 2-layer LSTM (hidden_size=128) over T <= 4 overpasses.
   - Evaluates the last valid timestep through the identical 6 multi-task prediction heads.
   - Parameter count: ~2.25M (0.75x of TC-GraphFormer's 2.98M).

2. ConvLSTM:
   - Reuses the 5 per-sensor encoders (IR, PMW, GPROF, Radar, Env).
   - Resizes all spatial feature maps to uniform 32x32 resolution.
   - Applies a ConvLSTM cell (hidden_channels=64, 3x3 kernel) over T for each modality.
   - Global-average-pools final hidden states (64-d per modality).
   - Concatenates pooled representations + 5 presence flags = 325-d.
   - Projects 325-d -> 128-d with LayerNorm.
   - Evaluates through the identical 6 multi-task prediction heads.
   - Parameter count: ~2.38M (0.80x of TC-GraphFormer's 2.98M).
"""

import math
from typing import Dict, Any, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .encoders.ir_encoder import IREncoder
from .encoders.pmw_encoder import PMWEncoder
from .encoders.gprof_encoder import GPROFEncoder
from .encoders.radar_encoder import RadarEncoder
from .encoders.env_encoder import EnvEncoder
from .heads.task_heads import TaskPredictionHeads


class ConvLSTMCell(nn.Module):
    """
    Standard 2D Convolutional LSTM cell (Shi et al., NeurIPS 2015).
    Operates on (B, C_in, H, W) feature maps with 3x3 convolutional gates.
    """

    def __init__(self, in_channels: int = 128, hidden_channels: int = 64, kernel_size: int = 3):
        super().__init__()
        self.in_channels = in_channels
        self.hidden_channels = hidden_channels
        padding = kernel_size // 2
        self.conv = nn.Conv2d(
            in_channels + hidden_channels,
            4 * hidden_channels,
            kernel_size=kernel_size,
            padding=padding,
            bias=True,
        )

    def forward(
        self,
        x: torch.Tensor,
        h: torch.Tensor,
        c: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        x: (B, in_channels, H, W)
        h: (B, hidden_channels, H, W)
        c: (B, hidden_channels, H, W)
        """
        combined = torch.cat([x, h], dim=1)
        gates = self.conv(combined)
        i, f, o, g = torch.split(gates, self.hidden_channels, dim=1)
        i = torch.sigmoid(i)
        f = torch.sigmoid(f)
        o = torch.sigmoid(o)
        g = torch.tanh(g)
        c_next = f * c + i * g
        h_next = o * torch.tanh(c_next)
        return h_next, c_next


class CNNLSTM(nn.Module):
    """
    Standard CNN-LSTM baseline:
    - 5 modality encoders -> global average pool -> concat + presence flags -> project to 128-d
    - 2-layer LSTM over historical sequence (T <= 4)
    - Last valid observation step routes to TaskPredictionHeads(d_model=128)
    """

    def __init__(
        self,
        d_model: int = 128,
        num_stages: int = 5,
        head_dropout: float = 0.0,
        encode_present_only: bool = False,
    ):
        super().__init__()
        self.d_model = d_model
        self.model_type = "cnnlstm"
        self.encode_present_only = bool(encode_present_only)

        # 1. Five Modality Encoders (exact matching prefixes for pretrained_backbone.pt)
        self.ir_encoder = IREncoder(in_channels=1, d_model=d_model)
        self.pmw_encoder = PMWEncoder(in_channels=4, d_model=d_model)
        self.gprof_encoder = GPROFEncoder(in_channels=4, d_model=d_model)
        self.radar_encoder = RadarEncoder(in_channels=1, d_model=d_model)
        self.env_encoder = EnvEncoder(in_channels=6, d_model=d_model)

        # 2. Input projection: 5 * 128 (pooled features) + 5 (presence flags) = 645 -> 128
        self.input_proj = nn.Sequential(
            nn.Linear(5 * d_model + 5, d_model),
            nn.LayerNorm(d_model),
        )

        # 3. 2-layer LSTM over time
        self.lstm = nn.LSTM(
            input_size=d_model,
            hidden_size=d_model,
            num_layers=2,
            batch_first=True,
        )

        # 4. Multi-Task Prediction Heads (identical structure, scaling, and physical priors)
        self.task_heads = TaskPredictionHeads(
            d_model=d_model,
            num_stages=num_stages,
            head_dropout=head_dropout,
        )

    def _encode_kinematic_context(
        self, kinematic_state: torch.Tensor, target_dim: int, dtype: torch.dtype
    ) -> torch.Tensor:
        """
        Deterministic multi-frequency Fourier physical encoding of causal observation-time
        kinematic and geophysical state (matching TC-GraphFormer).
        """
        kin = kinematic_state.to(dtype=torch.float32)
        f_kin = torch.stack([
            kin[..., 0] / 30.0,   # u_trans (30 km/h scale)
            kin[..., 1] / 30.0,   # v_trans (30 km/h scale)
            kin[..., 2] / 10.0,   # translation speed (10 m/s scale)
            kin[..., 3],          # sin(heading)
            kin[..., 4],          # cos(heading)
            kin[..., 5],          # sin(lat) -> Coriolis parameter
            kin[..., 7],          # hemisphere sign (+1 NH, -1 SH)
            kin[..., 8],          # log10(1 + dist_to_land_km) / 3.5
        ], dim=-1)
        freqs = torch.tensor([0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0], device=kin.device, dtype=torch.float32)
        angles = f_kin.unsqueeze(-1) * freqs
        emb = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1).reshape(*kin.shape[:-1], 128)
        if target_dim < 128:
            emb = emb[..., :target_dim]
        elif target_dim > 128:
            reps = (target_dim + 127) // 128
            emb = emb.repeat(*([1] * (emb.dim() - 1)), reps)[..., :target_dim]
        return (0.15 * emb).to(dtype=dtype)

    def _encode_modality(
        self,
        encoder: nn.Module,
        x: torch.Tensor,
        m: torch.Tensor,
        channel_mask: Optional[torch.Tensor] = None,
        pixel_mask: Optional[torch.Tensor] = None,
        is_radar: bool = False,
    ) -> torch.Tensor:
        """
        Encodes modality frames to 2D feature maps, respecting encode_present_only flag.
        Returns: (B, d_model, H, W)
        """
        B = x.size(0)
        if not self.encode_present_only:
            if is_radar:
                feat = encoder(x, m, voxel_mask=pixel_mask, return_spatial_map=True)
            elif channel_mask is not None:
                feat = encoder(x, m, channel_mask=channel_mask, pixel_mask=pixel_mask, return_spatial_map=True)
            else:
                feat = encoder(x, m, pixel_mask=pixel_mask, return_spatial_map=True)
            return feat * m.view(B, 1, 1, 1)

        present_idx = torch.nonzero(m > 0.5, as_tuple=True)[0]
        if len(present_idx) == 0:
            H_out = x.shape[-2] if is_radar else (x.shape[-2] // 2)
            W_out = x.shape[-1] if is_radar else (x.shape[-1] // 2)
            return torch.zeros((B, self.d_model, H_out, W_out), dtype=x.dtype, device=x.device)

        x_present = x[present_idx]
        m_present = m[present_idx]
        ch_present = channel_mask[present_idx] if channel_mask is not None else None
        pix_present = pixel_mask[present_idx] if pixel_mask is not None else None

        if is_radar:
            feat_p = encoder(x_present, m_present, voxel_mask=pix_present, return_spatial_map=True)
        elif channel_mask is not None:
            feat_p = encoder(x_present, m_present, channel_mask=ch_present, pixel_mask=pix_present, return_spatial_map=True)
        else:
            feat_p = encoder(x_present, m_present, pixel_mask=pix_present, return_spatial_map=True)

        out = torch.zeros((B, self.d_model, feat_p.shape[-2], feat_p.shape[-1]), dtype=feat_p.dtype, device=x.device)
        out[present_idx] = feat_p
        return out

    def forward(
        self,
        ir: torch.Tensor,
        pmw: torch.Tensor,
        gprof: torch.Tensor,
        radar: torch.Tensor,
        env: torch.Tensor,
        modality_masks: torch.Tensor,
        delta_times_hours: Optional[torch.Tensor] = None,
        seq_pad_mask: Optional[torch.Tensor] = None,
        channel_masks: Optional[Dict[str, torch.Tensor]] = None,
        pixel_masks: Optional[Dict[str, torch.Tensor]] = None,
        timestamps: Optional[torch.Tensor] = None,
        kinematic_state: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        is_sequence = (ir.dim() == 5)
        if is_sequence:
            B, T = ir.size(0), ir.size(1)
            ir_flat = ir.reshape(B * T, *ir.shape[2:])
            pmw_flat = pmw.reshape(B * T, *pmw.shape[2:])
            gprof_flat = gprof.reshape(B * T, *gprof.shape[2:])
            radar_flat = radar.reshape(B * T, *radar.shape[2:])
            env_flat = env.reshape(B * T, *env.shape[2:])
            masks_flat = modality_masks.reshape(B * T, *modality_masks.shape[2:])

            ch_flat = None
            if channel_masks:
                ch_flat = {k: v.reshape(B * T, *v.shape[2:]) for k, v in channel_masks.items() if v is not None and v.dim() >= 2}

            pix_flat = None
            if pixel_masks:
                pix_flat = {k: v.reshape(B * T, *v.shape[2:]) for k, v in pixel_masks.items() if v is not None and v.dim() >= 3}
        else:
            B, T = ir.size(0), 1
            ir_flat, pmw_flat, gprof_flat, radar_flat, env_flat = ir, pmw, gprof, radar, env
            masks_flat = modality_masks
            ch_flat = channel_masks
            pix_flat = pixel_masks

        BT = B * T
        m_ir = masks_flat[:, 0]
        m_pmw = masks_flat[:, 1]
        m_gprof = masks_flat[:, 2]
        m_radar = masks_flat[:, 3]
        m_env = masks_flat[:, 4]

        ch_pmw = ch_flat.get("pmw") if ch_flat else None
        ch_gprof = ch_flat.get("gprof") if ch_flat else None
        ch_env = ch_flat.get("env") if ch_flat else None

        pix_ir = pix_flat.get("ir") if pix_flat else None
        pix_pmw = pix_flat.get("pmw") if pix_flat else None
        pix_gprof = pix_flat.get("gprof") if pix_flat else None
        pix_radar = pix_flat.get("radar") if pix_flat else None
        pix_env = pix_flat.get("env") if pix_flat else None

        # 1. Spatial feature maps
        feat_ir = self._encode_modality(self.ir_encoder, ir_flat, m_ir, pixel_mask=pix_ir)
        feat_pmw = self._encode_modality(self.pmw_encoder, pmw_flat, m_pmw, channel_mask=ch_pmw, pixel_mask=pix_pmw)
        feat_gprof = self._encode_modality(self.gprof_encoder, gprof_flat, m_gprof, channel_mask=ch_gprof, pixel_mask=pix_gprof)
        feat_radar = self._encode_modality(self.radar_encoder, radar_flat, m_radar, pixel_mask=pix_radar, is_radar=True)
        feat_env = self._encode_modality(self.env_encoder, env_flat, m_env, channel_mask=ch_env, pixel_mask=pix_env)

        # 2. Global average pool each modality to 128-d
        v_ir = feat_ir.mean(dim=(-2, -1)) * (m_ir > 0.5).float().unsqueeze(-1)
        v_pmw = feat_pmw.mean(dim=(-2, -1)) * (m_pmw > 0.5).float().unsqueeze(-1)
        v_gprof = feat_gprof.mean(dim=(-2, -1)) * (m_gprof > 0.5).float().unsqueeze(-1)
        v_radar = feat_radar.mean(dim=(-2, -1)) * (m_radar > 0.5).float().unsqueeze(-1)
        v_env = feat_env.mean(dim=(-2, -1)) * (m_env > 0.5).float().unsqueeze(-1)

        # 3. Concatenate pooled vectors + 5 presence flags -> 645-d
        presence_flags = (masks_flat > 0.5).float()  # (BT, 5)
        v_concat = torch.cat([v_ir, v_pmw, v_gprof, v_radar, v_env, presence_flags], dim=-1)  # (BT, 645)
        step_emb = self.input_proj(v_concat).view(B, T, self.d_model)  # (B, T, 128)

        # Add kinematic context to sequence if present
        if kinematic_state is not None and kinematic_state.dim() == 3 and kinematic_state.size(1) == T:
            kin_emb = self._encode_kinematic_context(kinematic_state, self.d_model, step_emb.dtype)
            has_any_mod = (modality_masks.sum(dim=-1, keepdim=True) > 0.5).to(step_emb.dtype)
            step_emb = step_emb + kin_emb * has_any_mod

        # 4. LSTM temporal processing
        if is_sequence and seq_pad_mask is not None:
            lengths = (~seq_pad_mask).sum(dim=1).clamp(min=1).cpu()
            packed = nn.utils.rnn.pack_padded_sequence(
                step_emb, lengths, batch_first=True, enforce_sorted=False
            )
            packed_out, _ = self.lstm(packed)
            lstm_out, _ = nn.utils.rnn.pad_packed_sequence(
                packed_out, batch_first=True, total_length=T
            )

            anchor_latents = []
            anchor_kins = []
            for b in range(B):
                last_idx = int(lengths[b].item() - 1)
                anchor_latents.append(lstm_out[b, last_idx, :])
                if kinematic_state is not None and kinematic_state.dim() == 3:
                    anchor_kins.append(kinematic_state[b, last_idx, :])

            final_latent = torch.stack(anchor_latents, dim=0)
            anchor_kin = torch.stack(anchor_kins, dim=0) if anchor_kins else None
        elif is_sequence:
            lstm_out, _ = self.lstm(step_emb)
            final_latent = lstm_out[:, -1, :]
            anchor_kin = kinematic_state[:, -1, :] if (kinematic_state is not None and kinematic_state.dim() == 3) else None
        else:
            lstm_out, _ = self.lstm(step_emb)
            final_latent = lstm_out[:, 0, :]
            anchor_kin = kinematic_state if (kinematic_state is not None and kinematic_state.dim() == 2) else None

        # 5. Multi-task prediction heads
        predictions = self.task_heads(final_latent, kinematic_state=anchor_kin)
        predictions["latent"] = final_latent
        predictions["temporal_sequence"] = lstm_out
        return predictions


class ConvLSTM(nn.Module):
    """
    Standard ConvLSTM baseline:
    - 5 modality encoders -> 32x32 feature maps
    - ConvLSTMCell (in_channels=128, hidden_channels=64, 3x3) over T for each modality
    - Global average pool final states -> 64-d per modality
    - Concat 5 x 64 + 5 presence flags = 325-d -> project to 128-d with LayerNorm
    - Evaluates through TaskPredictionHeads(d_model=128)
    """

    def __init__(
        self,
        d_model: int = 128,
        hidden_channels: int = 64,
        num_stages: int = 5,
        head_dropout: float = 0.0,
        encode_present_only: bool = False,
    ):
        super().__init__()
        self.d_model = d_model
        self.model_type = "convlstm"
        self.hidden_channels = hidden_channels
        self.encode_present_only = bool(encode_present_only)

        # 1. Five Modality Encoders (exact matching prefixes for pretrained_backbone.pt)
        self.ir_encoder = IREncoder(in_channels=1, d_model=d_model)
        self.pmw_encoder = PMWEncoder(in_channels=4, d_model=d_model)
        self.gprof_encoder = GPROFEncoder(in_channels=4, d_model=d_model)
        self.radar_encoder = RadarEncoder(in_channels=1, d_model=d_model)
        self.env_encoder = EnvEncoder(in_channels=6, d_model=d_model)

        # 2. Shared ConvLSTM Cell (128 -> 64, 3x3 kernel)
        self.conv_lstm = ConvLSTMCell(
            in_channels=d_model,
            hidden_channels=hidden_channels,
            kernel_size=3,
        )

        # 3. Multimodal Aggregation: 5 modalities x 64 channels + 5 presence flags = 325 -> 128
        self.proj = nn.Sequential(
            nn.Linear(5 * hidden_channels + 5, d_model),
            nn.LayerNorm(d_model),
        )

        # 4. Multi-Task Prediction Heads (identical structure, scaling, and physical priors)
        self.task_heads = TaskPredictionHeads(
            d_model=d_model,
            num_stages=num_stages,
            head_dropout=head_dropout,
        )

    def _encode_kinematic_context(
        self, kinematic_state: torch.Tensor, target_dim: int, dtype: torch.dtype
    ) -> torch.Tensor:
        """
        Deterministic multi-frequency Fourier physical encoding of causal observation-time
        kinematic and geophysical state (matching TC-GraphFormer).
        """
        kin = kinematic_state.to(dtype=torch.float32)
        f_kin = torch.stack([
            kin[..., 0] / 30.0,   # u_trans (30 km/h scale)
            kin[..., 1] / 30.0,   # v_trans (30 km/h scale)
            kin[..., 2] / 10.0,   # translation speed (10 m/s scale)
            kin[..., 3],          # sin(heading)
            kin[..., 4],          # cos(heading)
            kin[..., 5],          # sin(lat) -> Coriolis parameter
            kin[..., 7],          # hemisphere sign (+1 NH, -1 SH)
            kin[..., 8],          # log10(1 + dist_to_land_km) / 3.5
        ], dim=-1)
        freqs = torch.tensor([0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0], device=kin.device, dtype=torch.float32)
        angles = f_kin.unsqueeze(-1) * freqs
        emb = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1).reshape(*kin.shape[:-1], 128)
        if target_dim < 128:
            emb = emb[..., :target_dim]
        elif target_dim > 128:
            reps = (target_dim + 127) // 128
            emb = emb.repeat(*([1] * (emb.dim() - 1)), reps)[..., :target_dim]
        return (0.15 * emb).to(dtype=dtype)

    def _encode_modality(
        self,
        encoder: nn.Module,
        x: torch.Tensor,
        m: torch.Tensor,
        channel_mask: Optional[torch.Tensor] = None,
        pixel_mask: Optional[torch.Tensor] = None,
        is_radar: bool = False,
    ) -> torch.Tensor:
        """
        Encodes modality frames to 2D feature maps, respecting encode_present_only flag.
        Returns: (B, d_model, H, W)
        """
        B = x.size(0)
        if not self.encode_present_only:
            if is_radar:
                feat = encoder(x, m, voxel_mask=pixel_mask, return_spatial_map=True)
            elif channel_mask is not None:
                feat = encoder(x, m, channel_mask=channel_mask, pixel_mask=pixel_mask, return_spatial_map=True)
            else:
                feat = encoder(x, m, pixel_mask=pixel_mask, return_spatial_map=True)
            return feat * m.view(B, 1, 1, 1)

        present_idx = torch.nonzero(m > 0.5, as_tuple=True)[0]
        if len(present_idx) == 0:
            H_out = x.shape[-2] if is_radar else (x.shape[-2] // 2)
            W_out = x.shape[-1] if is_radar else (x.shape[-1] // 2)
            return torch.zeros((B, self.d_model, H_out, W_out), dtype=x.dtype, device=x.device)

        x_present = x[present_idx]
        m_present = m[present_idx]
        ch_present = channel_mask[present_idx] if channel_mask is not None else None
        pix_present = pixel_mask[present_idx] if pixel_mask is not None else None

        if is_radar:
            feat_p = encoder(x_present, m_present, voxel_mask=pix_present, return_spatial_map=True)
        elif channel_mask is not None:
            feat_p = encoder(x_present, m_present, channel_mask=ch_present, pixel_mask=pix_present, return_spatial_map=True)
        else:
            feat_p = encoder(x_present, m_present, pixel_mask=pix_present, return_spatial_map=True)

        out = torch.zeros((B, self.d_model, feat_p.shape[-2], feat_p.shape[-1]), dtype=feat_p.dtype, device=x.device)
        out[present_idx] = feat_p
        return out

    def forward(
        self,
        ir: torch.Tensor,
        pmw: torch.Tensor,
        gprof: torch.Tensor,
        radar: torch.Tensor,
        env: torch.Tensor,
        modality_masks: torch.Tensor,
        delta_times_hours: Optional[torch.Tensor] = None,
        seq_pad_mask: Optional[torch.Tensor] = None,
        channel_masks: Optional[Dict[str, torch.Tensor]] = None,
        pixel_masks: Optional[Dict[str, torch.Tensor]] = None,
        timestamps: Optional[torch.Tensor] = None,
        kinematic_state: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        is_sequence = (ir.dim() == 5)
        if is_sequence:
            B, T = ir.size(0), ir.size(1)
            ir_flat = ir.reshape(B * T, *ir.shape[2:])
            pmw_flat = pmw.reshape(B * T, *pmw.shape[2:])
            gprof_flat = gprof.reshape(B * T, *gprof.shape[2:])
            radar_flat = radar.reshape(B * T, *radar.shape[2:])
            env_flat = env.reshape(B * T, *env.shape[2:])
            masks_flat = modality_masks.reshape(B * T, *modality_masks.shape[2:])

            ch_flat = None
            if channel_masks:
                ch_flat = {k: v.reshape(B * T, *v.shape[2:]) for k, v in channel_masks.items() if v is not None and v.dim() >= 2}

            pix_flat = None
            if pixel_masks:
                pix_flat = {k: v.reshape(B * T, *v.shape[2:]) for k, v in pixel_masks.items() if v is not None and v.dim() >= 3}
        else:
            B, T = ir.size(0), 1
            ir_flat, pmw_flat, gprof_flat, radar_flat, env_flat = ir, pmw, gprof, radar, env
            masks_flat = modality_masks
            ch_flat = channel_masks
            pix_flat = pixel_masks

        BT = B * T
        m_ir = masks_flat[:, 0]
        m_pmw = masks_flat[:, 1]
        m_gprof = masks_flat[:, 2]
        m_radar = masks_flat[:, 3]
        m_env = masks_flat[:, 4]

        ch_pmw = ch_flat.get("pmw") if ch_flat else None
        ch_gprof = ch_flat.get("gprof") if ch_flat else None
        ch_env = ch_flat.get("env") if ch_flat else None

        pix_ir = pix_flat.get("ir") if pix_flat else None
        pix_pmw = pix_flat.get("pmw") if pix_flat else None
        pix_gprof = pix_flat.get("gprof") if pix_flat else None
        pix_radar = pix_flat.get("radar") if pix_flat else None
        pix_env = pix_flat.get("env") if pix_flat else None

        # 1. Spatial feature maps
        feat_ir = self._encode_modality(self.ir_encoder, ir_flat, m_ir, pixel_mask=pix_ir)
        feat_pmw = self._encode_modality(self.pmw_encoder, pmw_flat, m_pmw, channel_mask=ch_pmw, pixel_mask=pix_pmw)
        feat_gprof = self._encode_modality(self.gprof_encoder, gprof_flat, m_gprof, channel_mask=ch_gprof, pixel_mask=pix_gprof)
        feat_radar = self._encode_modality(self.radar_encoder, radar_flat, m_radar, pixel_mask=pix_radar, is_radar=True)
        feat_env = self._encode_modality(self.env_encoder, env_flat, m_env, channel_mask=ch_env, pixel_mask=pix_env)

        # 2. Resize all feature maps to uniform 32x32 resolution
        # feat_ir: (BT, 128, 64, 64) -> adaptive avg pool to (32, 32)
        map_ir = F.adaptive_avg_pool2d(feat_ir, (32, 32))
        # feat_pmw: (BT, 128, 32, 32) -> already (32, 32)
        map_pmw = feat_pmw
        # feat_gprof: (BT, 128, 32, 32) -> already (32, 32)
        map_gprof = feat_gprof
        # feat_radar: (BT, 128, 64, 64) -> adaptive avg pool to (32, 32)
        map_radar = F.adaptive_avg_pool2d(feat_radar, (32, 32))
        # feat_env: (BT, 128, 16, 16) -> bilinear interpolate to (32, 32)
        map_env = F.interpolate(feat_env, size=(32, 32), mode="bilinear", align_corners=False)

        # 3. Reshape each modality to (B, T, 128, 32, 32)
        modality_maps = [
            map_ir.view(B, T, self.d_model, 32, 32),
            map_pmw.view(B, T, self.d_model, 32, 32),
            map_gprof.view(B, T, self.d_model, 32, 32),
            map_radar.view(B, T, self.d_model, 32, 32),
            map_env.view(B, T, self.d_model, 32, 32),
        ]

        # 4. Run ConvLSTM across T for each modality
        pooled_modalities = []
        for mod_idx, mod_seq in enumerate(modality_maps):
            # mod_seq: (B, T, 128, 32, 32)
            h = torch.zeros(B, self.hidden_channels, 32, 32, device=ir.device, dtype=ir.dtype)
            c = torch.zeros(B, self.hidden_channels, 32, 32, device=ir.device, dtype=ir.dtype)

            for t in range(T):
                x_t = mod_seq[:, t]
                h_next, c_next = self.conv_lstm(x_t, h, c)
                if is_sequence and seq_pad_mask is not None:
                    pad_t = seq_pad_mask[:, t].view(B, 1, 1, 1)
                    h = torch.where(pad_t, h, h_next)
                    c = torch.where(pad_t, c, c_next)
                else:
                    h, c = h_next, c_next

            # Global average pool final hidden state: (B, hidden_channels)
            pooled_m = h.mean(dim=(-2, -1))
            pooled_modalities.append(pooled_m)

        # 5. Multimodal concatenation: 5 * 64 + 5 presence flags = 325-d
        # Anchor presence flags: presence at the anchor (last valid) observation
        if is_sequence and seq_pad_mask is not None:
            lengths = (~seq_pad_mask).sum(dim=1).clamp(min=1).cpu()
            anchor_presence_list = []
            anchor_kins = []
            for b in range(B):
                last_idx = int(lengths[b].item() - 1)
                anchor_presence_list.append((modality_masks[b, last_idx] > 0.5).float())
                if kinematic_state is not None and kinematic_state.dim() == 3:
                    anchor_kins.append(kinematic_state[b, last_idx, :])
            anchor_presence = torch.stack(anchor_presence_list, dim=0)
            anchor_kin = torch.stack(anchor_kins, dim=0) if anchor_kins else None
        elif is_sequence:
            anchor_presence = (modality_masks[:, -1] > 0.5).float()
            anchor_kin = kinematic_state[:, -1, :] if (kinematic_state is not None and kinematic_state.dim() == 3) else None
        else:
            anchor_presence = (modality_masks > 0.5).float()
            anchor_kin = kinematic_state if (kinematic_state is not None and kinematic_state.dim() == 2) else None

        v_concat = torch.cat(pooled_modalities + [anchor_presence], dim=-1)  # (B, 325)
        final_latent = self.proj(v_concat)  # (B, 128)

        # Add kinematic context embedding if present
        if anchor_kin is not None:
            kin_emb = self._encode_kinematic_context(anchor_kin, self.d_model, final_latent.dtype)
            has_any_mod = (anchor_presence.sum(dim=-1, keepdim=True) > 0.5).to(final_latent.dtype)
            final_latent = final_latent + kin_emb * has_any_mod

        # 6. Multi-task prediction heads
        predictions = self.task_heads(final_latent, kinematic_state=anchor_kin)
        predictions["latent"] = final_latent
        return predictions
