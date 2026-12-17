"""Controlled visual residual adapters for Phase 2 Table 5 baselines.

Replaces ONLY `4D-SSM + CM-RADF` inside the exact locked CM-DA-SSM scaffold:
  Shared across all variants (byte-identical to A3):
    - 4-stream shared invocation (`pooler_output` + `deepstack_0/1/2`)
    - `LN_in (4096)` + `SharedDown (4096 -> 256, bias=False)`
    - `LN_fuse (256)` + zero-initialized `SharedUp (256 -> 4096, bias=True)`
    - Per-image `FP32 Capped RMS` (`eps=1e-6`, `rho_max=10.0`)
    - Global learnable FP32 scalar `lambda = sigmoid(lambda_a)` (`lambda_init=0.4`)

  Replaced core operator inside the 256-D bottleneck:
    - `mlp` (B1_MLP, AdaptFormer-style):
        token-wise `GELU(z)` (no spatial mixing)
    - `dwconv2d` (B2_DWConv, ConvPass-style):
        per-image 2D grid reshape `[t, 256, H, W]` -> `GELU` ->
        `Conv2d(256, 256, kernel_size=3, padding=1, groups=256)` -> `GELU`
        (strictly isolated per image & frame, zero cross-image leakage).
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from utils.qwen3vl.qwen3_vl_8B_cm_da_ssm_utils import (
    safe_logit,
    visual_token_split,
)


class BaselineFeatureAdapter(nn.Module):
    """Bottleneck feature residual generator R (without Capped RMS / lambda)."""

    def __init__(
        self,
        *,
        hidden_dim: int = 4096,
        r: int = 16,
        adapter_type: str = "mlp",
        dwconv_kernel_size: int = 3,
        zero_init_up: bool = True,
    ) -> None:
        super().__init__()
        if hidden_dim <= 0 or r <= 0 or hidden_dim % r != 0:
            raise ValueError(f"Invalid hidden_dim={hidden_dim}, r={r}")
        if adapter_type not in {"mlp", "dwconv2d"}:
            raise ValueError(f"Unsupported adapter_type={adapter_type!r}")

        self.hidden_dim = int(hidden_dim)
        self.r = int(r)
        self.bottleneck_dim = self.hidden_dim // self.r
        self.adapter_type = adapter_type
        self.dwconv_kernel_size = int(dwconv_kernel_size)

        # Locked shared input norm & down projection (identical to FourDirectionalSSM)
        self.ln_in = nn.LayerNorm(self.hidden_dim)
        self.down = nn.Linear(self.hidden_dim, self.bottleneck_dim, bias=False)

        # Core operator replacing 4D-SSM + CM-RADF
        if self.adapter_type == "dwconv2d":
            if self.dwconv_kernel_size <= 0 or self.dwconv_kernel_size % 2 == 0:
                raise ValueError(
                    f"dwconv_kernel_size must be a positive odd integer, got {dwconv_kernel_size}"
                )
            pad = self.dwconv_kernel_size // 2
            self.dwconv = nn.Conv2d(
                in_channels=self.bottleneck_dim,
                out_channels=self.bottleneck_dim,
                kernel_size=self.dwconv_kernel_size,
                padding=pad,
                groups=self.bottleneck_dim,
                bias=True,
            )
        else:
            self.dwconv = None

        # Locked shared output norm & zero-initialized up projection (identical to CM-RADF)
        self.ln_fuse = nn.LayerNorm(self.bottleneck_dim)
        self.up = nn.Linear(self.bottleneck_dim, self.hidden_dim, bias=True)

        if zero_init_up:
            nn.init.zeros_(self.up.weight)
            nn.init.zeros_(self.up.bias)

    def forward_one_image(
        self,
        sub_x: torch.Tensor,
        grid_shape: tuple[int, int, int],
    ) -> torch.Tensor:
        """Process a single isolated image/video item `[1, t*H*W, D] -> [1, t*H*W, D]`."""
        t, grid_h, grid_w = grid_shape
        expected_tokens = t * grid_h * grid_w
        if sub_x.ndim != 3 or sub_x.size(0) != 1 or sub_x.size(1) != expected_tokens:
            raise ValueError(
                f"Single-image token shape mismatch: sub_x={tuple(sub_x.shape)}, "
                f"grid_shape={grid_shape}"
            )

        orig_dtype = sub_x.dtype
        work_dtype = self.down.weight.dtype
        h = self.down(self.ln_in(sub_x.to(dtype=work_dtype)))  # [1, N_i, C]

        if self.adapter_type == "mlp":
            # AdaptFormer-style token-wise nonlinear bottleneck
            h = F.gelu(h)
        else:
            # ConvPass-style per-image 2D depthwise conv on spatial grid [t, C, H, W]
            h = F.gelu(h)
            grid = h.view(t, grid_h, grid_w, self.bottleneck_dim).permute(0, 3, 1, 2).contiguous()
            grid = self.dwconv(grid)
            h = F.gelu(grid).permute(0, 2, 3, 1).reshape(1, expected_tokens, self.bottleneck_dim)

        residual = self.up(self.ln_fuse(h))
        return residual.to(dtype=orig_dtype)


class BaselineVisualResidualAdapter(nn.Module):
    """Drop-in multi-stream visual adapter compatible with `install_cm_da_ssm_vision_patch`."""

    def __init__(
        self,
        *,
        hidden_dim: int = 4096,
        r: int = 16,
        adapter_type: str = "mlp",
        dwconv_kernel_size: int = 3,
        lambda_init: float = 0.4,
        residual_norm_eps: float = 1e-6,
        residual_norm_ratio_clip: float = 10.0,
        zero_init_up: bool = True,
        use_rms_norm: bool = True,
    ) -> None:
        super().__init__()
        if not math.isfinite(float(lambda_init)) or not (0.0 < float(lambda_init) < 1.0):
            raise ValueError(f"lambda_init must be in (0, 1), got {lambda_init}")
        if not math.isfinite(float(residual_norm_eps)) or residual_norm_eps <= 0.0:
            raise ValueError(f"residual_norm_eps must be positive, got {residual_norm_eps}")
        if not math.isfinite(float(residual_norm_ratio_clip)) or residual_norm_ratio_clip <= 0.0:
            raise ValueError(f"residual_norm_ratio_clip must be positive, got {residual_norm_ratio_clip}")

        self.hidden_dim = int(hidden_dim)
        self.adapter_type = adapter_type
        self.fusion_mode = f"baseline_{adapter_type}"
        self.lambda_mode = "learnable"
        self.use_rms_norm = bool(use_rms_norm)
        self.residual_norm_eps = float(residual_norm_eps)
        self.residual_norm_ratio_clip = float(residual_norm_ratio_clip)

        self.feature_adapter = BaselineFeatureAdapter(
            hidden_dim=hidden_dim,
            r=r,
            adapter_type=adapter_type,
            dwconv_kernel_size=dwconv_kernel_size,
            zero_init_up=zero_init_up,
        )

        # Keep lambda_a strictly in FP32, matching Qwen3VLCMDASSMVisualAdapter
        self.lambda_a = nn.Parameter(
            torch.tensor(safe_logit(float(lambda_init)), dtype=torch.float32)
        )

    def _compute_lambda(self) -> torch.Tensor:
        return torch.sigmoid(self.lambda_a.float())

    def _calibrate_one_image(
        self,
        x_i: torch.Tensor,
        residual_i: torch.Tensor,
        lambda_value: torch.Tensor,
        return_stats: bool = False,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor] | None]:
        """Exact per-image FP32 Capped RMS calibration (identical to Qwen3VLCMDASSMVisualAdapter)."""
        x_fp32 = x_i.float()
        residual_fp32 = residual_i.float()

        if self.use_rms_norm or return_stats:
            rms_x = torch.sqrt(
                x_fp32.square().mean(dim=(-2, -1), keepdim=True) + self.residual_norm_eps
            )
            rms_r = torch.sqrt(
                residual_fp32.square().mean(dim=(-2, -1), keepdim=True) + self.residual_norm_eps
            )
        else:
            rms_x = None
            rms_r = None

        if self.use_rms_norm:
            rho = torch.clamp(rms_x / rms_r, max=self.residual_norm_ratio_clip)
        else:
            rho = torch.ones((x_i.size(0), 1, 1), device=x_i.device, dtype=torch.float32)

        delta_fp32 = lambda_value.float() * rho * residual_fp32
        delta_x = delta_fp32.to(device=x_i.device, dtype=x_i.dtype)
        enhanced_i = x_i + delta_x

        if not return_stats:
            return enhanced_i, None

        stats = {
            "rms_x": rms_x.squeeze(),
            "rms_r": rms_r.squeeze(),
            "rho": rho.squeeze(),
            "lambda": lambda_value.squeeze(),
            "delta_rms": torch.sqrt(
                delta_fp32.square().mean(dim=(-2, -1), keepdim=True)
            ).squeeze(),
        }
        return enhanced_i, stats

    def forward(
        self,
        x: torch.Tensor,
        biomed_img_feat: torch.Tensor | None = None,
        biomed_txt_feat: torch.Tensor | None = None,
        grid_thw: torch.Tensor | None = None,
        return_details: bool = False,
    ):
        """Matches `Qwen3VLCMDASSMVisualAdapter.forward` interface for `install_cm_da_ssm_vision_patch`."""
        del biomed_img_feat, biomed_txt_feat  # Never used by B1_MLP / B2_DWConv

        if grid_thw is None:
            raise ValueError("BaselineVisualResidualAdapter requires grid_thw.")

        was_2d = x.ndim == 2
        if was_2d:
            x_3d = x.unsqueeze(0)
        elif x.ndim == 3 and x.size(0) == 1:
            x_3d = x
        else:
            raise ValueError(f"Expected x of shape [N, D] or [1, N, D], got {tuple(x.shape)}")

        splits = visual_token_split(x_3d, grid_thw)
        lambda_value = self._compute_lambda()

        enhanced_chunks: list[torch.Tensor] = []
        details: list[dict[str, Any]] = []

        for sub_x, grid_shape in splits:
            residual_i = self.feature_adapter.forward_one_image(sub_x, grid_shape)
            enhanced_i, stats = self._calibrate_one_image(
                sub_x,
                residual_i,
                lambda_value=lambda_value,
                return_stats=return_details,
            )
            enhanced_chunks.append(enhanced_i)
            if return_details and stats is not None:
                details.append(stats)

        enhanced = torch.cat(enhanced_chunks, dim=1)
        if was_2d:
            enhanced = enhanced.squeeze(0)

        if return_details:
            return enhanced, details
        return enhanced
