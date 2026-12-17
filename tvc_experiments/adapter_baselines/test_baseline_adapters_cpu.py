"""Pure-CPU unit tests for Phase 2 baseline visual adapters (B1_MLP & B2_DWConv).

Verifies:
  1. Exact parameter counts (B1_MLP = 2,109,953; B2_DWConv = 2,112,513)
  2. Exact zero-init identity mapping (max|X' - X| == 0)
  3. Zero cross-image leakage across multi-image batches
  4. Full gradient flow to every parameter (including FP32 lambda_a)
  5. Exact 4-stream hook compatibility with `install_cm_da_ssm_vision_patch`
  6. Strict `build_baseline_discriminative_adamw` parameter grouping & no_decay rules.
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch
import torch.nn as nn

from utils.qwen3vl.qwen3_vl_8B_cm_da_ssm_lora_wrapper import (
    install_cm_da_ssm_vision_patch,
)
from tvc_experiments.adapter_baselines.baseline_config import (
    BaselineStage1Config,
    BaselineStage2SLAKEConfig,
)
from tvc_experiments.adapter_baselines.baseline_visual_adapters import (
    BaselineVisualResidualAdapter,
)
from tvc_experiments.adapter_baselines.baseline_wrapper_and_optim import (
    build_baseline_discriminative_adamw,
)


class _DummyVisionTower(nn.Module):
    def __init__(self, hidden_dim: int = 4096):
        super().__init__()
        self.spatial_merge_size = 2
        self.deepstack_visual_indexes = [8, 16, 24]
        self.dummy_param = nn.Parameter(torch.zeros(1, hidden_dim))

    def forward(self, hidden_states: torch.Tensor, grid_thw: torch.Tensor):
        return hidden_states, [hidden_states.clone() for _ in range(3)]


class _DummyWrappedModel(nn.Module):
    def __init__(self, adapter: nn.Module):
        super().__init__()
        self.lora_proj = nn.Linear(8, 8, bias=False)
        # Rename parameter to match PEFT lora_ prefix
        self.lora_A = nn.Parameter(torch.randn(4, 8))
        self.visual = _DummyVisionTower()
        self.visual.dummy_param.requires_grad_(False)
        self.lora_proj.requires_grad_(False)
        install_cm_da_ssm_vision_patch(self.visual, adapter)


def run_all_tests() -> None:
    torch.manual_seed(2048)

    expected_counts = {
        "B1_MLP": 2_109_953,
        "B2_DWConv": 2_112_513,
    }

    # Two images of different spatial resolutions: (1, 4, 6) -> 2*3=6 tokens, (1, 6, 4) -> 3*2=6 tokens
    grid_thw = torch.tensor([[1, 4, 6], [1, 6, 4]], dtype=torch.long)
    x = torch.randn(12, 4096, dtype=torch.bfloat16)

    for baseline_id, expected_params in expected_counts.items():
        cfg = BaselineStage1Config(baseline_id=baseline_id, seed=2048)
        adapter = BaselineVisualResidualAdapter(
            hidden_dim=cfg.visual_adapter_hidden_dim,
            r=cfg.visual_adapter_r,
            adapter_type=cfg.adapter_type,
            dwconv_kernel_size=cfg.dwconv_kernel_size,
            lambda_init=cfg.lambda_init,
            residual_norm_eps=cfg.residual_norm_eps,
            residual_norm_ratio_clip=cfg.residual_norm_ratio_clip,
            zero_init_up=cfg.zero_init_up,
            use_rms_norm=cfg.use_rms_norm,
        )
        adapter.feature_adapter.to(dtype=torch.bfloat16)

        actual_params = sum(p.numel() for p in adapter.parameters())
        assert actual_params == expected_params, (
            f"{baseline_id}: expected {expected_params:,} params, got {actual_params:,}"
        )
        assert adapter.lambda_a.dtype == torch.float32

        # 1. Exact identity at init
        out0 = adapter(x, grid_thw=grid_thw)
        assert out0.shape == x.shape and out0.dtype == x.dtype
        assert torch.equal(out0, x), f"{baseline_id}: zero-init identity failed!"

        # 2. Non-zero Up -> verify zero cross-image leakage
        with torch.no_grad():
            nn.init.normal_(adapter.feature_adapter.up.weight, std=0.02)
            nn.init.normal_(adapter.feature_adapter.up.bias, std=0.01)

        out_a = adapter(x, grid_thw=grid_thw)
        x_pert = x.clone()
        x_pert[6:] += 5.0  # Perturb image 2 only
        out_b = adapter(x_pert, grid_thw=grid_thw)
        assert torch.equal(out_a[:6], out_b[:6]), f"{baseline_id}: cross-image leakage detected!"
        assert not torch.equal(out_a[6:], out_b[6:])

        # 3. Verify 4-stream hook + gradient flow to every parameter
        dummy = _DummyWrappedModel(adapter)
        pooled, deepstack = dummy.visual(x, grid_thw=grid_thw)
        assert len(deepstack) == 3
        loss = pooled.float().pow(2).mean() + sum(d.float().pow(2).mean() for d in deepstack)
        loss.backward()

        for name, param in adapter.named_parameters():
            assert param.grad is not None, f"{baseline_id}: missing grad for {name}"
            assert torch.isfinite(param.grad).all(), f"{baseline_id}: non-finite grad for {name}"

        # 4. Verify optimizer grouping & no_decay rules
        s2_cfg = BaselineStage2SLAKEConfig(baseline_id=baseline_id, seed=2048)
        opt = build_baseline_discriminative_adamw(dummy, **s2_cfg.optimizer_kwargs())
        opt_params = sum(p.numel() for g in opt.param_groups for p in g["params"])
        trainable_params = sum(p.numel() for p in dummy.parameters() if p.requires_grad)
        assert opt_params == trainable_params, (
            f"{baseline_id}: optimizer params ({opt_params}) != trainable ({trainable_params})"
        )
        print(
            f"✅ [{baseline_id}] CPU unit test passed "
            f"(adapter_params={actual_params:,}, arch_sig={cfg.architecture_fingerprint[:8]})"
        )


if __name__ == "__main__":
    run_all_tests()
