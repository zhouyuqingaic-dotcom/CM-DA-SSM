"""Qwen3-VL + QLoRA + 4-Stream Baseline Visual Adapter Wrapper & Discriminative AdamW.

Directly reuses mainline `install_cm_da_ssm_vision_patch` and
`Qwen3VLLoraAndCMDASSMWrapper._patch_forward_to_drop_biomed_kwargs` without
modifying any mainline files.
"""

from __future__ import annotations

from collections import defaultdict
from typing import List

import torch
import torch.nn as nn

from utils.ddp.ddp_utils import ddp_print
from utils.qwen3vl.qwen3_vl_8B_cm_da_ssm_lora_wrapper import (
    Qwen3VLLoraAndCMDASSMWrapper,
    install_cm_da_ssm_vision_patch,
)
from tvc_experiments.adapter_baselines.baseline_visual_adapters import (
    BaselineVisualResidualAdapter,
)


COMPONENT_ORDER = (
    "lora",
    "visual_core",
    "visual_projection",
    "lambda",
    "visual_norm",
)


class Qwen3VLLoraAndBaselineAdapterWrapper:
    """Identical QLoRA + 4-stream visual hook wrapper for B1_MLP and B2_DWConv."""

    def __init__(
        self,
        *,
        baseline_id: str,
        adapter_type: str,
        dwconv_kernel_size: int,
        lora_r: int,
        lora_alpha: int,
        lora_dropout: float,
        lora_target_modules: List[str],
        gradient_checkpointing: bool,
        visual_adapter_hidden_dim: int = 4096,
        visual_adapter_r: int = 16,
        lambda_init: float = 0.4,
        residual_norm_eps: float = 1e-6,
        residual_norm_ratio_clip: float = 10.0,
        zero_init_up: bool = True,
        use_rms_norm: bool = True,
    ) -> None:
        self.baseline_id = baseline_id
        self.adapter_type = adapter_type
        self.dwconv_kernel_size = int(dwconv_kernel_size)
        self.lora_r = lora_r
        self.lora_alpha = lora_alpha
        self.lora_dropout = lora_dropout
        self.lora_target_modules = list(lora_target_modules)
        self.gradient_checkpointing = bool(gradient_checkpointing)
        self.visual_adapter_hidden_dim = int(visual_adapter_hidden_dim)
        self.visual_adapter_r = int(visual_adapter_r)
        self.lambda_init = float(lambda_init)
        self.residual_norm_eps = float(residual_norm_eps)
        self.residual_norm_ratio_clip = float(residual_norm_ratio_clip)
        self.zero_init_up = bool(zero_init_up)
        self.use_rms_norm = bool(use_rms_norm)

    def wrap(self, model: nn.Module) -> nn.Module:
        from peft import (
            LoraConfig,
            get_peft_model,
            prepare_model_for_kbit_training,
        )

        # 1. Prepare QLoRA + LoRA (byte-identical to Qwen3VLLoraAndCMDASSMWrapper)
        model = prepare_model_for_kbit_training(
            model,
            use_gradient_checkpointing=self.gradient_checkpointing,
            gradient_checkpointing_kwargs={"use_reentrant": False},
        )
        if hasattr(model, "config"):
            model.config.use_cache = False

        peft_model = get_peft_model(
            model,
            LoraConfig(
                r=self.lora_r,
                lora_alpha=self.lora_alpha,
                target_modules=self.lora_target_modules,
                lora_dropout=self.lora_dropout,
                bias="none",
                task_type="CAUSAL_LM",
            ),
        )
        if hasattr(peft_model, "enable_input_require_grads"):
            peft_model.enable_input_require_grads()

        # 2. Locate Qwen3-VL Vision Tower
        vision_tower = peft_model.base_model.model.model.visual
        ref_param = next(vision_tower.parameters(), None)
        if ref_param is None:
            raise RuntimeError("Vision Tower has no parameters for device/dtype detection.")

        adapter_device = ref_param.device
        adapter_dtype = (
            ref_param.dtype if ref_param.is_floating_point() else torch.bfloat16
        )

        # 3. Instantiate controlled baseline visual adapter (keep lambda_a FP32)
        visual_adapter = BaselineVisualResidualAdapter(
            hidden_dim=self.visual_adapter_hidden_dim,
            r=self.visual_adapter_r,
            adapter_type=self.adapter_type,
            dwconv_kernel_size=self.dwconv_kernel_size,
            lambda_init=self.lambda_init,
            residual_norm_eps=self.residual_norm_eps,
            residual_norm_ratio_clip=self.residual_norm_ratio_clip,
            zero_init_up=self.zero_init_up,
            use_rms_norm=self.use_rms_norm,
        )
        visual_adapter = visual_adapter.to(device=adapter_device)
        visual_adapter.feature_adapter.to(dtype=adapter_dtype)

        # 4. Mount 4-stream shared hook via mainline install_cm_da_ssm_vision_patch
        install_cm_da_ssm_vision_patch(
            vision_tower=vision_tower,
            visual_adapter=visual_adapter,
        )

        # 5. Drop any unused biomed kwargs cleanly (no BiomedCLIP loaded)
        Qwen3VLLoraAndCMDASSMWrapper._patch_forward_to_drop_biomed_kwargs(peft_model)

        adapter_param_count = sum(p.numel() for p in visual_adapter.parameters())
        ddp_print(
            f"\n✨ [TVC Phase 2 · {self.baseline_id}] Mounted 4-stream shared "
            f"{self.adapter_type} adapter ({adapter_param_count:,} params, "
            f"R={self.visual_adapter_r}, lambda_init={self.lambda_init}, "
            f"CappedRMS={self.use_rms_norm}, BioMedCLIP=False)."
        )
        if hasattr(peft_model, "print_trainable_parameters"):
            peft_model.print_trainable_parameters()

        return peft_model


def _collect_norm_param_ids(model: nn.Module) -> set[int]:
    norm_ids: set[int] = set()
    for module in model.modules():
        if isinstance(module, (nn.LayerNorm, nn.GroupNorm, nn.BatchNorm1d, nn.BatchNorm2d)):
            for p in module.parameters(recurse=False):
                norm_ids.add(id(p))
    return norm_ids


def build_baseline_discriminative_adamw(
    model: nn.Module,
    *,
    baseline_id: str,
    lora_learning_rate: float,
    visual_core_learning_rate: float,
    visual_projection_learning_rate: float,
    lambda_learning_rate: float,
    visual_norm_learning_rate: float,
    weight_decay: float = 0.01,
    adam_beta1: float = 0.9,
    adam_beta2: float = 0.999,
    adam_epsilon: float = 1e-8,
) -> torch.optim.AdamW:
    """Strictly group every trainable parameter matching CM-DA-SSM CMDA-DLR rules."""
    lr_by_component = {
        "lora": float(lora_learning_rate),
        "visual_core": float(visual_core_learning_rate),
        "visual_projection": float(visual_projection_learning_rate),
        "lambda": float(lambda_learning_rate),
        "visual_norm": float(visual_norm_learning_rate),
    }

    norm_ids = _collect_norm_param_ids(model)
    buckets: dict[tuple[str, bool], list[nn.Parameter]] = defaultdict(list)
    unclassified: list[str] = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue

        if "lora_" in name and "res_adapter" not in name:
            component = "lora"
            no_decay = name.endswith(".bias")
        elif ".res_adapter." in name or name.startswith("res_adapter."):
            relative = (
                name.split(".res_adapter.", 1)[1]
                if ".res_adapter." in name
                else name[len("res_adapter."):]
            )
            if relative == "lambda_a":
                component = "lambda"
            elif relative.startswith("feature_adapter.dwconv."):
                component = "visual_core"
            elif relative.startswith(("feature_adapter.down.", "feature_adapter.up.")):
                component = "visual_projection"
            elif relative.startswith(("feature_adapter.ln_in.", "feature_adapter.ln_fuse.")):
                component = "visual_norm"
            else:
                unclassified.append(name)
                continue

            if id(param) in norm_ids:
                component = "visual_norm"
            no_decay = (
                id(param) in norm_ids
                or name.endswith(".bias")
                or relative == "lambda_a"
            )
        else:
            unclassified.append(name)
            continue

        buckets[(component, no_decay)].append(param)

    if unclassified:
        raise RuntimeError(
            f"[{baseline_id}] Unexpected unfrozen/unclassified trainable parameters: "
            f"{unclassified[:10]}"
        )

    required_components = {"lora", "visual_projection", "lambda", "visual_norm"}
    if baseline_id == "B2_DWConv":
        required_components.add("visual_core")
    present_components = {comp for comp, _ in buckets}
    missing = required_components - present_components
    if missing:
        raise RuntimeError(f"[{baseline_id}] Missing expected optimizer parameter groups: {missing}")

    param_groups = []
    for comp in COMPONENT_ORDER:
        for no_decay in (False, True):
            params = buckets.get((comp, no_decay))
            if not params:
                continue
            param_groups.append(
                {
                    "params": params,
                    "lr": lr_by_component[comp],
                    "weight_decay": 0.0 if no_decay else float(weight_decay),
                    "component": comp,
                    "decay_mode": "no_decay" if no_decay else "decay",
                }
            )

    return torch.optim.AdamW(
        param_groups,
        lr=float(lora_learning_rate),
        betas=(float(adam_beta1), float(adam_beta2)),
        eps=float(adam_epsilon),
    )


def format_baseline_optimizer_groups(optimizer: torch.optim.Optimizer) -> str:
    lines = ["📊 [Baseline Discriminative AdamW Parameter Groups]"]
    total = 0
    for idx, group in enumerate(optimizer.param_groups):
        count = sum(p.numel() for p in group["params"])
        total += count
        lines.append(
            f"   Group {idx:2d} | {group.get('component', '?'):17s} | "
            f"{group.get('decay_mode', '?'):8s} | lr={group['lr']:.2e} | "
            f"wd={group['weight_decay']:.3f} | params={count:,}"
        )
    lines.append(f"   Total trainable parameters in optimizer: {total:,}")
    return "\n".join(lines)
