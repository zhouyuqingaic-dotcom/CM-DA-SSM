"""Isolated configurations for Phase 2 visual adapter baselines (B1_MLP, B2_DWConv).

Strictly preserves the locked CM-DA-SSM A3 scaffold:
  - 4-stream shared injection (`pooler_output` + `deepstack_0/1/2`)
  - 256-D bottleneck (`hidden_dim=4096, r=16`)
  - Zero-initialized `SharedUp`
  - Per-image FP32 Capped RMS calibration (`eps=1e-6, rho_max=10.0`)
  - Learnable scalar `lambda = sigmoid(lambda_a)` with `lambda_init=0.4`
  - Identical 4-bit NF4 + BF16 QLoRA backbone (`r=64, alpha=128`)
  - Identical Stage 1 (MIMIC-CXR 160k) & Stage 2 (SLAKE T2.5) budgets and LRs
  - No BiomedCLIP (`requires_biomedclip=False`, matching A1)

All artifacts are isolated under `/home/yuqing/Models/CM_DA_SSM/TVC_AdapterBaselines`.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from dataclasses import dataclass, field
from typing import Any, Optional

from config.cm_da_ssm.ablation_config import validate_run_tag


BASELINE_IDS = (
    "B1_MLP",
    "B2_DWConv",
)

BASELINE_RULES: dict[str, dict[str, Any]] = {
    "B1_MLP": {
        "adapter_type": "mlp",
        "dwconv_kernel_size": 0,
        "enable_visual_adapter": True,
        "fusion_mode": "baseline_mlp",
        "lambda_mode": "learnable",
        "use_rms_norm": True,
        "requires_biomedclip": False,
    },
    "B2_DWConv": {
        "adapter_type": "dwconv2d",
        "dwconv_kernel_size": 3,
        "enable_visual_adapter": True,
        "fusion_mode": "baseline_dwconv2d",
        "lambda_mode": "learnable",
        "use_rms_norm": True,
        "requires_biomedclip": False,
    },
}

DEFAULT_BASELINE_OUTPUT_ROOT = "/home/yuqing/Models/CM_DA_SSM/TVC_AdapterBaselines"


@dataclass
class BaselineCommonConfig:
    """Shared locked architecture & path conventions for Phase 2 baselines."""

    baseline_id: str = "B1_MLP"
    seed: int = 2048
    print_rank: int = 0
    run_tag: str = "main"

    # Strictly isolated from locked mainline `/home/yuqing/Models/CM_DA_SSM/Stage*`
    output_root: str = DEFAULT_BASELINE_OUTPUT_ROOT

    # Locked Qwen3-VL / QLoRA settings (byte-identical to A3)
    model_name_or_path: str = "/home/yuqing/Models/Qwen3-VL-8B-Instruct"
    load_in_4bit: bool = True
    bnb_4bit_quant_type: str = "nf4"
    bnb_4bit_use_double_quant: bool = True
    bnb_4bit_compute_dtype: str = "bfloat16"
    torch_dtype: str = "bfloat16"
    attn_implementation: str = "flash_attention_2"
    gradient_checkpointing: bool = True

    lora_r: int = 64
    lora_alpha: int = 128
    lora_dropout: float = 0.05
    lora_target_modules: list[str] = field(
        default_factory=lambda: [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ]
    )

    # Locked visual adapter scaffold (byte-identical to A3)
    visual_adapter_hidden_dim: int = 4096
    visual_adapter_r: int = 16
    lambda_init: float = 0.4
    residual_norm_eps: float = 1e-6
    residual_norm_ratio_clip: float = 10.0
    zero_init_up: bool = True

    # Derived exclusively from baseline_id
    ablation_id: str = field(init=False)
    adapter_type: str = field(init=False)
    dwconv_kernel_size: int = field(init=False)
    enable_visual_adapter: bool = field(init=False)
    fusion_mode: str = field(init=False)
    lambda_mode: str = field(init=False)
    use_rms_norm: bool = field(init=False)
    requires_biomedclip: bool = field(init=False)
    adapt_pooled_tokens: bool = field(default=True, init=False)
    adapt_deepstack: bool = field(default=True, init=False)

    # Discriminative LR recipe (aligned with A3 CMDA-DLR)
    use_discriminative_lr: bool = True
    lr_recipe_name: str = "CMDA-DLR"
    learning_rate: float = 2e-5
    lora_learning_rate: float = 2e-5
    visual_core_learning_rate: float = 1e-4
    visual_projection_learning_rate: float = 1e-4
    lambda_learning_rate: float = 5e-5
    visual_norm_learning_rate: float = 2e-5
    weight_decay: float = 0.01

    # Compatibility fields expected by `stage1_checkpoint_utils._stage1_training_protocol`
    ssm_learning_rate: float = field(init=False)
    cm_radf_learning_rate: float = field(init=False)

    per_device_train_batch_size: int = 4
    gradient_accumulation_steps: int = 2
    num_train_epochs: float = 1.0
    max_steps: int = -1
    dataloader_num_workers: int = 12

    lr_scheduler_type: str = "cosine"
    warmup_steps: int = 200
    max_grad_norm: float = 1.0
    logging_steps: int = 10
    save_steps: int = 500
    save_total_limit: int = 2

    def __post_init__(self) -> None:
        if self.baseline_id not in BASELINE_RULES:
            raise ValueError(
                f"Unsupported baseline_id={self.baseline_id!r}; expected one of {BASELINE_IDS}"
            )
        self.ablation_id = self.baseline_id
        for key, value in BASELINE_RULES[self.baseline_id].items():
            setattr(self, key, value)

        self.ssm_learning_rate = float(self.visual_core_learning_rate)
        self.cm_radf_learning_rate = float(self.visual_core_learning_rate)
        self.validate_common()

    def validate_common(self) -> None:
        if self.visual_adapter_hidden_dim % self.visual_adapter_r != 0:
            raise ValueError("visual_adapter_hidden_dim must be divisible by visual_adapter_r.")
        if not math.isclose(float(self.lambda_init), 0.4, rel_tol=0.0, abs_tol=1e-12):
            raise ValueError("Phase 2 baselines must lock lambda_init=0.4 to match A3.")
        if self.zero_init_up is not True:
            raise ValueError("Phase 2 baselines must lock zero_init_up=True.")
        if self.requires_biomedclip is not False:
            raise ValueError("Phase 2 baselines (B1_MLP / B2_DWConv) do not use BiomedCLIP.")
        validate_run_tag(self.run_tag, "run_tag")

    @property
    def bottleneck_dim(self) -> int:
        return self.visual_adapter_hidden_dim // self.visual_adapter_r

    @property
    def ablation_rule(self) -> dict[str, Any]:
        return dict(BASELINE_RULES[self.baseline_id])

    def architecture_parameters(self) -> dict[str, Any]:
        return {
            "version": "CM-DA-SSM-TVC-AdapterBaseline-V1",
            "ablation_id": self.ablation_id,
            "baseline_id": self.baseline_id,
            "adapter_type": self.adapter_type,
            "dwconv_kernel_size": self.dwconv_kernel_size,
            "model_name_or_path": self.model_name_or_path,
            "lora_r": self.lora_r,
            "lora_alpha": self.lora_alpha,
            "lora_dropout": self.lora_dropout,
            "lora_target_modules": list(self.lora_target_modules),
            "enable_visual_adapter": self.enable_visual_adapter,
            "fusion_mode": self.fusion_mode,
            "lambda_mode": self.lambda_mode,
            "lambda_init": self.lambda_init,
            "use_rms_norm": self.use_rms_norm,
            "residual_norm_eps": self.residual_norm_eps,
            "residual_norm_ratio_clip": self.residual_norm_ratio_clip,
            "zero_init_up": self.zero_init_up,
            "hidden_dim": self.visual_adapter_hidden_dim,
            "r": self.visual_adapter_r,
            "adapt_pooled_tokens": self.adapt_pooled_tokens,
            "adapt_deepstack": self.adapt_deepstack,
        }

    @property
    def architecture_fingerprint(self) -> str:
        text = json.dumps(
            self.architecture_parameters(),
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]

    @staticmethod
    def _path_number(value: float | int) -> str:
        return f"{value:g}".replace(".", "p").replace("-", "m").replace("+", "")

    @staticmethod
    def _lr_number(value: float) -> str:
        mantissa, exp_text = f"{float(value):.12e}".split("e")
        mantissa = mantissa.rstrip("0").rstrip(".").replace(".", "p")
        exp = int(exp_text)
        return f"{mantissa}em{abs(exp)}" if exp < 0 else f"{mantissa}e{exp}"

    @property
    def architecture_tag(self) -> str:
        num = self._path_number
        core = (
            "AdaptFormerMLP"
            if self.adapter_type == "mlp"
            else f"ConvPassDWConv-K{self.dwconv_kernel_size}"
        )
        fragments = [
            self.baseline_id,
            f"{core}-H{self.visual_adapter_hidden_dim}-R{self.visual_adapter_r}",
            f"LambdaLearnInit{num(self.lambda_init)}",
            f"CappedRMS-Clip{num(self.residual_norm_ratio_clip)}-Eps{num(self.residual_norm_eps)}",
            "UpZero1-Pooled1-DeepStack1",
            f"LoRA-R{self.lora_r}-A{self.lora_alpha}-Drop{num(self.lora_dropout)}",
            "BioMedCLIP0",
            f"QLoRA-{self.bnb_4bit_quant_type}-{self.bnb_4bit_compute_dtype}",
            f"Sig{self.architecture_fingerprint[:8]}",
        ]
        return "_".join(fragments)

    @property
    def lr_tag(self) -> str:
        n = self._lr_number
        parts = [
            self.lr_recipe_name,
            f"LoRALR{n(self.lora_learning_rate)}",
            f"VisualProjLR{n(self.visual_projection_learning_rate)}",
        ]
        if self.adapter_type == "dwconv2d":
            parts.append(f"VisualCoreLR{n(self.visual_core_learning_rate)}")
        parts.extend([
            f"LambdaLR{n(self.lambda_learning_rate)}",
            f"VisualNormLR{n(self.visual_norm_learning_rate)}",
        ])
        return "_".join(parts)

    def wrapper_kwargs(self) -> dict[str, Any]:
        return {
            "baseline_id": self.baseline_id,
            "adapter_type": self.adapter_type,
            "dwconv_kernel_size": self.dwconv_kernel_size,
            "lora_r": self.lora_r,
            "lora_alpha": self.lora_alpha,
            "lora_dropout": self.lora_dropout,
            "lora_target_modules": list(self.lora_target_modules),
            "gradient_checkpointing": self.gradient_checkpointing,
            "visual_adapter_hidden_dim": self.visual_adapter_hidden_dim,
            "visual_adapter_r": self.visual_adapter_r,
            "lambda_init": self.lambda_init,
            "residual_norm_eps": self.residual_norm_eps,
            "residual_norm_ratio_clip": self.residual_norm_ratio_clip,
            "zero_init_up": self.zero_init_up,
            "use_rms_norm": self.use_rms_norm,
        }

    def optimizer_kwargs(self, training_args=None) -> dict[str, Any]:
        return {
            "baseline_id": self.baseline_id,
            "lora_learning_rate": self.lora_learning_rate,
            "visual_core_learning_rate": self.visual_core_learning_rate,
            "visual_projection_learning_rate": self.visual_projection_learning_rate,
            "lambda_learning_rate": self.lambda_learning_rate,
            "visual_norm_learning_rate": self.visual_norm_learning_rate,
            "weight_decay": self.weight_decay,
            "adam_beta1": getattr(training_args, "adam_beta1", 0.9),
            "adam_beta2": getattr(training_args, "adam_beta2", 0.999),
            "adam_epsilon": getattr(training_args, "adam_epsilon", 1e-8),
        }

    def stage1_manifest(self) -> dict[str, Any]:
        return {
            "ablation_id": self.ablation_id,
            "baseline_id": self.baseline_id,
            "architecture_fingerprint": self.architecture_fingerprint,
            "architecture_parameters": self.architecture_parameters(),
            "seed": self.seed,
            "run_tag": self.run_tag,
        }

    def assert_compatible_stage1_manifest(self, manifest: dict[str, Any]) -> None:
        if not isinstance(manifest, dict):
            raise ValueError("Stage 1 manifest must be a dict.")
        if manifest.get("ablation_id") != self.ablation_id:
            raise ValueError(
                f"Stage 1 baseline mismatch: expected={self.ablation_id}, found={manifest.get('ablation_id')}"
            )
        if manifest.get("architecture_fingerprint") != self.architecture_fingerprint:
            raise ValueError("Stage 1 architecture_fingerprint mismatch.")
        if manifest.get("architecture_parameters") != self.architecture_parameters():
            raise ValueError("Stage 1 full architecture_parameters mismatch.")


@dataclass
class BaselineStage1Config(BaselineCommonConfig):
    """Stage 1 MIMIC-CXR 160k alignment config for B1_MLP / B2_DWConv."""

    mimic_cxr_root: str = "/home/yuqing/Datas/mimic-cxr-jpg-2.1.0"
    mimic_cxr_metadata_csv: str = "/home/yuqing/Datas/mimic-cxr-jpg-2.1.0/mimic-cxr-2.0.0-metadata.csv.gz"
    mimic_cxr_image_root: str = "/home/yuqing/Datas/mimic-cxr-jpg-2.1.0/files"
    mimic_cxr_report_root: str = "/home/yuqing/Datas/mimic-cxr-jpg-2.1.0/reports"
    mimic_cxr_target_section: str = "impression"
    mimic_cxr_load_report: bool = True
    mimic_cxr_view_positions: Optional[list[str]] = None
    mimic_cxr_drop_empty_target: bool = True
    mimic_cxr_cache_dir: str = "/home/yuqing/Datas/mimic-cxr-jpg-2.1.0/cache"
    mimic_cxr_use_indices_cache: bool = True
    mimic_cxr_rebuild_indices_cache: bool = False
    mimic_cxr_cache_prefix: str = "mimic_cxr_train_clean_v2_screen160k_seed2048"
    mimic_cxr_instruction_suffix: str = (
        "Act as an expert radiologist. "
        "Carefully analyze this chest radiograph and provide a comprehensive clinical interpretation."
    )
    mimic_cxr_max_size: int = 1024
    max_mimic_cxr_train_samples: Optional[int] = None
    biomed_condition_text_mode: str = "fixed_instruction"

    output_dir: str = field(init=False)
    final_weights_dir: str = field(init=False)

    def __post_init__(self) -> None:
        super().__post_init__()
        self.output_dir = os.path.join(
            self.output_root,
            "Stage1_MIMIC_CXR",
            self.mimic_cxr_cache_prefix,
            self.architecture_tag,
            self.lr_tag,
            f"seed_{self.seed}",
            f"run_{self.run_tag}",
        )
        self.final_weights_dir = os.path.join(self.output_dir, "final_weights")


@dataclass
class BaselineStage2SLAKEConfig(BaselineCommonConfig):
    """Stage 2 SLAKE T2.5 config for B1_MLP / B2_DWConv (aligned with A3 s2048)."""

    dataset_name: str = "slake"
    stage1_seed: int = 2048
    stage1_run_tag: str = "main"
    stage1_mimic_cxr_cache_prefix: str = "mimic_cxr_train_clean_v2_screen160k_seed2048"

    slake_train_json_path: str = "/home/yuqing/Datas/SLAKE/Slake1.0/train.json"
    slake_val_json_path: str = "/home/yuqing/Datas/SLAKE/Slake1.0/validate.json"
    slake_test_json_path: str = "/home/yuqing/Datas/SLAKE/Slake1.0/test.json"
    slake_image_root: str = "/home/yuqing/Datas/SLAKE/Slake1.0/imgs"
    slake_max_size: int = 1024
    slake_instruction_suffix: str = (
        "Answer the question briefly and directly based on the image. "
        "Use a short medical term or phrase when possible. "
        "For yes/no questions, answer with yes or no. "
        "Do not add unnecessary explanation."
    )
    max_slake_train_samples: Optional[int] = None
    biomed_condition_text_mode: str = "question"

    # Exact SLAKE T2.5 recipe (matches config/slake/stage2_train_config_slake.py)
    per_device_train_batch_size: int = 4
    gradient_accumulation_steps: int = 1
    num_train_epochs: float = 4.0
    warmup_steps: int = 100
    save_steps: int = 250
    save_total_limit: int = 20
    dataloader_num_workers: int = 8
    max_steps: int = -1

    learning_rate: float = 1e-5
    lora_learning_rate: float = 1e-5
    visual_core_learning_rate: float = 3e-5
    visual_projection_learning_rate: float = 3e-5
    lambda_learning_rate: float = 5e-5
    visual_norm_learning_rate: float = 1e-5

    stage1_weights_dir: str = field(init=False)
    output_dir: str = field(init=False)

    def __post_init__(self) -> None:
        super().__post_init__()
        validate_run_tag(self.stage1_run_tag, "stage1_run_tag")

        s1_cfg = BaselineStage1Config(
            baseline_id=self.baseline_id,
            seed=self.stage1_seed,
            run_tag=self.stage1_run_tag,
            output_root=self.output_root,
            mimic_cxr_cache_prefix=self.stage1_mimic_cxr_cache_prefix,
        )
        self.stage1_weights_dir = s1_cfg.final_weights_dir
        self.output_dir = os.path.join(
            self.output_root,
            "Stage2_slake",
            self.architecture_tag,
            f"from_Stage1_seed_{self.stage1_seed}",
            self.lr_tag,
            f"seed_{self.seed}",
            f"run_{self.run_tag}",
        )


@dataclass
class BaselineEvalSLAKEConfig(BaselineStage2SLAKEConfig):
    """SLAKE Validation & Held-out Test config for Phase 2 baselines."""

    test_checkpoint_mode: str = "best_validation"
    eval_final_weights_only: bool = False
    strict_only: bool = False
    max_new_tokens: int = 64
    do_sample: bool = False
    temperature: float = 0.0
    per_device_eval_batch_size: int = 4
    dataloader_num_workers: int = 4

    eval_output_root: str = field(init=False)
    stage2_run_dir: str = field(init=False)
    eval_run_dir: str = field(init=False)
    validation_output_dir: str = field(init=False)
    test_output_dir: str = field(init=False)
    best_checkpoint_path: str = field(init=False)

    def __post_init__(self) -> None:
        super().__post_init__()
        self.eval_output_root = os.path.join(self.output_root, "Eval_SLAKE")
        self.stage2_run_dir = self.output_dir
        rel = os.path.relpath(self.stage2_run_dir, self.output_root)
        self.eval_run_dir = os.path.join(self.eval_output_root, rel)
        self.validation_output_dir = os.path.join(self.eval_run_dir, "validation")
        self.test_output_dir = os.path.join(self.eval_run_dir, "test")
        self.best_checkpoint_path = os.path.join(
            self.validation_output_dir, "best_checkpoint.json"
        )
