"""Phase 2 Stage 2 Trainer: SLAKE T2.5 fine-tuning for B1_MLP & B2_DWConv.

Strictly inherits the matching baseline's Stage 1 MIMIC-CXR `final_weights`
(verifying `architecture.json`, LoRA SHA256, and `visual_adapter.pt` SHA256)
and trains with the exact SLAKE T2.5 recipe (4 epochs, global batch=16 on 4 GPUs,
save every 250 steps, CMDA-DLR learning rates).

Example usage (on remote node `server140`):
  # Pure CPU config + Stage 1 artifact check:
  python tvc_experiments/adapter_baselines/stage2_train_baseline_slake.py \
      --baseline_id B1_MLP --seed 2048 --check_config_only

  # Full Stage 2 SLAKE training (4-GPU DDP):
  CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --standalone --nproc_per_node=4 \
      tvc_experiments/adapter_baselines/stage2_train_baseline_slake.py \
      --baseline_id B1_MLP --seed 2048 --stage1_seed 2048 --run_tag main
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from tvc_experiments.adapter_baselines.baseline_config import (
    BASELINE_IDS,
    BaselineStage1Config,
    BaselineStage2SLAKEConfig,
)


STAGE2_BASELINE_FORMAT_VERSION = "CM-DA-SSM-TVC-BASELINE-STAGE2-SLAKE-V1"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="CM-DA-SSM TVC Phase 2 Stage 2 SLAKE Baseline Trainer"
    )
    parser.add_argument("--baseline_id", type=str, required=True, choices=BASELINE_IDS)
    parser.add_argument("--seed", type=int, default=2048)
    parser.add_argument("--stage1_seed", type=int, default=2048)
    parser.add_argument("--run_tag", type=str, default="main")
    parser.add_argument("--stage1_run_tag", type=str, default="main")
    parser.add_argument("--check_config_only", action="store_true")
    parser.add_argument("--check_data_only", action="store_true")
    parser.add_argument("--smoke_steps", type=int, default=0)
    parser.add_argument(
        "--gradient_accumulation_steps",
        type=int,
        default=None,
        help="Optional override to preserve global batch=16 when running on 2 GPUs (pass 2).",
    )
    parser.add_argument("--resume_from_checkpoint", type=str, default=None)
    args, _ = parser.parse_known_args()
    if args.smoke_steps < 0:
        raise ValueError("--smoke_steps must be >= 0.")
    if args.smoke_steps and args.resume_from_checkpoint:
        raise ValueError("Cannot combine --smoke_steps with --resume_from_checkpoint.")
    return args


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    try:
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _stage2_manifest(
    cfg: BaselineStage2SLAKEConfig,
    stage1_manifest: dict[str, Any],
    global_step: int,
    train_count: int,
) -> dict[str, Any]:
    return {
        "format_version": STAGE2_BASELINE_FORMAT_VERSION,
        "dataset": "SLAKE",
        "stage": "Stage2",
        "baseline_id": cfg.baseline_id,
        "ablation_id": cfg.ablation_id,
        "architecture_fingerprint": cfg.architecture_fingerprint,
        "architecture_parameters": cfg.architecture_parameters(),
        "stage1_weights_dir": cfg.stage1_weights_dir,
        "stage1_global_step": stage1_manifest.get("global_step"),
        "stage1_architecture_fingerprint": stage1_manifest.get("architecture_fingerprint"),
        "seed": cfg.seed,
        "stage1_seed": cfg.stage1_seed,
        "run_tag": cfg.run_tag,
        "stage1_run_tag": cfg.stage1_run_tag,
        "global_step": int(global_step),
        "train_sample_count": int(train_count),
    }


def save_stage2_baseline_sidecars(
    *,
    model: Any,
    directory: str | Path,
    cfg: BaselineStage2SLAKEConfig,
    stage1_manifest: dict[str, Any],
    global_step: int,
    train_count: int,
) -> None:
    import torch
    from utils.training.stage1_checkpoint_utils import get_visual_adapter

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    adapter = get_visual_adapter(model)
    if adapter is None:
        raise RuntimeError(f"[{cfg.baseline_id}] Missing visual.res_adapter during Stage 2 save.")

    state = {
        name: tensor.detach().cpu().contiguous().clone()
        for name, tensor in adapter.state_dict().items()
    }
    tmp = directory / f"visual_adapter.pt.tmp.{os.getpid()}"
    try:
        torch.save(state, tmp)
        os.replace(tmp, directory / "visual_adapter.pt")
    finally:
        tmp.unlink(missing_ok=True)

    metadata = _stage2_manifest(cfg, stage1_manifest, global_step, train_count)
    metadata["visual_adapter_sha256"] = _sha256(directory / "visual_adapter.pt")
    _write_json_atomic(directory / "stage2_manifest.json", metadata)


def _resolve_stage2_resume(
    cfg: BaselineStage2SLAKEConfig,
    output_dir: str,
    requested: str | None,
) -> str | None:
    root = Path(output_dir).resolve()
    checkpoints = sorted(
        (
            p for p in root.glob("checkpoint-*")
            if p.is_dir() and re.fullmatch(r"checkpoint-\d+", p.name)
        ),
        key=lambda p: int(p.name.rsplit("-", 1)[1]),
        reverse=True,
    )
    final_path = root / "final_weights"
    if requested is None:
        if checkpoints or final_path.exists():
            raise RuntimeError(
                f"Existing Stage 2 baseline artifacts in {root}. "
                "Use --resume_from_checkpoint auto or a new --run_tag."
            )
        return None

    if requested != "auto":
        candidate = Path(requested).resolve()
        if candidate.parent != root or candidate not in checkpoints:
            raise ValueError("Can only resume from a checkpoint-* inside this run's output_dir.")
        checkpoints = [candidate]

    for ckpt in checkpoints:
        manifest_path = ckpt / "stage2_manifest.json"
        adapter_path = ckpt / "visual_adapter.pt"
        if not manifest_path.is_file() or not adapter_path.is_file():
            continue
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if (
            manifest.get("format_version") != STAGE2_BASELINE_FORMAT_VERSION
            or manifest.get("architecture_fingerprint") != cfg.architecture_fingerprint
            or manifest.get("baseline_id") != cfg.baseline_id
            or manifest.get("seed") != cfg.seed
            or manifest.get("stage1_weights_dir") != cfg.stage1_weights_dir
        ):
            continue
        if manifest.get("visual_adapter_sha256") != _sha256(adapter_path):
            continue
        if any(not (ckpt / f).is_file() for f in ("trainer_state.json", "optimizer.pt", "scheduler.pt")):
            continue
        if not list(ckpt.glob("rng_state*.pth")):
            continue
        return str(ckpt)

    raise RuntimeError(f"No valid resumable Stage 2 baseline checkpoint found in {root}.")


def main() -> None:
    args = parse_args()
    cfg = BaselineStage2SLAKEConfig(
        baseline_id=args.baseline_id,
        seed=args.seed,
        stage1_seed=args.stage1_seed,
        run_tag=args.run_tag,
        stage1_run_tag=args.stage1_run_tag,
    )
    if args.gradient_accumulation_steps is not None:
        if args.gradient_accumulation_steps <= 0:
            raise ValueError("--gradient_accumulation_steps must be > 0.")
        cfg.gradient_accumulation_steps = int(args.gradient_accumulation_steps)

    print("\n" + "=" * 76)
    print(f"🚀 TVC Phase 2 Stage 2 · SLAKE T2.5 · {cfg.baseline_id} (seed={cfg.seed})")
    print(f"   Arch tag      : {cfg.architecture_tag}")
    print(f"   Arch sig      : {cfg.architecture_fingerprint}")
    print(f"   LR tag        : {cfg.lr_tag}")
    print(f"   Stage 1 source: {cfg.stage1_weights_dir}")
    print(f"   Stage 2 output: {cfg.output_dir}")
    print("=" * 76)

    if args.check_config_only:
        s1_dir = Path(cfg.stage1_weights_dir)
        if s1_dir.is_dir():
            from utils.training.stage1_checkpoint_utils import validate_stage1_artifacts
            s1_cfg = BaselineStage1Config(
                baseline_id=cfg.baseline_id,
                seed=cfg.stage1_seed,
                run_tag=cfg.stage1_run_tag,
                output_root=cfg.output_root,
                mimic_cxr_cache_prefix=cfg.stage1_mimic_cxr_cache_prefix,
            )
            s1_manifest = validate_stage1_artifacts(cfg=s1_cfg, directory=s1_dir)
            print(f"✅ Stage 1 checkpoint verified (step={s1_manifest.get('global_step')}).")
        else:
            print(f"ℹ️  Stage 1 weights not yet trained at {s1_dir} (expected before Stage 1 runs).")
        print("✅ Phase 2 Stage 2 config pre-check passed.")
        return

    import torch
    import torch.distributed as dist
    from transformers import Trainer, TrainerCallback

    from training.stage2_trainer_slake import (
        _load_lora_strict,
        build_training_args,
        load_train_data,
        set_seed,
    )
    from utils.data_tools.collator.slake.slake_datasets_train_collator import (
        SLAKETrainCollator,
    )
    from utils.ddp.ddp_utils import ddp_print
    from utils.qwen3vl.qwen3_vl_8B_quant_loader import Qwen3VLQuantizedLoader
    from utils.training.stage1_checkpoint_utils import (
        restore_visual_adapter_strict,
        validate_stage1_artifacts,
    )
    from tvc_experiments.adapter_baselines.baseline_wrapper_and_optim import (
        Qwen3VLLoraAndBaselineAdapterWrapper,
        build_baseline_discriminative_adamw,
        format_baseline_optimizer_groups,
    )

    set_seed(cfg.seed)

    # Strictly validate Stage 1 artifacts for this baseline before training
    s1_cfg = BaselineStage1Config(
        baseline_id=cfg.baseline_id,
        seed=cfg.stage1_seed,
        run_tag=cfg.stage1_run_tag,
        output_root=cfg.output_root,
        mimic_cxr_cache_prefix=cfg.stage1_mimic_cxr_cache_prefix,
    )
    stage1_manifest = validate_stage1_artifacts(cfg=s1_cfg, directory=cfg.stage1_weights_dir)
    if not stage1_manifest.get("is_final", False):
        raise RuntimeError("Stage 2 must inherit from Stage 1 final_weights.")

    train_dataset = load_train_data(cfg)
    if args.check_data_only:
        ddp_print(f"✅ SLAKE train data check passed: N={len(train_dataset)}", print_rank=cfg.print_rank)
        return

    local_rank = int(os.environ.get("LOCAL_RANK", "-1"))
    if local_rank >= 0:
        torch.cuda.set_device(local_rank)

    output_dir = (
        cfg.output_dir + f"_smoke_steps{args.smoke_steps}"
        if args.smoke_steps
        else cfg.output_dir
    )
    resume_dir = (
        None
        if args.smoke_steps
        else _resolve_stage2_resume(cfg, output_dir, args.resume_from_checkpoint)
    )
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    loader = Qwen3VLQuantizedLoader(
        model_path=cfg.model_name_or_path,
        processor_path=cfg.model_name_or_path,
        load_in_4bit=cfg.load_in_4bit,
        bnb_4bit_quant_type=cfg.bnb_4bit_quant_type,
        bnb_4bit_use_double_quant=cfg.bnb_4bit_use_double_quant,
        bnb_4bit_compute_dtype=cfg.bnb_4bit_compute_dtype,
        torch_dtype=cfg.torch_dtype,
        attn_implementation=cfg.attn_implementation,
        device_map={"": local_rank} if local_rank >= 0 else "auto",
    )
    base_model, processor = loader.load()
    processor.tokenizer.padding_side = "right"

    model = Qwen3VLLoraAndBaselineAdapterWrapper(**cfg.wrapper_kwargs()).wrap(base_model)

    # Strictly inherit Stage 1 LoRA + Visual Adapter
    stage1_dir = Path(cfg.stage1_weights_dir)
    _load_lora_strict(model, stage1_dir)
    restore_visual_adapter_strict(model, cfg=cfg, directory=stage1_dir)
    if resume_dir is not None:
        restore_visual_adapter_strict(model, cfg=cfg, directory=resume_dir)

    ddp_print(
        f"✅ Inherited Stage 1 ({cfg.baseline_id}) LoRA + Visual Adapter from {stage1_dir}",
        print_rank=cfg.print_rank,
    )

    collator = SLAKETrainCollator(
        processor=processor,
        cfg=cfg,
        biomed_transform=None,
        biomed_tokenizer=None,
    )
    training_args = build_training_args(
        cfg=cfg,
        output_dir=output_dir,
        smoke_steps=args.smoke_steps,
    )
    optimizer = build_baseline_discriminative_adamw(
        model,
        **cfg.optimizer_kwargs(training_args),
    )
    ddp_print(format_baseline_optimizer_groups(optimizer), print_rank=cfg.print_rank)

    class _SaveSidecarsCallback(TrainerCallback):
        def on_save(self, cb_args, state, control, **kwargs):
            if not state.is_world_process_zero:
                return control
            ckpt_dir = Path(cb_args.output_dir) / f"checkpoint-{state.global_step}"
            save_stage2_baseline_sidecars(
                model=kwargs["model"],
                directory=ckpt_dir,
                cfg=cfg,
                stage1_manifest=stage1_manifest,
                global_step=int(state.global_step),
                train_count=len(train_dataset),
            )
            return control

    callbacks = [] if args.smoke_steps else [_SaveSidecarsCallback()]

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        data_collator=collator,
        optimizers=(optimizer, None),
        callbacks=callbacks,
    )

    try:
        trainer.train(resume_from_checkpoint=resume_dir)
        if args.smoke_steps:
            ddp_print(
                f"✅ Stage 2 SLAKE smoke test passed ({args.smoke_steps} steps).",
                print_rank=cfg.print_rank,
            )
            return

        final_path = Path(output_dir) / "final_weights"
        trainer.save_model(str(final_path))
        if trainer.is_world_process_zero():
            processor.save_pretrained(str(final_path))
            save_stage2_baseline_sidecars(
                model=model,
                directory=final_path,
                cfg=cfg,
                stage1_manifest=stage1_manifest,
                global_step=int(trainer.state.global_step),
                train_count=len(train_dataset),
            )
            _write_json_atomic(final_path / "stage2_full_config.json", asdict(cfg))
            ddp_print(
                f"🎉 Phase 2 Stage 2 SLAKE ({cfg.baseline_id}) complete: "
                f"{trainer.state.global_step} steps -> {final_path}",
                print_rank=cfg.print_rank,
            )

        if dist.is_available() and dist.is_initialized():
            dist.barrier()
    finally:
        if dist.is_available() and dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
