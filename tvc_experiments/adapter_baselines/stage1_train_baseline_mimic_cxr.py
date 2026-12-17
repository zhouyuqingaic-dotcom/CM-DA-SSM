"""Phase 2 Stage 1 Trainer: MIMIC-CXR 160k alignment for B1_MLP & B2_DWConv.

Strictly mirrors `training/stage1_trainer_mimic_cxr.py` (160k subset, 4-GPU DDP,
global batch=32, 1 epoch, cosine LR, strict visual_adapter.pt + architecture.json
sidecars) while isolating all outputs under `/home/yuqing/Models/CM_DA_SSM/TVC_AdapterBaselines/`.

Example usage (on remote node `server140`):
  # Pure CPU config check:
  python tvc_experiments/adapter_baselines/stage1_train_baseline_mimic_cxr.py \
      --baseline_id B1_MLP --seed 2048 --check_config_only

  # 4-GPU DDP smoke test (2 steps, isolated _smoke_steps2):
  CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --standalone --nproc_per_node=4 \
      tvc_experiments/adapter_baselines/stage1_train_baseline_mimic_cxr.py \
      --baseline_id B1_MLP --seed 2048 --smoke_steps 2

  # Full Stage 1 training (4-GPU DDP):
  CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --standalone --nproc_per_node=4 \
      tvc_experiments/adapter_baselines/stage1_train_baseline_mimic_cxr.py \
      --baseline_id B1_MLP --seed 2048 --run_tag main
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from tvc_experiments.adapter_baselines.baseline_config import (
    BASELINE_IDS,
    BaselineStage1Config,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="CM-DA-SSM TVC Phase 2 Stage 1 MIMIC-CXR Baseline Trainer"
    )
    parser.add_argument("--baseline_id", type=str, required=True, choices=BASELINE_IDS)
    parser.add_argument("--seed", type=int, default=2048)
    parser.add_argument("--run_tag", type=str, default="main")
    parser.add_argument("--check_config_only", action="store_true")
    parser.add_argument(
        "--smoke_steps",
        type=int,
        default=0,
        help="Run N optimizer steps in an isolated _smoke_stepsN directory without publishing final_weights.",
    )
    parser.add_argument(
        "--gradient_accumulation_steps",
        type=int,
        default=None,
        help="Optional override to preserve global batch=32 when running on 2 GPUs (pass 4).",
    )
    parser.add_argument(
        "--resume_from_checkpoint",
        type=str,
        default=None,
        help="Optional resume path or 'auto' within this baseline's output_dir.",
    )
    args, _ = parser.parse_known_args()
    if args.smoke_steps < 0:
        raise ValueError("--smoke_steps must be >= 0.")
    if args.smoke_steps and args.resume_from_checkpoint:
        raise ValueError("Cannot combine --smoke_steps with --resume_from_checkpoint.")
    return args


def main() -> None:
    args = parse_args()
    cfg = BaselineStage1Config(
        baseline_id=args.baseline_id,
        seed=args.seed,
        run_tag=args.run_tag,
    )
    if args.gradient_accumulation_steps is not None:
        if args.gradient_accumulation_steps <= 0:
            raise ValueError("--gradient_accumulation_steps must be > 0.")
        cfg.gradient_accumulation_steps = int(args.gradient_accumulation_steps)

    print("\n" + "=" * 76)
    print(f"🚀 TVC Phase 2 Stage 1 · MIMIC-CXR 160k · {cfg.baseline_id} (seed={cfg.seed})")
    print(f"   Adapter type : {cfg.adapter_type} (kernel={cfg.dwconv_kernel_size})")
    print(f"   Arch tag     : {cfg.architecture_tag}")
    print(f"   Arch sig     : {cfg.architecture_fingerprint}")
    print(f"   LR tag       : {cfg.lr_tag}")
    print(f"   BioMedCLIP   : {cfg.requires_biomedclip}")
    print(f"   Output dir   : {cfg.output_dir}")
    print(f"   Final weights: {cfg.final_weights_dir}")
    print("=" * 76)

    if args.check_config_only:
        print("✅ Phase 2 Stage 1 config pre-check passed.")
        return

    import torch
    import torch.distributed as dist
    from transformers import Trainer

    from training.stage1_trainer_mimic_cxr import (
        build_stage1_collator,
        build_training_arguments,
        check_same_dataset_across_ranks,
        initialize_distributed,
        load_dataset_rank0_first,
        rank_barrier,
        set_seed,
    )
    from utils.ddp.ddp_utils import ddp_print
    from utils.qwen3vl.qwen3_vl_8B_quant_loader import Qwen3VLQuantizedLoader
    from utils.training.stage1_checkpoint_utils import (
        create_stage1_checkpoint_callback,
        fingerprint_train_dataset,
        is_global_main_process,
        resolve_resume_checkpoint,
        restore_visual_adapter_strict,
        save_stage1_artifacts,
    )
    from tvc_experiments.adapter_baselines.baseline_wrapper_and_optim import (
        Qwen3VLLoraAndBaselineAdapterWrapper,
        build_baseline_discriminative_adamw,
        format_baseline_optimizer_groups,
    )

    local_rank, rank, world_size = initialize_distributed()
    set_seed(cfg.seed)
    ddp_print(
        f"🌐 DDP initialized: rank={rank}, local_rank={local_rank}, world_size={world_size}",
        print_rank=cfg.print_rank,
    )

    try:
        train_dataset = load_dataset_rank0_first(cfg, rank=rank)
        train_sample_digest = fingerprint_train_dataset(train_dataset)
        check_same_dataset_across_ranks(train_sample_digest)
        ddp_print(
            f"📦 MIMIC-CXR dataset verified across ranks: N={len(train_dataset)}, "
            f"digest={train_sample_digest[:12]}",
            print_rank=cfg.print_rank,
        )

        output_dir = (
            cfg.output_dir + f"_smoke_steps{args.smoke_steps}"
            if args.smoke_steps
            else cfg.output_dir
        )
        resume_dir = (
            None
            if args.smoke_steps
            else resolve_resume_checkpoint(
                cfg=cfg,
                output_dir=output_dir,
                requested=args.resume_from_checkpoint,
                expected_train_sample_count=len(train_dataset),
                expected_train_sample_digest=train_sample_digest,
            )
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

        if resume_dir is not None:
            restore_visual_adapter_strict(model, cfg=cfg, directory=resume_dir)
            ddp_print(
                f"♻️  Restored Stage 1 visual_adapter.pt from {resume_dir}",
                print_rank=cfg.print_rank,
            )

        collator = build_stage1_collator(
            cfg=cfg,
            processor=processor,
            biomed_transform=None,
            biomed_tokenizer=None,
        )

        training_args = build_training_arguments(cfg)
        training_args.output_dir = output_dir
        if args.smoke_steps:
            training_args.max_steps = args.smoke_steps
            training_args.logging_steps = 1
            training_args.save_strategy = "no"

        optimizer = build_baseline_discriminative_adamw(
            model,
            **cfg.optimizer_kwargs(training_args),
        )
        ddp_print(format_baseline_optimizer_groups(optimizer), print_rank=cfg.print_rank)

        callbacks = (
            []
            if args.smoke_steps
            else [
                create_stage1_checkpoint_callback(
                    cfg=cfg,
                    train_sample_count=len(train_dataset),
                    train_sample_digest=train_sample_digest,
                )
            ]
        )

        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=train_dataset,
            data_collator=collator,
            optimizers=(optimizer, None),
            callbacks=callbacks,
        )

        trainer.train(resume_from_checkpoint=resume_dir)

        if args.smoke_steps:
            ddp_print(
                f"✅ Stage 1 smoke test passed ({args.smoke_steps} steps). No formal final_weights saved.",
                print_rank=cfg.print_rank,
            )
            return

        final_dir = Path(cfg.final_weights_dir)
        final_dir.mkdir(parents=True, exist_ok=True)
        trainer.save_model(str(final_dir))

        if is_global_main_process(trainer):
            processor.save_pretrained(str(final_dir))
            save_stage1_artifacts(
                model=model,
                cfg=cfg,
                directory=final_dir,
                global_step=int(trainer.state.global_step),
                train_sample_count=len(train_dataset),
                is_final=True,
                train_sample_digest=train_sample_digest,
            )
            ddp_print(
                f"🎉 Phase 2 Stage 1 ({cfg.baseline_id}) complete: "
                f"{trainer.state.global_step} steps -> {final_dir}",
                print_rank=cfg.print_rank,
            )

        rank_barrier()
    finally:
        if dist.is_available() and dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
