"""Phase 1B: Controlled computational overhead benchmark (A0 vs. A3 on SLAKE).

Measures on identical hardware, identical real SLAKE inputs (max_size=1024),
and identical batch configurations:
  1. Inference Prefill latency (ms/img) at bs=1 and bs=4
  2. Inference Full Generation latency (do_sample=False, max_new_tokens=64, ms/img)
  3. Fine-grained A3 component breakdown:
       - Single-pass frozen BiomedCLIP forward (ms/img)
       - 4-stream shared visual adapter (pooler_output + deepstack_0/1/2:
         4D-SSM + CM-RADF + SharedDown/Up + FP32 Capped RMS) (ms/img)
  4. Peak GPU VRAM (allocated & reserved, GB) for both Inference and Training
  5. Single-step Training latency (ms/step: forward + backward + optimizer.step)
     aligned with Stage 2 SLAKE (`bs=4`, `grad_accum=1`, `gradient_checkpointing=True`,
     Discriminative AdamW).

When run with `--ablation both` (default), spawns clean isolated subprocesses for
A0 and A3 sequentially on the same GPU to prevent allocator/VRAM contamination,
then merges results into `overhead_summary.json` with exact A3-vs-A0 deltas.

Strictly read-only with respect to all locked checkpoints under `/home/yuqing/Models/CM_DA_SSM`.

Example usage (on remote GPU node `server140`):
  # Pure CPU config check:
  python tvc_experiments/efficiency/benchmark_a0_vs_a3_overhead.py --check_config_only

  # Smoke test:
  CUDA_VISIBLE_DEVICES=4 python tvc_experiments/efficiency/benchmark_a0_vs_a3_overhead.py \
      --ablation both --infer_batch_sizes 1,4 \
      --warmup_batches 1 --measure_batches 2 \
      --train_warmup_steps 1 --train_measure_steps 2 \
      --output_dir /home/yuqing/Models/CM_DA_SSM/Eval_TVC_Efficiency_smoke

  # Full benchmark (ensure target GPU is completely idle):
  CUDA_VISIBLE_DEVICES=4 python tvc_experiments/efficiency/benchmark_a0_vs_a3_overhead.py \
      --ablation both --infer_batch_sizes 1,4 \
      --warmup_batches 5 --measure_batches 25 \
      --train_warmup_steps 5 --train_measure_steps 25
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import statistics
import subprocess
import sys
import types
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DEFAULT_OUTPUT_DIR = "/home/yuqing/Models/CM_DA_SSM/Eval_TVC_Efficiency"
STREAM_NAMES = ("pooled", "deepstack_0", "deepstack_1", "deepstack_2")


def parse_cli_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="CM-DA-SSM TVC Phase 1B: A0 vs. A3 Compute Overhead Benchmark"
    )
    parser.add_argument(
        "--ablation",
        type=str,
        default="both",
        choices=("A0", "A3", "both"),
        help="Benchmark A0, A3, or both sequentially in isolated subprocesses.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=2048,
        help="Locked Stage 2 SLAKE seed for checkpoint lookup (default 2048).",
    )
    parser.add_argument(
        "--infer_batch_sizes",
        type=str,
        default="1,4",
        help="Comma-separated inference batch sizes to benchmark (default '1,4').",
    )
    parser.add_argument(
        "--warmup_batches",
        type=int,
        default=5,
        help="Number of warmup batches before timed inference (default 5).",
    )
    parser.add_argument(
        "--measure_batches",
        type=int,
        default=25,
        help="Number of timed batches per inference setting (default 25).",
    )
    parser.add_argument(
        "--train_batch_size",
        type=int,
        default=4,
        help="Training batch size per GPU (default 4, aligned with SLAKE Stage 2).",
    )
    parser.add_argument(
        "--train_warmup_steps",
        type=int,
        default=5,
        help="Warmup optimization steps before timed training benchmark (default 5).",
    )
    parser.add_argument(
        "--train_measure_steps",
        type=int,
        default=25,
        help="Timed optimization steps for training benchmark (default 25).",
    )
    parser.add_argument(
        "--num_workers",
        type=int,
        default=4,
        help="DataLoader workers for batch preparation (default 4).",
    )
    parser.add_argument(
        "--no_load_checkpoint",
        action="store_true",
        help="Benchmark freshly initialized A0/A3 architecture without loading Stage 2 weights.",
    )
    parser.add_argument(
        "--skip_training",
        action="store_true",
        help="Run inference benchmark only (skip training step benchmark).",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=DEFAULT_OUTPUT_DIR,
        help="Isolated output directory for overhead JSON reports.",
    )
    parser.add_argument(
        "--check_config_only",
        action="store_true",
        help="Pure CPU validation of configs and imports without loading GPU weights.",
    )
    args = parser.parse_args()
    batch_sizes = [int(x.strip()) for x in args.infer_batch_sizes.split(",") if x.strip()]
    if not batch_sizes or any(bs <= 0 for bs in batch_sizes):
        raise ValueError(f"Invalid --infer_batch_sizes: {args.infer_batch_sizes!r}")
    args.parsed_infer_batch_sizes = batch_sizes
    if args.warmup_batches < 0 or args.measure_batches <= 0:
        raise ValueError("warmup_batches must be >= 0 and measure_batches must be > 0.")
    if args.train_batch_size <= 0 or args.train_warmup_steps < 0 or args.train_measure_steps <= 0:
        raise ValueError("Invalid training benchmark step/batch parameters.")
    return args


def _bytes_to_gb(num_bytes: int) -> float:
    return float(num_bytes) / (1024.0 ** 3)


def _mean_std(values: list[float]) -> dict[str, float]:
    if not values:
        return {"mean": 0.0, "std": 0.0, "min": 0.0, "max": 0.0}
    return {
        "mean": float(statistics.mean(values)),
        "std": float(statistics.stdev(values)) if len(values) > 1 else 0.0,
        "min": float(min(values)),
        "max": float(max(values)),
    }


def _resolve_slake_eval_config(ablation_id: str, seed: int):
    from config.slake.stage2_eval_config_slake import Stage2EvalConfig

    return Stage2EvalConfig(
        ablation_id=ablation_id,
        seed=seed,
        stage1_seed=seed,
        run_tag="main",
        stage1_run_tag="main",
    )


def _resolve_best_checkpoint(cfg: Any) -> Path:
    """Read-only lookup of the Val-selected best Stage 2 SLAKE checkpoint."""
    from evaling.stage2_validate_checkpoints_slake import validate_stage2_checkpoint

    best_path = Path(cfg.best_checkpoint_path)
    if best_path.is_file():
        best = json.loads(best_path.read_text(encoding="utf-8"))
        candidate = Path(best["selected_checkpoint_path"]).resolve()
        validate_stage2_checkpoint(candidate, cfg)
        return candidate

    final_path = Path(cfg.stage2_run_dir) / "final_weights"
    validate_stage2_checkpoint(final_path, cfg)
    return final_path.resolve()


class _CudaEventCollector:
    """Non-invasive CUDA event collector for A3 BiomedCLIP and 4-stream adapter timing."""

    def __init__(self) -> None:
        self.enabled: bool = False
        self.biomed_events: list[tuple[Any, Any]] = []
        self.adapter_events: list[tuple[Any, Any]] = []

    def reset(self) -> None:
        self.biomed_events.clear()
        self.adapter_events.clear()

    def collect_ms(self) -> dict[str, Any]:
        """Must be called AFTER torch.cuda.synchronize()."""
        biomed_ms = sum(s.elapsed_time(e) for s, e in self.biomed_events)
        per_stream = [s.elapsed_time(e) for s, e in self.adapter_events]
        adapter_total_ms = sum(per_stream)
        return {
            "biomed_ms": float(biomed_ms),
            "adapter_total_ms": float(adapter_total_ms),
            "adapter_call_count": len(per_stream),
            "adapter_per_stream_ms": [float(x) for x in per_stream],
        }


def _install_a3_event_timers(model: Any, collector: _CudaEventCollector):
    """Wrap A3's res_adapter.forward and biomed_extractor.forward with CUDA event timers."""
    import torch
    from utils.training.stage1_checkpoint_utils import get_visual_adapter

    restorers: list[tuple[Any, str, Any]] = []

    adapter = get_visual_adapter(model)
    if adapter is not None:
        orig_adapter_forward = adapter.forward

        def timed_adapter_forward(self, *args, **kwargs):
            if not collector.enabled:
                return orig_adapter_forward(*args, **kwargs)
            ev_start = torch.cuda.Event(enable_timing=True)
            ev_end = torch.cuda.Event(enable_timing=True)
            ev_start.record()
            out = orig_adapter_forward(*args, **kwargs)
            ev_end.record()
            collector.adapter_events.append((ev_start, ev_end))
            return out

        adapter.forward = types.MethodType(timed_adapter_forward, adapter)
        restorers.append((adapter, "forward", orig_adapter_forward))

    if hasattr(model, "biomed_extractor") and model.biomed_extractor is not None:
        biomed = model.biomed_extractor
        orig_biomed_forward = biomed.forward

        def timed_biomed_forward(self, *args, **kwargs):
            if not collector.enabled:
                return orig_biomed_forward(*args, **kwargs)
            ev_start = torch.cuda.Event(enable_timing=True)
            ev_end = torch.cuda.Event(enable_timing=True)
            ev_start.record()
            out = orig_biomed_forward(*args, **kwargs)
            ev_end.record()
            collector.biomed_events.append((ev_start, ev_end))
            return out

        biomed.forward = types.MethodType(timed_biomed_forward, biomed)
        restorers.append((biomed, "forward", orig_biomed_forward))

    def restore() -> None:
        for obj, attr, orig in restorers:
            setattr(obj, attr, orig)

    return restore


def _build_model(
    cfg: Any,
    *,
    checkpoint: Path | None,
    for_training: bool,
):
    """Construct A0 or A3 model identically to mainline eval/train scripts."""
    from utils.qwen3vl.qwen3_vl_8B_quant_loader import Qwen3VLQuantizedLoader
    from utils.qwen3vl.qwen3_vl_8B_cm_da_ssm_lora_wrapper import (
        Qwen3VLLoraAndCMDASSMWrapper,
    )
    from training.stage2_trainer_slake import _load_lora_strict
    from utils.training.stage1_checkpoint_utils import restore_visual_adapter_strict
    from evaling.stage2_validate_checkpoints_slake import _install_generation_forward

    loader = Qwen3VLQuantizedLoader(
        model_path=cfg.model_name_or_path,
        processor_path=cfg.model_name_or_path,
        load_in_4bit=cfg.load_in_4bit,
        bnb_4bit_quant_type=cfg.bnb_4bit_quant_type,
        bnb_4bit_use_double_quant=cfg.bnb_4bit_use_double_quant,
        bnb_4bit_compute_dtype=cfg.bnb_4bit_compute_dtype,
        torch_dtype=cfg.torch_dtype,
        attn_implementation=cfg.attn_implementation,
        device_map={"": 0},
    )
    base_model, processor = loader.load()
    processor.tokenizer.padding_side = "right" if for_training else "left"

    biomed_extractor = biomed_transform = biomed_tokenizer = None
    if cfg.requires_biomedclip:
        from utils.biomedclip.biomed_clip_loader import load_biomedclip
        biomed_extractor, biomed_transform, biomed_tokenizer = load_biomedclip(
            biomedclip_path=cfg.biomedclip_path,
            print_rank=0,
        )

    kwargs = cfg.wrapper_kwargs(biomed_extractor=biomed_extractor)
    kwargs["gradient_checkpointing"] = bool(for_training and cfg.gradient_checkpointing)
    model = Qwen3VLLoraAndCMDASSMWrapper(**kwargs).wrap(base_model)

    if checkpoint is not None:
        _load_lora_strict(model, checkpoint)
        restore_visual_adapter_strict(model, cfg=cfg, directory=checkpoint)

    if for_training:
        model.config.use_cache = False
        model.train()
        if hasattr(model, "biomed_extractor") and model.biomed_extractor is not None:
            model.biomed_extractor.eval()
            model.biomed_extractor.requires_grad_(False)
    else:
        model.requires_grad_(False)
        if hasattr(model, "gradient_checkpointing_disable"):
            model.gradient_checkpointing_disable()
        model.config.use_cache = True
        model.eval()
        if cfg.requires_biomedclip:
            _install_generation_forward(model)

    return model, processor, biomed_transform, biomed_tokenizer


def _count_parameters(model: Any) -> dict[str, int]:
    from utils.training.stage1_checkpoint_utils import get_visual_adapter

    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    adapter = get_visual_adapter(model)
    adapter_params = sum(p.numel() for p in adapter.parameters()) if adapter is not None else 0
    biomed_params = (
        sum(p.numel() for p in model.biomed_extractor.parameters())
        if hasattr(model, "biomed_extractor") and model.biomed_extractor is not None
        else 0
    )
    return {
        "total_params_loaded_module": int(total),
        "trainable_params": int(trainable),
        "visual_adapter_params": int(adapter_params),
        "frozen_biomedclip_params": int(biomed_params),
    }


def _prepare_eval_batches(
    cfg: Any,
    processor: Any,
    biomed_transform: Any,
    biomed_tokenizer: Any,
    *,
    batch_size: int,
    total_batches: int,
    num_workers: int,
) -> list[tuple[dict[str, Any], list[dict[str, Any]]]]:
    """Pre-collate a fixed deterministic slice of real SLAKE test samples (CPU)."""
    from torch.utils.data import DataLoader, Subset
    from datas.slake_datasets import SLAKEDataset
    from utils.data_tools.collator.slake.slake_datasets_eval_collator import (
        SLAKEEvalCollator,
    )

    dataset: Any = SLAKEDataset(
        json_path=cfg.slake_test_json_path,
        image_root=cfg.slake_image_root,
    )
    needed_samples = min(len(dataset), total_batches * batch_size)
    subset = Subset(dataset, range(needed_samples))
    collator = SLAKEEvalCollator(
        processor=processor,
        cfg=cfg,
        biomed_transform=biomed_transform,
        biomed_tokenizer=biomed_tokenizer,
    )
    loader = DataLoader(
        subset,
        batch_size=batch_size,
        collate_fn=collator,
        num_workers=num_workers,
        shuffle=False,
        drop_last=True,
    )
    batches = list(loader)
    if len(batches) < total_batches:
        raise RuntimeError(
            f"Requested {total_batches} eval batches of size {batch_size}, got {len(batches)}."
        )
    return batches[:total_batches]


def _prepare_train_batches(
    cfg: Any,
    processor: Any,
    biomed_transform: Any,
    biomed_tokenizer: Any,
    *,
    batch_size: int,
    total_steps: int,
    num_workers: int,
) -> list[dict[str, Any]]:
    """Pre-collate a fixed deterministic slice of real SLAKE train samples (CPU)."""
    from torch.utils.data import DataLoader, Subset
    from datas.slake_datasets import SLAKEDataset
    from utils.data_tools.collator.slake.slake_datasets_train_collator import (
        SLAKETrainCollator,
    )
    from utils.data_tools.prompt_cleaning.slake_answer_cleaning import (
        slake_answer_train_cleaning,
    )

    raw = SLAKEDataset(
        json_path=cfg.slake_train_json_path,
        image_root=cfg.slake_image_root,
    )
    needed_samples = total_steps * batch_size
    valid_indices: list[int] = []
    for i in range(len(raw)):
        if slake_answer_train_cleaning(str(raw[i]["answer"])):
            valid_indices.append(i)
            if len(valid_indices) >= needed_samples:
                break

    subset = Subset(raw, valid_indices)
    collator = SLAKETrainCollator(
        processor=processor,
        cfg=cfg,
        biomed_transform=biomed_transform,
        biomed_tokenizer=biomed_tokenizer,
    )
    loader = DataLoader(
        subset,
        batch_size=batch_size,
        collate_fn=collator,
        num_workers=num_workers,
        shuffle=False,
        drop_last=True,
    )
    batches = list(loader)
    if len(batches) < total_steps:
        raise RuntimeError(
            f"Requested {total_steps} train batches of size {batch_size}, got {len(batches)}."
        )
    return batches[:total_steps]


def _run_prefill_step(
    model: Any,
    vision: Any,
    cfg: Any,
    inputs: dict[str, Any],
    device: Any,
) -> None:
    """Execute one visual + LLM prefill forward pass (aligned with eval generation entry)."""
    import torch
    batch_inputs = {
        k: v.to(device, non_blocking=False) if isinstance(v, torch.Tensor) else v
        for k, v in inputs.items()
    }
    if cfg.requires_biomedclip:
        vision.current_biomed_img_feat = None
        vision.current_biomed_txt_feat = None
    try:
        if cfg.requires_biomedclip:
            image = batch_inputs.pop("biomed_image_tensors")
            text = batch_inputs.pop("biomed_text_tokens")
            biomed_model = model.biomed_extractor
            ref_param = next(biomed_model.parameters())
            image = image.to(ref_param.device, dtype=ref_param.dtype)
            text = text.to(ref_param.device)
            image_feat, text_feat = biomed_model(image, text)
            vision.current_biomed_img_feat = image_feat.detach()
            vision.current_biomed_txt_feat = text_feat.detach()
        else:
            batch_inputs.pop("biomed_image_tensors", None)
            batch_inputs.pop("biomed_text_tokens", None)

        _ = model(**batch_inputs, use_cache=False)
    finally:
        if cfg.requires_biomedclip:
            vision.current_biomed_img_feat = None
            vision.current_biomed_txt_feat = None


def _run_generate_step(
    model: Any,
    vision: Any,
    cfg: Any,
    inputs: dict[str, Any],
    device: Any,
) -> int:
    """Execute full greedy generation (do_sample=False, max_new_tokens=64) and return total new tokens."""
    import torch
    batch_inputs = {
        k: v.to(device, non_blocking=False) if isinstance(v, torch.Tensor) else v
        for k, v in inputs.items()
    }
    if cfg.requires_biomedclip:
        vision.current_biomed_img_feat = None
        vision.current_biomed_txt_feat = None
    try:
        if cfg.requires_biomedclip:
            image = batch_inputs.pop("biomed_image_tensors")
            text = batch_inputs.pop("biomed_text_tokens")
            biomed_model = model.biomed_extractor
            ref_param = next(biomed_model.parameters())
            image = image.to(ref_param.device, dtype=ref_param.dtype)
            text = text.to(ref_param.device)
            image_feat, text_feat = biomed_model(image, text)
            vision.current_biomed_img_feat = image_feat.detach()
            vision.current_biomed_txt_feat = text_feat.detach()
        else:
            batch_inputs.pop("biomed_image_tensors", None)
            batch_inputs.pop("biomed_text_tokens", None)

        generated = model.generate(
            **batch_inputs,
            max_new_tokens=cfg.max_new_tokens,
            do_sample=False,
        )
        new_tokens_total = sum(
            int(out_ids.shape[0] - in_ids.shape[0])
            for in_ids, out_ids in zip(batch_inputs["input_ids"], generated)
        )
        return new_tokens_total
    finally:
        if cfg.requires_biomedclip:
            vision.current_biomed_img_feat = None
            vision.current_biomed_txt_feat = None


def benchmark_single_ablation(
    ablation_id: str,
    args: argparse.Namespace,
) -> dict[str, Any]:
    """Run inference and training overhead benchmarks for a single ablation (A0 or A3)."""
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("Phase 1B benchmark requires a CUDA GPU on server140.")

    cfg = _resolve_slake_eval_config(ablation_id, args.seed)
    checkpoint = None if args.no_load_checkpoint else _resolve_best_checkpoint(cfg)

    gpu_name = torch.cuda.get_device_name(0)
    print(f"\n{'=' * 76}")
    print(f"🚀 Phase 1B Benchmark · {ablation_id} · GPU={gpu_name}")
    print(f"   Checkpoint: {checkpoint if checkpoint else 'fresh_init (no checkpoint)'}")
    print(f"{'=' * 76}")

    # =========================================================================
    # Part 1: Inference Benchmark (Prefill + Full Generate, per batch_size)
    # =========================================================================
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    model, processor, biomed_transform, biomed_tokenizer = _build_model(
        cfg, checkpoint=checkpoint, for_training=False
    )
    torch.cuda.synchronize()
    static_infer_mem = {
        "allocated_gb": round(_bytes_to_gb(torch.cuda.memory_allocated()), 4),
        "reserved_gb": round(_bytes_to_gb(torch.cuda.memory_reserved()), 4),
    }

    vision = model.base_model.model.model.visual
    device = next(vision.parameters()).device
    collector = _CudaEventCollector()
    restore_timers = _install_a3_event_timers(model, collector)

    inference_results: dict[str, Any] = {}
    try:
        total_batches = args.warmup_batches + args.measure_batches
        for bs in args.parsed_infer_batch_sizes:
            print(
                f"⏱️  [{ablation_id}] Preparing {total_batches} SLAKE test batches "
                f"(bs={bs}, warmup={args.warmup_batches}, measure={args.measure_batches})..."
            )
            batches = _prepare_eval_batches(
                cfg,
                processor,
                biomed_transform,
                biomed_tokenizer,
                batch_size=bs,
                total_batches=total_batches,
                num_workers=args.num_workers,
            )

            # --- 1A. Prefill Benchmark ---
            prefill_ms_per_img: list[float] = []
            prefill_biomed_ms_per_img: list[float] = []
            prefill_adapter_ms_per_img: list[float] = []
            prefill_stream_ms_per_img: dict[str, list[float]] = {k: [] for k in STREAM_NAMES}

            with torch.inference_mode():
                for idx in range(args.warmup_batches):
                    collector.enabled = False
                    _run_prefill_step(model, vision, cfg, batches[idx][0], device)
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()

                for idx in range(args.warmup_batches, total_batches):
                    collector.reset()
                    collector.enabled = True
                    ev_s = torch.cuda.Event(enable_timing=True)
                    ev_e = torch.cuda.Event(enable_timing=True)
                    ev_s.record()
                    _run_prefill_step(model, vision, cfg, batches[idx][0], device)
                    ev_e.record()
                    torch.cuda.synchronize()
                    collector.enabled = False

                    total_ms = float(ev_s.elapsed_time(ev_e))
                    comp = collector.collect_ms()
                    prefill_ms_per_img.append(total_ms / bs)
                    prefill_biomed_ms_per_img.append(comp["biomed_ms"] / bs)
                    prefill_adapter_ms_per_img.append(comp["adapter_total_ms"] / bs)
                    if comp["adapter_call_count"] == len(STREAM_NAMES):
                        for s_name, s_ms in zip(STREAM_NAMES, comp["adapter_per_stream_ms"]):
                            prefill_stream_ms_per_img[s_name].append(s_ms / bs)

            prefill_peak_alloc_gb = _bytes_to_gb(torch.cuda.max_memory_allocated())
            prefill_peak_res_gb = _bytes_to_gb(torch.cuda.max_memory_reserved())

            # --- 1B. Full Generation Benchmark (do_sample=False, max_new_tokens=64) ---
            gen_ms_per_img: list[float] = []
            gen_biomed_ms_per_img: list[float] = []
            gen_adapter_ms_per_img: list[float] = []
            gen_new_tokens_per_img: list[float] = []
            gen_ms_per_token: list[float] = []

            with torch.inference_mode():
                for idx in range(args.warmup_batches):
                    collector.enabled = False
                    _run_generate_step(model, vision, cfg, batches[idx][0], device)
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()

                for idx in range(args.warmup_batches, total_batches):
                    collector.reset()
                    collector.enabled = True
                    ev_s = torch.cuda.Event(enable_timing=True)
                    ev_e = torch.cuda.Event(enable_timing=True)
                    ev_s.record()
                    new_toks = _run_generate_step(model, vision, cfg, batches[idx][0], device)
                    ev_e.record()
                    torch.cuda.synchronize()
                    collector.enabled = False

                    total_ms = float(ev_s.elapsed_time(ev_e))
                    comp = collector.collect_ms()
                    gen_ms_per_img.append(total_ms / bs)
                    gen_biomed_ms_per_img.append(comp["biomed_ms"] / bs)
                    gen_adapter_ms_per_img.append(comp["adapter_total_ms"] / bs)
                    gen_new_tokens_per_img.append(new_toks / bs)
                    if new_toks > 0:
                        gen_ms_per_token.append(total_ms / new_toks)

            gen_peak_alloc_gb = _bytes_to_gb(torch.cuda.max_memory_allocated())
            gen_peak_res_gb = _bytes_to_gb(torch.cuda.max_memory_reserved())

            inference_results[f"bs{bs}"] = {
                "batch_size": bs,
                "warmup_batches": args.warmup_batches,
                "measure_batches": args.measure_batches,
                "prefill": {
                    "latency_ms_per_img": _mean_std(prefill_ms_per_img),
                    "biomedclip_ms_per_img": _mean_std(prefill_biomed_ms_per_img),
                    "adapter_4stream_ms_per_img": _mean_std(prefill_adapter_ms_per_img),
                    "adapter_per_stream_ms_per_img": {
                        k: _mean_std(v) for k, v in prefill_stream_ms_per_img.items() if v
                    },
                    "peak_vram_allocated_gb": round(prefill_peak_alloc_gb, 4),
                    "peak_vram_reserved_gb": round(prefill_peak_res_gb, 4),
                },
                "generate": {
                    "latency_ms_per_img": _mean_std(gen_ms_per_img),
                    "biomedclip_ms_per_img": _mean_std(gen_biomed_ms_per_img),
                    "adapter_4stream_ms_per_img": _mean_std(gen_adapter_ms_per_img),
                    "avg_new_tokens_per_img": _mean_std(gen_new_tokens_per_img),
                    "latency_ms_per_new_token": _mean_std(gen_ms_per_token),
                    "peak_vram_allocated_gb": round(gen_peak_alloc_gb, 4),
                    "peak_vram_reserved_gb": round(gen_peak_res_gb, 4),
                },
            }
            print(
                f"✅ [{ablation_id} bs={bs}] "
                f"Prefill={inference_results[f'bs{bs}']['prefill']['latency_ms_per_img']['mean']:.2f} ms/img "
                f"(BiomedCLIP={inference_results[f'bs{bs}']['prefill']['biomedclip_ms_per_img']['mean']:.2f}, "
                f"4-Stream Adapter={inference_results[f'bs{bs}']['prefill']['adapter_4stream_ms_per_img']['mean']:.2f}) | "
                f"Generate={inference_results[f'bs{bs}']['generate']['latency_ms_per_img']['mean']:.2f} ms/img | "
                f"Peak VRAM={gen_peak_alloc_gb:.2f} GB"
            )
    finally:
        restore_timers()
        del model
        del processor
        gc.collect()
        torch.cuda.empty_cache()

    # =========================================================================
    # Part 2: Single-Step Training Benchmark (bs=4, grad_ckpt=True, Discr. AdamW)
    # =========================================================================
    training_results: dict[str, Any] | None = None
    param_counts: dict[str, int] = {}

    if not args.skip_training:
        from utils.training.discriminative_optimizer import build_discriminative_adamw

        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

        model, processor, biomed_transform, biomed_tokenizer = _build_model(
            cfg, checkpoint=checkpoint, for_training=True
        )
        param_counts = _count_parameters(model)
        optimizer = build_discriminative_adamw(model, **cfg.optimizer_kwargs())

        device = next(model.base_model.model.model.visual.parameters()).device
        collector = _CudaEventCollector()
        restore_timers = _install_a3_event_timers(model, collector)

        total_train_steps = args.train_warmup_steps + args.train_measure_steps
        print(
            f"🏋️  [{ablation_id}] Preparing {total_train_steps} SLAKE train batches "
            f"(bs={args.train_batch_size}, warmup={args.train_warmup_steps}, "
            f"measure={args.train_measure_steps}, grad_ckpt={cfg.gradient_checkpointing})..."
        )
        train_batches = _prepare_train_batches(
            cfg,
            processor,
            biomed_transform,
            biomed_tokenizer,
            batch_size=args.train_batch_size,
            total_steps=total_train_steps,
            num_workers=args.num_workers,
        )

        step_total_ms: list[float] = []
        step_fwd_ms: list[float] = []
        step_bwd_ms: list[float] = []
        step_opt_ms: list[float] = []
        step_biomed_ms: list[float] = []
        step_adapter_fwd_ms: list[float] = []
        trainable_params = [p for p in model.parameters() if p.requires_grad]

        try:
            for step_idx in range(total_train_steps):
                batch = {
                    k: v.to(device, non_blocking=False) if isinstance(v, torch.Tensor) else v
                    for k, v in train_batches[step_idx].items()
                }
                is_timed = step_idx >= args.train_warmup_steps
                if step_idx == args.train_warmup_steps:
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()

                optimizer.zero_grad(set_to_none=True)

                if not is_timed:
                    collector.enabled = False
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        outputs = model(**batch)
                        loss = outputs.loss
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(trainable_params, cfg.max_grad_norm)
                    optimizer.step()
                    continue

                collector.reset()
                ev_t0 = torch.cuda.Event(enable_timing=True)
                ev_t1 = torch.cuda.Event(enable_timing=True)
                ev_t2 = torch.cuda.Event(enable_timing=True)
                ev_t3 = torch.cuda.Event(enable_timing=True)

                collector.enabled = True
                ev_t0.record()
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    outputs = model(**batch)
                    loss = outputs.loss
                ev_t1.record()
                # Disable forward-only subcomponent timer before backward so any
                # activation recomputation does not double-count forward subcomponents.
                collector.enabled = False

                loss.backward()
                ev_t2.record()

                torch.nn.utils.clip_grad_norm_(trainable_params, cfg.max_grad_norm)
                optimizer.step()
                ev_t3.record()
                torch.cuda.synchronize()

                comp = collector.collect_ms()
                step_fwd_ms.append(float(ev_t0.elapsed_time(ev_t1)))
                step_bwd_ms.append(float(ev_t1.elapsed_time(ev_t2)))
                step_opt_ms.append(float(ev_t2.elapsed_time(ev_t3)))
                step_total_ms.append(float(ev_t0.elapsed_time(ev_t3)))
                step_biomed_ms.append(comp["biomed_ms"])
                step_adapter_fwd_ms.append(comp["adapter_total_ms"])

            train_peak_alloc_gb = _bytes_to_gb(torch.cuda.max_memory_allocated())
            train_peak_res_gb = _bytes_to_gb(torch.cuda.max_memory_reserved())

            training_results = {
                "batch_size": args.train_batch_size,
                "gradient_accumulation_steps": 1,
                "gradient_checkpointing": bool(cfg.gradient_checkpointing),
                "warmup_steps": args.train_warmup_steps,
                "measure_steps": args.train_measure_steps,
                "total_step_ms": _mean_std(step_total_ms),
                "forward_ms": _mean_std(step_fwd_ms),
                "backward_ms": _mean_std(step_bwd_ms),
                "optimizer_step_ms": _mean_std(step_opt_ms),
                "biomedclip_fwd_ms_per_step": _mean_std(step_biomed_ms),
                "adapter_4stream_fwd_ms_per_step": _mean_std(step_adapter_fwd_ms),
                "peak_vram_allocated_gb": round(train_peak_alloc_gb, 4),
                "peak_vram_reserved_gb": round(train_peak_res_gb, 4),
            }
            print(
                f"✅ [{ablation_id} Train bs={args.train_batch_size}] "
                f"Step={training_results['total_step_ms']['mean']:.2f} ms/step "
                f"(fwd={training_results['forward_ms']['mean']:.2f}, "
                f"bwd={training_results['backward_ms']['mean']:.2f}, "
                f"opt={training_results['optimizer_step_ms']['mean']:.2f}) | "
                f"Peak VRAM={train_peak_alloc_gb:.2f} GB"
            )
        finally:
            restore_timers()
            del optimizer
            del model
            del processor
            gc.collect()
            torch.cuda.empty_cache()

    return {
        "ablation_id": ablation_id,
        "seed": args.seed,
        "checkpoint": str(checkpoint) if checkpoint else None,
        "gpu_name": gpu_name,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", "unset"),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "max_size": cfg.slake_max_size,
        "max_new_tokens": cfg.max_new_tokens,
        "do_sample": False,
        "static_inference_vram": static_infer_mem,
        "param_counts": param_counts,
        "inference": inference_results,
        "training": training_results,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }


def _pct_delta(a3_val: float, a0_val: float) -> float:
    if a0_val == 0:
        return 0.0
    return (a3_val - a0_val) / a0_val * 100.0


def _build_comparison_summary(a0: dict[str, Any], a3: dict[str, Any]) -> dict[str, Any]:
    """Compute exact A3-vs-A0 absolute and percentage overhead deltas."""
    infer_deltas: dict[str, Any] = {}
    for bs_key in a0["inference"]:
        if bs_key not in a3["inference"]:
            continue
        p0 = a0["inference"][bs_key]["prefill"]
        p3 = a3["inference"][bs_key]["prefill"]
        g0 = a0["inference"][bs_key]["generate"]
        g3 = a3["inference"][bs_key]["generate"]
        infer_deltas[bs_key] = {
            "prefill_delta_ms_per_img": round(
                p3["latency_ms_per_img"]["mean"] - p0["latency_ms_per_img"]["mean"], 3
            ),
            "prefill_delta_pct": round(
                _pct_delta(p3["latency_ms_per_img"]["mean"], p0["latency_ms_per_img"]["mean"]), 2
            ),
            "generate_delta_ms_per_img": round(
                g3["latency_ms_per_img"]["mean"] - g0["latency_ms_per_img"]["mean"], 3
            ),
            "generate_delta_pct": round(
                _pct_delta(g3["latency_ms_per_img"]["mean"], g0["latency_ms_per_img"]["mean"]), 2
            ),
            "peak_vram_allocated_delta_gb": round(
                g3["peak_vram_allocated_gb"] - g0["peak_vram_allocated_gb"], 4
            ),
            "peak_vram_allocated_delta_pct": round(
                _pct_delta(g3["peak_vram_allocated_gb"], g0["peak_vram_allocated_gb"]), 2
            ),
        }

    train_delta = None
    if a0.get("training") and a3.get("training"):
        t0 = a0["training"]
        t3 = a3["training"]
        train_delta = {
            "step_delta_ms": round(
                t3["total_step_ms"]["mean"] - t0["total_step_ms"]["mean"], 3
            ),
            "step_delta_pct": round(
                _pct_delta(t3["total_step_ms"]["mean"], t0["total_step_ms"]["mean"]), 2
            ),
            "peak_vram_allocated_delta_gb": round(
                t3["peak_vram_allocated_gb"] - t0["peak_vram_allocated_gb"], 4
            ),
            "peak_vram_allocated_delta_pct": round(
                _pct_delta(t3["peak_vram_allocated_gb"], t0["peak_vram_allocated_gb"]), 2
            ),
        }

    return {
        "hardware": a3["gpu_name"],
        "torch_version": a3["torch_version"],
        "cuda_version": a3["cuda_version"],
        "A0": a0,
        "A3": a3,
        "deltas": {
            "inference": infer_deltas,
            "training": train_delta,
        },
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }


def _print_comparison_markdown(summary: dict[str, Any]) -> None:
    a0 = summary["A0"]
    a3 = summary["A3"]
    print("\n" + "=" * 100)
    print(f"Phase 1B Overhead Comparison ({summary['hardware']}, Ready for RECORD.md Section 5.2)")
    print("=" * 100)
    for bs_key in a0["inference"]:
        if bs_key not in a3["inference"]:
            continue
        p0, g0 = a0["inference"][bs_key]["prefill"], a0["inference"][bs_key]["generate"]
        p3, g3 = a3["inference"][bs_key]["prefill"], a3["inference"][bs_key]["generate"]
        d = summary["deltas"]["inference"][bs_key]
        print(f"\n### Inference ({bs_key}, SLAKE Test max_size=1024)")
        print(
            "| Variant / Component | Prefill (ms/img) | Full Generate (ms/img) | "
            "Avg New Tokens | Peak VRAM Alloc (GB) | Overhead vs. A0 |"
        )
        print("|---|---:|---:|---:|---:|---|")
        print(
            f"| A0 (LoRA-Only) | {p0['latency_ms_per_img']['mean']:.2f} ± {p0['latency_ms_per_img']['std']:.2f} | "
            f"{g0['latency_ms_per_img']['mean']:.2f} ± {g0['latency_ms_per_img']['std']:.2f} | "
            f"{g0['avg_new_tokens_per_img']['mean']:.2f} | {g0['peak_vram_allocated_gb']:.2f} | Baseline |"
        )
        print(
            f"| A3 (CM-DA-SSM) | {p3['latency_ms_per_img']['mean']:.2f} ± {p3['latency_ms_per_img']['std']:.2f} | "
            f"{g3['latency_ms_per_img']['mean']:.2f} ± {g3['latency_ms_per_img']['std']:.2f} | "
            f"{g3['avg_new_tokens_per_img']['mean']:.2f} | {g3['peak_vram_allocated_gb']:.2f} | "
            f"Prefill +{d['prefill_delta_ms_per_img']:.2f}ms ({d['prefill_delta_pct']:+.2f}%), "
            f"Gen +{d['generate_delta_ms_per_img']:.2f}ms ({d['generate_delta_pct']:+.2f}%), "
            f"VRAM {d['peak_vram_allocated_delta_gb']:+.2f}GB |"
        )
        print(
            f"|   ↳ Frozen BiomedCLIP (1×/img) | {p3['biomedclip_ms_per_img']['mean']:.2f} | "
            f"{g3['biomedclip_ms_per_img']['mean']:.2f} | — | — | once per image-question |"
        )
        print(
            f"|   ↳ 4-Stream Adapter (4D-SSM+CM-RADF+RMS) | {p3['adapter_4stream_ms_per_img']['mean']:.2f} | "
            f"{g3['adapter_4stream_ms_per_img']['mean']:.2f} | — | — | 4 streams total |"
        )

    if summary["deltas"]["training"] is not None:
        t0, t3 = a0["training"], a3["training"]
        td = summary["deltas"]["training"]
        print(f"\n### Single-Step Training (SLAKE Train bs={t0['batch_size']}, grad_ckpt=True)")
        print(
            "| Variant | Step Total (ms/step) | Forward / Backward / Optim (ms) | "
            "BiomedCLIP / 4-Stream Adapter Fwd (ms) | Peak VRAM Alloc (GB) | Overhead vs. A0 |"
        )
        print("|---|---:|---|---|---:|---|")
        print(
            f"| A0 (LoRA-Only) | {t0['total_step_ms']['mean']:.2f} ± {t0['total_step_ms']['std']:.2f} | "
            f"{t0['forward_ms']['mean']:.2f} / {t0['backward_ms']['mean']:.2f} / {t0['optimizer_step_ms']['mean']:.2f} | "
            f"0.00 / 0.00 | {t0['peak_vram_allocated_gb']:.2f} | Baseline |"
        )
        print(
            f"| A3 (CM-DA-SSM) | {t3['total_step_ms']['mean']:.2f} ± {t3['total_step_ms']['std']:.2f} | "
            f"{t3['forward_ms']['mean']:.2f} / {t3['backward_ms']['mean']:.2f} / {t3['optimizer_step_ms']['mean']:.2f} | "
            f"{t3['biomedclip_fwd_ms_per_step']['mean']:.2f} / {t3['adapter_4stream_fwd_ms_per_step']['mean']:.2f} | "
            f"{t3['peak_vram_allocated_gb']:.2f} | "
            f"+{td['step_delta_ms']:.2f}ms ({td['step_delta_pct']:+.2f}%), "
            f"VRAM {td['peak_vram_allocated_delta_gb']:+.2f}GB |"
        )
    print("=" * 100 + "\n")


def main() -> None:
    args = parse_cli_args()
    output_dir = Path(args.output_dir)

    if args.check_config_only:
        cfg_a0 = _resolve_slake_eval_config("A0", args.seed)
        cfg_a3 = _resolve_slake_eval_config("A3", args.seed)
        assert cfg_a0.enable_visual_adapter is False and cfg_a0.requires_biomedclip is False
        assert cfg_a3.enable_visual_adapter is True and cfg_a3.requires_biomedclip is True
        print("🔍 [Phase 1B --check_config_only] Pure CPU verification:")
        print(f"   Output dir        : {output_dir}")
        print(f"   Infer batch sizes : {args.parsed_infer_batch_sizes}")
        print(f"   Train batch size  : {args.train_batch_size} (grad_ckpt={cfg_a3.gradient_checkpointing})")
        print(f"   A0 best ckpt json : {cfg_a0.best_checkpoint_path}")
        print(f"   A3 best ckpt json : {cfg_a3.best_checkpoint_path}")
        print(f"   A3 arch signature : {cfg_a3.architecture_fingerprint[:8]}")
        print("✅ Phase 1B config and imports self-check passed.")
        return

    output_dir.mkdir(parents=True, exist_ok=True)

    if args.ablation == "both":
        script_path = Path(__file__).resolve()
        for sub_ablation in ("A0", "A3"):
            cmd = [
                sys.executable,
                str(script_path),
                "--ablation",
                sub_ablation,
                "--seed",
                str(args.seed),
                "--infer_batch_sizes",
                args.infer_batch_sizes,
                "--warmup_batches",
                str(args.warmup_batches),
                "--measure_batches",
                str(args.measure_batches),
                "--train_batch_size",
                str(args.train_batch_size),
                "--train_warmup_steps",
                str(args.train_warmup_steps),
                "--train_measure_steps",
                str(args.train_measure_steps),
                "--num_workers",
                str(args.num_workers),
                "--output_dir",
                str(output_dir),
            ]
            if args.no_load_checkpoint:
                cmd.append("--no_load_checkpoint")
            if args.skip_training:
                cmd.append("--skip_training")

            print(f"\n🔄 Spawning isolated subprocess for {sub_ablation}...")
            subprocess.run(cmd, check=True)

        a0_data = json.loads((output_dir / "A0_overhead.json").read_text(encoding="utf-8"))
        a3_data = json.loads((output_dir / "A3_overhead.json").read_text(encoding="utf-8"))
        summary = _build_comparison_summary(a0_data, a3_data)
        summary_path = output_dir / "overhead_summary.json"
        summary_path.write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        _print_comparison_markdown(summary)
        print(f"🎉 Phase 1B complete. Combined summary saved to: {summary_path}")
        return

    result = benchmark_single_ablation(args.ablation, args)
    out_file = output_dir / f"{args.ablation}_overhead.json"
    out_file.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"💾 Saved {args.ablation} benchmark report to: {out_file}")


if __name__ == "__main__":
    main()
