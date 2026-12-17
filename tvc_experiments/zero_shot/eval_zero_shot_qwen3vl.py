"""Phase 1A: Zero-shot baseline evaluation for frozen Qwen3-VL-8B-Instruct.

Strictly matches the mainlines (`evaling/stage2_validate_checkpoints_*.py` and
`evaling/stage2_test_checkpoints_*.py`) in:
  - 4-bit NF4 + BF16 + FlashAttention-2 model loading (`Qwen3VLQuantizedLoader`)
  - No Stage 1/2 LoRA, no CM-DA-SSM visual adapter, no BiomedCLIP
  - Identical Datasets, EvalCollators (`max_size=1024`, `instruction_suffix`),
    left padding, greedy decoding (`do_sample=False`, `max_new_tokens=64`)
  - Dual-track reporting:
      Track 1 (Zero-LLM): Normalized Exact Match + verified paper BLEU-1
      Track 2 (Semantic): DeepSeek LLM Judge (CLOSED=Exact only; OPEN calls
      Judge only on Exact mismatch, score=="correct" only) with explicit
      `api_fail` and `parse_fail` counters.

Two-stage persistence design:
  Stage 1: Run GPU inference and persist `predictions.jsonl` + strict summary
           to disk immediately per dataset, then release GPU VRAM.
  Stage 2: Run DeepSeek Judge over persisted predictions (supports
           `--skip_inference` and `--resume_judge` for safe crash recovery).

Example usage (on remote GPU node `server140`):
  # Pure CPU config/import sanity check:
  python tvc_experiments/zero_shot/eval_zero_shot_qwen3vl.py --check_config_only

  # Smoke test (8 samples per dataset, strict + Judge):
  CUDA_VISIBLE_DEVICES=4 python tvc_experiments/zero_shot/eval_zero_shot_qwen3vl.py \
      --dataset all --max_samples 8

  # Full 4-dataset evaluation:
  CUDA_VISIBLE_DEVICES=4 python tvc_experiments/zero_shot/eval_zero_shot_qwen3vl.py \
      --dataset all
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from tvc_experiments.zero_shot.metrics_utils import (
    compute_bleu1_sentence,
    parse_judge_response_strict,
    summarize_dual_track_metrics,
)


SUPPORTED_DATASETS = (
    "slake",
    "vqa_med_2019",
    "vqa_med_2021",
    "vqa_rad",
)

DEFAULT_OUTPUT_ROOT = "/home/yuqing/Models/CM_DA_SSM/Eval_TVC_ZeroShot"


def parse_cli_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="CM-DA-SSM TVC Phase 1A: Zero-shot Qwen3-VL-8B-Instruct evaluation"
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="all",
        choices=(*SUPPORTED_DATASETS, "all"),
        help="Target benchmark test set (or 'all' for all 4 benchmarks).",
    )
    parser.add_argument(
        "--output_root",
        type=str,
        default=DEFAULT_OUTPUT_ROOT,
        help="Root directory for zero-shot outputs (isolated from locked Eval_* dirs).",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=4,
        help="Evaluation batch size (default 4, aligned with mainlines).",
    )
    parser.add_argument(
        "--num_workers",
        type=int,
        default=4,
        help="DataLoader worker count (default 4).",
    )
    parser.add_argument(
        "--max_samples",
        type=int,
        default=None,
        help="Optional sample limit per dataset for smoke testing (e.g. 8 or 16).",
    )
    parser.add_argument(
        "--strict_only",
        action="store_true",
        help="Run inference and Zero-LLM Exact/BLEU-1 only without calling DeepSeek Judge.",
    )
    parser.add_argument(
        "--skip_inference",
        action="store_true",
        help="Skip GPU inference and run DeepSeek Judge on saved predictions.jsonl.",
    )
    parser.add_argument(
        "--resume_judge",
        action="store_true",
        help="Resume judging from existing samples.jsonl (skips already-succeeded rows).",
    )
    parser.add_argument(
        "--judge_checkpoint_every",
        type=int,
        default=50,
        help="Flush partial samples.jsonl every N Judge calls for crash resilience.",
    )
    parser.add_argument(
        "--no_assert_zero_fail",
        action="store_true",
        help="Do not exit non-zero if api_fail > 0 or parse_fail > 0.",
    )
    parser.add_argument(
        "--check_config_only",
        action="store_true",
        help="Pure CPU check of imports, configs, and metrics without loading GPU weights.",
    )
    args = parser.parse_args()
    if args.batch_size <= 0:
        raise ValueError("--batch_size must be > 0.")
    if args.num_workers < 0:
        raise ValueError("--num_workers must be >= 0.")
    if args.max_samples is not None and args.max_samples <= 0:
        raise ValueError("--max_samples must be > 0 when provided.")
    if args.skip_inference and args.strict_only:
        raise ValueError("--skip_inference cannot be combined with --strict_only.")
    return args


def _load_dataset_eval_config(dataset_name: str):
    """Instantiate each dataset's locked Stage2EvalConfig in A0 mode (requires_biomedclip=False)."""
    if dataset_name == "slake":
        from config.slake.stage2_eval_config_slake import Stage2EvalConfig
        return Stage2EvalConfig(ablation_id="A0")
    if dataset_name == "vqa_med_2019":
        from config.vqa_med_2019.stage2_eval_config_vqa_med_2019 import Stage2EvalConfig
        return Stage2EvalConfig(ablation_id="A0")
    if dataset_name == "vqa_med_2021":
        from config.vqa_med_2021.stage2_eval_config_vqa_med_2021 import Stage2EvalConfig
        return Stage2EvalConfig(ablation_id="A0")
    if dataset_name == "vqa_rad":
        from config.vqa_rad.stage2_eval_config_vqa_rad import Stage2EvalConfig
        return Stage2EvalConfig(ablation_id="A0")
    raise ValueError(f"Unsupported dataset: {dataset_name!r}")


def _build_dataset_and_collator(
    dataset_name: str,
    cfg: Any,
    processor: Any,
    *,
    max_samples: int | None,
):
    """Reuse exact mainline Dataset and EvalCollator classes with requires_biomedclip=False."""
    if cfg.requires_biomedclip:
        raise RuntimeError("Zero-shot evaluation must not require BiomedCLIP.")

    if dataset_name == "slake":
        from datas.slake_datasets import SLAKEDataset
        from utils.data_tools.collator.slake.slake_datasets_eval_collator import (
            SLAKEEvalCollator,
        )
        dataset: Any = SLAKEDataset(
            json_path=cfg.slake_test_json_path,
            image_root=cfg.slake_image_root,
        )
        collator = SLAKEEvalCollator(
            processor=processor,
            cfg=cfg,
            biomed_transform=None,
            biomed_tokenizer=None,
        )
    elif dataset_name == "vqa_med_2019":
        from datas.vqa_med_2019_datasets import VQAMED2019Dataset
        from utils.data_tools.collator.vqa_med_2019.vqa_med_2019_eval_collator import (
            VQAMED2019EvalCollator,
        )
        dataset = VQAMED2019Dataset(
            data_path=cfg.vqa_med_2019_test_data_path,
            image_root=cfg.vqa_med_2019_test_image_root,
        )
        collator = VQAMED2019EvalCollator(
            processor=processor,
            cfg=cfg,
            biomed_transform=None,
            biomed_tokenizer=None,
        )
    elif dataset_name == "vqa_med_2021":
        from datas.vqa_med_2021_datasets import VQAMED2021Dataset
        from utils.data_tools.collator.vqa_med_2021.vqa_med_2021_eval_collator import (
            VQAMED2021EvalCollator,
        )
        dataset = VQAMED2021Dataset(
            jsonl_path=cfg.vqa_med_2021_test_jsonl_path,
            expected_split="test",
            expected_count=cfg.vqa_med_2021_test_expected_count,
            verify_images=cfg.vqa_med_2021_verify_images,
            strict=cfg.vqa_med_2021_dataset_strict,
        )
        collator = VQAMED2021EvalCollator(
            processor=processor,
            cfg=cfg,
            biomed_transform=None,
            biomed_tokenizer=None,
        )
    elif dataset_name == "vqa_rad":
        from datas.vqa_rad_datasets import VQARADDataset
        from utils.data_tools.collator.vqa_rad.vqa_rad_datasets_eval_collator import (
            VQARADEvalCollator,
        )
        dataset = VQARADDataset(
            jsonl_path=cfg.vqa_rad_test_jsonl_path,
            image_root=cfg.vqa_rad_image_root,
        )
        collator = VQARADEvalCollator(
            processor=processor,
            cfg=cfg,
            biomed_transform=None,
            biomed_tokenizer=None,
        )
    else:
        raise ValueError(f"Unsupported dataset: {dataset_name!r}")

    if max_samples is not None:
        from torch.utils.data import Subset
        dataset = Subset(dataset, range(min(max_samples, len(dataset))))
    if len(dataset) == 0:
        raise RuntimeError(f"Empty test dataset: {dataset_name}")
    return dataset, collator


def _build_record(dataset_name: str, prediction: str, meta: dict[str, Any]) -> dict[str, Any]:
    """Normalize prediction & GT using exact dataset-specific mainline cleaning."""
    pred_raw = prediction.strip()
    category = (
        "closed"
        if str(meta.get("answer_type", "")).strip().upper() == "CLOSED"
        else "open"
    )

    if dataset_name == "vqa_med_2021":
        from utils.data_tools.prompt_cleaning.vqa_med_2021_answer_cleaning import (
            vqa_med_2021_answer_eval_cleaning,
            vqa_med_2021_references_eval_cleaning,
        )
        references_raw = [
            str(ref).strip()
            for ref in meta.get("references", [])
            if str(ref).strip()
        ]
        if not references_raw:
            gt_ans = str(meta.get("gt_answer", "")).strip()
            if gt_ans:
                references_raw = [gt_ans]
        references_norm = vqa_med_2021_references_eval_cleaning(references_raw)
        if not references_norm:
            raise ValueError(f"VQA-Med 2021 empty normalized refs: index={meta.get('index')}")
        pred_norm = vqa_med_2021_answer_eval_cleaning(pred_raw)
        matched = pred_norm in references_norm
        bleu1 = compute_bleu1_sentence(pred_norm, references_norm)
        return {
            "index": meta.get("index"),
            "split": meta.get("split", "test"),
            "image_id": meta.get("image_id"),
            "image_path": meta.get("image_path"),
            "question": meta["question"],
            "question_type": meta.get("question_type", "Abnormality"),
            "question_category": category,
            "gt_raw": str(meta.get("gt_answer", "")),
            "gt_norm": references_norm[0],
            "references_raw": references_raw,
            "references_norm": references_norm,
            "pred_raw": pred_raw,
            "pred_norm": pred_norm,
            "is_norm_match": matched,
            "bleu1": bleu1,
            "llm_judge_score": None,
            "llm_judge_reason": None,
            "llm_judge_raw_response": None,
            "judge_api_failed": False,
            "judge_parse_failed": False,
            "final_correct": matched,
        }

    if dataset_name == "slake":
        from utils.data_tools.prompt_cleaning.slake_answer_cleaning import (
            slake_answer_eval_cleaning as clean_fn,
        )
    elif dataset_name == "vqa_med_2019":
        from utils.data_tools.prompt_cleaning.vqa_med_2019_answer_cleaning import (
            vqa_med_2019_answer_eval_cleaning as clean_fn,
        )
    elif dataset_name == "vqa_rad":
        from utils.data_tools.prompt_cleaning.vqa_rad_answer_cleaning import (
            vqa_rad_answer_eval_cleaning as clean_fn,
        )
    else:
        raise ValueError(f"Unsupported dataset: {dataset_name!r}")

    gt_raw = str(meta.get("gt_answer", meta.get("answer", "")))
    gt_norm = clean_fn(gt_raw)
    pred_norm = clean_fn(pred_raw)
    matched = gt_norm == pred_norm
    bleu1 = compute_bleu1_sentence(pred_norm, [gt_norm])
    row: dict[str, Any] = {
        "index": meta.get("index"),
        "image_path": meta.get("image_path"),
        "question": meta["question"],
        "question_category": category,
        "gt_raw": gt_raw,
        "gt_norm": gt_norm,
        "pred_raw": pred_raw,
        "pred_norm": pred_norm,
        "is_norm_match": matched,
        "bleu1": bleu1,
        "llm_judge_score": None,
        "llm_judge_reason": None,
        "llm_judge_raw_response": None,
        "judge_api_failed": False,
        "judge_parse_failed": False,
        "final_correct": matched,
    }
    if "question_type" in meta:
        row["question_type"] = meta.get("question_type", "UNKNOWN")
    return row


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            text = line.strip()
            if text:
                rows.append(json.loads(text))
    return rows


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    k: json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v
                    for k, v in row.items()
                }
            )


def _load_frozen_qwen3vl(cfg: Any):
    """Load untouched frozen Qwen3-VL-8B-Instruct via mainline Qwen3VLQuantizedLoader."""
    from utils.qwen3vl.qwen3_vl_8B_quant_loader import Qwen3VLQuantizedLoader

    loader = Qwen3VLQuantizedLoader(
        model_path=cfg.model_name_or_path,
        processor_path=cfg.model_name_or_path,
        load_in_4bit=cfg.load_in_4bit,
        bnb_4bit_quant_type=cfg.bnb_4bit_quant_type,
        bnb_4bit_use_double_quant=cfg.bnb_4bit_use_double_quant,
        bnb_4bit_compute_dtype=cfg.bnb_4bit_compute_dtype,
        torch_dtype=cfg.torch_dtype,
        attn_implementation=cfg.attn_implementation,
        device_map="auto",
    )
    model, processor = loader.load()
    processor.tokenizer.padding_side = "left"
    model.requires_grad_(False)
    if hasattr(model, "gradient_checkpointing_disable"):
        model.gradient_checkpointing_disable()
    model.config.use_cache = True
    model.eval()
    return model, processor


def run_inference_for_dataset(
    dataset_name: str,
    cfg: Any,
    model: Any,
    processor: Any,
    *,
    output_dir: Path,
    batch_size: int,
    num_workers: int,
    max_samples: int | None,
) -> list[dict[str, Any]]:
    """Stage 1: Run deterministic greedy inference and persist predictions.jsonl immediately."""
    import torch
    from torch.utils.data import DataLoader
    from tqdm import tqdm

    dataset, collator = _build_dataset_and_collator(
        dataset_name,
        cfg,
        processor,
        max_samples=max_samples,
    )
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        collate_fn=collator,
        num_workers=num_workers,
        shuffle=False,
    )

    device = next(model.parameters()).device
    records: list[dict[str, Any]] = []
    t0 = time.perf_counter()

    with torch.inference_mode():
        for inputs, metadata in tqdm(loader, desc=f"[Zero-shot Inference] {dataset_name}"):
            inputs = {
                k: v.to(device) if isinstance(v, torch.Tensor) else v
                for k, v in inputs.items()
            }
            # Guard: zero-shot never sends BiomedCLIP tensors
            inputs.pop("biomed_image_tensors", None)
            inputs.pop("biomed_text_tokens", None)

            generated = model.generate(
                **inputs,
                max_new_tokens=cfg.max_new_tokens,
                do_sample=False,
            )
            new_tokens = [
                output_ids[len(input_ids):]
                for input_ids, output_ids in zip(inputs["input_ids"], generated)
            ]
            predictions = processor.batch_decode(
                new_tokens,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )
            if len(predictions) != len(metadata):
                raise RuntimeError(
                    f"Decoded batch size mismatch on {dataset_name}: "
                    f"{len(predictions)} vs {len(metadata)}"
                )
            for prediction, meta in zip(predictions, metadata):
                records.append(_build_record(dataset_name, prediction, meta))

    elapsed = time.perf_counter() - t0
    pred_path = output_dir / "predictions.jsonl"
    _write_jsonl(pred_path, records)

    strict_summary = {
        "dataset": dataset_name,
        "split": "test",
        "model": "Qwen3-VL-8B-Instruct (Zero-shot, frozen 4-bit NF4 + BF16)",
        "model_path": cfg.model_name_or_path,
        "max_new_tokens": cfg.max_new_tokens,
        "do_sample": False,
        "batch_size": batch_size,
        "max_samples": max_samples,
        "inference_seconds": round(elapsed, 2),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        **summarize_dual_track_metrics(records, strict_only=True),
    }
    (output_dir / "predictions_strict_summary.json").write_text(
        json.dumps(strict_summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        f"✅ [{dataset_name}] Predictions persisted to {pred_path} "
        f"(N={len(records)}, Exact={strict_summary['exact_overall']:.2%}, "
        f"BLEU-1={strict_summary['bleu1_overall']:.2%}, {elapsed:.1f}s)"
    )
    return records


def _build_judge_prompts(
    dataset_name: str,
    row: dict[str, Any],
    llm_cfg: Any,
) -> tuple[str, str]:
    """Build exact mainline DeepSeek Judge system & user prompts per dataset."""
    if dataset_name == "vqa_med_2021":
        from evaling.stage2_validate_checkpoints_vqa_med_2021 import (
            _build_multi_ref_judge_prompt,
        )
        system_prompt = (
            llm_cfg.medical_vqa_llm_judge_system_prompt
            + "\nFor VQA-Med 2021, multiple ground truths are "
            "alternative acceptable answers. A prediction is correct "
            "if it is clinically equivalent to any one of them."
        )
        user_prompt = _build_multi_ref_judge_prompt(
            question=row["question"],
            references_raw=row["references_raw"],
            references_norm=row["references_norm"],
            pred_raw=row["pred_raw"],
            pred_norm=row["pred_norm"],
        )
        return system_prompt, user_prompt

    if dataset_name == "slake":
        from LLM_api.prompts.slake_prompt_builder_deepseek import (
            build_llm_judge_user_prompt,
        )
    elif dataset_name == "vqa_med_2019":
        from LLM_api.prompts.vqa_med_2019_prompt_builder_deepseek import (
            build_llm_judge_user_prompt,
        )
    elif dataset_name == "vqa_rad":
        from LLM_api.prompts.vqa_rad_prompt_builder_deepseek import (
            build_llm_judge_user_prompt,
        )
    else:
        raise ValueError(f"Unsupported dataset: {dataset_name!r}")

    user_prompt = build_llm_judge_user_prompt(
        question=row["question"],
        gt_raw=row["gt_raw"],
        gt_norm=row["gt_norm"],
        pred_raw=row["pred_raw"],
        pred_norm=row["pred_norm"],
    )
    return llm_cfg.medical_vqa_llm_judge_system_prompt, user_prompt


def run_judge_for_dataset(
    dataset_name: str,
    records: list[dict[str, Any]],
    *,
    output_dir: Path,
    llm_client: Any,
    llm_cfg: Any,
    resume_judge: bool,
    checkpoint_every: int,
) -> list[dict[str, Any]]:
    """Stage 2: Run DeepSeek Judge on OPEN non-exact-match rows with crash recovery."""
    from tqdm import tqdm

    samples_path = output_dir / "samples.jsonl"
    if resume_judge and samples_path.is_file():
        existing = _read_jsonl(samples_path)
        if len(existing) == len(records):
            print(f"♻️  [{dataset_name}] Resuming Judge from existing {samples_path}")
            records = existing

    calls_since_flush = 0
    for row in tqdm(records, desc=f"[DeepSeek Judge] {dataset_name}"):
        if row["question_category"] != "open" or row["is_norm_match"]:
            row["final_correct"] = bool(row["is_norm_match"])
            row["judge_api_failed"] = False
            row["judge_parse_failed"] = False
            continue

        already_valid = (
            resume_judge
            and row.get("llm_judge_raw_response") is not None
            and not row.get("judge_api_failed", False)
            and not row.get("judge_parse_failed", False)
            and row.get("llm_judge_score") in ("correct", "partially_correct", "incorrect")
        )
        if already_valid:
            continue

        system_prompt, user_prompt = _build_judge_prompts(dataset_name, row, llm_cfg)
        response = llm_client.ask(system_prompt, user_prompt)
        parsed = parse_judge_response_strict(response)

        row["llm_judge_raw_response"] = response
        row["llm_judge_score"] = parsed["score"]
        row["llm_judge_reason"] = parsed["reasoning"]
        row["judge_api_failed"] = parsed["api_failed"]
        row["judge_parse_failed"] = parsed["parse_failed"]
        row["final_correct"] = parsed["score"] == "correct"

        calls_since_flush += 1
        if checkpoint_every > 0 and calls_since_flush >= checkpoint_every:
            _write_jsonl(samples_path, records)
            calls_since_flush = 0

    return records


def _format_pct(val: float | None) -> str:
    return "—" if val is None else f"{val * 100.0:.2f}"


def _print_markdown_summary(all_summaries: dict[str, dict[str, Any]]) -> None:
    print("\n" + "=" * 90)
    print("Phase 1A Zero-Shot Summary (Ready for RECORD.md Table 3)")
    print("=" * 90)
    print(
        "| Dataset | N | Exact Overall (C / O) | BLEU-1 | "
        "LLM Judge Overall (C / O) | api_fail / parse_fail |"
    )
    print("|---|---:|---:|---:|---:|:---:|")
    for name, s in all_summaries.items():
        exact_str = (
            f"{_format_pct(s['exact_overall'])} "
            f"({_format_pct(s['exact_closed'])} / {_format_pct(s['exact_open'])})"
        )
        judge_str = (
            f"{_format_pct(s['judge_overall'])} "
            f"({_format_pct(s['judge_closed'])} / {_format_pct(s['judge_open'])})"
        )
        print(
            f"| {name} | {s['total_count']} | {exact_str} | "
            f"{_format_pct(s['bleu1_overall'])} | {judge_str} | "
            f"{s['api_fail']} / {s['parse_fail']} |"
        )
    print("=" * 90 + "\n")


def main() -> None:
    args = parse_cli_args()
    datasets = list(SUPPORTED_DATASETS) if args.dataset == "all" else [args.dataset]

    # Isolate smoke test outputs automatically unless user already chose a custom path
    output_root = Path(args.output_root)
    if args.max_samples is not None and args.output_root == DEFAULT_OUTPUT_ROOT:
        output_root = Path(f"{DEFAULT_OUTPUT_ROOT}_smoke{args.max_samples}")

    configs = {name: _load_dataset_eval_config(name) for name in datasets}

    if args.check_config_only:
        from config.LLM_config import LLMAPIConfig
        llm_cfg = LLMAPIConfig()
        print("🔍 [Phase 1A --check_config_only] Pure CPU verification:")
        print(f"   Datasets       : {datasets}")
        print(f"   Output root    : {output_root}")
        print(f"   Base model path: {configs[datasets[0]].model_name_or_path}")
        print(f"   Judge model    : {llm_cfg.judge_model_name} @ {llm_cfg.base_url}")
        print(f"   Decoding       : do_sample=False, max_new_tokens={configs[datasets[0]].max_new_tokens}")
        for name, cfg in configs.items():
            assert cfg.requires_biomedclip is False
            assert cfg.enable_visual_adapter is False
            print(f"   - {name:14s}: OK (max_size=1024, requires_biomedclip={cfg.requires_biomedclip})")
        # Self-test BLEU-1 & strict judge parser on CPU
        assert abs(compute_bleu1_sentence("right lung", ["right lung"]) - 1.0) < 1e-9
        assert abs(compute_bleu1_sentence("lung", ["right lung"]) - math.exp(-1.0)) < 1e-9
        assert parse_judge_response_strict("ERROR")["api_failed"] is True
        assert parse_judge_response_strict("not-json")["parse_failed"] is True
        assert parse_judge_response_strict('{"score":"correct","reasoning":"ok"}')["score"] == "correct"
        print("✅ Phase 1A config, imports, and metrics self-check passed.")
        return

    # =========================================================================
    # Stage 1: GPU Inference -> Persist predictions.jsonl BEFORE LLM Judge
    # =========================================================================
    records_by_dataset: dict[str, list[dict[str, Any]]] = {}
    if not args.skip_inference:
        base_cfg = configs[datasets[0]]
        print(f"🚀 Loading frozen base model: {base_cfg.model_name_or_path}")
        model, processor = _load_frozen_qwen3vl(base_cfg)
        try:
            for name in datasets:
                ds_out = output_root / name
                ds_out.mkdir(parents=True, exist_ok=True)
                records_by_dataset[name] = run_inference_for_dataset(
                    name,
                    configs[name],
                    model,
                    processor,
                    output_dir=ds_out,
                    batch_size=args.batch_size,
                    num_workers=args.num_workers,
                    max_samples=args.max_samples,
                )
        finally:
            import torch
            del model
            del processor
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    else:
        for name in datasets:
            pred_path = output_root / name / "predictions.jsonl"
            if not pred_path.is_file():
                raise FileNotFoundError(
                    f"--skip_inference set, but missing saved predictions: {pred_path}"
                )
            records_by_dataset[name] = _read_jsonl(pred_path)
            print(f"📂 Loaded {len(records_by_dataset[name])} saved predictions from {pred_path}")

    # =========================================================================
    # Stage 2: DeepSeek LLM Judge (over persisted predictions) -> Final Summary
    # =========================================================================
    llm_client = None
    llm_cfg = None
    if not args.strict_only:
        from config.LLM_config import LLMAPIConfig
        from LLM_api.deepseek import DeepSeekClient

        llm_cfg = LLMAPIConfig()
        llm_client = DeepSeekClient.from_config(llm_cfg)
        print(
            f"⚖️  Initialized DeepSeek Judge: model={llm_cfg.judge_model_name}, "
            f"base_url={llm_cfg.base_url}, temperature={llm_cfg.temperature}"
        )

    all_summaries: dict[str, dict[str, Any]] = {}
    any_judge_failure = False

    for name in datasets:
        ds_out = output_root / name
        ds_out.mkdir(parents=True, exist_ok=True)
        records = records_by_dataset[name]

        if not args.strict_only:
            records = run_judge_for_dataset(
                name,
                records,
                output_dir=ds_out,
                llm_client=llm_client,
                llm_cfg=llm_cfg,
                resume_judge=args.resume_judge,
                checkpoint_every=args.judge_checkpoint_every,
            )

        summary = {
            "dataset": name,
            "split": "test",
            "model": "Qwen3-VL-8B-Instruct (Zero-shot, frozen 4-bit NF4 + BF16)",
            "model_path": configs[name].model_name_or_path,
            "judge_model_name": None if llm_cfg is None else llm_cfg.judge_model_name,
            "max_new_tokens": configs[name].max_new_tokens,
            "do_sample": False,
            "batch_size": args.batch_size,
            "max_samples": args.max_samples,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            **summarize_dual_track_metrics(records, strict_only=args.strict_only),
        }

        _write_jsonl(ds_out / "samples.jsonl", records)
        _write_csv(ds_out / "samples.csv", records)
        (ds_out / "summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        all_summaries[name] = summary
        if not args.strict_only and not summary["judge_reliable"]:
            any_judge_failure = True
            print(
                f"❌ [{name}] Judge reliability check FAILED: "
                f"api_fail={summary['api_fail']}, parse_fail={summary['parse_fail']}. "
                "Re-run with --skip_inference --resume_judge to retry failed rows."
            )

    output_root.mkdir(parents=True, exist_ok=True)
    combined_path = output_root / "zero_shot_all_summary.json"
    combined_path.write_text(
        json.dumps(all_summaries, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    _print_markdown_summary(all_summaries)
    print(f"🎉 Phase 1A complete. Combined summary saved to: {combined_path}")

    if any_judge_failure and not args.no_assert_zero_fail:
        sys.exit(2)


if __name__ == "__main__":
    main()
