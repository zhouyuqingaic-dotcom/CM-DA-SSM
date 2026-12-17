"""Phase 2 SLAKE Zero-Leakage Validation Selection & Held-Out Test Evaluator.

Supports `--split validation`, `--split test`, or `--split both` (Val-select ->
single-checkpoint Test) for `B1_MLP` and `B2_DWConv`.

Strictly mirrors `evaling/stage2_validate_checkpoints_slake.py` and Phase 1A:
  - 4-bit NF4 + BF16 + FlashAttention-2, left padding, greedy decoding
    (`do_sample=False`, `max_new_tokens=64`, `batch_size=4`)
  - Persists `predictions.jsonl` BEFORE DeepSeek Judge (`--skip_inference` and
    `--resume_judge` supported for zero-GPU recovery)
  - Dual-track metrics: Zero-LLM Exact Match & verified paper BLEU-1 separated
    from semantic DeepSeek LLM Judge (`api_fail=0, parse_fail=0` checked)
  - Records learned `lambda`, per-stream `rho`, and `injected_residual_rms`.
"""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import re
import sys
import types
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from tvc_experiments.adapter_baselines.baseline_config import (
    BASELINE_IDS,
    BaselineEvalSLAKEConfig,
)
from tvc_experiments.adapter_baselines.stage2_train_baseline_slake import (
    STAGE2_BASELINE_FORMAT_VERSION,
)
from tvc_experiments.zero_shot.metrics_utils import (
    compute_bleu1_sentence,
    parse_judge_response_strict,
    summarize_dual_track_metrics,
)


STREAM_NAMES = ("pooled", "deepstack_0", "deepstack_1", "deepstack_2")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="CM-DA-SSM TVC Phase 2 SLAKE Baseline Val/Test Evaluator"
    )
    parser.add_argument("--baseline_id", type=str, required=True, choices=BASELINE_IDS)
    parser.add_argument("--seed", type=int, default=2048)
    parser.add_argument("--stage1_seed", type=int, default=2048)
    parser.add_argument("--run_tag", type=str, default="main")
    parser.add_argument("--stage1_run_tag", type=str, default="main")
    parser.add_argument(
        "--split",
        type=str,
        default="both",
        choices=("validation", "test", "both"),
        help="Run validation sweep, test on Val-selected checkpoint, or both sequentially.",
    )
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--strict_only", action="store_true")
    parser.add_argument("--skip_inference", action="store_true")
    parser.add_argument("--resume_judge", action="store_true")
    parser.add_argument("--judge_checkpoint_every", type=int, default=50)
    parser.add_argument("--no_assert_zero_fail", action="store_true")
    parser.add_argument("--check_config_only", action="store_true")
    args = parser.parse_args()
    if args.max_samples is not None and args.max_samples <= 0:
        raise ValueError("--max_samples must be > 0.")
    if args.skip_inference and args.strict_only:
        raise ValueError("--skip_inference cannot be combined with --strict_only.")
    return args


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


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
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def validate_baseline_stage2_checkpoint(path: Path, cfg: BaselineEvalSLAKEConfig) -> dict[str, Any]:
    p = path.resolve()
    root = Path(cfg.stage2_run_dir).resolve()
    if p.parent != root or not (p.name == "final_weights" or re.fullmatch(r"checkpoint-\d+", p.name)):
        raise RuntimeError(f"Checkpoint does not belong to this baseline run: {p}")

    manifest_path = p / "stage2_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing stage2_manifest.json: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    expected = {
        "format_version": STAGE2_BASELINE_FORMAT_VERSION,
        "dataset": "SLAKE",
        "baseline_id": cfg.baseline_id,
        "architecture_fingerprint": cfg.architecture_fingerprint,
        "stage1_weights_dir": cfg.stage1_weights_dir,
        "seed": cfg.seed,
        "stage1_seed": cfg.stage1_seed,
        "run_tag": cfg.run_tag,
        "stage1_run_tag": cfg.stage1_run_tag,
    }
    for k, v in expected.items():
        if manifest.get(k) != v:
            raise RuntimeError(f"Stage 2 manifest mismatch on {k}: expected={v!r}, actual={manifest.get(k)!r}")
    if manifest.get("architecture_parameters") != cfg.architecture_parameters():
        raise RuntimeError("Stage 2 manifest architecture_parameters mismatch.")

    if not (p / "adapter_config.json").is_file():
        raise FileNotFoundError(f"Missing adapter_config.json in {p}")
    lora_files = [
        p / n for n in ("adapter_model.safetensors", "adapter_model.bin")
        if (p / n).is_file()
    ]
    if len(lora_files) != 1:
        raise RuntimeError(f"Expected unique LoRA weight file in {p}")

    visual_path = p / "visual_adapter.pt"
    if not visual_path.is_file():
        raise FileNotFoundError(f"Missing visual_adapter.pt: {visual_path}")
    if manifest.get("visual_adapter_sha256") != _sha256(visual_path):
        raise RuntimeError(f"visual_adapter.pt SHA256 mismatch: {visual_path}")
    return manifest


def discover_stage2_checkpoints(cfg: BaselineEvalSLAKEConfig) -> list[Path]:
    root = Path(cfg.stage2_run_dir)
    ckpts = sorted(
        (
            item for item in root.glob("checkpoint-*")
            if item.is_dir() and re.fullmatch(r"checkpoint-\d+", item.name)
        ),
        key=lambda p: int(p.name.split("-")[-1]),
    )
    final_path = root / "final_weights"
    if final_path.is_dir():
        ckpts.append(final_path)
    if not ckpts:
        raise FileNotFoundError(f"No Stage 2 baseline checkpoints found under {root}")
    for c in ckpts:
        validate_baseline_stage2_checkpoint(c, cfg)
    return ckpts


def _enable_baseline_diagnostics(adapter: Any):
    original = adapter.forward
    holder: dict[str, list[Any]] = {"streams": []}

    def wrapped(self, *args, **kwargs):
        kwargs.pop("return_details", None)
        enhanced, details = original(*args, return_details=True, **kwargs)
        holder["streams"].append([
            {
                "lambda": float(v["lambda"].detach().float().cpu().item()),
                "rho": float(v["rho"].detach().float().cpu().item()),
                "delta_rms": float(v["delta_rms"].detach().float().cpu().item()),
            }
            for v in details
        ])
        return enhanced

    adapter.forward = types.MethodType(wrapped, adapter)
    return holder, original


def _build_eval_model(cfg: BaselineEvalSLAKEConfig, checkpoint: Path):
    from utils.qwen3vl.qwen3_vl_8B_quant_loader import Qwen3VLQuantizedLoader
    from training.stage2_trainer_slake import _load_lora_strict
    from utils.training.stage1_checkpoint_utils import restore_visual_adapter_strict
    from tvc_experiments.adapter_baselines.baseline_wrapper_and_optim import (
        Qwen3VLLoraAndBaselineAdapterWrapper,
    )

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
    base_model, processor = loader.load()
    processor.tokenizer.padding_side = "left"

    kwargs = cfg.wrapper_kwargs()
    kwargs["gradient_checkpointing"] = False
    model = Qwen3VLLoraAndBaselineAdapterWrapper(**kwargs).wrap(base_model)

    _load_lora_strict(model, checkpoint)
    restore_visual_adapter_strict(model, cfg=cfg, directory=checkpoint)
    model.requires_grad_(False)
    if hasattr(model, "gradient_checkpointing_disable"):
        model.gradient_checkpointing_disable()
    model.config.use_cache = True
    model.eval()
    return model, processor


def _run_inference_for_checkpoint(
    checkpoint: Path,
    cfg: BaselineEvalSLAKEConfig,
    *,
    split: str,
    out_dir: Path,
    batch_size: int,
    num_workers: int,
    max_samples: int | None,
) -> list[dict[str, Any]]:
    import torch
    from torch.utils.data import DataLoader, Subset
    from tqdm import tqdm
    from datas.slake_datasets import SLAKEDataset
    from utils.data_tools.collator.slake.slake_datasets_eval_collator import (
        SLAKEEvalCollator,
    )
    from utils.data_tools.prompt_cleaning.slake_answer_cleaning import (
        slake_answer_eval_cleaning,
    )
    from utils.training.stage1_checkpoint_utils import get_visual_adapter

    json_path = cfg.slake_val_json_path if split == "validation" else cfg.slake_test_json_path
    dataset: Any = SLAKEDataset(json_path=json_path, image_root=cfg.slake_image_root)
    if max_samples is not None:
        dataset = Subset(dataset, range(min(max_samples, len(dataset))))

    model, processor = _build_eval_model(cfg, checkpoint)
    collator = SLAKEEvalCollator(
        processor=processor,
        cfg=cfg,
        biomed_transform=None,
        biomed_tokenizer=None,
    )
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        collate_fn=collator,
        num_workers=num_workers,
        shuffle=False,
    )

    adapter = get_visual_adapter(model)
    vision = model.base_model.model.model.visual
    device = next(vision.parameters()).device
    holder, orig_forward = _enable_baseline_diagnostics(adapter)

    records: list[dict[str, Any]] = []
    try:
        with torch.inference_mode():
            for inputs, metadata in tqdm(loader, desc=f"[{cfg.baseline_id} {split}] {checkpoint.name}"):
                inputs = {
                    k: v.to(device) if isinstance(v, torch.Tensor) else v
                    for k, v in inputs.items()
                }
                inputs.pop("biomed_image_tensors", None)
                inputs.pop("biomed_text_tokens", None)
                holder["streams"] = []

                generated = model.generate(
                    **inputs,
                    max_new_tokens=cfg.max_new_tokens,
                    do_sample=False,
                )
                new_tokens = [
                    out_ids[len(in_ids):]
                    for in_ids, out_ids in zip(inputs["input_ids"], generated)
                ]
                predictions = processor.batch_decode(
                    new_tokens,
                    skip_special_tokens=True,
                    clean_up_tokenization_spaces=False,
                )

                streams = holder["streams"]
                if len(streams) != len(STREAM_NAMES):
                    raise RuntimeError(
                        f"Expected {len(STREAM_NAMES)} visual streams, observed {len(streams)}."
                    )

                for idx, (prediction, meta) in enumerate(zip(predictions, metadata)):
                    gt_raw = str(meta.get("gt_answer", meta.get("answer", "")))
                    gt_norm = slake_answer_eval_cleaning(gt_raw)
                    pred_raw = prediction.strip()
                    pred_norm = slake_answer_eval_cleaning(pred_raw)
                    matched = gt_norm == pred_norm
                    category = (
                        "closed"
                        if str(meta.get("answer_type", "")).strip().upper() == "CLOSED"
                        else "open"
                    )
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
                        "bleu1": compute_bleu1_sentence(pred_norm, [gt_norm]),
                        "llm_judge_score": None,
                        "llm_judge_reason": None,
                        "llm_judge_raw_response": None,
                        "judge_api_failed": False,
                        "judge_parse_failed": False,
                        "final_correct": matched,
                    }
                    for s_i, s_name in enumerate(STREAM_NAMES):
                        st = streams[s_i][idx]
                        prefix = "" if s_i == 0 else f"{s_name}_"
                        row[f"{prefix}lambda_value"] = st["lambda"]
                        row[f"{prefix}rho"] = st["rho"]
                        row[f"{prefix}injected_residual_rms"] = st["delta_rms"]
                    records.append(row)
    finally:
        adapter.forward = orig_forward
        del model
        del processor
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    _write_jsonl(out_dir / "predictions.jsonl", records)
    return records


def _judge_records(
    records: list[dict[str, Any]],
    *,
    out_dir: Path,
    llm_client: Any,
    llm_cfg: Any,
    resume_judge: bool,
    checkpoint_every: int,
    label: str,
) -> list[dict[str, Any]]:
    from tqdm import tqdm
    from LLM_api.prompts.slake_prompt_builder_deepseek import (
        build_llm_judge_user_prompt,
    )

    samples_path = out_dir / "samples.jsonl"
    if resume_judge and samples_path.is_file():
        existing = _read_jsonl(samples_path)
        if len(existing) == len(records):
            records = existing

    calls_since_flush = 0
    for row in tqdm(records, desc=f"[DeepSeek Judge] {label}"):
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

        user_prompt = build_llm_judge_user_prompt(
            question=row["question"],
            gt_raw=row["gt_raw"],
            gt_norm=row["gt_norm"],
            pred_raw=row["pred_raw"],
            pred_norm=row["pred_norm"],
        )
        response = llm_client.ask(llm_cfg.medical_vqa_llm_judge_system_prompt, user_prompt)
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


def _evaluate_one_checkpoint(
    checkpoint: Path,
    cfg: BaselineEvalSLAKEConfig,
    *,
    split: str,
    args: argparse.Namespace,
    llm_client: Any,
    llm_cfg: Any,
) -> dict[str, Any]:
    out_root = Path(cfg.validation_output_dir if split == "validation" else cfg.test_output_dir)
    out_dir = out_root / checkpoint.name
    out_dir.mkdir(parents=True, exist_ok=True)

    pred_path = out_dir / "predictions.jsonl"
    if args.skip_inference:
        if not pred_path.is_file():
            raise FileNotFoundError(f"Missing predictions.jsonl for --skip_inference: {pred_path}")
        records = _read_jsonl(pred_path)
    else:
        records = _run_inference_for_checkpoint(
            checkpoint,
            cfg,
            split=split,
            out_dir=out_dir,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            max_samples=args.max_samples,
        )

    if not args.strict_only:
        records = _judge_records(
            records,
            out_dir=out_dir,
            llm_client=llm_client,
            llm_cfg=llm_cfg,
            resume_judge=args.resume_judge,
            checkpoint_every=args.judge_checkpoint_every,
            label=f"{cfg.baseline_id} {split} {checkpoint.name}",
        )

    metrics = summarize_dual_track_metrics(records, strict_only=args.strict_only)
    mean_lambda = sum(float(r["lambda_value"]) for r in records) / len(records)
    stream_stats = {}
    for s_i, s_name in enumerate(STREAM_NAMES):
        prefix = "" if s_i == 0 else f"{s_name}_"
        stream_stats[s_name] = {
            "mean_rho": sum(float(r[f"{prefix}rho"]) for r in records) / len(records),
            "mean_delta_rms": sum(float(r[f"{prefix}injected_residual_rms"]) for r in records) / len(records),
        }

    summary = {
        "baseline_id": cfg.baseline_id,
        "checkpoint": checkpoint.name,
        "checkpoint_path": str(checkpoint.resolve()),
        "split": split,
        "seed": cfg.seed,
        "stage1_seed": cfg.stage1_seed,
        "judge_model_name": None if llm_cfg is None else llm_cfg.judge_model_name,
        "mean_lambda": mean_lambda,
        "stream_calibration": stream_stats,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        **metrics,
    }
    _write_jsonl(out_dir / "samples.jsonl", records)
    _write_csv(out_dir / "samples.csv", records)
    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    judge_str = "—" if summary["judge_overall"] is None else f"{summary['judge_overall']*100:.2f}"
    print(
        f"✅ [{cfg.baseline_id} {split}] {checkpoint.name} | "
        f"Exact={summary['exact_overall']*100:.2f} | BLEU-1={summary['bleu1_overall']*100:.2f} | "
        f"Judge={judge_str} | "
        f"λ={mean_lambda:.4f} | api_fail={summary['api_fail']}, parse_fail={summary['parse_fail']}"
    )
    if not args.strict_only and not summary["judge_reliable"]:
        print(f"❌ Judge reliability check FAILED on {checkpoint.name}!")
    return summary


def main() -> None:
    args = parse_args()
    cfg = BaselineEvalSLAKEConfig(
        baseline_id=args.baseline_id,
        seed=args.seed,
        stage1_seed=args.stage1_seed,
        run_tag=args.run_tag,
        stage1_run_tag=args.stage1_run_tag,
        strict_only=args.strict_only,
    )

    if args.check_config_only:
        print("🔍 [Phase 2 SLAKE Eval --check_config_only]:")
        print(f"   Baseline       : {cfg.baseline_id} ({cfg.adapter_type})")
        print(f"   Arch sig       : {cfg.architecture_fingerprint}")
        print(f"   Stage 2 dir    : {cfg.stage2_run_dir}")
        print(f"   Val output dir : {cfg.validation_output_dir}")
        print(f"   Test output dir: {cfg.test_output_dir}")
        print(f"   Best ckpt json : {cfg.best_checkpoint_path}")
        print("✅ Phase 2 SLAKE eval config pre-check passed.")
        return

    llm_client = llm_cfg = None
    if not args.strict_only:
        from config.LLM_config import LLMAPIConfig
        from LLM_api.deepseek import DeepSeekClient

        llm_cfg = LLMAPIConfig()
        llm_client = DeepSeekClient.from_config(llm_cfg)
        print(f"⚖️  DeepSeek Judge: model={llm_cfg.judge_model_name} @ {llm_cfg.base_url}")

    any_fail = False
    selection_key = "exact_overall" if args.strict_only else "judge_overall"
    expected_protocol = "strict_only" if args.strict_only else "strict_plus_deepseek_judge"

    if args.split in ("validation", "both"):
        ckpts = discover_stage2_checkpoints(cfg)
        print(f"🔎 [{cfg.baseline_id}] Validation candidates: {[c.name for c in ckpts]}")
        val_results = [
            _evaluate_one_checkpoint(
                c, cfg, split="validation", args=args, llm_client=llm_client, llm_cfg=llm_cfg
            )
            for c in ckpts
        ]
        if any(not r["judge_reliable"] for r in val_results) and not args.strict_only:
            any_fail = True

        val_root = Path(cfg.validation_output_dir)
        val_root.mkdir(parents=True, exist_ok=True)
        (val_root / "leaderboard.json").write_text(
            json.dumps(val_results, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        best = max(val_results, key=lambda r: float(r[selection_key]))
        selected = {
            "dataset": "SLAKE",
            "selection_split": "validation",
            "selection_metric": selection_key,
            "metric_protocol": expected_protocol,
            "selected_checkpoint": best["checkpoint"],
            "selected_checkpoint_path": best["checkpoint_path"],
            "validation_score": best[selection_key],
            "validation_exact": best["exact_overall"],
            "validation_bleu1": best["bleu1_overall"],
            "validation_judge": best["judge_overall"],
            "baseline_id": cfg.baseline_id,
            "architecture_fingerprint": cfg.architecture_fingerprint,
            "seed": cfg.seed,
            "stage1_seed": cfg.stage1_seed,
            "run_tag": cfg.run_tag,
        }
        Path(cfg.best_checkpoint_path).write_text(
            json.dumps(selected, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        print(
            f"🏆 [{cfg.baseline_id}] Validation selected: {best['checkpoint']} "
            f"({selection_key}={best[selection_key]*100:.2f})"
        )

    if args.split in ("test", "both"):
        best_path = Path(cfg.best_checkpoint_path)
        if not best_path.is_file():
            raise FileNotFoundError(
                f"Missing Val selection {best_path}. Run --split validation first (zero-leakage)."
            )
        best_meta = json.loads(best_path.read_text(encoding="utf-8"))
        for k, v in (
            ("dataset", "SLAKE"),
            ("selection_split", "validation"),
            ("baseline_id", cfg.baseline_id),
            ("architecture_fingerprint", cfg.architecture_fingerprint),
            ("seed", cfg.seed),
            ("stage1_seed", cfg.stage1_seed),
            ("run_tag", cfg.run_tag),
            ("metric_protocol", expected_protocol),
        ):
            if best_meta.get(k) != v:
                raise RuntimeError(f"best_checkpoint.json mismatch on {k}: {best_meta.get(k)!r} != {v!r}")

        candidate = Path(best_meta["selected_checkpoint_path"]).resolve()
        validate_baseline_stage2_checkpoint(candidate, cfg)

        test_res = _evaluate_one_checkpoint(
            candidate, cfg, split="test", args=args, llm_client=llm_client, llm_cfg=llm_cfg
        )
        if not args.strict_only and not test_res["judge_reliable"]:
            any_fail = True

        test_root = Path(cfg.test_output_dir)
        test_root.mkdir(parents=True, exist_ok=True)
        (test_root / "leaderboard.json").write_text(
            json.dumps([test_res], ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

        print("\n" + "=" * 96)
        print(f"Phase 2 Table 5 Row ({cfg.baseline_id}, seed={cfg.seed}, ckpt={candidate.name})")
        print("=" * 96)
        val_j = best_meta.get("validation_judge")
        val_j_str = "—" if val_j is None else f"{val_j*100:.2f}"
        test_j_str = "—" if test_res["judge_overall"] is None else f"{test_res['judge_overall']*100:.2f}"
        print(
            f"| {cfg.baseline_id} (s{cfg.seed}) | "
            f"Val Judge={val_j_str} | "
            f"Test Exact={test_res['exact_overall']*100:.2f} | "
            f"Test BLEU-1={test_res['bleu1_overall']*100:.2f} | "
            f"Test Judge={test_j_str} | "
            f"λ={test_res['mean_lambda']:.4f} | "
            f"api_fail={test_res['api_fail']} / parse_fail={test_res['parse_fail']} |"
        )
        print("=" * 96 + "\n")

    if any_fail and not args.no_assert_zero_fail:
        sys.exit(2)


if __name__ == "__main__":
    main()
