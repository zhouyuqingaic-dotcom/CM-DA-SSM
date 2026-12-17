"""Dual-track deterministic (Exact Match, BLEU-1) and LLM Judge metrics utilities.

Verified 100% identical to the paper's main tables (Table 3 & Table 5):
  - Tokenization: `re.findall(r"\\w+", text.lower())` on normalized answers
  - Unigram BLEU-1: sentence-level standard multi-reference clipped unigram
    precision with closest-reference-length brevity penalty (reduces identically
    to standard single-reference BLEU-1 when len(references_norm) == 1).
  - Track 2 LLM Judge: CLOSED uses normalized exact match only; OPEN invokes
    DeepSeek Judge only when normalized exact match fails, counting only
    score == "correct" as correct. Explicitly tracks `api_fail` and `parse_fail`.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from typing import Any, Sequence


VALID_JUDGE_SCORES = ("correct", "partially_correct", "incorrect")
_TOKEN_PATTERN = re.compile(r"\w+")


def tokenize_for_bleu1(text: str) -> list[str]:
    """Unicode word tokenization matching the paper's BLEU-1 protocol."""
    if not text:
        return []
    return _TOKEN_PATTERN.findall(str(text).lower())


def compute_bleu1_sentence(
    pred_norm: str,
    references_norm: Sequence[str],
) -> float:
    """Compute sentence-level unigram BLEU-1 (in [0.0, 1.0]).

    Supports both single-reference (SLAKE, VQA-Med 2019, VQA-RAD) and
    multi-reference (VQA-Med 2021) ground truths using standard clipped
    max-reference counts and closest-reference-length brevity penalty.
    """
    pred_tokens = tokenize_for_bleu1(pred_norm)
    ref_token_lists = [tokenize_for_bleu1(ref) for ref in references_norm]

    if not ref_token_lists:
        return 1.0 if not pred_tokens else 0.0

    if not pred_tokens:
        return 1.0 if any(len(r) == 0 for r in ref_token_lists) else 0.0

    pred_counts = Counter(pred_tokens)
    max_ref_counts: Counter[str] = Counter()
    for ref_tokens in ref_token_lists:
        ref_counts = Counter(ref_tokens)
        for token, count in ref_counts.items():
            if count > max_ref_counts[token]:
                max_ref_counts[token] = count

    clipped = sum(min(count, max_ref_counts[token]) for token, count in pred_counts.items())
    precision = clipped / len(pred_tokens)

    closest_ref_len = min(
        (len(ref_tokens) for ref_tokens in ref_token_lists),
        key=lambda ref_len: (abs(ref_len - len(pred_tokens)), ref_len),
    )
    if len(pred_tokens) >= closest_ref_len:
        bp = 1.0
    else:
        bp = math.exp(1.0 - closest_ref_len / len(pred_tokens))

    return float(bp * precision)


def parse_judge_response_strict(response_text: str) -> dict[str, Any]:
    """Parse DeepSeek Judge JSON output while explicitly tracking failures.

    Returns:
        dict with keys: score, reasoning, api_failed, parse_failed.
    """
    if response_text == "ERROR":
        return {
            "score": "incorrect",
            "reasoning": "API Request Failed.",
            "api_failed": True,
            "parse_failed": False,
        }

    text = str(response_text).strip()
    if text.startswith("```json"):
        text = text[7:]
    elif text.startswith("```"):
        text = text[3:]
    if text.endswith("```"):
        text = text[:-3]
    text = text.strip()

    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return {
            "score": "incorrect",
            "reasoning": f"JSON Decode Error. Raw Output: {text}",
            "api_failed": False,
            "parse_failed": True,
        }

    if not isinstance(parsed, dict):
        return {
            "score": "incorrect",
            "reasoning": f"Non-dict JSON Output. Raw Output: {text}",
            "api_failed": False,
            "parse_failed": True,
        }

    score = parsed.get("score")
    if score not in VALID_JUDGE_SCORES:
        return {
            "score": "incorrect",
            "reasoning": f"Invalid Score generated. Raw Output: {text}",
            "api_failed": False,
            "parse_failed": True,
        }

    reasoning = (
        parsed.get("reasoning")
        or parsed.get("reason")
        or parsed.get("explanation")
        or "No reasoning provided by model."
    )
    return {
        "score": score,
        "reasoning": str(reasoning),
        "api_failed": False,
        "parse_failed": False,
    }


def _safe_mean(values: Sequence[float]) -> float | None:
    if not values:
        return None
    return float(sum(values) / len(values))


def _record_references_norm(row: dict[str, Any]) -> list[str]:
    refs = row.get("references_norm")
    if isinstance(refs, list) and refs:
        return [str(item) for item in refs]
    return [str(row.get("gt_norm", ""))]


def summarize_dual_track_metrics(
    records: Sequence[dict[str, Any]],
    *,
    strict_only: bool,
) -> dict[str, Any]:
    """Compute dual-track Zero-LLM (Exact Match + BLEU-1) and LLM Judge metrics."""
    if not records:
        raise RuntimeError("No evaluation records provided.")

    closed_rows = [r for r in records if r["question_category"] == "closed"]
    open_rows = [r for r in records if r["question_category"] == "open"]

    def _exact_acc(rows: Sequence[dict[str, Any]]) -> float | None:
        return _safe_mean([1.0 if bool(r["is_norm_match"]) else 0.0 for r in rows])

    def _bleu1_acc(rows: Sequence[dict[str, Any]]) -> float | None:
        return _safe_mean(
            [
                float(
                    r["bleu1"]
                    if r.get("bleu1") is not None
                    else compute_bleu1_sentence(
                        str(r.get("pred_norm", "")),
                        _record_references_norm(r),
                    )
                )
                for r in rows
            ]
        )

    def _judge_acc(rows: Sequence[dict[str, Any]]) -> float | None:
        if strict_only:
            return None
        return _safe_mean([1.0 if bool(r["final_correct"]) else 0.0 for r in rows])

    api_fail = sum(1 for r in records if bool(r.get("judge_api_failed", False)))
    parse_fail = sum(1 for r in records if bool(r.get("judge_parse_failed", False)))
    judge_called = sum(1 for r in records if r.get("llm_judge_raw_response") is not None)
    judge_correct = sum(1 for r in records if r.get("llm_judge_score") == "correct")
    judge_partial = sum(1 for r in records if r.get("llm_judge_score") == "partially_correct")
    judge_incorrect = sum(1 for r in records if r.get("llm_judge_score") == "incorrect")

    summary: dict[str, Any] = {
        "metric_protocol": "strict_only" if strict_only else "strict_plus_deepseek_judge",
        "total_count": len(records),
        "closed_count": len(closed_rows),
        "open_count": len(open_rows),
        # Track 1: Zero-LLM Deterministic Metrics
        "exact_overall": _exact_acc(records),
        "exact_closed": _exact_acc(closed_rows),
        "exact_open": _exact_acc(open_rows),
        "bleu1_overall": _bleu1_acc(records),
        "bleu1_closed": _bleu1_acc(closed_rows),
        "bleu1_open": _bleu1_acc(open_rows),
        # Track 2: Semantic LLM Judge Metrics
        "judge_overall": _judge_acc(records),
        "judge_closed": _judge_acc(closed_rows),
        "judge_open": _judge_acc(open_rows),
        # Reliability & Audit Counters
        "judge_called_count": judge_called,
        "judge_correct_count": judge_correct,
        "judge_partially_correct_count": judge_partial,
        "judge_incorrect_count": judge_incorrect,
        "api_fail": api_fail,
        "parse_fail": parse_fail,
        "judge_reliable": (api_fail == 0 and parse_fail == 0),
    }

    # Optional per-question_type breakdown (e.g., VQA-Med 2019 categories)
    if any(r.get("question_type") is not None for r in records):
        by_type: dict[str, dict[str, Any]] = {}
        q_types = sorted({str(r.get("question_type", "UNKNOWN")) for r in records})
        for q_type in q_types:
            sub = [r for r in records if str(r.get("question_type", "UNKNOWN")) == q_type]
            by_type[q_type] = {
                "count": len(sub),
                "exact_acc": _exact_acc(sub),
                "bleu1": _bleu1_acc(sub),
                "judge_acc": _judge_acc(sub),
            }
        summary["by_question_type"] = by_type

    return summary
