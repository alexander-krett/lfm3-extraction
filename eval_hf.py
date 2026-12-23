#!/usr/bin/env python3
"""Resumable Hugging Face PyTorch evaluation matching verify_extraction.py JSONL output."""

from __future__ import annotations

import argparse
from integrity import save_json, save_records, validate_records
import json
import os
import time
from pathlib import Path
from typing import Any

import torch
from datasets import load_dataset
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from extraction_eval import DATASET_ID, DATASET_REVISION, build_messages, evaluate_prediction
from splits import _example_id
from verify_extraction import (
    EvalSummary,
    check_resume_manifest,
    load_existing_predictions,
    safe_config_filename,
    write_summaries,
)


@torch.no_grad()
def evaluate_hf_resumable(
    model: Any,
    tokenizer: Any,
    cases: list[dict[str, Any]],
    config_id: str,
    model_label: str,
    split: str,
    output_dir: Path,
    batch_size: int,
    max_new_tokens: int,
    resume: bool,
) -> EvalSummary:
    """Evaluate a Hugging Face causal LM split with incremental JSONL writes and --resume."""
    pred_dir = output_dir / "predictions"
    fail_dir = output_dir / "failures"
    pred_dir.mkdir(parents=True, exist_ok=True)
    fail_dir.mkdir(parents=True, exist_ok=True)

    stem = f"{safe_config_filename(config_id)}_{split}"
    pred_path = pred_dir / f"{stem}.jsonl"
    fail_path = fail_dir / f"{stem}.jsonl"

    existing: dict[str, dict[str, Any]] = {}
    if resume and pred_path.is_file():
        existing, repaired = load_existing_predictions(pred_path)
        if repaired:
            print(f"[{config_id} / {split}] Repaired {repaired} trailing line(s)")

    if existing:
        existing = {key: row for key, row in existing.items() if not row["infra_error"]}
        if set(existing) - {_example_id(row, i) for i, row in enumerate(cases)}:
            raise ValueError("Unexpected cached HF examples")
        for row in existing.values():
            if "timing_mode" not in row:
                row.update(ttft_ms=None, prompt_tokens=None, timing_mode="legacy_amortized")
        save_records(pred_path, existing.values())
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    model.eval()

    records: list[dict[str, Any]] = []
    pending: list[tuple[int, str, dict[str, Any]]] = []
    for idx, example in enumerate(cases):
        ex_id = _example_id(example, idx)
        if ex_id in existing:
            records.append(existing[ex_id])
        else:
            pending.append((idx, ex_id, example))

    mode = "a" if (resume and pred_path.is_file()) else "w"
    with pred_path.open(mode, encoding="utf-8") as pred_f:
        for start in tqdm(range(0, len(pending), batch_size), desc=f"{config_id} [{split}]", leave=False):
            chunk = pending[start : start + batch_size]
            prompts = [
                tokenizer.apply_chat_template(
                    build_messages(ex),
                    add_generation_prompt=True,
                    tokenize=False,
                    enable_thinking=False,
                )
                for _, _, ex in chunk
            ]
            inputs = tokenizer(
                prompts, return_tensors="pt", padding=True, add_special_tokens=False
            ).to(model.device)
            t0 = time.perf_counter()
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                repetition_penalty=1.1,
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            per_item_ms = elapsed_ms / max(1, len(chunk))
            prompt_width = inputs["input_ids"].shape[1]

            for offset, (out_ids, (_, ex_id, example)) in enumerate(zip(outputs, chunk)):
                gen_ids = out_ids[prompt_width:]
                non_pad = (
                    gen_ids[gen_ids != tokenizer.pad_token_id]
                    if tokenizer.pad_token_id is not None
                    else gen_ids
                )
                gen_len = int(len(non_pad))
                has_eos = (
                    tokenizer.eos_token_id is not None
                    and bool((non_pad == tokenizer.eos_token_id).any())
                )
                finish_reason = "length" if (gen_len >= max_new_tokens and not has_eos) else "stop"
                raw_text = tokenizer.decode(gen_ids, skip_special_tokens=True)
                metrics = evaluate_prediction(
                    raw_text=raw_text,
                    gold_str=example["extraction"],
                    schema_str=example["schema"],
                    finish_reason=finish_reason,
                )
                rec = {
                    "id": ex_id,
                    "config_id": config_id,
                    "split": split,
                    "constrained": False,
                    "doc_type": example.get("doc_type"),
                    "language": example.get("language"),
                    "gold": json.loads(example["extraction"]),
                    "prediction_raw": raw_text,
                    "prediction_parsed": metrics["parsed_tolerant"],
                    "valid_json": metrics["valid_json"],
                    "strict_json": metrics["strict_json"],
                    "schema_compliance": metrics["schema_compliance"],
                    "field_accuracy": metrics["field_accuracy"],
                    "strict_field_accuracy": metrics["strict_field_accuracy"],
                    "exact_match": metrics["exact_match"],
                    "strict_exact_match": metrics["strict_exact_match"],
                    "truncated": metrics["truncated"],
                    "infra_error": metrics["infra_error"],
                    "error_message": None,
                    "finish_reason": finish_reason,
                    "prompt_tokens": int(inputs["attention_mask"][offset].sum().item()),
                    "completion_tokens": gen_len,
                    "ttft_ms": None,
                    "timing_mode": "amortized",
                    "latency_ms": per_item_ms,
                    "pp_tok_per_sec": 0.0,
                    "tg_tok_per_sec": (gen_len / (per_item_ms / 1000.0)) if per_item_ms > 0 else 0.0,
                }
                pred_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                pred_f.flush()
                records.append(rec)

    validate_records(records, {_example_id(r, i) for i, r in enumerate(cases)}, config_id, split)
    save_records(pred_path, records)
    with fail_path.open("w", encoding="utf-8") as fail_f:
        for rec in records:
            if not rec["exact_match"] or rec["infra_error"]:
                fail_f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    n = max(1, len(records))
    lats = sorted(r["latency_ms"] for r in records if r.get("latency_ms") is not None)
    total_sec = sum(lats) / 1000.0 if lats else 0.0
    p95_lat = lats[min(len(lats) - 1, int(0.95 * len(lats)))] if lats else 0.0
    tg_vals = [r["tg_tok_per_sec"] for r in records if (r.get("tg_tok_per_sec") or 0) > 0]
    vram_gb = (torch.cuda.max_memory_reserved() / 1e9) if torch.cuda.is_available() else 0.0

    return EvalSummary(
        config_id=config_id,
        model_file=model_label,
        split=split,
        constrained=False,
        model_size_gb=None,
        timing_mode="legacy_amortized" if any(r["timing_mode"] == "legacy_amortized" for r in records) else "amortized",
        rss_mb=None,
        vram_delta_mb=round(vram_gb * 1000.0, 1) if vram_gb else None,
        n=len(records),
        valid_json=sum(bool(r["valid_json"]) for r in records) / n,
        strict_json=sum(bool(r["strict_json"]) for r in records) / n,
        schema_compliance=sum(bool(r["schema_compliance"]) for r in records) / n,
        field_accuracy=sum(float(r["field_accuracy"]) for r in records) / n,
        strict_field_accuracy=sum(float(r["strict_field_accuracy"]) for r in records) / n,
        exact_match=sum(bool(r["exact_match"]) for r in records) / n,
        strict_exact_match=sum(bool(r["strict_exact_match"]) for r in records) / n,
        truncation_rate=sum(bool(r["truncated"]) for r in records) / n,
        failure_rate=sum(bool(r["infra_error"]) for r in records) / n,
        avg_pp_tok_per_sec=0.0,
        avg_tg_tok_per_sec=sum(tg_vals) / len(tg_vals) if tg_vals else 0.0,
        median_ttft_ms=None,
        median_latency_ms=lats[len(lats) // 2] if lats else 0.0,
        p95_latency_ms=p95_lat,
        docs_per_min=(len(records) / (total_sec / 60.0)) if total_sec > 0 else 0.0,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--revision", default=None)
    parser.add_argument("--config-id", default="HF-BF16")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--splits", nargs="+", default=["test", "test_unseen"])
    parser.add_argument("--dataset-n", type=int, default=-1)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--ignore-manifest-mismatch", action="store_true")
    args = parser.parse_args()

    run_manifest = {
        "model_id": args.model_id,
        "revision": args.revision,
        "config_id": args.config_id,
        "dataset_id": DATASET_ID,
        "dataset_revision": DATASET_REVISION,
        "splits": args.splits,
        "dataset_n": args.dataset_n,
        "ctx_size": 4096,
        "max_tokens": args.max_tokens,
        "cache_prompt": False,
    }
    if args.resume:
        check_resume_manifest(
            args.output_dir,
            run_manifest,
            force=args.ignore_manifest_mismatch,
            manifest_name="manifest_hf.json",
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    run_manifest.update(generation="greedy", repetition_penalty=1.1, timing_mode="amortized")
    save_json(args.output_dir / "manifest_hf.json", run_manifest)
    dtype = (
        torch.bfloat16
        if torch.cuda.is_available() and torch.cuda.is_bf16_supported(including_emulation=False)
        else torch.float16
    )
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_id, revision=args.revision, trust_remote_code=True, padding_side="left"
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        revision=args.revision,
        dtype=dtype,
        device_map="auto",
        trust_remote_code=True,
    )

    summaries: list[EvalSummary] = []
    for split_name in args.splits:
        ds = load_dataset(DATASET_ID, revision=DATASET_REVISION, split=split_name)
        if args.dataset_n > 0 and args.dataset_n < len(ds):
            ds = ds.shuffle(seed=42).select(range(args.dataset_n))
        summaries.append(
            evaluate_hf_resumable(
                model=model,
                tokenizer=tokenizer,
                cases=[dict(r) for r in ds],
                config_id=args.config_id,
                model_label=f"{args.model_id}@{args.revision or 'main'}",
                split=split_name,
                output_dir=args.output_dir,
                batch_size=args.batch_size,
                max_new_tokens=args.max_tokens,
                resume=args.resume,
            )
        )

    write_summaries(summaries, args.output_dir, run_manifest, manifest_name="manifest_hf.json")
    return 0


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    raise SystemExit(main())
