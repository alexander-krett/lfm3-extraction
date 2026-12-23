#!/usr/bin/env python3
"""Slurm ROCm LoRA SFT preflight and 3-epoch training script for LFM3-1.7B."""

from __future__ import annotations

import argparse
import gc
from integrity import save_json, digest
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import torch
from datasets import load_dataset
from peft import LoraConfig, PeftModel
from tqdm.auto import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback
from trl import SFTConfig, SFTTrainer

from extraction_eval import (
    BASE_MODEL_ID,
    BASE_MODEL_REVISION,
    DATASET_ID,
    DATASET_REVISION,
    build_messages,
    canonical_extraction_json,
    evaluate_prediction,
)
from splits import _example_id, create_or_load_splits

LORA_TARGETS_BASE = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "in_proj",
    "out_proj",
    "w1",
    "w2",
    "w3",
]


def to_prompt_completion(example: dict[str, Any]) -> dict[str, Any]:
    """Convert raw dataset row to TRL prompt-completion format (non-thinking)."""
    return {
        "prompt": build_messages(example),
        "completion": [{"role": "assistant", "content": canonical_extraction_json(example)}],
        "chat_template_kwargs": {"enable_thinking": False},
    }


def collect_environment_manifest() -> dict[str, Any]:
    """Record GPU, ROCm/HIP, container, and library version metadata."""
    info: dict[str, Any] = {
        "hostname": platform.node(),
        "python": sys.version,
        "torch": torch.__version__,
        "hip": getattr(torch.version, "hip", None),
        "cuda_available": torch.cuda.is_available(),
        "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "bf16_supported": (
            torch.cuda.is_bf16_supported(including_emulation=False)
            if torch.cuda.is_available()
            else False
        ),
        "pinned_revisions": {
            "base_model": f"{BASE_MODEL_ID}@{BASE_MODEL_REVISION}",
            "dataset": f"{DATASET_ID}@{DATASET_REVISION}",
        },
    }
    for pkg in ("transformers", "trl", "peft", "accelerate", "datasets", "huggingface_hub"):
        try:
            mod = __import__(pkg)
            info[pkg] = getattr(mod, "__version__", "unknown")
        except ImportError:
            info[pkg] = None

    sif_path = Path("/scratch/containers/rocm-pytorch.sif")
    if sif_path.is_file():
        info["container_path"] = str(sif_path)
        info["container_size_bytes"] = sif_path.stat().st_size
        info["container_mtime"] = sif_path.stat().st_mtime

    try:
        smi = subprocess.check_output(
            ["amd-smi", "static", "--asic"], text=True, stderr=subprocess.DEVNULL
        )
        info["amd_smi_asic"] = smi.strip()
    except Exception:
        pass

    if Path("source.sha256").is_file():
        info["source_sha256"] = digest("source.sha256")
    return info


def export_calibration_corpus(
    dataset_train: Any,
    calib_indices: list[int],
    tokenizer: Any,
    calib_dir: Path,
) -> dict[str, Any]:
    """Write stratified non-thinking calibration text (prompts + completions) and metadata."""
    calib_dir.mkdir(parents=True, exist_ok=True)
    calib_path = calib_dir / "imatrix_calibration.txt"
    meta_path = calib_dir / "calibration_meta.json"

    blocks: list[str] = []
    total_tokens = 0
    for idx in calib_indices:
        row = dataset_train[idx]
        messages = build_messages(row) + [
            {"role": "assistant", "content": canonical_extraction_json(row)}
        ]
        rendered = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False,
            enable_thinking=False,
        )
        total_tokens += len(tokenizer.encode(rendered, add_special_tokens=False))
        blocks.append(rendered)

    content = "\n\n".join(blocks) + "\n"
    calib_path.write_text(content, encoding="utf-8")
    sha256 = hashlib.sha256(content.encode("utf-8")).hexdigest()
    meta = {
        "file": str(calib_path),
        "num_examples": len(calib_indices),
        "total_tokens": total_tokens,
        "sha256": sha256,
        "dataset_id": DATASET_ID,
        "dataset_revision": DATASET_REVISION,
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


@torch.no_grad()
def evaluate_hf_split(
    model: Any,
    tokenizer: Any,
    examples: Any,
    split_name: str,
    batch_size: int = 8,
    max_new_tokens: int = 1024,
    jsonl_path: Path | None = None,
) -> dict[str, Any]:
    """Run batched left-padded greedy generation on a split and compute all metrics."""
    prev_padding = tokenizer.padding_side
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    model.eval()

    records: list[dict[str, Any]] = []
    n = len(examples)
    try:
        for start in tqdm(range(0, n, batch_size), desc=f"HF eval {split_name}", leave=False):
            end = min(start + batch_size, n)
            batch = [examples[i] for i in range(start, end)]
            prompts = [
                tokenizer.apply_chat_template(
                    build_messages(e),
                    add_generation_prompt=True,
                    tokenize=False,
                    enable_thinking=False,
                )
                for e in batch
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
            prompt_width = inputs["input_ids"].shape[1]

            for offset, (out_ids, example) in enumerate(zip(outputs, batch)):
                gen_ids = out_ids[prompt_width:]
                # Count non-pad tokens and detect length truncation.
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
                ex_id = _example_id(example, start + offset)
                records.append(
                    {
                        "id": ex_id,
                        "split": split_name,
                        "doc_type": example.get("doc_type"),
                        "language": example.get("language"),
                        "raw_text": raw_text,
                        "finish_reason": finish_reason,
                        "completion_tokens": gen_len,
                        "batch_latency_ms": round(elapsed_ms / len(batch), 2),
                        **{k: v for k, v in metrics.items() if k != "parsed_tolerant"},
                    }
                )
    finally:
        tokenizer.padding_side = prev_padding

    if jsonl_path is not None:
        jsonl_path.parent.mkdir(parents=True, exist_ok=True)
        with jsonl_path.open("w", encoding="utf-8") as f:
            for rec in records:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    total = max(1, len(records))
    return {
        "split": split_name,
        "n": len(records),
        "valid_json": sum(r["valid_json"] for r in records) / total,
        "strict_json": sum(r["strict_json"] for r in records) / total,
        "schema_compliance": sum(r["schema_compliance"] for r in records) / total,
        "field_accuracy": sum(r["field_accuracy"] for r in records) / total,
        "strict_field_accuracy": sum(r["strict_field_accuracy"] for r in records) / total,
        "exact_match": sum(r["exact_match"] for r in records) / total,
        "strict_exact_match": sum(r["strict_exact_match"] for r in records) / total,
        "truncation_rate": sum(r["truncated"] for r in records) / total,
        "failure_rate": sum(r["infra_error"] for r in records) / total,
    }


def analyze_token_lengths(dataset_pc: Any, tokenizer: Any, max_length: int) -> dict[str, Any]:
    """Measure combined prompt+completion token length distribution."""
    lengths: list[int] = []
    for row in tqdm(dataset_pc, desc="Token length audit", leave=False):
        rendered = tokenizer.apply_chat_template(
            row["prompt"] + row["completion"],
            tokenize=False,
            add_generation_prompt=False,
            enable_thinking=False,
        )
        lengths.append(len(tokenizer.encode(rendered, add_special_tokens=False)))
    lengths.sort()
    n = len(lengths)
    over = sum(1 for x in lengths if x > max_length)
    return {
        "n": n,
        "min": lengths[0],
        "p50": lengths[n // 2],
        "p95": lengths[min(n - 1, int(0.95 * n))],
        "p99": lengths[min(n - 1, int(0.99 * n))],
        "max": lengths[-1],
        "over_max_length": over,
        "max_length": max_length,
        "longest_indices": sorted(range(n), key=lambda i: -lengths[i])[:20],
    }


def build_peft_config(enable_gate_proj: bool) -> LoraConfig:
    """Create LoRA configuration for LFM3-1.7B."""
    targets = list(LORA_TARGETS_BASE)
    if enable_gate_proj:
        targets.append("gate_proj")
    return LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=targets,
        task_type="CAUSAL_LM",
    )


def assert_lora_and_masking(
    trainer: SFTTrainer,
    tokenizer: Any,
    enable_gate_proj: bool,
) -> dict[str, Any]:
    """Verify right padding, gate_proj attachment, and completion-only loss masking."""
    assert tokenizer.padding_side == "right", f"Expected right padding, got {tokenizer.padding_side}"
    trainable_names = [n for n, p in trainer.model.named_parameters() if p.requires_grad]
    gate_matches = [n for n in trainable_names if "gate_proj" in n]
    if enable_gate_proj:
        assert gate_matches, "gate_proj was enabled in LoraConfig but matched zero trainable modules!"

    dl = trainer.get_train_dataloader()
    batch = next(iter(dl))
    labels = batch["labels"]
    input_ids = batch["input_ids"]
    ignored_tokens = int((labels == -100).sum().item())
    active_tokens = int((labels != -100).sum().item())
    assert ignored_tokens > 0 and active_tokens > 0, (
        f"Completion-only masking invalid: ignored={ignored_tokens}, active={active_tokens}"
    )

    # Check first sequence: prompt prefix must be -100, non-pad suffix active.
    seq_labels = labels[0].tolist()
    first_active = next(i for i, v in enumerate(seq_labels) if v != -100)
    assert first_active > 0, "Expected prompt prefix to be masked with -100"
    decoded_active = tokenizer.decode(
        [tok for tok, lbl in zip(input_ids[0].tolist(), seq_labels) if lbl != -100],
        skip_special_tokens=True,
    )
    return {
        "trainable_params": sum(p.numel() for p in trainer.model.parameters() if p.requires_grad),
        "total_params": sum(p.numel() for p in trainer.model.parameters()),
        "gate_proj_module_count": len(gate_matches),
        "sample_batch_ignored_tokens": ignored_tokens,
        "sample_batch_active_tokens": active_tokens,
        "sample_active_preview": decoded_active[:120],
    }


def make_sft_config(
    output_dir: Path,
    microbatch: int,
    grad_accum: int,
    max_length: int,
    epochs: float,
    max_steps: int = -1,
    eval_strategy: str = "no",
    save_strategy: str = "no",
) -> SFTConfig:
    """Build SFTConfig for ROCm bf16 training."""
    return SFTConfig(
        output_dir=str(output_dir),
        num_train_epochs=epochs,
        max_steps=max_steps,
        per_device_train_batch_size=microbatch,
        per_device_eval_batch_size=microbatch,
        gradient_accumulation_steps=grad_accum,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        learning_rate=2e-4,
        lr_scheduler_type="cosine",
        warmup_steps=0.05,
        max_length=max_length,
        logging_steps=10,
        eval_strategy=eval_strategy,
        save_strategy=save_strategy,
        save_total_limit=3,
        save_steps=100,
        bf16=True,
        fp16=False,
        seed=42,
        report_to="none",
    )


class EpochValidationCallback(TrainerCallback):
    """Evaluate exact extraction metrics on val split each epoch and save best adapter."""

    def __init__(
        self,
        val_examples: Any,
        tokenizer: Any,
        checkpoints_dir: Path,
        metrics_dir: Path,
        eval_batch_size: int = 8,
    ) -> None:
        self.val_examples = val_examples
        self.tokenizer = tokenizer
        self.checkpoints_dir = checkpoints_dir
        self.metrics_dir = metrics_dir
        self.eval_batch_size = eval_batch_size
        self.history: list[dict[str, Any]] = []
        self.best_score: tuple[float, float] = (-1.0, -1.0)
        self.best_epoch: int = 0
        self.best_adapter_dir = checkpoints_dir / "best_adapter"

    def restore(self, checkpoint: Path) -> None:
        state = json.loads((checkpoint / "selection.json").read_text())
        self.history = state["history"]
        self.best_epoch = state["best_epoch"]
        self.best_score = tuple(state["score"])
        if self.best_epoch:
            self.best_adapter_dir = self.checkpoints_dir / state["adapter"]
            if not (self.best_adapter_dir / "adapter_config.json").is_file():
                raise RuntimeError("Winning adapter missing from restored checkpoint")
        save_json(self.metrics_dir / "epoch_metrics.json", self.history)

    def on_save(self, args, state, control, **kwargs):
        checkpoint = self.checkpoints_dir / f"checkpoint-{state.global_step}"
        save_json(checkpoint / "selection.json", {
            "history": self.history, "best_epoch": self.best_epoch, "score": self.best_score,
            "adapter": str(self.best_adapter_dir.relative_to(self.checkpoints_dir)),
        })

    def on_epoch_end(self, args, state, control, **kwargs):
        control.should_save = True

    def on_evaluate(self, args, state, control, metrics, model=None, **kwargs):
        eval_loss = metrics["eval_loss"]
        epoch_num = int(round(state.epoch or len(self.history) + 1))
        epoch_adapter = self.checkpoints_dir / f"epoch-{epoch_num}" / "adapter"
        epoch_adapter.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(str(epoch_adapter))

        val_metrics = evaluate_hf_split(
            model=model,
            tokenizer=self.tokenizer,
            examples=self.val_examples,
            split_name=f"val_epoch_{epoch_num}",
            batch_size=self.eval_batch_size,
            jsonl_path=self.metrics_dir / f"val_epoch_{epoch_num}.jsonl",
        )
        record = {"epoch": epoch_num, "global_step": state.global_step, "eval_loss": eval_loss, **val_metrics}
        self.history.append(record)
        save_json(self.metrics_dir / "epoch_metrics.json", self.history)

        key = (val_metrics["field_accuracy"], val_metrics["exact_match"])
        if key > self.best_score:
            self.best_score = key
            self.best_epoch = epoch_num
            self.best_adapter_dir = epoch_adapter

        print(
            f"[Epoch {epoch_num}] val field_acc={val_metrics['field_accuracy']:.2%} "
            f"exact={val_metrics['exact_match']:.2%} strict_exact={val_metrics['strict_exact_match']:.2%} "
            f"valid_json={val_metrics['valid_json']:.2%} (best_epoch={self.best_epoch})",
            flush=True,
        )
        # Ensure training resumes with right padding and train mode.
        self.tokenizer.padding_side = "right"
        model.train()


def load_base_model_and_tokenizer() -> tuple[Any, Any]:
    """Load pinned LFM3-1.7B model in bf16 and right-padded tokenizer."""
    tokenizer = AutoTokenizer.from_pretrained(
        BASE_MODEL_ID,
        revision=BASE_MODEL_REVISION,
        trust_remote_code=True,
        padding_side="right",
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_ID,
        revision=BASE_MODEL_REVISION,
        dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    return model, tokenizer


def run_preflight(args: argparse.Namespace) -> int:
    """Validate VRAM, masking, gate_proj, long sequences, merge/reload, and output preflight_config.json."""
    out_dir = args.output_dir
    metrics_dir = out_dir / "metrics"
    splits_dir = out_dir / "splits"
    calib_dir = out_dir / "calibration"
    metrics_dir.mkdir(parents=True, exist_ok=True)

    ds_train = load_dataset(DATASET_ID, revision=DATASET_REVISION, split="train")
    split_manifest = create_or_load_splits(ds_train, output_dir=splits_dir)
    train_raw = ds_train.select(split_manifest["train_sft_indices"])
    val_raw = ds_train.select(split_manifest["val_indices"])

    _, tokenizer = load_base_model_and_tokenizer()
    calib_meta = export_calibration_corpus(
        ds_train, split_manifest["calib_indices"], tokenizer, calib_dir
    )

    train_pc = train_raw.map(to_prompt_completion, remove_columns=train_raw.column_names)
    val_pc = val_raw.map(to_prompt_completion, remove_columns=val_raw.column_names)

    len_stats = analyze_token_lengths(train_pc, tokenizer, max_length=args.max_length)
    # Build a 40-example stress subset containing the 20 longest + 20 normal examples.
    stress_indices = list(dict.fromkeys(len_stats["longest_indices"] + list(range(20))))
    stress_pc = train_pc.select(stress_indices)

    peft_cfg = build_peft_config(enable_gate_proj=not args.disable_gate_proj)
    chosen_microbatch = 2
    chosen_grad_accum = 8
    mask_report: dict[str, Any] = {}
    peak_vram_gb = 0.0

    for microbatch, grad_accum in [(2, 8), (1, 16)]:
        print(f"Preflight trial: microbatch={microbatch}, grad_accum={grad_accum}...", flush=True)
        model, tokenizer = load_base_model_and_tokenizer()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        try:
            tmp_ckpt = out_dir / "preflight_tmp"
            cfg = make_sft_config(
                output_dir=tmp_ckpt,
                microbatch=microbatch,
                grad_accum=grad_accum,
                max_length=args.max_length,
                epochs=1,
                max_steps=20,
            )
            trainer = SFTTrainer(
                model=model,
                args=cfg,
                train_dataset=stress_pc,
                eval_dataset=val_pc.select(range(16)),
                processing_class=tokenizer,
                peft_config=peft_cfg,
            )
            mask_report = assert_lora_and_masking(
                trainer, tokenizer, enable_gate_proj=not args.disable_gate_proj
            )
            trainer.train()

            # 1 validation pass (16 examples) + save + merge + reload check.
            val_sample_metrics = evaluate_hf_split(
                model=trainer.model,
                tokenizer=tokenizer,
                examples=val_raw.select(range(16)),
                split_name="preflight_val16",
                batch_size=4,
            )
            adapter_dir = out_dir / "preflight_adapter"
            merged_dir = args.preflight_merged_dir or (out_dir / "preflight_merged")
            trainer.save_model(str(adapter_dir))
            merged = trainer.model.merge_and_unload()
            merged.save_pretrained(str(merged_dir))
            tokenizer.save_pretrained(str(merged_dir))

            reloaded = AutoModelForCausalLM.from_pretrained(
                str(merged_dir), dtype=torch.bfloat16, device_map="auto", trust_remote_code=True
            )
            del reloaded
            if torch.cuda.is_available():
                peak_vram_gb = torch.cuda.max_memory_reserved() / 1e9

            chosen_microbatch = microbatch
            chosen_grad_accum = grad_accum
            shutil.rmtree(tmp_ckpt, ignore_errors=True)
            shutil.rmtree(adapter_dir, ignore_errors=True)
            if args.preflight_merged_dir is None:
                shutil.rmtree(merged_dir, ignore_errors=True)
            break
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower() and microbatch == 2:
                print("Preflight microbatch=2 hit OOM; falling back to microbatch=1, grad_accum=16.")
                del model
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                continue
            raise

    preflight_config = {
        "preflight_passed": True,
        "microbatch": chosen_microbatch,
        "gradient_accumulation_steps": chosen_grad_accum,
        "effective_batch_size": chosen_microbatch * chosen_grad_accum,
        "max_length": args.max_length,
        "dtype": "bfloat16",
        "epochs": 3,
        "enable_gate_proj": not args.disable_gate_proj,
        "peak_vram_gb": round(peak_vram_gb, 3),
    }
    (out_dir / "preflight_config.json").write_text(
        json.dumps(preflight_config, indent=2), encoding="utf-8"
    )
    report = {
        "preflight_config": preflight_config,
        "token_lengths": {k: v for k, v in len_stats.items() if k != "longest_indices"},
        "lora_and_masking": mask_report,
        "val_sample_16": val_sample_metrics,
        "calibration": calib_meta,
        "environment": collect_environment_manifest(),
    }
    (metrics_dir / "preflight.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Preflight PASSED: {json.dumps(preflight_config)}")
    return 0


def run_train(args: argparse.Namespace) -> int:
    """Run 3-epoch SFT training with per-epoch val selection and clean output separation."""
    out_dir = args.output_dir
    ckpt_dir = out_dir / "checkpoints"
    adapter_dir = out_dir / "adapter"
    merged_dir = out_dir / "merged"
    calib_dir = out_dir / "calibration"
    splits_dir = out_dir / "splits"
    metrics_dir = out_dir / "metrics"
    for d in (ckpt_dir, adapter_dir, merged_dir, calib_dir, splits_dir, metrics_dir):
        d.mkdir(parents=True, exist_ok=True)

    cfg_data: dict[str, Any] = {}
    if args.config is not None:
        cfg_data = json.loads(args.config.read_text(encoding="utf-8"))
        assert cfg_data.get("preflight_passed"), f"Preflight config did not pass: {args.config}"

    microbatch = int(cfg_data.get("microbatch", args.microbatch))
    grad_accum = int(cfg_data.get("gradient_accumulation_steps", args.grad_accum))
    max_length = int(cfg_data.get("max_length", args.max_length))
    epochs = int(cfg_data.get("epochs", args.epochs))
    enable_gate_proj = bool(
        cfg_data.get("enable_gate_proj", True) and not args.disable_gate_proj
    )

    ds = load_dataset(DATASET_ID, revision=DATASET_REVISION)
    split_manifest = create_or_load_splits(ds["train"], output_dir=splits_dir)
    train_raw = ds["train"].select(split_manifest["train_sft_indices"])
    val_raw = ds["train"].select(split_manifest["val_indices"])

    model, tokenizer = load_base_model_and_tokenizer()
    calib_meta = export_calibration_corpus(
        ds["train"], split_manifest["calib_indices"], tokenizer, calib_dir
    )

    if args.regression:
        train_raw = train_raw.select(range(16))
        val_raw = val_raw.select(range(2))
        epochs = 2 if args.resume else 1
    train_pc = train_raw.map(to_prompt_completion, remove_columns=train_raw.column_names)
    val_pc = val_raw.map(to_prompt_completion, remove_columns=val_raw.column_names)

    peft_cfg = build_peft_config(enable_gate_proj=enable_gate_proj)
    sft_cfg = make_sft_config(
        output_dir=ckpt_dir,
        microbatch=microbatch,
        grad_accum=grad_accum,
        max_length=max_length,
        epochs=epochs,
        eval_strategy="epoch",
        save_strategy="steps",
    )
    epoch_cb = EpochValidationCallback(
        val_examples=val_raw,
        tokenizer=tokenizer,
        checkpoints_dir=ckpt_dir,
        metrics_dir=metrics_dir,
        eval_batch_size=args.eval_batch_size,
    )

    trainer = SFTTrainer(
        model=model,
        args=sft_cfg,
        train_dataset=train_pc,
        eval_dataset=val_pc,
        processing_class=tokenizer,
        peft_config=peft_cfg,
        callbacks=[epoch_cb],
    )
    mask_report = assert_lora_and_masking(trainer, tokenizer, enable_gate_proj=enable_gate_proj)

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    resume_ckpt: str | bool | None = None
    if args.resume:
        ckpts = sorted(ckpt_dir.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))
        complete = [c for c in ckpts if all((c / name).is_file() for name in
                    ("selection.json", "trainer_state.json", "optimizer.pt", "scheduler.pt",
                     "rng_state.pth", "adapter_model.safetensors"))]
        if not complete:
            raise RuntimeError("No complete resumable trainer checkpoint")
        if complete:
            epoch_cb.restore(complete[-1])
            resume_ckpt = str(complete[-1])
            print(f"Resuming training from {resume_ckpt}", flush=True)

    train_result = trainer.train(resume_from_checkpoint=resume_ckpt)
    peak_vram_gb = torch.cuda.max_memory_reserved() / 1e9 if torch.cuda.is_available() else 0.0

    if args.regression:
        expected = list(range(1, epochs + 1))
        assert [row["epoch"] for row in epoch_cb.history] == expected
        assert all(row["eval_loss"] is not None for row in epoch_cb.history)
        assert (ckpt_dir / f"checkpoint-{trainer.state.global_step}" / "selection.json").exists()
        print("Checkpoint regression passed", expected)
        return 0

    # Reload base model + best epoch adapter so we merge strictly the winning epoch.
    best_epoch = epoch_cb.best_epoch or epochs
    best_adapter = epoch_cb.best_adapter_dir
    if adapter_dir.exists():
        shutil.rmtree(adapter_dir)
    shutil.copytree(best_adapter, adapter_dir)

    del trainer, model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    base_model, tokenizer = load_base_model_and_tokenizer()
    peft_best = PeftModel.from_pretrained(base_model, str(adapter_dir))
    def probe(model, tok, label):
        path = metrics_dir / f"probe_{label}.jsonl"
        evaluate_hf_split(model, tok, val_raw.select([0]), label, batch_size=1, jsonl_path=path)
        return json.loads(path.read_text())["raw_text"]

    expected = probe(peft_best, tokenizer, "adapter")
    merged_model = peft_best.merge_and_unload()
    merged_model.save_pretrained(str(merged_dir))
    tokenizer.save_pretrained(str(merged_dir))

    del merged_model, peft_best, base_model
    gc.collect()
    torch.cuda.empty_cache()
    tokenizer = AutoTokenizer.from_pretrained(merged_dir, trust_remote_code=True)
    merged_model = AutoModelForCausalLM.from_pretrained(
        merged_dir, trust_remote_code=True, dtype=torch.bfloat16, device_map="auto")
    if probe(merged_model, tokenizer, "reloaded") != expected:
        raise RuntimeError("Merged model greedy validation differs from selected adapter. Inspect probe logs.")
    save_json(metrics_dir / "manifest_hf.json", {
        "dataset_revision": DATASET_REVISION, "max_tokens": 1024,
        "model_sha256": {p.name: digest(p) for p in merged_dir.glob("*.safetensors")},
        "best_epoch": best_epoch, "generation": "greedy", "repetition_penalty": 1.1,
    })
    # Full 800-doc HF reference evaluation on the merged checkpoint.
    from dataclasses import asdict
    from eval_hf import evaluate_hf_resumable

    hf_eval = {}
    for split_name in ("test", "test_unseen"):
        summary = evaluate_hf_resumable(
            model=merged_model,
            tokenizer=tokenizer,
            cases=[dict(r) for r in ds[split_name]],
            config_id="v2-HF-BF16" if enable_gate_proj else "v2-A-HF-BF16",
            model_label=str(merged_dir),
            split=split_name,
            output_dir=metrics_dir,
            batch_size=args.eval_batch_size,
            max_new_tokens=1024,
            resume=False,
        )
        hf_eval[split_name] = asdict(summary)

    (metrics_dir / "hf_eval_summary.json").write_text(
        json.dumps(hf_eval, indent=2), encoding="utf-8"
    )
    manifest = {
        "model_version": "v2.0" if enable_gate_proj else "v2-A-no-gate-proj",
        "training_args": {
            "epochs": epochs,
            "microbatch": microbatch,
            "gradient_accumulation_steps": grad_accum,
            "effective_batch_size": microbatch * grad_accum,
            "max_length": max_length,
            "enable_gate_proj": enable_gate_proj,
            "learning_rate": 2e-4,
            "lora_r": 16,
            "lora_alpha": 32,
        },
        "best_epoch": best_epoch,
        "epoch_metrics": epoch_cb.history,
        "train_runtime_sec": train_result.metrics.get("train_runtime"),
        "peak_vram_gb": round(peak_vram_gb, 3),
        "lora_and_masking": mask_report,
        "calibration": calib_meta,
        "hf_eval": hf_eval,
        "environment": collect_environment_manifest(),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Training complete! Best epoch={best_epoch}, merged model at {merged_dir}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--regression", action="store_true")
    parser.add_argument("--preflight", action="store_true", help="Run preflight checks instead of full SFT")
    parser.add_argument("--config", type=Path, default=None, help="Path to preflight_config.json")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--microbatch", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=4096)
    parser.add_argument("--eval-batch-size", type=int, default=4)
    parser.add_argument("--disable-gate-proj", action="store_true", help="Ablation: omit gate_proj LoRA")
    parser.add_argument("--resume", action="store_true", help="Resume from latest checkpoint in output-dir")
    parser.add_argument(
        "--preflight-merged-dir",
        type=Path,
        default=None,
        help="Optional directory to retain the preflight merged model for GGUF smoke testing",
    )
    args = parser.parse_args()

    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("WANDB_DISABLED", "true")
    return run_preflight(args) if args.preflight else run_train(args)


if __name__ == "__main__":
    raise SystemExit(main())
