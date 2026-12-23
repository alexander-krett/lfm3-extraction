#!/usr/bin/env python3
"""Verify LFM3-1.7B GGUF and Hugging Face models on structured JSON extraction.

Features:
- Globally unique config IDs (e.g., F16, Q8_0, Q4_K_M-std, Q4_K_M-imatrix, Q4_K_M-imatrix+schema)
- Streaming HTTP client measurement for accurate TTFT, latency percentiles, pp/tg t/s, docs/min
- Legacy normalized + strict JSON / schema compliance / strict field accuracy metrics
- Resumable per-example JSONL predictions with truncated-line recovery, deduplication, and retries
"""

from __future__ import annotations

import argparse
import hashlib
from integrity import digest, save_json, save_records, validate_records
import csv
import json
import os
import platform
import shutil
import socket
import statistics
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import requests
from tqdm import tqdm

from extraction_eval import (
    DATASET_ID,
    DATASET_REVISION,
    SYSTEM_PROMPT,
    build_messages,
    evaluate_prediction,
)
from splits import _example_id

OFFLINE_SMOKE_CASES: list[dict[str, Any]] = [
    {
        "id": "smoke_00_receipt",
        "doc_type": "receipt_smoke",
        "language": "en",
        "schema": json.dumps(
            {
                "type": "object",
                "properties": {
                    "vendor": {"type": "string"},
                    "date": {"type": ["string", "null"]},
                    "total_amount": {"type": ["number", "null"]},
                    "currency": {"type": ["string", "null"]},
                    "paid": {"type": ["boolean", "null"]},
                },
                "required": ["vendor", "date", "total_amount", "currency", "paid"],
                "additionalProperties": False,
            }
        ),
        "document": (
            "NORTHSIDE HARDWARE LLC\n"
            "Receipt #R-4491\n"
            "Date: 03/14/2026\n"
            "2x M3 Brass Standoff Kit   $18.50\n"
            "1x USB-C Logic Probe       $42.00\n"
            "Total Due: $60.50\n"
            "Status: Paid by card"
        ),
        "extraction": json.dumps(
            {
                "vendor": "NORTHSIDE HARDWARE LLC",
                "date": "2026-03-14",
                "total_amount": 60.5,
                "currency": "USD",
                "paid": True,
            }
        ),
    },
    {
        "id": "smoke_01_telemetry",
        "doc_type": "sparse_telemetry_smoke",
        "language": "en",
        "schema": json.dumps(
            {
                "type": "object",
                "properties": {
                    "device_id": {"type": "string"},
                    "severity": {"type": "string", "enum": ["info", "warning", "critical"]},
                    "temperature_c": {"type": ["number", "null"]},
                    "firmware_version": {"type": ["string", "null"]},
                    "affected_pins": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["device_id", "severity", "temperature_c", "firmware_version", "affected_pins"],
                "additionalProperties": False,
            }
        ),
        "document": (
            "ALERT NOTICE\n"
            "Node: uno-q-bench-04\n"
            "Severity: Critical overheating detected on mainboard.\n"
            "Core temperature reached 84.2 C.\n"
            "No GPIO pins reported faults."
        ),
        "extraction": json.dumps(
            {
                "device_id": "uno-q-bench-04",
                "severity": "critical",
                "temperature_c": 84.2,
                "firmware_version": None,
                "affected_pins": [],
            }
        ),
    },
    {
        "id": "smoke_02_booking",
        "doc_type": "booking_smoke",
        "language": "en",
        "schema": json.dumps(
            {
                "type": "object",
                "properties": {
                    "confirmation_code": {"type": "string"},
                    "guest_name": {"type": "string"},
                    "check_in_date": {"type": "string"},
                    "check_in_time": {"type": ["string", "null"]},
                    "items": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "name": {"type": "string"},
                                "quantity": {"type": "integer"},
                            },
                            "required": ["name", "quantity"],
                            "additionalProperties": False,
                        },
                    },
                },
                "required": ["confirmation_code", "guest_name", "check_in_date", "check_in_time", "items"],
                "additionalProperties": False,
            }
        ),
        "document": (
            "Reservation Confirmed\n"
            "Code: BK-9021A\n"
            "Guest: Dr. Elena Rostova\n"
            "Original arrival: May 9, 2026 at 2:00 PM\n"
            "Updated arrival: May 10, 2026 at 4:30 PM\n"
            "Add-ons requested: 2 Airport Shuttle, 1 Baby Crib"
        ),
        "extraction": json.dumps(
            {
                "confirmation_code": "BK-9021A",
                "guest_name": "Elena Rostova",
                "check_in_date": "2026-05-10",
                "check_in_time": "16:30",
                "items": [
                    {"name": "Airport Shuttle", "quantity": 2},
                    {"name": "Baby Crib", "quantity": 1},
                ],
            }
        ),
    },
    {
        "id": "smoke_03_invoice_de",
        "doc_type": "multilingual_invoice_smoke",
        "language": "de",
        "schema": json.dumps(
            {
                "type": "object",
                "properties": {
                    "invoice_number": {"type": "string"},
                    "customer_name": {"type": "string"},
                    "total_amount": {"type": "number"},
                    "currency": {"type": "string"},
                    "payment_method": {"type": ["string", "null"], "enum": ["card", "bank_transfer", "cash", None]},
                },
                "required": ["invoice_number", "customer_name", "total_amount", "currency", "payment_method"],
                "additionalProperties": False,
            }
        ),
        "document": (
            "Rechnung Nr.: RE-2026-771\n"
            "Kunde: Herr Lukas Weber\n"
            "Gesamtbetrag: 1.234,50 €\n"
            "Zahlungsart: Überweisung"
        ),
        "extraction": json.dumps(
            {
                "invoice_number": "RE-2026-771",
                "customer_name": "Lukas Weber",
                "total_amount": 1234.5,
                "currency": "EUR",
                "payment_method": "bank_transfer",
            }
        ),
    },
]


def resolve_llama_server(explicit: Path | None = None) -> Path:
    """Locate llama-server binary across Slurm, PATH, and macOS Homebrew."""
    candidates: list[Path] = []
    if explicit is not None:
        candidates.append(explicit)
    if os.environ.get("LLAMA_SERVER_BIN"):
        candidates.append(Path(os.environ["LLAMA_SERVER_BIN"]))
    which_bin = shutil.which("llama-server")
    if which_bin:
        candidates.append(Path(which_bin))
    candidates.extend(
        [
            Path("/scratch/tools/llama.cpp/build/bin/llama-server"),
            Path("/opt/homebrew/bin/llama-server"),
        ]
    )
    for cand in candidates:
        if cand.is_file() and os.access(cand, os.X_OK):
            return cand
    raise FileNotFoundError(
        "Could not find executable llama-server. Pass --llama-server or set LLAMA_SERVER_BIN."
    )


def find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def get_rss_mb(pid: int) -> float | None:
    try:
        out = subprocess.check_output(["ps", "-o", "rss=", "-p", str(pid)], text=True).strip()
        return int(out) / 1024.0
    except Exception:
        return None


def get_amd_vram_mb() -> float | None:
    """Query current GPU VRAM used (MB) via amd-smi if running on ROCm."""
    for card in Path("/sys/class/drm").glob("card[0-9]*/device"):
        try:
            if int((card / "mem_info_vram_total").read_text()) >= 12 * 1024**3:
                return int((card / "mem_info_vram_used").read_text()) / 1e6
        except (OSError, ValueError):
            continue
    if shutil.which("amd-smi") is None:
        return None
    try:
        out = subprocess.check_output(
            ["amd-smi", "metric", "-m", "--json"],
            text=True,
            stderr=subprocess.DEVNULL,
        )
        data = json.loads(out)
        gpus = data if isinstance(data, list) else data.get("gpu_data", [])
        if gpus and isinstance(gpus, list):
            mem = gpus[0].get("mem_usage", {})
            val = mem.get("used_vram", {})
            if isinstance(val, dict):
                return float(val.get("value", 0.0))
            if isinstance(val, (int, float)):
                return float(val)
    except Exception:
        pass
    return None


@dataclass
class EvalSummary:
    config_id: str
    model_file: str
    split: str
    constrained: bool
    model_size_gb: float | None
    rss_mb: float | None
    vram_delta_mb: float | None
    n: int
    valid_json: float
    strict_json: float
    schema_compliance: float
    field_accuracy: float
    strict_field_accuracy: float
    exact_match: float
    strict_exact_match: float
    truncation_rate: float
    failure_rate: float
    avg_pp_tok_per_sec: float
    avg_tg_tok_per_sec: float
    median_ttft_ms: float | None
    median_latency_ms: float
    p95_latency_ms: float
    docs_per_min: float
    timing_mode: str = "streaming"


class LlamaServer:
    """Manage a local llama-server subprocess with streaming TTFT & cache controls."""

    def __init__(
        self,
        binary: Path,
        model_path: Path,
        ctx_size: int = 4096,
        max_tokens: int = 1024,
        ngl: int = 99,
        cache_prompt: bool = True,
    ) -> None:
        self.binary = binary
        self.model_path = model_path
        self.ctx_size = ctx_size
        self.max_tokens = max_tokens
        self.ngl = ngl
        self.cache_prompt = cache_prompt
        self.port = find_free_port()
        self.base_url = f"http://127.0.0.1:{self.port}"
        self.proc: subprocess.Popen[str] | None = None
        self.log_path = Path(f"/tmp/llama-server-{self.port}.log")
        self._log_file: Any = None
        self.pre_load_vram_mb: float | None = None
        self.session = requests.Session()
        self.session.trust_env = False

    def __enter__(self) -> "LlamaServer":
        self.pre_load_vram_mb = get_amd_vram_mb()
        cmd = [
            str(self.binary),
            "-m",
            str(self.model_path),
            "--host",
            "127.0.0.1",
            "--port",
            str(self.port),
            "-ngl",
            str(self.ngl),
            "--ctx-size",
            str(self.ctx_size),
            "--parallel",
            "1",
            "--jinja",
            "--reasoning",
            "off",
            "--no-reasoning-preserve",
        ]
        if not self.cache_prompt:
            cmd.append("--no-cache-prompt")

        self._log_file = self.log_path.open("w", encoding="utf-8")
        self.proc = subprocess.Popen(
            cmd,
            stdout=self._log_file,
            stderr=subprocess.STDOUT,
            text=True,
        )
        deadline = time.time() + 180.0
        while time.time() < deadline:
            if self.proc.poll() is not None:
                self._log_file.flush()
                tail = self.log_path.read_text(encoding="utf-8", errors="replace")[-1500:]
                raise RuntimeError(f"llama-server exited early ({self.proc.returncode}): {tail}")
            try:
                r = self.session.get(f"{self.base_url}/health", timeout=1.0)
                if r.status_code == 200:
                    return self
            except requests.RequestException:
                pass
            time.sleep(0.25)
        self._log_file.flush()
        tail = self.log_path.read_text(encoding="utf-8", errors="replace")[-1500:]
        raise TimeoutError(f"Timed out waiting for llama-server on {self.model_path}: {tail}")

    def __exit__(self, *_: Any) -> None:
        self.session.close()
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        if self._log_file is not None:
            self._log_file.close()
        self.log_path.unlink(missing_ok=True)

    def extract_stream(
        self, example: dict[str, Any], constrained: bool = False
    ) -> dict[str, Any]:
        """Run streaming chat completion to measure TTFT, latency, and token speeds."""
        payload: dict[str, Any] = {
            "messages": build_messages(example),
            "temperature": 0.0,
            "repeat_penalty": 1.1,
            "max_tokens": self.max_tokens,
            "stream": True,
            "cache_prompt": self.cache_prompt,
        }
        if constrained:
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": "extraction",
                    "strict": True,
                    "schema": json.loads(example["schema"]),
                },
            }

        t_start = time.perf_counter()
        ttft_ms: float | None = None
        chunks: list[str] = []
        finish_reason: str | None = None
        timings: dict[str, Any] = {}
        usage: dict[str, Any] = {}

        with self.session.post(
            f"{self.base_url}/v1/chat/completions",
            json=payload,
            stream=True,
            timeout=240,
        ) as resp:
            resp.raise_for_status()
            done = False
            for line in resp.iter_lines(decode_unicode=False):
                raw_line = line.decode("utf-8")
                if not raw_line:
                    continue
                if not raw_line.startswith("data:"):
                    continue
                data_str = raw_line[5:].strip()
                if data_str == "[DONE]":
                    done = True
                    break
                obj = json.loads(data_str)
                if "error" in obj:
                    raise ValueError(str(obj["error"]))
                if "timings" in obj and obj["timings"]:
                    timings = obj["timings"]
                if "usage" in obj and obj["usage"]:
                    usage = obj["usage"]
                choices = obj.get("choices") or []
                if choices:
                    ch = choices[0]
                    delta = ch.get("delta", {}).get("content") or ""
                    if delta:
                        if ttft_ms is None:
                            ttft_ms = (time.perf_counter() - t_start) * 1000.0
                        chunks.append(delta)
                    if ch.get("finish_reason"):
                        finish_reason = ch["finish_reason"]

        latency_ms = (time.perf_counter() - t_start) * 1000.0
        content = "".join(chunks)
        if not done or not finish_reason or not content.strip():
            raise ValueError("Incomplete or empty SSE response")
        return {
            "raw_text": content,
            "finish_reason": finish_reason,
            "ttft_ms": ttft_ms if ttft_ms is not None else latency_ms,
            "latency_ms": latency_ms,
            "prompt_tokens": timings.get("prompt_n") or usage.get("prompt_tokens"),
            "completion_tokens": timings.get("predicted_n") or usage.get("completion_tokens"),
            "pp_tok_per_sec": float(timings.get("prompt_per_second") or 0.0),
            "tg_tok_per_sec": float(timings.get("predicted_per_second") or 0.0),
        }


def load_existing_predictions(jsonl_path: Path) -> tuple[dict[str, dict[str, Any]], int]:
    """Load valid records from a JSONL file, repairing a partially written final line if needed."""
    records_by_id: dict[str, dict[str, Any]] = {}
    if not jsonl_path.is_file():
        return records_by_id, 0

    raw_bytes = jsonl_path.read_bytes()
    lines = raw_bytes.splitlines(keepends=True)
    valid_bytes = 0
    repaired = 0
    for i, raw_line in enumerate(lines):
        text = raw_line.strip()
        if not text:
            valid_bytes += len(raw_line)
            continue
        try:
            obj = json.loads(text)
            ex_id = str(obj["id"])
            if ex_id not in records_by_id or records_by_id[ex_id].get("infra_error"):
                records_by_id[ex_id] = obj
            valid_bytes += len(raw_line)
        except (json.JSONDecodeError, UnicodeDecodeError, KeyError):
            # Only truncate if it's the final trailing line from an interrupted write.
            if i == len(lines) - 1:
                repaired += 1
                break
            raise RuntimeError(f"Corrupt non-trailing line {i + 1} in {jsonl_path}")

    if repaired:
        with jsonl_path.open("r+b") as f:
            f.truncate(valid_bytes)
    return records_by_id, repaired


def safe_config_filename(config_id: str) -> str:
    return config_id.replace("/", "_").replace("+", "__").replace(" ", "_")


def discover_gguf_models(gguf_dir: Path, config_filter: set[str] | None, constrained_set: set[str]) -> list[tuple[str, Path, bool]]:
    """Discover GGUF checkpoints with globally unique config IDs across v1 and v2 layouts."""
    found: list[tuple[str, Path, bool]] = []
    seen_ids: set[str] = set()

    # Check known standard paths and fallback recursive scan.
    for path in sorted(gguf_dir.rglob("*.gguf")):
        name = path.name
        parts = set(path.relative_to(gguf_dir).parts)
        if "-std.gguf" in name:
            quant = name.split("LFM3-1.7B-extraction-")[-1].replace("-std.gguf", "")
            base_id = f"{quant}-std"
        elif "-imatrix.gguf" in name:
            quant = name.split("LFM3-1.7B-extraction-")[-1].replace("-imatrix.gguf", "")
            base_id = f"{quant}-imatrix"
        elif "std" in parts:
            quant = name.split("LFM3-1.7B-extraction-")[-1].replace(".gguf", "")
            base_id = quant if quant == "Q8_0" else f"{quant}-std"
        elif "imatrix" in parts:
            quant = name.split("LFM3-1.7B-extraction-")[-1].replace(".gguf", "")
            base_id = f"{quant}-imatrix"
        else:
            # v1.0 naming (F16/f16, Q8_0, Q4_K_M)
            base_id = name.split("LFM3-1.7B-extraction-")[-1].replace(".gguf", "")
            if base_id.lower() == "f16":
                base_id = "F16"

        if base_id in seen_ids:
            raise ValueError(f"Duplicate GGUF config_id detected: {base_id} ({path})")
        seen_ids.add(base_id)

        if config_filter is None or base_id in config_filter:
            found.append((base_id, path, False))
        constrained_id = f"{base_id}+schema"
        if base_id in constrained_set and (config_filter is None or constrained_id in config_filter):
            found.append((constrained_id, path, True))

    return found


def summarize_records(
    config_id: str,
    model_path: Path,
    split: str,
    constrained: bool,
    records: list[dict[str, Any]],
    rss_mb: float | None,
    vram_delta_mb: float | None,
) -> EvalSummary:
    """Aggregate per-example JSONL records into EvalSummary."""
    n = max(1, len(records))
    pp_vals = [r["pp_tok_per_sec"] for r in records if (r.get("pp_tok_per_sec") or 0) > 0]
    tg_vals = [r["tg_tok_per_sec"] for r in records if (r.get("tg_tok_per_sec") or 0) > 0]
    ttfts = sorted(r["ttft_ms"] for r in records if r.get("ttft_ms") is not None)
    lats = sorted(r["latency_ms"] for r in records if r.get("latency_ms") is not None)
    total_sec = sum(lats) / 1000.0 if lats else 0.0
    p95_lat = lats[min(len(lats) - 1, int(0.95 * len(lats)))] if lats else 0.0

    return EvalSummary(
        config_id=config_id,
        model_file=model_path.name,
        split=split,
        constrained=constrained,
        model_size_gb=round(model_path.stat().st_size / 1e9, 4),
        rss_mb=round(rss_mb, 1) if rss_mb is not None else None,
        vram_delta_mb=round(vram_delta_mb, 1) if vram_delta_mb is not None else None,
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
        avg_pp_tok_per_sec=statistics.fmean(pp_vals) if pp_vals else 0.0,
        avg_tg_tok_per_sec=statistics.fmean(tg_vals) if tg_vals else 0.0,
        median_ttft_ms=statistics.median(ttfts) if ttfts else 0.0,
        median_latency_ms=statistics.median(lats) if lats else 0.0,
        p95_latency_ms=p95_lat,
        docs_per_min=(len(records) / (total_sec / 60.0)) if total_sec > 0 else 0.0,
    )


def evaluate_split_with_server(
    server: LlamaServer,
    cases: list[dict[str, Any]],
    config_id: str,
    split: str,
    constrained: bool,
    output_dir: Path,
    resume: bool,
    retries: int,
    warmup: int,
    retry_failed: bool = False,
) -> EvalSummary:
    """Evaluate cases incrementally against a running LlamaServer with resume & retry support."""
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
            print(f"[{config_id} / {split}] Repaired {repaired} truncated trailing line(s) in {pred_path.name}")
        if existing:
            print(f"[{config_id} / {split}] Resuming with {len(existing)}/{len(cases)} completed records")

        allowed = {_example_id(ex, i) for i, ex in enumerate(cases)}
        if set(existing) - allowed or any(r["config_id"] != config_id or r["split"] != split for r in existing.values()):
            raise ValueError("Resume records do not match current evaluation")
        if retry_failed:
            existing = {k: v for k, v in existing.items() if not v["infra_error"]}
        save_records(pred_path, existing.values())

    # Warm up server once for the first uncached pass.
    for _ in range(warmup):
        if cases:
            try:
                server.extract_stream(cases[0], constrained=constrained)
            except Exception:
                pass

    peak_vram_delta: float | None = None
    records: list[dict[str, Any]] = []
    mode = "a" if (resume and pred_path.is_file()) else "w"

    with pred_path.open(mode, encoding="utf-8") as pred_f, fail_path.open("w", encoding="utf-8") as fail_f:
        for idx, example in enumerate(tqdm(cases, desc=f"{config_id} [{split}]", leave=False)):
            ex_id = _example_id(example, idx)
            if ex_id in existing:
                rec = existing[ex_id]
                records.append(rec)
                if not rec["exact_match"] or rec["infra_error"]:
                    fail_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                continue

            resp: dict[str, Any] | None = None
            last_err: str | None = None
            error_type = None
            for attempt in range(retries + 1):
                try:
                    resp = server.extract_stream(example, constrained=constrained)
                    break
                except Exception as exc:
                    last_err = str(exc)
                    error_type = type(exc).__name__
                    if attempt < retries:
                        time.sleep(min(2**attempt, 5))

            if resp is None:
                resp = {
                    "raw_text": "",
                    "finish_reason": "error",
                    "ttft_ms": None,
                    "latency_ms": None,
                    "prompt_tokens": None,
                    "completion_tokens": None,
                    "pp_tok_per_sec": 0.0,
                    "tg_tok_per_sec": 0.0,
                }
                metrics = evaluate_prediction(
                    "", example["extraction"], example["schema"], finish_reason="error", infra_error=True
                )
            else:
                metrics = evaluate_prediction(
                    resp["raw_text"],
                    example["extraction"],
                    example["schema"],
                    finish_reason=resp["finish_reason"],
                    infra_error=False,
                )

            cur_vram = get_amd_vram_mb()
            if cur_vram is not None and server.pre_load_vram_mb is not None:
                delta = cur_vram - server.pre_load_vram_mb
                peak_vram_delta = max(peak_vram_delta or delta, delta)

            rec = {
                "id": ex_id,
                "config_id": config_id,
                "split": split,
                "constrained": constrained,
                "doc_type": example.get("doc_type"),
                "language": example.get("language"),
                "gold": json.loads(example["extraction"]),
                "prediction_raw": resp["raw_text"],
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
                "error_message": last_err,
                "exception_type": error_type,
                "attempts": attempt + 1,
                "finish_reason": resp["finish_reason"],
                "prompt_tokens": resp["prompt_tokens"],
                "completion_tokens": resp["completion_tokens"],
                "ttft_ms": resp["ttft_ms"],
                "latency_ms": resp["latency_ms"],
                "pp_tok_per_sec": resp["pp_tok_per_sec"],
                "tg_tok_per_sec": resp["tg_tok_per_sec"],
            }
            pred_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            pred_f.flush()
            records.append(rec)
            if not rec["exact_match"] or rec["infra_error"]:
                fail_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fail_f.flush()

    save_records(pred_path, records)
    rss_mb = get_rss_mb(server.proc.pid) if server.proc else None
    return summarize_records(
        config_id=config_id,
        model_path=server.model_path,
        split=split,
        constrained=constrained,
        records=records,
        rss_mb=rss_mb,
        vram_delta_mb=peak_vram_delta,
    )


def write_summaries(
    summaries: list[EvalSummary],
    output_dir: Path,
    run_manifest: dict[str, Any],
    manifest_name: str = "manifest.json",
) -> None:
    """Write summary.json (merging prior configs), summary.csv, manifest, and print tables."""
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_dicts = [asdict(s) for s in summaries]

    merged_by_key: dict[tuple[str, str], dict[str, Any]] = {}
    summary_json_path = output_dir / "summary.json"
    if summary_json_path.is_file():
        for row in json.loads(summary_json_path.read_text(encoding="utf-8")):
            merged_by_key[(str(row["config_id"]), str(row["split"]))] = row
    for row in summary_dicts:
        merged_by_key[(str(row["config_id"]), str(row["split"]))] = row

    all_rows = list(merged_by_key.values())
    save_json(summary_json_path, all_rows)
    save_json(output_dir / manifest_name, run_manifest)

    if all_rows:
        csv_path = output_dir / "summary.csv"
        with csv_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
            writer.writeheader()
            writer.writerows(all_rows)

    for split in dict.fromkeys(s.split for s in summaries):
        rows = [s for s in summaries if s.split == split]
        print(f"\n=== Split: {split} (n={rows[0].n}) ===")
        header = (
            f"{'Config':<24} {'Size':>6} {'Valid':>7} {'StrictJ':>8} {'Schema':>7} "
            f"{'FldAcc':>7} {'StrFld':>7} {'Exact':>7} {'StrEx':>7} {'TTFT':>7} {'tg t/s':>7}"
        )
        print(header)
        print("-" * len(header))
        for r in rows:
            size = f"{r.model_size_gb:.2f}G" if r.model_size_gb is not None else "n/a"
            ttft = f"{r.median_ttft_ms:.0f}ms" if r.median_ttft_ms is not None else "n/a"
            print(
                f"{r.config_id:<24} {size:>6} {r.valid_json:>6.1%} "
                f"{r.strict_json:>7.1%} {r.schema_compliance:>6.1%} {r.field_accuracy:>6.1%} "
                f"{r.strict_field_accuracy:>6.1%} {r.exact_match:>6.1%} {r.strict_exact_match:>6.1%} "
                f"{ttft:>7} {r.avg_tg_tok_per_sec:>7.1f}"
            )


def check_resume_manifest(
    output_dir: Path,
    current_manifest: dict[str, Any],
    force: bool,
    manifest_name: str = "manifest.json",
) -> None:
    """Ensure resumed run matches prior run parameters unless forced."""
    manifest_path = output_dir / manifest_name
    if current_manifest.get("stream_decoder_version"):
        if not manifest_path.is_file():
            if any(not p.name.startswith("v1-HF-BF16_") for p in (output_dir / "predictions").glob("*.jsonl")):
                raise RuntimeError("Unversioned GGUF predictions require a fresh directory")
            return
        prior = json.loads(manifest_path.read_text())
        for key in current_manifest.keys() - {"hostname", "llama_server", "source_sha256"}:
            if prior.get(key) != current_manifest[key]:
                raise RuntimeError(f"Incompatible GGUF cache: {key}")
    if not manifest_path.is_file() or force:
        return
    prev = json.loads(manifest_path.read_text(encoding="utf-8"))
    for key in ("model_id", "revision", "config_id", "dataset_id", "dataset_revision", "ctx_size", "max_tokens", "cache_prompt"):
        if prev.get(key) != current_manifest.get(key):
            raise RuntimeError(
                f"Resume manifest mismatch on {key!r}: previous={prev.get(key)!r} vs current={current_manifest.get(key)!r}. "
                "Use a fresh --output-dir or pass --ignore-manifest-mismatch."
            )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gguf-dir", type=Path, default=Path("gguf"))
    parser.add_argument("--output-dir", type=Path, default=Path("eval_results"))
    parser.add_argument("--llama-server", type=Path, default=None)
    parser.add_argument("--smoke", action="store_true", help="Run 4 offline smoke cases")
    parser.add_argument("--splits", nargs="+", default=["test_unseen"], help="Dataset splits to evaluate")
    parser.add_argument("--dataset-n", type=int, default=20, help="Examples per split (-1 for full split)")
    parser.add_argument("--configs", type=str, default="", help="Comma-separated config_id filter")
    parser.add_argument(
        "--constrained-quants",
        type=str,
        default="Q4_K_M",
        help="Comma-separated base config_ids to also evaluate with json_schema constrained decoding",
    )
    parser.add_argument("--ctx-size", type=int, default=4096)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--ngl", type=int, default=99)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--no-cache-prompt", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--ignore-manifest-mismatch", action="store_true")
    parser.add_argument("--retry-failed", action="store_true")
    parser.add_argument("--require-complete", action="store_true")
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--example-ids-file", type=Path)
    args = parser.parse_args()
    if args.retries < 0:
        parser.error("Retries cannot be negative")
    if args.require_complete and (args.dataset_n != -1 or set(args.splits) != {"test", "test_unseen"} or args.example_ids_file):
        parser.error("Full evaluation requires both complete splits")
    requested = set(args.example_ids_file.read_text().split()) if args.example_ids_file else None

    llama_bin = None if args.validate_only else resolve_llama_server(args.llama_server)
    config_filter = {c.strip() for c in args.configs.split(",") if c.strip()} or None
    constrained_set = {c.strip() for c in args.constrained_quants.split(",") if c.strip()}
    configs = discover_gguf_models(args.gguf_dir, config_filter, constrained_set)
    if not configs:
        print(f"No matching GGUF models found under {args.gguf_dir}", file=sys.stderr)
        return 1

    if config_filter and config_filter != {c[0] for c in configs}:
        raise ValueError("Missing requested GGUF configuration")
    run_manifest = {
        "stream_decoder_version": 2,
        "source_sha256": digest(__file__),
        "models": {path.name: digest(path) for path in sorted({c[1] for c in configs})},
        "prompt_sha256": hashlib.sha256(SYSTEM_PROMPT.encode()).hexdigest(),
        "generation": {"temperature": 0, "repeat_penalty": 1.1, "thinking": False},
        "example_ids": sorted(requested) if requested is not None else None,
        "smoke": args.smoke,
        "hostname": platform.node(),
        "llama_server": str(llama_bin),
        "dataset_id": DATASET_ID,
        "dataset_revision": DATASET_REVISION,
        "splits": args.splits,
        "dataset_n": args.dataset_n,
        "ctx_size": args.ctx_size,
        "max_tokens": args.max_tokens,
        "ngl": args.ngl,
        "cache_prompt": not args.no_cache_prompt,
        "configs": [c[0] for c in configs],
    }
    if args.resume or args.validate_only:
        check_resume_manifest(
            args.output_dir,
            run_manifest,
            force=args.ignore_manifest_mismatch,
            manifest_name="manifest_gguf.json",
        )

    split_cases: dict[str, list[dict[str, Any]]] = {}
    if args.smoke:
        split_cases["smoke"] = OFFLINE_SMOKE_CASES
    if args.dataset_n != 0:
        from datasets import load_dataset

        for split_name in args.splits:
            ds = load_dataset(DATASET_ID, revision=DATASET_REVISION, split=split_name)
            if requested is None and args.dataset_n > 0 and args.dataset_n < len(ds):
                ds = ds.shuffle(seed=42).select(range(args.dataset_n))
            split_cases[split_name] = [dict(row) for row in ds if requested is None or row["id"] in requested]
            if args.require_complete and len(split_cases[split_name]) != {"test":500, "test_unseen":300}[split_name]:
                raise ValueError("Unexpected dataset size")
    if requested is not None:
        if not requested or requested != {r["id"] for sp, rows in split_cases.items() if sp != "smoke" for r in rows}:
            raise ValueError("Unknown example IDs")
        split_cases = {sp: rows for sp, rows in split_cases.items() if rows}

    def validate_outputs():
        for cfg, _, _ in configs:
            for sp, rows in split_cases.items():
                path = args.output_dir / "predictions" / f"{safe_config_filename(cfg)}_{sp}.jsonl"
                with path.open(encoding="utf-8") as f:
                    validate_records([json.loads(line) for line in f],
                                     {_example_id(ex, i) for i, ex in enumerate(rows)}, cfg, sp)
    if args.validate_only:
        validate_outputs()
        return 0
    args.output_dir.mkdir(parents=True, exist_ok=True)
    save_json(args.output_dir / "manifest_gguf.json", run_manifest)

    # Group by file path so llama-server only loads each checkpoint once.
    grouped: dict[Path, list[tuple[str, bool]]] = {}
    for cfg_id, path, constrained in configs:
        grouped.setdefault(path, []).append((cfg_id, constrained))

    summaries: list[EvalSummary] = []
    for path, runs in grouped.items():
        print(f"\nBooting {llama_bin.name} for {path.name}...", flush=True)
        with LlamaServer(
            binary=llama_bin,
            model_path=path,
            ctx_size=args.ctx_size,
            max_tokens=args.max_tokens,
            ngl=args.ngl,
            cache_prompt=not args.no_cache_prompt,
        ) as server:
            for cfg_id, constrained in runs:
                for split_name, cases in split_cases.items():
                    summaries.append(
                        evaluate_split_with_server(
                            server=server,
                            cases=cases,
                            config_id=cfg_id,
                            split=split_name,
                            constrained=constrained,
                            output_dir=args.output_dir,
                            resume=args.resume,
                            retries=args.retries,
                            warmup=args.warmup,
                            retry_failed=args.retry_failed,
                        )
                    )

    write_summaries(summaries, args.output_dir, run_manifest, manifest_name="manifest_gguf.json")
    validate_outputs()
    return 0


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    raise SystemExit(main())
