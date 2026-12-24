#!/usr/bin/env python3
"""Benchmark DFlash2 and DSpark speculative decoding on RX 9070 (ROCm HIP).

Evaluates fine-tuned LFM3-1.7B-extraction (Q4_K_M, F16) and base
LFM3-1.7B-QAD-Q4_0 (control) against DFlash2 (Q4_0/Q8_0, n_max=15) and
DSpark (Q4_0/Q8_0, n_max=9) on a deterministic stratified n=100 real subset
(50 test + 50 test_unseen) of LiquidAI/structured-extraction.

Also probes JSON-schema grammar compatibility with the best DFlash2 and DSpark
drafters on v1.0 Q4_K_M and records exact greedy parity vs each target baseline.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import signal
import statistics
import subprocess
import sys
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import requests
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from extraction_eval import (
    DATASET_ID,
    DATASET_REVISION,
    build_messages,
    evaluate_prediction,
)
from integrity import save_json, save_records
from splits import _example_id, stratified_sample_indices
from verify_extraction import find_free_port, get_amd_vram_mb

SMOKE_CASES = [
    {
        "id": "smoke_invoice",
        "split": "smoke",
        "doc_type": "invoice",
        "language": "en",
        "schema": json.dumps(
            {
                "type": "object",
                "properties": {
                    "vendor": {"type": "string"},
                    "invoice_number": {"type": "string"},
                    "total_amount": {"type": ["number", "null"]},
                    "currency": {"type": ["string", "null"]},
                },
                "required": ["vendor", "invoice_number", "total_amount", "currency"],
                "additionalProperties": False,
            }
        ),
        "document": "NORTHSIDE HARDWARE LLC\nInvoice #: NH-2026-1042\nTotal Due: $60.50",
        "extraction": json.dumps(
            {
                "vendor": "NORTHSIDE HARDWARE LLC",
                "invoice_number": "NH-2026-1042",
                "total_amount": 60.5,
                "currency": "USD",
            }
        ),
    },
    {
        "id": "smoke_nulls",
        "split": "smoke",
        "doc_type": "receipt",
        "language": "en",
        "schema": json.dumps(
            {
                "type": "object",
                "properties": {
                    "merchant": {"type": "string"},
                    "date": {"type": ["string", "null"]},
                    "paid": {"type": ["boolean", "null"]},
                    "notes": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["merchant", "date", "paid", "notes"],
                "additionalProperties": False,
            }
        ),
        "document": "Corner Coffee Shop - Espresso $3.75",
        "extraction": json.dumps(
            {
                "merchant": "Corner Coffee Shop",
                "date": None,
                "paid": None,
                "notes": [],
            }
        ),
    },
    {
        "id": "smoke_date_enum",
        "split": "smoke",
        "doc_type": "ticket",
        "language": "en",
        "schema": json.dumps(
            {
                "type": "object",
                "properties": {
                    "issue_date": {"type": ["string", "null"]},
                    "priority": {"type": "string", "enum": ["low", "medium", "high"]},
                    "assignee": {"type": ["string", "null"]},
                },
                "required": ["issue_date", "priority", "assignee"],
                "additionalProperties": False,
            }
        ),
        "document": "Opened: 04/18/2026\nUrgency: Critical outage\nOwner: Dr. Maya Patel",
        "extraction": json.dumps(
            {
                "issue_date": "2026-04-18",
                "priority": "high",
                "assignee": "Maya Patel",
            }
        ),
    },
    {
        "id": "smoke_items",
        "split": "smoke",
        "doc_type": "order",
        "language": "en",
        "schema": json.dumps(
            {
                "type": "object",
                "properties": {
                    "order_id": {"type": "string"},
                    "items": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "name": {"type": "string"},
                                "qty": {"type": "integer"},
                            },
                            "required": ["name", "qty"],
                            "additionalProperties": False,
                        },
                    },
                },
                "required": ["order_id", "items"],
                "additionalProperties": False,
            }
        ),
        "document": "Order #ORD-88\n- 2x USB-C Cable\n- 1x HDMI Adapter",
        "extraction": json.dumps(
            {
                "order_id": "ORD-88",
                "items": [
                    {"name": "USB-C Cable", "qty": 2},
                    {"name": "HDMI Adapter", "qty": 1},
                ],
            }
        ),
    },
]


@dataclass(frozen=True)
class TargetSpec:
    id: str
    filename: str
    source: str  # "v1" | "drafters"


@dataclass(frozen=True)
class DrafterSpec:
    id: str
    family: str  # "none" | "dflash2" | "dspark"
    filename: str | None
    spec_type: str | None
    n_max: int | None


@dataclass(frozen=True)
class SpecRunConfig:
    id: str
    target_id: str
    target_filename: str
    target_source: str
    drafter_id: str
    family: str
    drafter_filename: str | None
    spec_type: str | None
    n_max: int | None
    constrained: bool = False


TARGETS: list[TargetSpec] = [
    TargetSpec("v1_q4", "LFM3-1.7B-extraction-Q4_K_M.gguf", "v1"),
    TargetSpec("v1_f16", "LFM3-1.7B-extraction-f16.gguf", "v1"),
    TargetSpec("base_q4", "LFM3-1.7B-QAD-Q4_0.gguf", "drafters"),
]

DRAFTERS: list[DrafterSpec] = [
    DrafterSpec("none", "none", None, None, None),
    DrafterSpec("dflash2_q4", "dflash2", "LFM3-1.7B-DFlash2-Q4_0.gguf", "draft-dflash2", 15),
    DrafterSpec("dflash2_q8", "dflash2", "LFM3-1.7B-DFlash2-Q8_0.gguf", "draft-dflash2", 15),
    DrafterSpec("dspark_q4", "dspark", "LFM3-1.7B-DSpark-Q4_0.gguf", "draft-dspark", 9),
    DrafterSpec("dspark_q8", "dspark", "LFM3-1.7B-DSpark-Q8_0.gguf", "draft-dspark", 9),
]


def build_raw_matrix() -> list[SpecRunConfig]:
    """Build the 3 targets x 5 drafter configs matrix."""
    out: list[SpecRunConfig] = []
    for target in TARGETS:
        for drafter in DRAFTERS:
            out.append(
                SpecRunConfig(
                    id=f"{target.id}__{drafter.id}",
                    target_id=target.id,
                    target_filename=target.filename,
                    target_source=target.source,
                    drafter_id=drafter.id,
                    family=drafter.family,
                    drafter_filename=drafter.filename,
                    spec_type=drafter.spec_type,
                    n_max=drafter.n_max,
                    constrained=False,
                )
            )
    return out


def find_gguf(base_dir: Path, filename: str) -> Path:
    """Locate a GGUF file either directly in base_dir or inside a subdirectory."""
    direct = base_dir / filename
    if direct.is_file():
        return direct
    matches = sorted(p for p in base_dir.rglob(filename) if p.is_file())
    if not matches:
        raise FileNotFoundError(f"Could not find {filename} under {base_dir}")
    if len(matches) > 1:
        raise RuntimeError(f"Multiple matches for {filename} under {base_dir}: {matches}")
    return matches[0]


def read_vmhwm_mib(pid: int) -> float | None:
    try:
        text = Path(f"/proc/{pid}/status").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    for line in text.splitlines():
        if line.startswith("VmHWM:"):
            parts = line.split()
            if len(parts) >= 2 and parts[1].isdigit():
                return int(parts[1]) / 1024.0
    return None


def parse_log_spec_stats(log_text: str) -> dict[str, Any]:
    """Extract best-effort draft acceptance stats from llama-server logs."""
    stats: dict[str, Any] = {}
    m_all = re.findall(
        r"draft[^\n]*?(?:accept(?:ed|ance)?)\s*[:=]?\s*([0-9]+(?:\.[0-9]+)?)\s*%?"
        r"(?:\s*\(\s*([0-9]+)\s*/\s*([0-9]+)\s*\))?",
        log_text,
        flags=re.IGNORECASE,
    )
    if m_all:
        with_frac = [m for m in m_all if m[1] and m[2]]
        if with_frac:
            last = with_frac[-1]
            stats["log_draft_accepted"] = int(last[1])
            stats["log_draft_total"] = int(last[2])
        else:
            stats["log_draft_raw"] = m_all[-1][0]

    mean_matches = re.findall(
        r"mean\s+(?:draft|accepted)[^\n]*?([0-9]+(?:\.[0-9]+)?)",
        log_text,
        flags=re.IGNORECASE,
    )
    if mean_matches:
        stats["log_mean_accepted"] = float(mean_matches[-1])

    drafted = re.findall(
        r"n_drafted\s*=\s*([0-9]+).*?n_accept\s*=\s*([0-9]+)",
        log_text,
        flags=re.IGNORECASE,
    )
    if drafted:
        stats["log_n_drafted"] = sum(int(d) for d, _ in drafted)
        stats["log_n_accepted"] = sum(int(a) for _, a in drafted)
    return stats


def build_subset(per_split: int, seed: int) -> tuple[list[dict[str, Any]], dict[str, list[str]]]:
    """Build deterministic stratified subset across test and test_unseen."""
    from datasets import load_dataset

    examples: list[dict[str, Any]] = []
    ids_by_split: dict[str, list[str]] = {}
    for split in ("test", "test_unseen"):
        ds = load_dataset(DATASET_ID, split=split, revision=DATASET_REVISION)
        rows: list[dict[str, Any]] = []
        for idx in range(len(ds)):
            item = dict(ds[idx])
            item["_id"] = _example_id(item, idx)
            item["_doc_len"] = len(str(item.get("document", ""))) + len(str(item.get("schema", "")))
            rows.append(item)
        chosen_idx = stratified_sample_indices(rows, n=per_split, seed=seed, length_key="_doc_len")
        chosen_ids: list[str] = []
        for idx in chosen_idx:
            row = rows[idx]
            chosen_ids.append(row["_id"])
            examples.append(
                {
                    "id": row["_id"],
                    "split": split,
                    "doc_type": row.get("doc_type", "unknown"),
                    "language": row.get("language", "unknown"),
                    "schema": row["schema"],
                    "document": row["document"],
                    "extraction": row["extraction"],
                }
            )
        ids_by_split[split] = chosen_ids
    return examples, ids_by_split


def safe_name(config_id: str) -> str:
    return config_id.replace("+", "_plus_").replace("/", "_")


def percentile(values: list[float], p: float) -> float | None:
    if not values:
        return None
    s = sorted(values)
    idx = min(len(s) - 1, max(0, int(round((p / 100.0) * (len(s) - 1)))))
    return s[idx]


def load_existing_jsonl(path: Path) -> dict[str, dict[str, Any]]:
    records: dict[str, dict[str, Any]] = {}
    if not path.is_file():
        return records
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        rec_id = obj.get("id")
        if rec_id is not None:
            records[str(rec_id)] = obj
    return records


class SpecLlamaServer:
    """Manage a llama-server subprocess (with optional draft model + log capture)."""

    def __init__(
        self,
        binary: Path,
        target_path: Path,
        drafter_path: Path | None,
        spec_type: str | None,
        n_max: int | None,
        log_path: Path,
        ctx_size: int = 4096,
        ngl: int = 99,
        ngld: int = 99,
        flash_attn: str = "on",
        max_tokens: int = 1024,
        cache_prompt: bool = True,
    ) -> None:
        self.binary = binary
        self.target_path = target_path
        self.drafter_path = drafter_path
        self.spec_type = spec_type
        self.n_max = n_max
        self.log_path = log_path
        self.ctx_size = ctx_size
        self.ngl = ngl
        self.ngld = ngld
        self.flash_attn = flash_attn
        self.max_tokens = max_tokens
        self.cache_prompt = cache_prompt
        self.port = find_free_port()
        self.base_url = f"http://127.0.0.1:{self.port}"
        self.proc: subprocess.Popen[str] | None = None
        self._log_file: Any = None
        self.pre_load_vram_mb: float | None = None
        self.peak_rss_mib = 0.0
        self.peak_vram_mb: float | None = None
        self._stop_poll = threading.Event()
        self._poller: threading.Thread | None = None
        self.session = requests.Session()
        self.session.trust_env = False
        self.cmd: list[str] = []

    def __enter__(self) -> "SpecLlamaServer":
        self.pre_load_vram_mb = get_amd_vram_mb()
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        cmd = [
            str(self.binary),
            "-m",
            str(self.target_path),
            "--host",
            "127.0.0.1",
            "--port",
            str(self.port),
            "-ngl",
            str(self.ngl),
            "-c",
            str(self.ctx_size),
            "-np",
            "1",
            "-fa",
            self.flash_attn,
            "--jinja",
            "--reasoning",
            "off",
            "--no-reasoning-preserve",
        ]
        if not self.cache_prompt:
            cmd.append("--no-cache-prompt")
        if self.drafter_path is not None:
            cmd.extend(["-md", str(self.drafter_path), "-ngld", str(self.ngld)])
        if self.spec_type is not None:
            cmd.extend(["--spec-type", self.spec_type])
        if self.n_max is not None:
            cmd.extend(["--spec-draft-n-max", str(self.n_max)])
        self.cmd = cmd

        env = os.environ.copy()
        env["LD_LIBRARY_PATH"] = f"{self.binary.parent}:{env.get('LD_LIBRARY_PATH', '')}".rstrip(":")

        self._log_file = self.log_path.open("w", encoding="utf-8")
        self.proc = subprocess.Popen(
            cmd,
            stdout=self._log_file,
            stderr=subprocess.STDOUT,
            text=True,
            env=env,
        )

        def poll() -> None:
            while not self._stop_poll.is_set():
                if self.proc is not None:
                    rss = read_vmhwm_mib(self.proc.pid)
                    if rss is not None and rss > self.peak_rss_mib:
                        self.peak_rss_mib = rss
                vram = get_amd_vram_mb()
                if vram is not None and (self.peak_vram_mb is None or vram > self.peak_vram_mb):
                    self.peak_vram_mb = vram
                self._stop_poll.wait(0.25)

        self._poller = threading.Thread(target=poll, daemon=True)
        self._poller.start()

        deadline = time.time() + 180.0
        while time.time() < deadline:
            if self.proc.poll() is not None:
                self._log_file.flush()
                tail = self.log_path.read_text(encoding="utf-8", errors="replace")[-2000:]
                raise RuntimeError(f"llama-server exited early ({self.proc.returncode}): {tail}")
            try:
                r = self.session.get(f"{self.base_url}/health", timeout=1.0)
                if r.status_code == 200:
                    return self
            except requests.RequestException:
                pass
            time.sleep(0.25)
        self._log_file.flush()
        tail = self.log_path.read_text(encoding="utf-8", errors="replace")[-2000:]
        raise TimeoutError(f"Timed out waiting for llama-server: {tail}")

    def __exit__(self, *_: Any) -> None:
        self._stop_poll.set()
        if self._poller is not None:
            self._poller.join(timeout=2.0)
        self.session.close()
        if self.proc and self.proc.poll() is None:
            self.proc.send_signal(signal.SIGTERM)
            try:
                self.proc.wait(timeout=8)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=5)
        if self._log_file is not None:
            self._log_file.flush()
            self._log_file.close()

    def run_stream(self, example: dict[str, Any], constrained: bool = False) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "messages": build_messages(example),
            "temperature": 0.0,
            "repeat_penalty": 1.1,
            "max_tokens": self.max_tokens,
            "stream": True,
            "cache_prompt": self.cache_prompt,
            "stream_options": {"include_usage": True},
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
                if not raw_line or not raw_line.startswith("data:"):
                    continue
                data = raw_line[5:].strip()
                if data == "[DONE]":
                    done = True
                    break
                obj = json.loads(data)
                if "error" in obj:
                    raise ValueError(str(obj["error"]))
                if obj.get("timings"):
                    timings = obj["timings"]
                if obj.get("usage"):
                    usage = obj["usage"]
                choices = obj.get("choices") or []
                if choices:
                    choice = choices[0]
                    if choice.get("finish_reason") is not None:
                        finish_reason = choice["finish_reason"]
                    delta = choice.get("delta") or {}
                    text = delta.get("content")
                    if text:
                        if ttft_ms is None:
                            ttft_ms = (time.perf_counter() - t_start) * 1000.0
                        chunks.append(text)

        latency_ms = (time.perf_counter() - t_start) * 1000.0
        content = "".join(chunks)
        if not done or not finish_reason or not content.strip():
            raise ValueError("Incomplete or empty SSE response")
        return {
            "raw_text": content,
            "finish_reason": finish_reason,
            "ttft_ms": ttft_ms,
            "latency_ms": latency_ms,
            "timings": timings,
            "usage": usage,
        }


def compute_summary(
    cfg: SpecRunConfig,
    rows: list[dict[str, Any]],
    meta: dict[str, Any],
    baseline_by_id: dict[str, dict[str, Any]] | None,
) -> dict[str, Any]:
    ok_rows = [r for r in rows if not r.get("infra_error")]
    n = len(rows)
    n_ok = len(ok_rows)

    def mean_field(key: str) -> float:
        vals = [float(r[key]) for r in ok_rows if r.get(key) is not None]
        return statistics.fmean(vals) if vals else 0.0

    ttfts = [float(r["ttft_ms"]) for r in ok_rows if r.get("ttft_ms") is not None]
    lats = [float(r["latency_ms"]) for r in ok_rows if r.get("latency_ms") is not None]
    pp_tps = [float(r["pp_tok_per_sec"]) for r in ok_rows if r.get("pp_tok_per_sec")]
    tg_tps = [float(r["tg_tok_per_sec"]) for r in ok_rows if r.get("tg_tok_per_sec")]

    draft_n = sum(int(r.get("draft_n") or 0) for r in ok_rows)
    draft_acc = sum(int(r.get("draft_n_accepted") or 0) for r in ok_rows)
    log_stats = meta.get("log_spec_stats") or {}

    if draft_n > 0:
        accept_rate = draft_acc / draft_n
        accept_source = "timings"
    elif log_stats.get("log_n_drafted"):
        accept_rate = log_stats["log_n_accepted"] / log_stats["log_n_drafted"]
        draft_n = log_stats["log_n_drafted"]
        draft_acc = log_stats["log_n_accepted"]
        accept_source = "log_sum"
    elif log_stats.get("log_draft_total"):
        accept_rate = log_stats["log_draft_accepted"] / log_stats["log_draft_total"]
        draft_n = log_stats["log_draft_total"]
        draft_acc = log_stats["log_draft_accepted"]
        accept_source = "log_last"
    else:
        accept_rate = None
        accept_source = None

    exact_text_parity = None
    if baseline_by_id:
        compared = 0
        matched = 0
        for r in ok_rows:
            base_r = baseline_by_id.get(str(r["id"]))
            if base_r is None or base_r.get("infra_error"):
                continue
            compared += 1
            if r.get("raw_text", "") == base_r.get("raw_text", ""):
                matched += 1
        exact_text_parity = (matched / compared) if compared else None

    return {
        "config_id": cfg.id,
        "status": meta.get("status", "ok"),
        "error": meta.get("error"),
        "target_id": cfg.target_id,
        "target_filename": cfg.target_filename,
        "drafter_id": cfg.drafter_id,
        "family": cfg.family,
        "drafter_filename": cfg.drafter_filename,
        "spec_type": cfg.spec_type,
        "n_max": cfg.n_max,
        "constrained": cfg.constrained,
        "flash_attn": meta.get("flash_attn"),
        "n": n,
        "n_ok": n_ok,
        "infra_errors": n - n_ok,
        "valid_json": mean_field("valid_json"),
        "strict_json": mean_field("strict_json"),
        "schema_compliance": mean_field("schema_compliance"),
        "field_accuracy": mean_field("field_accuracy"),
        "strict_field_accuracy": mean_field("strict_field_accuracy"),
        "exact_match": mean_field("exact_match"),
        "strict_exact_match": mean_field("strict_exact_match"),
        "truncation_rate": mean_field("truncated"),
        "greedy_text_parity_vs_none": exact_text_parity,
        "avg_pp_tok_per_sec": statistics.fmean(pp_tps) if pp_tps else 0.0,
        "avg_tg_tok_per_sec": statistics.fmean(tg_tps) if tg_tps else 0.0,
        "median_tg_tok_per_sec": statistics.median(tg_tps) if tg_tps else 0.0,
        "median_ttft_ms": statistics.median(ttfts) if ttfts else None,
        "median_latency_ms": statistics.median(lats) if lats else None,
        "p95_latency_ms": percentile(lats, 95),
        "draft_n": draft_n,
        "draft_n_accepted": draft_acc,
        "draft_accept_rate": accept_rate,
        "draft_accept_source": accept_source,
        "log_spec_stats": log_stats,
        "peak_rss_mib": meta.get("peak_rss_mib"),
        "vram_delta_mb": meta.get("vram_delta_mb"),
        "peak_vram_mb": meta.get("peak_vram_mb"),
    }


def render_markdown(summaries: list[dict[str, Any]]) -> str:
    lines = [
        "# RX 9070 Speculative Decoding Sweep (`DFlash2` vs `DSpark`)",
        "",
        "| Config | Target | Drafter | Schema | FA | n | Decode t/s (avg / med) | Speedup | Accept % | Med TTFT (ms) | Med Lat (ms) | p95 Lat (ms) | Parity | Field Acc (norm / strict) | Peak RSS (MiB) | Status |",
        "| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
    ]
    base_tg: dict[tuple[str, bool], float] = {}
    for s in summaries:
        if s["drafter_id"] == "none" and s["status"] == "ok" and s["avg_tg_tok_per_sec"] > 0:
            base_tg[(s["target_id"], bool(s["constrained"]))] = s["avg_tg_tok_per_sec"]

    for s in summaries:
        ref = base_tg.get((s["target_id"], bool(s["constrained"]))) or base_tg.get((s["target_id"], False))
        speedup = f"{s['avg_tg_tok_per_sec'] / ref:.2f}×" if (ref and s["avg_tg_tok_per_sec"] > 0) else "—"
        acc = f"{100.0 * s['draft_accept_rate']:.1f}%" if s["draft_accept_rate"] is not None else "—"
        ttft = f"{s['median_ttft_ms']:.1f}" if s["median_ttft_ms"] is not None else "—"
        mlat = f"{s['median_latency_ms']:.1f}" if s["median_latency_ms"] is not None else "—"
        p95 = f"{s['p95_latency_ms']:.1f}" if s["p95_latency_ms"] is not None else "—"
        par = f"{100.0 * s['greedy_text_parity_vs_none']:.1f}%" if s["greedy_text_parity_vs_none"] is not None else "—"
        rss = f"{s['peak_rss_mib']:.0f}" if s["peak_rss_mib"] is not None else "—"
        lines.append(
            f"| `{s['config_id']}` | `{s['target_id']}` | `{s['drafter_id']}` | "
            f"{'yes' if s['constrained'] else 'no'} | {s.get('flash_attn') or '—'} | {s['n_ok']}/{s['n']} | "
            f"{s['avg_tg_tok_per_sec']:.1f} / {s['median_tg_tok_per_sec']:.1f} | {speedup} | {acc} | "
            f"{ttft} | {mlat} | {p95} | {par} | "
            f"{100.0 * s['field_accuracy']:.2f}% / {100.0 * s['strict_field_accuracy']:.2f}% | "
            f"{rss} | {s['status']} |"
        )
    lines.append("")
    return "\n".join(lines)


def run_config(
    cfg: SpecRunConfig,
    examples: list[dict[str, Any]],
    args: argparse.Namespace,
    out_dir: Path,
    run_smoke_first: bool,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    target_dir = args.v1_gguf_dir if cfg.target_source == "v1" else args.drafters_dir
    target_path = find_gguf(target_dir, cfg.target_filename)
    drafter_path = find_gguf(args.drafters_dir, cfg.drafter_filename) if cfg.drafter_filename else None

    pred_path = out_dir / "predictions" / f"{safe_name(cfg.id)}.jsonl"
    pred_path.parent.mkdir(parents=True, exist_ok=True)
    existing = load_existing_jsonl(pred_path) if args.resume else {}

    pending = [ex for ex in examples if str(ex["id"]) not in existing or existing[str(ex["id"])].get("infra_error")]
    meta: dict[str, Any] = {
        "status": "ok",
        "error": None,
        "flash_attn": None,
        "peak_rss_mib": None,
        "peak_vram_mb": None,
        "vram_delta_mb": None,
        "log_spec_stats": {},
    }
    if not pending:
        return [existing[str(ex["id"])] for ex in examples], meta

    last_err: Exception | None = None
    for flash_attn in ("on", "off"):
        log_path = out_dir / "raw" / f"{safe_name(cfg.id)}.fa_{flash_attn}.log"
        try:
            with SpecLlamaServer(
                binary=args.llama_server,
                target_path=target_path,
                drafter_path=drafter_path,
                spec_type=cfg.spec_type,
                n_max=cfg.n_max,
                log_path=log_path,
                ctx_size=args.ctx_size,
                ngl=args.ngl,
                ngld=args.ngld,
                flash_attn=flash_attn,
                max_tokens=args.max_tokens,
                cache_prompt=True,
            ) as srv:
                meta["flash_attn"] = flash_attn
                meta["cmd"] = srv.cmd

                # Warmup (not recorded)
                for w_idx in range(min(args.warmup, len(SMOKE_CASES))):
                    srv.run_stream(SMOKE_CASES[w_idx], constrained=cfg.constrained)

                if run_smoke_first:
                    for sc in SMOKE_CASES:
                        srv.run_stream(sc, constrained=cfg.constrained)

                pbar = tqdm(pending, desc=f"{cfg.id} (fa={flash_attn})", unit="doc")
                for ex in pbar:
                    rec: dict[str, Any] | None = None
                    for attempt in range(1, args.retries + 1):
                        try:
                            res = srv.run_stream(ex, constrained=cfg.constrained)
                            timings = res.get("timings") or {}
                            metrics = evaluate_prediction(
                                raw_text=res["raw_text"],
                                gold_str=ex["extraction"],
                                schema_str=ex["schema"],
                                finish_reason=res["finish_reason"],
                                infra_error=False,
                            )
                            metrics.pop("parsed_tolerant", None)
                            rec = {
                                "id": str(ex["id"]),
                                "split": ex["split"],
                                "config_id": cfg.id,
                                "doc_type": ex.get("doc_type", "unknown"),
                                "language": ex.get("language", "unknown"),
                                "raw_text": res["raw_text"],
                                "finish_reason": res["finish_reason"],
                                "ttft_ms": res["ttft_ms"],
                                "latency_ms": res["latency_ms"],
                                "pp_tok_per_sec": timings.get("prompt_per_second"),
                                "tg_tok_per_sec": timings.get("predicted_per_second"),
                                "prompt_n": timings.get("prompt_n"),
                                "predicted_n": timings.get("predicted_n"),
                                "draft_n": timings.get("draft_n"),
                                "draft_n_accepted": timings.get("draft_n_accepted"),
                                "usage": res.get("usage") or {},
                                **metrics,
                            }
                            break
                        except Exception as exc:
                            if attempt == args.retries:
                                metrics = evaluate_prediction(
                                    raw_text="",
                                    gold_str=ex["extraction"],
                                    schema_str=ex["schema"],
                                    finish_reason="error",
                                    infra_error=True,
                                )
                                metrics.pop("parsed_tolerant", None)
                                rec = {
                                    "id": str(ex["id"]),
                                    "split": ex["split"],
                                    "config_id": cfg.id,
                                    "doc_type": ex.get("doc_type", "unknown"),
                                    "language": ex.get("language", "unknown"),
                                    "raw_text": "",
                                    "finish_reason": "error",
                                    "error": f"{type(exc).__name__}: {exc}",
                                    "ttft_ms": None,
                                    "latency_ms": None,
                                    **metrics,
                                }
                            else:
                                time.sleep(1.5 * attempt)
                    assert rec is not None
                    existing[str(ex["id"])] = rec
                    with pred_path.open("a", encoding="utf-8") as fh:
                        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

                meta["peak_rss_mib"] = srv.peak_rss_mib
                meta["peak_vram_mb"] = srv.peak_vram_mb
                if srv.pre_load_vram_mb is not None and srv.peak_vram_mb is not None:
                    meta["vram_delta_mb"] = srv.peak_vram_mb - srv.pre_load_vram_mb

            log_text = log_path.read_text(encoding="utf-8", errors="replace") if log_path.is_file() else ""
            meta["log_spec_stats"] = parse_log_spec_stats(log_text)
            rows_final = [existing[str(ex["id"])] for ex in examples if str(ex["id"]) in existing]
            # Rewrite clean deduplicated JSONL
            save_records(pred_path, rows_final)
            return rows_final, meta
        except Exception as exc:
            last_err = exc
            print(f"[{cfg.id}] fa={flash_attn} failed: {exc}", flush=True)
            if flash_attn == "off":
                break
            # If warmup/request failed because grammar+draft is unsupported, still try fa=off once
            continue

    meta["status"] = "unsupported" if cfg.constrained else "failed"
    meta["error"] = f"{type(last_err).__name__}: {last_err}" if last_err else "unknown error"
    return [existing[str(ex["id"])] for ex in examples if str(ex["id"]) in existing], meta


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Benchmark DFlash2/DSpark on RX 9070 (ROCm HIP).")
    p.add_argument("--llama-server", type=Path, default=Path("/scratch/tools/llama.cpp-spec/build/bin/llama-server"))
    p.add_argument("--v1-gguf-dir", type=Path, default=Path("/scratch/hf-cache/v1_gguf"))
    p.add_argument("--drafters-dir", type=Path, default=Path("/scratch/hf-cache/drafters"))
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--subset-per-split", type=int, default=50)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--ctx-size", type=int, default=4096)
    p.add_argument("--max-tokens", type=int, default=1024)
    p.add_argument("--ngl", type=int, default=99)
    p.add_argument("--ngld", type=int, default=99)
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--retries", type=int, default=3)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--skip-grammar-check", action="store_true")
    p.add_argument("--configs", type=str, default="", help="Comma-separated config ID filter")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--validate-only", action="store_true")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_json = out_dir / "spec_summary.json"
    summary_md = out_dir / "spec_summary.md"

    if args.validate_only:
        data = json.loads(summary_json.read_text(encoding="utf-8"))
        summaries = data["summaries"]
        bad = [s["config_id"] for s in summaries if s["status"] == "failed" or s["infra_errors"] > 0]
        if bad:
            print(f"VALIDATION FAILED: {bad}", file=sys.stderr)
            return 1
        print(f"VALIDATION OK: {len(summaries)} configs checked.")
        return 0

    examples, ids_by_split = build_subset(per_split=args.subset_per_split, seed=args.seed)
    save_json(
        out_dir / "subset_ids.json",
        {
            "dataset_id": DATASET_ID,
            "dataset_revision": DATASET_REVISION,
            "seed": args.seed,
            "per_split": args.subset_per_split,
            "total": len(examples),
            "ids_by_split": ids_by_split,
        },
    )

    matrix = build_raw_matrix()
    if args.configs:
        wanted = {c.strip() for c in args.configs.split(",") if c.strip()}
        matrix = [c for c in matrix if c.id in wanted]

    summaries: list[dict[str, Any]] = []
    rows_by_cfg: dict[str, list[dict[str, Any]]] = {}

    def persist() -> None:
        payload = {
            "dataset_id": DATASET_ID,
            "dataset_revision": DATASET_REVISION,
            "subset_per_split": args.subset_per_split,
            "seed": args.seed,
            "total_examples": len(examples),
            "llama_server": str(args.llama_server),
            "ctx_size": args.ctx_size,
            "max_tokens": args.max_tokens,
            "ngl": args.ngl,
            "ngld": args.ngld,
            "summaries": summaries,
        }
        save_json(summary_json, payload)
        summary_md.write_text(render_markdown(summaries), encoding="utf-8")

    for cfg in matrix:
        rows, meta = run_config(cfg, examples, args, out_dir, run_smoke_first=args.smoke)
        rows_by_cfg[cfg.id] = rows
        base_id = f"{cfg.target_id}__none"
        baseline_map = (
            {str(r["id"]): r for r in rows_by_cfg[base_id]}
            if cfg.drafter_id != "none" and base_id in rows_by_cfg
            else None
        )
        summaries.append(compute_summary(cfg, rows, meta, baseline_map))
        persist()

    # Optional json_schema grammar compatibility check on v1_q4
    if not args.skip_grammar_check:
        v1_none_base = {str(r["id"]): r for r in rows_by_cfg.get("v1_q4__none", [])}
        best_by_family: dict[str, dict[str, Any]] = {}
        for s in summaries:
            if s["target_id"] == "v1_q4" and not s["constrained"] and s["status"] == "ok":
                fam = s["family"]
                if fam in ("dflash2", "dspark"):
                    if fam not in best_by_family or s["avg_tg_tok_per_sec"] > best_by_family[fam]["avg_tg_tok_per_sec"]:
                        best_by_family[fam] = s

        grammar_cfgs: list[SpecRunConfig] = [
            SpecRunConfig("v1_q4__none+schema", "v1_q4", "LFM3-1.7B-extraction-Q4_K_M.gguf", "v1", "none", "none", None, None, None, True)
        ]
        for fam in ("dflash2", "dspark"):
            if fam in best_by_family:
                b = best_by_family[fam]
                grammar_cfgs.append(
                    SpecRunConfig(
                        id=f"v1_q4__{b['drafter_id']}+schema",
                        target_id="v1_q4",
                        target_filename="LFM3-1.7B-extraction-Q4_K_M.gguf",
                        target_source="v1",
                        drafter_id=b["drafter_id"],
                        family=fam,
                        drafter_filename=b["drafter_filename"],
                        spec_type=b["spec_type"],
                        n_max=b["n_max"],
                        constrained=True,
                    )
                )

        grammar_base_rows: dict[str, dict[str, Any]] | None = None
        for cfg in grammar_cfgs:
            rows, meta = run_config(cfg, examples, args, out_dir, run_smoke_first=True)
            if cfg.drafter_id == "none" and meta["status"] == "ok":
                grammar_base_rows = {str(r["id"]): r for r in rows}
            ref_rows = grammar_base_rows if cfg.drafter_id != "none" else (v1_none_base or None)
            summaries.append(compute_summary(cfg, rows, meta, ref_rows))
            persist()

    print(f"Done. Wrote {summary_json} and {summary_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
