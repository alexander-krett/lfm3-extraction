#!/usr/bin/env python3
"""Evaluate LiquidAI 350M GGUF models (LFM2.5-350M vs LFM2-350M-Extract).

Reuses extraction_eval.py, splits.py, and integrity.py so results are strictly
comparable against LFM3-1.7B-extraction v1.0 on LiquidAI/structured-extraction.

Supports two system prompt variants:
- shared10: exact 10-rule SYSTEM_PROMPT from extraction_eval.py
- native_extract: "Return data as a JSON object with the following schema:\n{schema}"
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import signal
import statistics
import subprocess
import sys
import threading
import time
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
    SYSTEM_PROMPT,
    evaluate_prediction,
)
from integrity import digest, save_json, save_records, validate_records
from splits import _example_id
from verify_extraction import find_free_port, get_amd_vram_mb

NATIVE_EXTRACT_PROMPT = "Return data as a JSON object with the following schema:\n{schema}"


def build_messages_variant(example: dict[str, Any], prompt_variant: str) -> list[dict[str, str]]:
    if prompt_variant == "shared10":
        sys_text = SYSTEM_PROMPT.format(schema=example["schema"])
    elif prompt_variant == "native_extract":
        sys_text = NATIVE_EXTRACT_PROMPT.format(schema=example["schema"])
    else:
        raise ValueError(f"Unknown prompt_variant: {prompt_variant}")
    return [
        {"role": "system", "content": sys_text},
        {"role": "user", "content": example["document"]},
    ]


def safe_name(config_id: str) -> str:
    return config_id.replace("+", "_plus_").replace("/", "_").replace(":", "_")


def percentile(values: list[float], p: float) -> float | None:
    if not values:
        return None
    s = sorted(values)
    idx = min(len(s) - 1, max(0, int(round((p / 100.0) * (len(s) - 1)))))
    return s[idx]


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


def load_existing_predictions(path: Path) -> dict[str, dict[str, Any]]:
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


class ModelServer:
    """Manage a llama-server subprocess for 350M evaluation."""

    def __init__(
        self,
        binary: Path,
        model_path: Path,
        ctx_size: int = 4096,
        max_tokens: int = 1024,
        ngl: int = 99,
        cache_prompt: bool = True,
        disable_reasoning: bool = True,
    ) -> None:
        self.binary = binary
        self.model_path = model_path
        self.ctx_size = ctx_size
        self.max_tokens = max_tokens
        self.ngl = ngl
        self.cache_prompt = cache_prompt
        self.disable_reasoning = disable_reasoning
        self.port = find_free_port()
        self.base_url = f"http://127.0.0.1:{self.port}"
        self.proc: subprocess.Popen[str] | None = None
        self.log_path = Path(f"/tmp/llama-350m-{self.port}.log")
        self._log_file: Any = None
        self.peak_rss_mib = 0.0
        self.pre_load_vram_mb: float | None = None
        self.peak_vram_mb: float | None = None
        self._stop_poll = threading.Event()
        self._poller: threading.Thread | None = None
        self.session = requests.Session()
        self.session.trust_env = False
        self.cmd: list[str] = []

    def __enter__(self) -> "ModelServer":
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
        ]
        if self.disable_reasoning:
            cmd.extend(["--reasoning", "off", "--no-reasoning-preserve"])
        if not self.cache_prompt:
            cmd.append("--no-cache-prompt")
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
            self._log_file.close()
        self.log_path.unlink(missing_ok=True)

    def extract_stream(
        self, example: dict[str, Any], prompt_variant: str, constrained: bool
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "messages": build_messages_variant(example, prompt_variant),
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
            if resp.status_code >= 400:
                body = resp.text[:500].strip()
                raise requests.HTTPError(
                    f"{resp.status_code} {resp.reason} for url: {resp.url}: {body}",
                    response=resp,
                )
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


def load_split_examples(split: str, dataset_n: int) -> list[dict[str, Any]]:
    from datasets import load_dataset

    ds = load_dataset(DATASET_ID, split=split, revision=DATASET_REVISION)
    limit = len(ds) if dataset_n == -1 else min(len(ds), dataset_n)
    out: list[dict[str, Any]] = []
    for idx in range(limit):
        item = dict(ds[idx])
        out.append(
            {
                "id": _example_id(item, idx),
                "split": split,
                "doc_type": item.get("doc_type", "unknown"),
                "language": item.get("language", "unknown"),
                "schema": item["schema"],
                "document": item["document"],
                "extraction": item["extraction"],
            }
        )
    return out


def summarize(cfg: dict[str, Any], split: str, rows: list[dict[str, Any]], meta: dict[str, Any]) -> dict[str, Any]:
    ok_rows = [r for r in rows if not r.get("infra_error")]
    n = len(rows)

    def mean_field(key: str) -> float:
        vals = [float(r[key]) for r in ok_rows if r.get(key) is not None]
        return statistics.fmean(vals) if vals else 0.0

    ttfts = [float(r["ttft_ms"]) for r in ok_rows if r.get("ttft_ms") is not None]
    lats = [float(r["latency_ms"]) for r in ok_rows if r.get("latency_ms") is not None]
    pp_tps = [float(r["pp_tok_per_sec"]) for r in ok_rows if r.get("pp_tok_per_sec")]
    tg_tps = [float(r["tg_tok_per_sec"]) for r in ok_rows if r.get("tg_tok_per_sec")]
    total_sec = sum(lats) / 1000.0 if lats else 0.0
    docs_per_min = (len(ok_rows) / total_sec * 60.0) if total_sec > 0 else 0.0

    return {
        "config_id": cfg["config_id"],
        "repo_id": cfg.get("repo_id"),
        "revision": cfg.get("revision"),
        "model_file": Path(cfg["model_path"]).name,
        "model_size_gb": round(Path(cfg["model_path"]).stat().st_size / 1e9, 3) if Path(cfg["model_path"]).is_file() else None,
        "prompt_variant": cfg["prompt_variant"],
        "constrained": bool(cfg.get("constrained", False)),
        "split": split,
        "n": n,
        "infra_errors": n - len(ok_rows),
        "valid_json": mean_field("valid_json"),
        "strict_json": mean_field("strict_json"),
        "schema_compliance": mean_field("schema_compliance"),
        "field_accuracy": mean_field("field_accuracy"),
        "strict_field_accuracy": mean_field("strict_field_accuracy"),
        "exact_match": mean_field("exact_match"),
        "strict_exact_match": mean_field("strict_exact_match"),
        "truncation_rate": mean_field("truncated"),
        "failure_rate": (n - len(ok_rows)) / n if n else 0.0,
        "avg_pp_tok_per_sec": statistics.fmean(pp_tps) if pp_tps else 0.0,
        "avg_tg_tok_per_sec": statistics.fmean(tg_tps) if tg_tps else 0.0,
        "median_ttft_ms": statistics.median(ttfts) if ttfts else None,
        "median_latency_ms": statistics.median(lats) if lats else None,
        "p95_latency_ms": percentile(lats, 95),
        "docs_per_min": docs_per_min,
        "peak_rss_mib": meta.get("peak_rss_mib"),
        "vram_delta_mb": meta.get("vram_delta_mb"),
        "disable_reasoning": meta.get("disable_reasoning"),
    }


def render_markdown(summaries: list[dict[str, Any]]) -> str:
    lines = [
        "# 350M Structured Extraction Evaluation (`RX 9070`)",
        "",
        "| Config | Split | Prompt | Schema | n | Valid (tol / strict) | Schema OK | Field Acc (norm / strict) | Exact (norm / strict) | Trunc | Med TTFT (ms) | Med Lat (ms) | Decode t/s |",
        "| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for s in summaries:
        ttft = f"{s['median_ttft_ms']:.1f}" if s["median_ttft_ms"] is not None else "—"
        mlat = f"{s['median_latency_ms']:.1f}" if s["median_latency_ms"] is not None else "—"
        lines.append(
            f"| `{s['config_id']}` | `{s['split']}` | `{s['prompt_variant']}` | "
            f"{'yes' if s['constrained'] else 'no'} | {s['n']} | "
            f"{100*s['valid_json']:.1f}% / {100*s['strict_json']:.1f}% | "
            f"{100*s['schema_compliance']:.1f}% | "
            f"{100*s['field_accuracy']:.2f}% / {100*s['strict_field_accuracy']:.2f}% | "
            f"{100*s['exact_match']:.1f}% / {100*s['strict_exact_match']:.1f}% | "
            f"{100*s['truncation_rate']:.1f}% | {ttft} | {mlat} | {s['avg_tg_tok_per_sec']:.1f} |"
        )
    lines.append("")
    return "\n".join(lines)


def write_all_summaries(out_dir: Path, summaries: list[dict[str, Any]]) -> None:
    save_json(out_dir / "summary_350m.json", {"dataset_id": DATASET_ID, "dataset_revision": DATASET_REVISION, "summaries": summaries})
    (out_dir / "summary_350m.md").write_text(render_markdown(summaries), encoding="utf-8")
    if summaries:
        csv_path = out_dir / "summary_350m.csv"
        fieldnames = list(summaries[0].keys())
        with csv_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(summaries)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate 350M GGUF models on LiquidAI/structured-extraction.")
    p.add_argument("--llama-server", type=Path, default=Path("/scratch/tools/llama.cpp-spec/build/bin/llama-server"))
    p.add_argument("--models-config", type=Path, required=True, help="JSON list of model configs to evaluate.")
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--splits", nargs="+", default=["test", "test_unseen"])
    p.add_argument("--dataset-n", type=int, default=-1)
    p.add_argument("--ctx-size", type=int, default=4096)
    p.add_argument("--max-tokens", type=int, default=1024)
    p.add_argument("--ngl", type=int, default=99)
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--retries", type=int, default=3)
    p.add_argument("--configs", type=str, default="")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--retry-failed", action="store_true")
    p.add_argument("--require-complete", action="store_true")
    p.add_argument("--validate-only", action="store_true")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    pred_dir = out_dir / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)

    configs: list[dict[str, Any]] = json.loads(args.models_config.read_text(encoding="utf-8"))
    if args.configs:
        wanted = {c.strip() for c in args.configs.split(",") if c.strip()}
        configs = [c for c in configs if c["config_id"] in wanted]

    split_data: dict[str, list[dict[str, Any]]] = {
        sp: load_split_examples(sp, args.dataset_n) for sp in args.splits
    }

    if args.validate_only:
        for cfg in configs:
            for sp, examples in split_data.items():
                path = pred_dir / f"{safe_name(cfg['config_id'])}__{sp}.jsonl"
                recs = list(load_existing_predictions(path).values())
                validate_records(recs, [str(e["id"]) for e in examples], cfg["config_id"], sp)
        print(f"VALIDATION OK: {len(configs)} configs x {len(split_data)} splits.")
        return 0

    manifest: dict[str, Any] = {
        "dataset_id": DATASET_ID,
        "dataset_revision": DATASET_REVISION,
        "llama_server": str(args.llama_server),
        "ctx_size": args.ctx_size,
        "max_tokens": args.max_tokens,
        "ngl": args.ngl,
        "splits": {sp: len(exs) for sp, exs in split_data.items()},
        "models": [],
    }
    summaries: list[dict[str, Any]] = []

    for cfg in configs:
        model_path = Path(cfg["model_path"])
        prompt_variant = cfg["prompt_variant"]
        constrained = bool(cfg.get("constrained", False))
        cfg_id = cfg["config_id"]

        model_entry = {
            "config_id": cfg_id,
            "repo_id": cfg.get("repo_id"),
            "revision": cfg.get("revision"),
            "model_file": model_path.name,
            "model_sha256": digest(model_path) if model_path.is_file() else None,
            "prompt_variant": prompt_variant,
            "constrained": constrained,
        }

        meta: dict[str, Any] = {"disable_reasoning": True, "peak_rss_mib": None, "vram_delta_mb": None}
        # Only start server if any split has pending records
        needs_server = False
        existing_by_split: dict[str, dict[str, dict[str, Any]]] = {}
        pending_by_split: dict[str, list[dict[str, Any]]] = {}
        for sp, examples in split_data.items():
            path = pred_dir / f"{safe_name(cfg_id)}__{sp}.jsonl"
            existing = load_existing_predictions(path) if args.resume else {}
            existing_by_split[sp] = existing
            pending = [
                ex
                for ex in examples
                if str(ex["id"]) not in existing
                or (args.retry_failed and existing[str(ex["id"])].get("infra_error"))
            ]
            pending_by_split[sp] = pending
            if pending:
                needs_server = True

        if needs_server:
            last_err: Exception | None = None
            for disable_reasoning in (True, False):
                srv = ModelServer(
                    binary=args.llama_server,
                    model_path=model_path,
                    ctx_size=args.ctx_size,
                    max_tokens=args.max_tokens,
                    ngl=args.ngl,
                    cache_prompt=True,
                    disable_reasoning=disable_reasoning,
                )
                try:
                    srv.__enter__()
                except Exception as exc:
                    srv.__exit__(None, None, None)
                    last_err = exc
                    if not disable_reasoning:
                        break
                    print(f"[{cfg_id}] startup failed with --reasoning off, retrying without: {exc}", flush=True)
                    continue

                try:
                    meta["disable_reasoning"] = disable_reasoning
                    model_entry["server_cmd"] = srv.cmd
                    first_split = args.splits[0]
                    for w_idx in range(min(args.warmup, len(split_data[first_split]))):
                        srv.extract_stream(split_data[first_split][w_idx], prompt_variant, constrained)

                    for sp, examples in split_data.items():
                        path = pred_dir / f"{safe_name(cfg_id)}__{sp}.jsonl"
                        existing = existing_by_split[sp]
                        pending = pending_by_split[sp]
                        for ex in tqdm(pending, desc=f"{cfg_id}/{sp}", unit="doc"):
                            rec: dict[str, Any] | None = None
                            for attempt in range(1, args.retries + 1):
                                try:
                                    res = srv.extract_stream(ex, prompt_variant, constrained)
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
                                        "split": sp,
                                        "config_id": cfg_id,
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
                                            "split": sp,
                                            "config_id": cfg_id,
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
                            with path.open("a", encoding="utf-8") as fh:
                                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        save_records(path, [existing[str(ex["id"])] for ex in examples if str(ex["id"]) in existing])

                    meta["peak_rss_mib"] = srv.peak_rss_mib
                    if srv.pre_load_vram_mb is not None and srv.peak_vram_mb is not None:
                        meta["vram_delta_mb"] = srv.peak_vram_mb - srv.pre_load_vram_mb
                    last_err = None
                finally:
                    srv.__exit__(None, None, None)
                break
            if last_err is not None:
                raise last_err

        manifest["models"].append(model_entry)
        save_json(out_dir / "manifest_350m.json", manifest)

        for sp, examples in split_data.items():
            rows = [existing_by_split[sp][str(ex["id"])] for ex in examples if str(ex["id"]) in existing_by_split[sp]]
            if args.require_complete:
                validate_records(rows, [str(e["id"]) for e in examples], cfg_id, sp)
            summaries.append(summarize(cfg, sp, rows, meta))
            write_all_summaries(out_dir, summaries)

    print(f"Done. Wrote summary_350m.json / .csv / .md in {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
