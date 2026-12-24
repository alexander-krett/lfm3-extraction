#!/usr/bin/env python3
"""Benchmark harness for LFM3-1.7B DFlash2 and DSpark drafters on Arduino UNO Q.

Uses Python 3 stdlib only. Spawns llama-server per configuration, queries
/v1/chat/completions on a fixed 2-prompt greedy suite, tracks peak RSS (VmHWM),
parses speculative-decoding acceptance metrics, and writes summary.json and
summary.md incrementally after each config.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

PROMPTS = [
    {
        "id": "prose",
        "messages": [
            {
                "role": "user",
                "content": (
                    "In one concise paragraph of about 90 to 110 words, explain how "
                    "a stovetop pressure cooker cooks food faster than an ordinary "
                    "pot, using dried beans or tough stew meat as a concrete example."
                ),
            }
        ],
    },
    {
        "id": "json",
        "messages": [
            {
                "role": "user",
                "content": (
                    "Extract the information from the document into a single JSON object that follows the schema below. "
                    "Rules: output exactly one compact JSON object with exactly the schema keys in schema order (no extra keys, no prose, no code fences); "
                    "copy strings verbatim leaving out labels and honorifics from person names (Mr, Mrs, Ms, Dr, etc.); "
                    "format dates as YYYY-MM-DD and times as HH:MM (24-hour); "
                    "format amounts/quantities as JSON numbers with no currency symbol or thousands separator; "
                    "use ISO 4217 currency codes; pick enum values by meaning; use null for missing fields and [] for empty arrays; "
                    "preserve item order; use updated values when they supersede earlier ones.\n\n"
                    "Schema:\n"
                    '{"type":"object","properties":{"vendor":{"type":"string"},"invoice_number":{"type":"string"},"issue_date":{"type":["string","null"]},"recipient_name":{"type":"string"},"delivery_date":{"type":["string","null"]},"service_level":{"type":"string","enum":["ground","express","freight"]},"total_amount":{"type":["number","null"]},"currency":{"type":["string","null"]},"payment_status":{"type":["string","null"],"enum":["paid","pending","overdue",null]},"carrier_tracking_id":{"type":["string","null"]},"items":{"type":"array","items":{"type":"object","properties":{"description":{"type":"string"},"quantity":{"type":"integer"},"unit_price":{"type":"number"}},"required":["description","quantity","unit_price"],"additionalProperties":false}}},"required":["vendor","invoice_number","issue_date","recipient_name","delivery_date","service_level","total_amount","currency","payment_status","carrier_tracking_id","items"],"additionalProperties":false}\n\n'
                    "Document:\n"
                    "HARBORVIEW FREIGHT CO.\n"
                    "Invoice #: HV-2026-0842\n"
                    "Issued: 04/18/2026\n"
                    "Recipient: Ms. Hannah Lindqvist\n"
                    "Original delivery: April 21, 2026\n"
                    "Updated delivery: April 23, 2026\n"
                    "Service: Express Parcel\n"
                    "Items:\n"
                    "2x Corrugated Shipping Crates   $145.00\n"
                    "1x Pallet Wrap Roll             $38.50\n"
                    "Total Due: $328.50\n"
                    "Payment Status: Pending"
                ),
            }
        ],
    },
]


@dataclass(frozen=True)
class BenchConfig:
    id: str
    family: str  # baseline | dflash2 | dspark
    drafter_file: str | None
    spec_type: str | None
    n_max: int | None
    ngl: int
    ngld: int | None
    backend_label: str  # cpu | draft-gpu | gpu


ALL_CONFIGS: list[BenchConfig] = [
    BenchConfig("base_cpu", "baseline", None, None, None, 0, None, "cpu"),
    BenchConfig("base_gpu", "baseline", None, None, None, 99, None, "gpu"),
    BenchConfig(
        "dflash2_q4_cpu",
        "dflash2",
        "LFM3-1.7B-DFlash2-Q4_0.gguf",
        "draft-dflash2",
        15,
        0,
        0,
        "cpu",
    ),
    BenchConfig(
        "dflash2_q4_dg",
        "dflash2",
        "LFM3-1.7B-DFlash2-Q4_0.gguf",
        "draft-dflash2",
        15,
        0,
        99,
        "draft-gpu",
    ),
    BenchConfig(
        "dflash2_q4_gpu",
        "dflash2",
        "LFM3-1.7B-DFlash2-Q4_0.gguf",
        "draft-dflash2",
        15,
        99,
        99,
        "gpu",
    ),
    BenchConfig(
        "dflash2_q8_cpu",
        "dflash2",
        "LFM3-1.7B-DFlash2-Q8_0.gguf",
        "draft-dflash2",
        15,
        0,
        0,
        "cpu",
    ),
    BenchConfig(
        "dflash2_q8_dg",
        "dflash2",
        "LFM3-1.7B-DFlash2-Q8_0.gguf",
        "draft-dflash2",
        15,
        0,
        99,
        "draft-gpu",
    ),
    BenchConfig(
        "dflash2_q8_gpu",
        "dflash2",
        "LFM3-1.7B-DFlash2-Q8_0.gguf",
        "draft-dflash2",
        15,
        99,
        99,
        "gpu",
    ),
    BenchConfig(
        "dspark_q4_cpu",
        "dspark",
        "LFM3-1.7B-DSpark-Q4_0.gguf",
        "draft-dspark",
        9,
        0,
        0,
        "cpu",
    ),
    BenchConfig(
        "dspark_q4_dg",
        "dspark",
        "LFM3-1.7B-DSpark-Q4_0.gguf",
        "draft-dspark",
        9,
        0,
        99,
        "draft-gpu",
    ),
    BenchConfig(
        "dspark_q4_gpu",
        "dspark",
        "LFM3-1.7B-DSpark-Q4_0.gguf",
        "draft-dspark",
        9,
        99,
        99,
        "gpu",
    ),
    BenchConfig(
        "dspark_q8_cpu",
        "dspark",
        "LFM3-1.7B-DSpark-Q8_0.gguf",
        "draft-dspark",
        9,
        0,
        0,
        "cpu",
    ),
    BenchConfig(
        "dspark_q8_dg",
        "dspark",
        "LFM3-1.7B-DSpark-Q8_0.gguf",
        "draft-dspark",
        9,
        0,
        99,
        "draft-gpu",
    ),
    BenchConfig(
        "dspark_q8_gpu",
        "dspark",
        "LFM3-1.7B-DSpark-Q8_0.gguf",
        "draft-dspark",
        9,
        99,
        99,
        "gpu",
    ),
]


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


def http_get_json(url: str, timeout: float = 2.0) -> tuple[int, dict[str, Any]]:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8", errors="replace"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        try:
            return exc.code, json.loads(body)
        except json.JSONDecodeError:
            return exc.code, {"error": body}


def http_post_json(url: str, payload: dict[str, Any], timeout: float) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8", errors="replace"))


def parse_log_spec_stats(log_text: str) -> dict[str, Any]:
    """Extract best-effort draft acceptance stats from llama-server logs."""
    stats: dict[str, Any] = {}
    # Match patterns like: "draft acceptance = 62.50% (15 / 24)" or "accepted 15/24"
    m_all = re.findall(
        r"draft[^\n]*?(?:accept(?:ed|ance)?)\s*[:=]?\s*([0-9]+(?:\.[0-9]+)?)\s*%?"
        r"(?:\s*\(\s*([0-9]+)\s*/\s*([0-9]+)\s*\))?",
        log_text,
        flags=re.IGNORECASE,
    )
    if m_all:
        last = m_all[-1]
        if last[1] and last[2]:
            stats["log_draft_accepted"] = int(last[1])
            stats["log_draft_total"] = int(last[2])
        else:
            stats["log_draft_raw"] = last[0]

    # Also look for llama.cpp mean draft length lines
    mean_matches = re.findall(
        r"mean\s+(?:draft|accepted)[^\n]*?([0-9]+(?:\.[0-9]+)?)",
        log_text,
        flags=re.IGNORECASE,
    )
    if mean_matches:
        stats["log_mean_accepted"] = float(mean_matches[-1])

    # Capture total drafts / n_drafted lines if printed
    drafted = re.findall(
        r"n_drafted\s*=\s*([0-9]+).*?n_accept\s*=\s*([0-9]+)",
        log_text,
        flags=re.IGNORECASE,
    )
    if drafted:
        total_d = sum(int(d) for d, _ in drafted)
        total_a = sum(int(a) for _, a in drafted)
        stats["log_n_drafted"] = total_d
        stats["log_n_accepted"] = total_a

    return stats


def terminate_proc(proc: subprocess.Popen[bytes]) -> None:
    if proc.poll() is not None:
        return
    try:
        proc.send_signal(signal.SIGTERM)
        proc.wait(timeout=8)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=5)
    except OSError:
        pass


def build_cmd(
    cfg: BenchConfig,
    server_bin: Path,
    models_dir: Path,
    target_file: str,
    port: int,
    ctx_size: int,
    threads: int,
    flash_attn: str,
    log_path: Path,
    extra_flags: list[str],
) -> list[str]:
    cmd = [
        str(server_bin),
        "-m",
        str(models_dir / target_file),
        "-c",
        str(ctx_size),
        "-t",
        str(threads),
        "-np",
        "1",
        "-ngl",
        str(cfg.ngl),
        "-fa",
        flash_attn,
        "--jinja",
        "--reasoning",
        "off",
        "--no-reasoning-preserve",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--log-file",
        str(log_path),
    ]
    if cfg.drafter_file is not None:
        cmd.extend(["-md", str(models_dir / cfg.drafter_file)])
    if cfg.ngld is not None:
        cmd.extend(["-ngld", str(cfg.ngld)])
    if cfg.spec_type is not None:
        cmd.extend(["--spec-type", cfg.spec_type])
    if cfg.n_max is not None:
        cmd.extend(["--spec-draft-n-max", str(cfg.n_max)])
    cmd.extend(extra_flags)
    return cmd


def run_single_config(
    cfg: BenchConfig,
    server_bin: Path,
    models_dir: Path,
    raw_dir: Path,
    target_file: str,
    prompts: list[dict[str, Any]],
    port: int,
    ctx_size: int,
    threads: int,
    max_tokens: int,
    load_timeout: float,
    req_timeout: float,
    extra_flags: list[str],
) -> dict[str, Any]:
    uses_gpu = cfg.ngl > 0 or (cfg.ngld is not None and cfg.ngld > 0)
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = f"{server_bin.parent}:{env.get('LD_LIBRARY_PATH', '')}".rstrip(":")
    if uses_gpu:
        # Pin to GPU0 = Turnip Adreno (TM) 702 (avoid GPU1 = llvmpipe CPU renderer)
        env["GGML_VK_VISIBLE_DEVICES"] = "0"
    else:
        env.pop("GGML_VK_VISIBLE_DEVICES", None)

    for flash_attn in ("on", "off"):
        log_path = raw_dir / f"{cfg.id}.log"
        if log_path.exists():
            log_path.unlink()
        cmd = build_cmd(
            cfg,
            server_bin,
            models_dir,
            target_file,
            port,
            ctx_size,
            threads,
            flash_attn,
            log_path,
            extra_flags,
        )
        print(f"\n[{cfg.id}] starting ({cfg.backend_label}, fa={flash_attn}): {' '.join(cmd)}", flush=True)
        t_start = time.monotonic()
        stderr_path = raw_dir / f"{cfg.id}.stderr.log"
        stderr_fh = stderr_path.open("w", encoding="utf-8", errors="replace")
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=stderr_fh,
            env=env,
        )

        peak_rss_mib = 0.0
        stop_poll = threading.Event()

        def poll_rss() -> None:
            nonlocal peak_rss_mib
            while not stop_poll.is_set():
                val = read_vmhwm_mib(proc.pid)
                if val is not None and val > peak_rss_mib:
                    peak_rss_mib = val
                stop_poll.wait(0.25)

        poller = threading.Thread(target=poll_rss, daemon=True)
        poller.start()

        health_url = f"http://127.0.0.1:{port}/health"
        comp_url = f"http://127.0.0.1:{port}/v1/chat/completions"

        try:
            ready = False
            while time.monotonic() - t_start < load_timeout:
                if proc.poll() is not None:
                    break
                try:
                    code, _ = http_get_json(health_url, timeout=1.5)
                    if code == 200:
                        ready = True
                        break
                except (OSError, urllib.error.URLError):
                    pass
                time.sleep(0.5)

            load_s = round(time.monotonic() - t_start, 2)

            if not ready:
                rc = proc.poll()
                stop_poll.set()
                poller.join(timeout=2)
                terminate_proc(proc)
                stderr_fh.close()
                err_txt = (
                    (log_path.read_text(encoding="utf-8", errors="replace") if log_path.exists() else "")
                    + "\n"
                    + (stderr_path.read_text(encoding="utf-8", errors="replace") if stderr_path.exists() else "")
                )
                if flash_attn == "on" and re.search(r"flash[-_ ]?attn|invalid.*-fa", err_txt, re.I):
                    print(f"[{cfg.id}] flash-attn rejected, retrying with -fa off", flush=True)
                    continue
                tail = "\n".join(err_txt.strip().splitlines()[-15:])
                print(f"[{cfg.id}] FAILED to load (rc={rc}, {load_s}s): {tail}", flush=True)
                return {
                    "id": cfg.id,
                    "family": cfg.family,
                    "drafter": cfg.drafter_file,
                    "spec_type": cfg.spec_type,
                    "n_max": cfg.n_max,
                    "ngl": cfg.ngl,
                    "ngld": cfg.ngld,
                    "backend": cfg.backend_label,
                    "server_bin": str(server_bin),
                    "flash_attn": flash_attn,
                    "status": "failed",
                    "error": f"Server failed to become healthy (rc={rc}, load_s={load_s})",
                    "log_tail": tail,
                    "load_s": load_s,
                    "peak_rss_mib": round(peak_rss_mib, 1),
                    "prompts": {},
                }

            print(f"[{cfg.id}] ready in {load_s}s", flush=True)
            prompt_results: dict[str, Any] = {}
            failed_err: str | None = None
            for p in prompts:
                payload = {
                    "model": target_file,
                    "messages": p["messages"],
                    "temperature": 0,
                    "max_tokens": max_tokens,
                    "seed": 42,
                    "stream": False,
                }
                pt0 = time.monotonic()
                try:
                    resp = http_post_json(comp_url, payload, timeout=req_timeout)
                except Exception as exc:
                    failed_err = f"Prompt '{p['id']}' failed: {exc}"
                    print(f"[{cfg.id}] {failed_err}", flush=True)
                    break
                wall_s = round(time.monotonic() - pt0, 3)
                val = read_vmhwm_mib(proc.pid)
                if val is not None and val > peak_rss_mib:
                    peak_rss_mib = val

                (raw_dir / f"{cfg.id}.{p['id']}.json").write_text(
                    json.dumps(resp, indent=2), encoding="utf-8"
                )
                choice = (resp.get("choices") or [{}])[0]
                msg = choice.get("message") or {}
                content = msg.get("content") or ""
                timings = resp.get("timings") or {}
                draft_n = timings.get("draft_n")
                draft_acc = timings.get("draft_n_accepted")
                acc_rate = (
                    round(100.0 * draft_acc / draft_n, 2)
                    if isinstance(draft_n, (int, float))
                    and draft_n > 0
                    and isinstance(draft_acc, (int, float))
                    else None
                )
                pr = {
                    "wall_s": wall_s,
                    "content": content,
                    "finish_reason": choice.get("finish_reason"),
                    "prompt_n": timings.get("prompt_n"),
                    "prompt_ms": round(timings["prompt_ms"], 1) if timings.get("prompt_ms") is not None else None,
                    "prompt_tps": round(timings["prompt_per_second"], 2) if timings.get("prompt_per_second") is not None else None,
                    "predicted_n": timings.get("predicted_n"),
                    "predicted_ms": round(timings["predicted_ms"], 1) if timings.get("predicted_ms") is not None else None,
                    "decode_tps": round(timings["predicted_per_second"], 2) if timings.get("predicted_per_second") is not None else None,
                    "draft_n": draft_n,
                    "draft_n_accepted": draft_acc,
                    "draft_accept_pct": acc_rate,
                }
                prompt_results[p["id"]] = pr
                print(
                    f"[{cfg.id}] {p['id']}: decode={pr['decode_tps']} t/s, "
                    f"pp={pr['prompt_tps']} t/s, n={pr['predicted_n']}, "
                    f"draft_acc={draft_acc}/{draft_n} ({acc_rate}%), wall={wall_s}s",
                    flush=True,
                )

            stop_poll.set()
            poller.join(timeout=2)
            final_hwm = read_vmhwm_mib(proc.pid)
            if final_hwm is not None and final_hwm > peak_rss_mib:
                peak_rss_mib = final_hwm
            terminate_proc(proc)
            stderr_fh.close()

            log_text = (
                (log_path.read_text(encoding="utf-8", errors="replace") if log_path.exists() else "")
                + "\n"
                + (stderr_path.read_text(encoding="utf-8", errors="replace") if stderr_path.exists() else "")
            )
            log_stats = parse_log_spec_stats(log_text)
            if failed_err:
                return {
                    "id": cfg.id,
                    "family": cfg.family,
                    "drafter": cfg.drafter_file,
                    "spec_type": cfg.spec_type,
                    "n_max": cfg.n_max,
                    "ngl": cfg.ngl,
                    "ngld": cfg.ngld,
                    "backend": cfg.backend_label,
                    "server_bin": str(server_bin),
                    "flash_attn": flash_attn,
                    "status": "failed",
                    "error": failed_err,
                    "log_tail": "\n".join(log_text.strip().splitlines()[-15:]),
                    "load_s": load_s,
                    "peak_rss_mib": round(peak_rss_mib, 1),
                    "prompts": prompt_results,
                    "log_stats": log_stats,
                }

            decode_vals = [v["decode_tps"] for v in prompt_results.values() if v.get("decode_tps")]
            pp_vals = [v["prompt_tps"] for v in prompt_results.values() if v.get("prompt_tps")]
            total_draft_n = sum(v["draft_n"] for v in prompt_results.values() if isinstance(v.get("draft_n"), (int, float)))
            total_draft_acc = sum(v["draft_n_accepted"] for v in prompt_results.values() if isinstance(v.get("draft_n_accepted"), (int, float)))
            return {
                "id": cfg.id,
                "family": cfg.family,
                "drafter": cfg.drafter_file,
                "spec_type": cfg.spec_type,
                "n_max": cfg.n_max,
                "ngl": cfg.ngl,
                "ngld": cfg.ngld,
                "backend": cfg.backend_label,
                "server_bin": str(server_bin),
                "flash_attn": flash_attn,
                "status": "ok",
                "load_s": load_s,
                "peak_rss_mib": round(peak_rss_mib, 1),
                "avg_decode_tps": round(sum(decode_vals) / len(decode_vals), 2) if decode_vals else None,
                "avg_prompt_tps": round(sum(pp_vals) / len(pp_vals), 2) if pp_vals else None,
                "total_draft_n": total_draft_n if total_draft_n else None,
                "total_draft_n_accepted": total_draft_acc if total_draft_n else None,
                "overall_accept_pct": round(100.0 * total_draft_acc / total_draft_n, 2) if total_draft_n else None,
                "prompts": prompt_results,
                "log_stats": log_stats,
            }
        finally:
            stop_poll.set()
            terminate_proc(proc)
            if not stderr_fh.closed:
                stderr_fh.close()

    raise RuntimeError("unreachable")


def compute_comparisons_and_write(
    results: list[dict[str, Any]],
    out_dir: Path,
    meta: dict[str, Any],
) -> None:
    by_id = {r["id"]: r for r in results}
    base_cpu = by_id.get("base_cpu")
    base_gpu = by_id.get("base_gpu")
    base_cpu_tps = base_cpu.get("avg_decode_tps") if base_cpu and base_cpu.get("status") == "ok" else None
    base_gpu_tps = base_gpu.get("avg_decode_tps") if base_gpu and base_gpu.get("status") == "ok" else None

    for r in results:
        if r.get("status") != "ok":
            continue
        tps = r.get("avg_decode_tps")
        r["speedup_vs_base_cpu"] = round(tps / base_cpu_tps, 2) if tps and base_cpu_tps else None
        r["speedup_vs_base_gpu"] = round(tps / base_gpu_tps, 2) if tps and base_gpu_tps else None
        if base_cpu and base_cpu.get("status") == "ok":
            matches: dict[str, bool] = {}
            for pid, pdata in r.get("prompts", {}).items():
                bdata = base_cpu.get("prompts", {}).get(pid)
                if bdata is not None:
                    matches[pid] = pdata.get("content", "").strip() == bdata.get("content", "").strip()
            r["exact_match_base_cpu"] = matches

    summary = {"meta": meta, "results": results}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    lines = [
        "# LFM3-1.7B DFlash2 vs DSpark Benchmark Results (Arduino UNO Q)",
        "",
        f"- Target: `{meta['target_file']}` | `ctx={meta['ctx_size']}` | `threads={meta['threads']}` | `max_tokens={meta['max_tokens']}` | `temp=0` (greedy) | `reasoning=off`",
        f"- Prompts: {', '.join(meta['prompt_ids'])}",
        f"- Vulkan binary: `{meta['vk_server_bin']}` | CPU binary: `{meta['cpu_server_bin']}`",
        "",
        "| Config | Backend | Status | Decode t/s | vs `base_cpu` | vs `base_gpu` | Prompt t/s | Draft Acc | Peak RSS (MiB) | Exact Match |",
        "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |",
    ]
    for r in results:
        status = r["status"]
        if status == "ok":
            tps = f"{r['avg_decode_tps']:.2f}" if r.get("avg_decode_tps") is not None else "-"
            sp_cpu = f"{r['speedup_vs_base_cpu']:.2f}x" if r.get("speedup_vs_base_cpu") is not None else "-"
            sp_gpu = f"{r['speedup_vs_base_gpu']:.2f}x" if r.get("speedup_vs_base_gpu") is not None else "-"
            pp = f"{r['avg_prompt_tps']:.2f}" if r.get("avg_prompt_tps") is not None else "-"
            if r.get("total_draft_n"):
                acc = f"{r['total_draft_n_accepted']}/{r['total_draft_n']} ({r['overall_accept_pct']:.1f}%)"
            else:
                acc = "-"
            rss = f"{r['peak_rss_mib']:.0f}" if r.get("peak_rss_mib") is not None else "-"
            em = r.get("exact_match_base_cpu") or {}
            em_str = ", ".join(f"{k}:{'Y' if v else 'N'}" for k, v in em.items()) if em else "-"
        else:
            tps = sp_cpu = sp_gpu = pp = acc = "-"
            rss = f"{r['peak_rss_mib']:.0f}" if r.get("peak_rss_mib") else "-"
            em_str = r.get("error", "-")[:50]
        lines.append(
            f"| `{r['id']}` | `{r['backend']}` | {status} | {tps} | {sp_cpu} | {sp_gpu} | {pp} | {acc} | {rss} | {em_str} |"
        )

    lines.extend(["", "## Per-Prompt Breakdown", ""])
    lines.append("| Config | Prompt | Decode t/s | Prompt t/s | Tokens | Draft Acc | Wall (s) |")
    lines.append("| :--- | :--- | ---: | ---: | ---: | ---: | ---: |")
    for r in results:
        if r["status"] != "ok":
            continue
        for pid, pr in r.get("prompts", {}).items():
            acc = (
                f"{pr['draft_n_accepted']}/{pr['draft_n']} ({pr['draft_accept_pct']:.1f}%)"
                if pr.get("draft_n")
                else "-"
            )
            lines.append(
                f"| `{r['id']}` | `{pid}` | {pr.get('decode_tps','-')} | {pr.get('prompt_tps','-')} | "
                f"{pr.get('predicted_n','-')} | {acc} | {pr.get('wall_s','-')} |"
            )

    (out_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path.home() / "github" / "lfm3-bench")
    parser.add_argument("--vk-server", type=Path, default=None)
    parser.add_argument("--cpu-server", type=Path, default=None)
    parser.add_argument("--target", default="LFM3-1.7B-QAD-Q4_0.gguf")
    parser.add_argument("--mode", choices=("smoke", "full"), default="full")
    parser.add_argument("--configs", default=None, help="Comma-separated config IDs")
    parser.add_argument("--skip-gpu", action="store_true")
    parser.add_argument("--ctx-size", type=int, default=2048)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--port", type=int, default=18080)
    parser.add_argument("--load-timeout", type=float, default=90.0)
    parser.add_argument("--req-timeout", type=float, default=240.0)
    parser.add_argument("--merge", action="store_true", help="Merge into existing summary.json by config id")
    args = parser.parse_args()

    models_dir = args.root / "models"
    results_dir = args.root / "results"
    raw_dir = results_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    vk_server = args.vk_server or (args.root / "bin" / "llama-b13638-vulkan" / "llama-server")
    cpu_server = args.cpu_server or (args.root / "bin" / "llama-b13638-cpu" / "llama-server")
    if not cpu_server.exists():
        cpu_server = vk_server

    if args.configs:
        wanted = {c.strip() for c in args.configs.split(",") if c.strip()}
        configs = [c for c in ALL_CONFIGS if c.id in wanted]
    elif args.mode == "smoke":
        configs = [c for c in ALL_CONFIGS if c.id in {"base_cpu", "base_gpu", "dflash2_q4_dg"}]
    else:
        configs = list(ALL_CONFIGS)

    prompts = PROMPTS[:1] if args.mode == "smoke" else PROMPTS

    existing_by_id: dict[str, dict[str, Any]] = {}
    summary_path = results_dir / "summary.json"
    if args.merge and summary_path.exists():
        old = json.loads(summary_path.read_text(encoding="utf-8"))
        for r in old.get("results", []):
            existing_by_id[r["id"]] = r

    results: list[dict[str, Any]] = []
    meta = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "target_file": args.target,
        "ctx_size": args.ctx_size,
        "threads": args.threads,
        "max_tokens": args.max_tokens,
        "prompt_ids": [p["id"] for p in prompts],
        "mode": args.mode,
        "vk_server_bin": str(vk_server),
        "cpu_server_bin": str(cpu_server),
    }

    gpu_disabled = args.skip_gpu or not vk_server.exists()
    for cfg in configs:
        uses_gpu = cfg.ngl > 0 or (cfg.ngld is not None and cfg.ngld > 0)
        if uses_gpu and gpu_disabled:
            rec = {
                "id": cfg.id,
                "family": cfg.family,
                "drafter": cfg.drafter_file,
                "spec_type": cfg.spec_type,
                "n_max": cfg.n_max,
                "ngl": cfg.ngl,
                "ngld": cfg.ngld,
                "backend": cfg.backend_label,
                "status": "skipped",
                "error": "GPU/Vulkan disabled or unavailable",
                "prompts": {},
            }
            existing_by_id[cfg.id] = rec
            results = list(existing_by_id.values()) if args.merge else results + [rec]
            compute_comparisons_and_write(results, results_dir, meta)
            continue

        server_bin = vk_server if uses_gpu else cpu_server
        rec = run_single_config(
            cfg=cfg,
            server_bin=server_bin,
            models_dir=models_dir,
            raw_dir=raw_dir,
            target_file=args.target,
            prompts=prompts,
            port=args.port,
            ctx_size=args.ctx_size,
            threads=args.threads,
            max_tokens=args.max_tokens,
            load_timeout=args.load_timeout,
            req_timeout=args.req_timeout,
            extra_flags=[],
        )
        # If the first GPU baseline fails to load at all, auto-skip remaining GPU modes in full mode
        if args.mode == "full" and cfg.id == "base_gpu" and rec["status"] != "ok":
            print("[warn] base_gpu failed; disabling remaining GPU/draft-gpu configs", flush=True)
            gpu_disabled = True

        existing_by_id[cfg.id] = rec
        results = list(existing_by_id.values()) if args.merge else results + [rec]
        compute_comparisons_and_write(results, results_dir, meta)

    print(f"\n[done] Wrote {results_dir / 'summary.json'} and {results_dir / 'summary.md'}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
