#!/usr/bin/env python3
"""Zero-drafter-compute n-gram speculative decoding benchmark for Arduino UNO Q.

Uses Python 3 stdlib only. Leaves run_bench.py and DFlash2/DSpark results untouched,
writing to results/ngram_summary.{json,md} and results/ngram_raw/.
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


@dataclass(frozen=True)
class NgramConfig:
    id: str
    spec_type: str | None
    extra_args: tuple[str, ...]


CONFIGS: list[NgramConfig] = [
    NgramConfig("base_cpu", None, ()),
    NgramConfig(
        "ngram_simple_m4",
        "ngram-simple",
        (
            "--spec-type", "ngram-simple",
            "--spec-ngram-simple-size-n", "3",
            "--spec-ngram-simple-size-m", "4",
            "--spec-draft-n-max", "4",
        ),
    ),
    NgramConfig(
        "ngram_simple_m8",
        "ngram-simple",
        (
            "--spec-type", "ngram-simple",
            "--spec-ngram-simple-size-n", "3",
            "--spec-ngram-simple-size-m", "8",
            "--spec-draft-n-max", "8",
        ),
    ),
    NgramConfig(
        "ngram_map_k_m8",
        "ngram-map-k",
        (
            "--spec-type", "ngram-map-k",
            "--spec-ngram-map-k-size-n", "3",
            "--spec-ngram-map-k-size-m", "8",
            "--spec-draft-n-max", "8",
        ),
    ),
    NgramConfig(
        "ngram_cache_m8",
        "ngram-cache",
        (
            "--spec-type", "ngram-cache",
            "--spec-draft-n-max", "8",
        ),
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


def parse_log_mean_lens(log_text: str) -> list[float]:
    return [
        float(m)
        for m in re.findall(
            r"draft acceptance\s*=.*?mean len\s*=\s*([0-9]+(?:\.[0-9]+)?)",
            log_text,
            flags=re.IGNORECASE,
        )
    ]


def is_valid_json_obj(text: str) -> bool:
    stripped = text.strip()
    if not (stripped.startswith("{") and stripped.endswith("}")):
        return False
    try:
        return isinstance(json.loads(stripped), dict)
    except json.JSONDecodeError:
        return False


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


def run_config(
    cfg: NgramConfig,
    server_bin: Path,
    model_path: Path,
    raw_dir: Path,
    prompts: list[dict[str, Any]],
    port: int,
    ctx_size: int,
    threads: int,
    load_timeout: float,
    req_timeout: float,
) -> dict[str, Any]:
    log_path = raw_dir / f"{cfg.id}.log"
    stderr_path = raw_dir / f"{cfg.id}.stderr.log"
    if log_path.exists():
        log_path.unlink()

    cmd = [
        str(server_bin),
        "-m", str(model_path),
        "-c", str(ctx_size),
        "-t", str(threads),
        "-np", "1",
        "-ngl", "0",
        "-fa", "on",
        "--jinja",
        "--reasoning", "off",
        "--no-reasoning-preserve",
        "--host", "127.0.0.1",
        "--port", str(port),
        "--log-file", str(log_path),
        *cfg.extra_args,
    ]
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = f"{server_bin.parent}:{env.get('LD_LIBRARY_PATH', '')}".rstrip(":")

    print(f"\n[{cfg.id}] starting: {' '.join(cmd)}", flush=True)
    t_start = time.monotonic()
    stderr_fh = stderr_path.open("w", encoding="utf-8", errors="replace")
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=stderr_fh, env=env)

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
            tail = "\n".join(err_txt.strip().splitlines()[-15:])
            print(f"[{cfg.id}] FAILED to load (rc={rc}, {load_s}s): {tail}", flush=True)
            return {
                "id": cfg.id,
                "spec_type": cfg.spec_type or "none",
                "extra_args": list(cfg.extra_args),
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
                "model": model_path.name,
                "messages": p["messages"],
                "temperature": 0,
                "max_tokens": p["max_tokens"],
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
                json.dumps(resp, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            choice = (resp.get("choices") or [{}])[0]
            content = ((choice.get("message") or {}).get("content")) or ""
            timings = resp.get("timings") or {}
            draft_n = timings.get("draft_n")
            draft_acc = timings.get("draft_n_accepted")
            acc_rate = (
                round(100.0 * draft_acc / draft_n, 2)
                if isinstance(draft_n, (int, float)) and draft_n > 0 and isinstance(draft_acc, (int, float))
                else None
            )
            valid_json = is_valid_json_obj(content) if p.get("is_json") else None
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
                "valid_json": valid_json,
            }
            prompt_results[p["id"]] = pr
            print(
                f"[{cfg.id}] {p['id']}: decode={pr['decode_tps']} t/s, pp={pr['prompt_tps']} t/s, "
                f"n={pr['predicted_n']}, draft_acc={draft_acc}/{draft_n} ({acc_rate}%), "
                f"valid_json={valid_json}, wall={wall_s}s",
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
        mean_lens = parse_log_mean_lens(log_text)
        # Map mean lens values onto prompts in order when counts align
        if cfg.spec_type is not None and len(mean_lens) == len(prompt_results):
            for pr, ml in zip(prompt_results.values(), mean_lens):
                pr["mean_len"] = ml

        if failed_err:
            return {
                "id": cfg.id,
                "spec_type": cfg.spec_type or "none",
                "extra_args": list(cfg.extra_args),
                "status": "failed",
                "error": failed_err,
                "log_tail": "\n".join(log_text.strip().splitlines()[-15:]),
                "load_s": load_s,
                "peak_rss_mib": round(peak_rss_mib, 1),
                "prompts": prompt_results,
            }

        decode_vals = [v["decode_tps"] for v in prompt_results.values() if v.get("decode_tps")]
        pp_vals = [v["prompt_tps"] for v in prompt_results.values() if v.get("prompt_tps")]
        total_draft_n = sum(v["draft_n"] for v in prompt_results.values() if isinstance(v.get("draft_n"), (int, float)))
        total_draft_acc = sum(v["draft_n_accepted"] for v in prompt_results.values() if isinstance(v.get("draft_n_accepted"), (int, float)))
        return {
            "id": cfg.id,
            "spec_type": cfg.spec_type or "none",
            "extra_args": list(cfg.extra_args),
            "status": "ok",
            "load_s": load_s,
            "peak_rss_mib": round(peak_rss_mib, 1),
            "avg_decode_tps": round(sum(decode_vals) / len(decode_vals), 2) if decode_vals else None,
            "avg_prompt_tps": round(sum(pp_vals) / len(pp_vals), 2) if pp_vals else None,
            "total_draft_n": total_draft_n if total_draft_n else None,
            "total_draft_n_accepted": total_draft_acc if total_draft_n else None,
            "overall_accept_pct": round(100.0 * total_draft_acc / total_draft_n, 2) if total_draft_n else None,
            "prompts": prompt_results,
        }
    finally:
        stop_poll.set()
        terminate_proc(proc)
        if not stderr_fh.closed:
            stderr_fh.close()


def write_summary(results: list[dict[str, Any]], out_dir: Path, meta: dict[str, Any]) -> None:
    by_id = {r["id"]: r for r in results}
    base = by_id.get("base_cpu")
    base_tps = base.get("avg_decode_tps") if base and base.get("status") == "ok" else None

    for r in results:
        if r.get("status") != "ok":
            continue
        tps = r.get("avg_decode_tps")
        r["speedup_vs_base"] = round(tps / base_tps, 2) if tps and base_tps else None
        if base and base.get("status") == "ok":
            matches: dict[str, bool] = {}
            for pid, pdata in r.get("prompts", {}).items():
                bdata = base.get("prompts", {}).get(pid)
                if bdata is not None:
                    matches[pid] = pdata.get("content", "").strip() == bdata.get("content", "").strip()
                    btps = bdata.get("decode_tps")
                    ptps = pdata.get("decode_tps")
                    pdata["speedup_vs_base"] = round(ptps / btps, 2) if ptps and btps else None
            r["exact_match_base"] = matches

    (out_dir / "ngram_summary.json").write_text(
        json.dumps({"meta": meta, "results": results}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    lines = [
        "# LFM3-1.7B N-Gram Speculative Decoding Results (Arduino UNO Q)",
        "",
        f"- Target: `{meta['target_file']}` | `ctx={meta['ctx_size']}` | `threads={meta['threads']}` | `temp=0` (greedy) | `reasoning=off`",
        f"- Prompts: {', '.join(meta['prompt_ids'])} (`sub_1`/`sub_2` from `LiquidAI/structured-extraction` `test_unseen`)",
        "",
        "| Config | Spec Type | Status | Avg Decode t/s | vs `base_cpu` | Prompt t/s | Draft Acc | Peak RSS (MiB) | Exact Match |",
        "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |",
    ]
    for r in results:
        if r["status"] == "ok":
            tps = f"{r['avg_decode_tps']:.2f}" if r.get("avg_decode_tps") is not None else "-"
            sp = f"{r['speedup_vs_base']:.2f}x" if r.get("speedup_vs_base") is not None else "-"
            pp = f"{r['avg_prompt_tps']:.2f}" if r.get("avg_prompt_tps") is not None else "-"
            acc = (
                f"{r['total_draft_n_accepted']}/{r['total_draft_n']} ({r['overall_accept_pct']:.1f}%)"
                if r.get("total_draft_n")
                else "-"
            )
            rss = f"{r['peak_rss_mib']:.0f}" if r.get("peak_rss_mib") is not None else "-"
            em = r.get("exact_match_base") or {}
            em_str = ", ".join(f"{k}:{'Y' if v else 'N'}" for k, v in em.items()) if em else "-"
        else:
            tps = sp = pp = acc = "-"
            rss = f"{r['peak_rss_mib']:.0f}" if r.get("peak_rss_mib") else "-"
            em_str = r.get("error", "-")[:60]
        lines.append(
            f"| `{r['id']}` | `{r['spec_type']}` | {r['status']} | {tps} | {sp} | {pp} | {acc} | {rss} | {em_str} |"
        )

    lines.extend(["", "## Per-Prompt Breakdown", ""])
    lines.append("| Config | Prompt | Decode t/s | vs `base_cpu` | Prompt t/s | Tokens | Draft Acc | Mean Len | Valid JSON | Wall (s) |")
    lines.append("| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- | ---: |")
    for r in results:
        if r["status"] != "ok":
            continue
        for pid, pr in r.get("prompts", {}).items():
            sp = f"{pr['speedup_vs_base']:.2f}x" if pr.get("speedup_vs_base") is not None else "-"
            acc = (
                f"{pr['draft_n_accepted']}/{pr['draft_n']} ({pr['draft_accept_pct']:.1f}%)"
                if pr.get("draft_n")
                else "-"
            )
            ml = f"{pr['mean_len']:.2f}" if pr.get("mean_len") is not None else "-"
            vj = "-" if pr.get("valid_json") is None else ("Y" if pr["valid_json"] else "N")
            lines.append(
                f"| `{r['id']}` | `{pid}` | {pr.get('decode_tps','-')} | {sp} | {pr.get('prompt_tps','-')} | "
                f"{pr.get('predicted_n','-')} | {acc} | {ml} | {vj} | {pr.get('wall_s','-')} |"
            )

    (out_dir / "ngram_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path.home() / "github" / "lfm3-bench")
    parser.add_argument("--prompts", type=Path, default=None)
    parser.add_argument("--target", default="LFM3-1.7B-QAD-Q4_0.gguf")
    parser.add_argument("--ctx-size", type=int, default=2048)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--port", type=int, default=18080)
    parser.add_argument("--load-timeout", type=float, default=90.0)
    parser.add_argument("--req-timeout", type=float, default=240.0)
    args = parser.parse_args()

    server_bin = args.root / "bin" / "llama-b13638-cpu" / "llama-server"
    model_path = args.root / "models" / args.target
    prompts_path = args.prompts or (args.root / "ngram_prompts.json")
    results_dir = args.root / "results"
    raw_dir = results_dir / "ngram_raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    prompts = json.loads(prompts_path.read_text(encoding="utf-8"))
    meta = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "target_file": args.target,
        "server_bin": str(server_bin),
        "ctx_size": args.ctx_size,
        "threads": args.threads,
        "prompt_ids": [p["id"] for p in prompts],
    }

    results: list[dict[str, Any]] = []
    for cfg in CONFIGS:
        rec = run_config(
            cfg=cfg,
            server_bin=server_bin,
            model_path=model_path,
            raw_dir=raw_dir,
            prompts=prompts,
            port=args.port,
            ctx_size=args.ctx_size,
            threads=args.threads,
            load_timeout=args.load_timeout,
            req_timeout=args.req_timeout,
        )
        results.append(rec)
        write_summary(results, results_dir, meta)

    print(f"\n[done] Wrote {results_dir / 'ngram_summary.json'} and {results_dir / 'ngram_summary.md'}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
