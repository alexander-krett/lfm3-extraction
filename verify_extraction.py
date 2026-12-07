#!/usr/bin/env python3
"""Verify LFM3-1.7B GGUF models on structured JSON extraction.

Starts local llama-server (Apple Metal / CPU) for each GGUF checkpoint, enforces
non-reasoning mode (enable_thinking=false), and measures valid JSON rate,
field accuracy, exact match, throughput, and memory footprint.
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import requests
from tqdm import tqdm

SYSTEM_PROMPT = """Extract the information from the document into a JSON object that follows the schema below, with these rules:

1. Output exactly one JSON object with exactly the keys of the schema, in schema order, at every nesting level. No extra keys, no prose, no code fences.
2. String values are copied from the document exactly as written: same language, script, spelling and capitalization. Never translate or paraphrase. Leave out field labels ("Order no.:"), surrounding quotes and trailing punctuation. For person names, leave out honorifics and courtesy titles (Mr, Mrs, Dr, Prof, Herr, Frau, Mme, M., Sr., Sra., 様, さん, 先生, 님, г-н). Phone numbers, IDs, emails, URLs and codes are copied as written. A value printed over several lines is joined with ", ".
3. Dates are `YYYY-MM-DD` and times are `HH:MM` on a 24-hour clock, whatever the document's local format, language or calendar (a Buddhist-era year 2569 is 2026).
4. Amounts and quantities are JSON numbers: no currency symbol, no thousands separator, dot as the decimal separator (`1.234,50 €` -> `1234.5`, `¥12,800` -> `12800`).
5. A currency field holds the ISO 4217 code (EUR, USD, JPY, ...) of the amounts in the document.
6. Booleans are `true` or `false` only when the document states it; otherwise `null`.
7. Enum fields take one of the schema's allowed values, chosen by meaning even when the document is in another language.
8. If the document does not contain the information for a field, the value is `null`. Never guess, infer from outside knowledge, or compute a value that is not printed. An array with no entries is `[]`.
9. Array items follow the order they appear in the document.
10. When the document mentions several candidate values (an old and a new date, a previous balance and the amount due, a CC'd person and an attendee), use the one the field description asks for; updated values replace superseded ones.

Schema:
{schema}"""

OFFLINE_SMOKE_CASES: list[dict[str, Any]] = [
    {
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


def parse_json(text: str) -> dict[str, Any] | None:
    """Parse the JSON object in a model's answer, tolerating optional Markdown fences."""
    text = text.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[-1].rsplit("```", 1)[0].strip()
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, dict) else None


def flatten(value: Any, path: str = "") -> dict[str, Any]:
    """Flatten JSON leaves as {path: value}, matching copy_of_lfm3_sft_with_trl-2.py."""
    if isinstance(value, dict):
        return {
            k: v
            for key, child in value.items()
            for k, v in flatten(child, f"{path}.{key}" if path else key).items()
        }
    if isinstance(value, list):
        return {
            k: v
            for i, child in enumerate(value)
            for k, v in flatten(child, f"{path}[{i}]").items()
        } or {path: []}
    return {path: value}


def same(a: Any, b: Any) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return a is b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(a - b) < 1e-6
    if isinstance(a, str) and isinstance(b, str):
        return " ".join(a.split()).casefold() == " ".join(b.split()).casefold()
    return a == b


def score(prediction: dict[str, Any], gold: dict[str, Any]) -> float:
    """Field accuracy: matching leaves / union of gold and predicted leaves."""
    gold_fields, predicted_fields = flatten(gold), flatten(prediction)
    paths = set(gold_fields) | set(predicted_fields)
    if not paths:
        return 1.0
    return sum(
        p in gold_fields and p in predicted_fields and same(gold_fields[p], predicted_fields[p])
        for p in paths
    ) / len(paths)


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


@dataclass
class EvalResult:
    label: str
    model_size_gb: float
    rss_mb: float | None
    n: int
    valid_json: float
    field_accuracy: float
    exact_match: float
    avg_tok_per_sec: float


class LlamaServer:
    """Manage a local llama-server subprocess for one GGUF checkpoint."""

    def __init__(self, model_path: Path, ctx_size: int = 4096, ngl: int = 99) -> None:
        self.model_path = model_path
        self.ctx_size = ctx_size
        self.ngl = ngl
        self.port = find_free_port()
        self.base_url = f"http://127.0.0.1:{self.port}"
        self.proc: subprocess.Popen[str] | None = None
        self.log_path = Path(f"/tmp/llama-server-{self.port}.log")
        self._log_file: Any = None
        # Ignore HTTP_PROXY/HTTPS_PROXY when talking to local llama-server.
        self.session = requests.Session()
        self.session.trust_env = False

    def __enter__(self) -> "LlamaServer":
        cmd = [
            "/opt/homebrew/bin/llama-server",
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
        self._log_file = self.log_path.open("w", encoding="utf-8")
        self.proc = subprocess.Popen(
            cmd,
            stdout=self._log_file,
            stderr=subprocess.STDOUT,
            text=True,
        )
        deadline = time.time() + 120.0
        while time.time() < deadline:
            if self.proc.poll() is not None:
                self._log_file.flush()
                log_tail = self.log_path.read_text(encoding="utf-8", errors="replace")[-1500:]
                raise RuntimeError(f"llama-server exited early ({self.proc.returncode}): {log_tail}")
            try:
                r = self.session.get(f"{self.base_url}/health", timeout=1.0)
                if r.status_code == 200:
                    return self
            except requests.RequestException:
                pass
            time.sleep(0.25)
        self._log_file.flush()
        log_tail = self.log_path.read_text(encoding="utf-8", errors="replace")[-1500:]
        raise TimeoutError(f"Timed out waiting for llama-server on {self.model_path}: {log_tail}")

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

    def extract(self, example: dict[str, Any], constrained: bool = False) -> tuple[str, float]:
        payload: dict[str, Any] = {
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT.format(schema=example["schema"])},
                {"role": "user", "content": example["document"]},
            ],
            "temperature": 0.0,
            "repeat_penalty": 1.1,
            "max_tokens": 1024,
        }
        if constrained:
            schema_obj = json.loads(example["schema"])
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": "extraction",
                    "strict": True,
                    "schema": schema_obj,
                },
            }
        resp = self.session.post(f"{self.base_url}/v1/chat/completions", json=payload, timeout=180)
        resp.raise_for_status()
        data = resp.json()
        content = data["choices"][0]["message"]["content"]
        tps = float(data.get("timings", {}).get("predicted_per_second") or 0.0)
        return content, tps


def evaluate_cases(
    server: LlamaServer,
    cases: list[dict[str, Any]],
    label: str,
    constrained: bool = False,
    verbose_failures: bool = False,
) -> EvalResult:
    valid = 0
    acc_sum = 0.0
    exact = 0
    tps_list: list[float] = []

    for idx, example in enumerate(tqdm(cases, desc=label, leave=False)):
        raw, tps = server.extract(example, constrained=constrained)
        if tps > 0:
            tps_list.append(tps)
        gold = json.loads(example["extraction"])
        pred = parse_json(raw)
        if pred is None:
            if verbose_failures:
                print(f"\n[{label}] #{idx} ({example.get('doc_type')}) INVALID JSON:\n{raw[:400]}")
            continue
        valid += 1
        s = score(pred, gold)
        acc_sum += s
        if s == 1.0:
            exact += 1
        elif verbose_failures:
            print(
                f"\n[{label}] #{idx} ({example.get('doc_type')}) acc={s:.1%}\n"
                f"  GOLD: {json.dumps(gold, ensure_ascii=False)}\n"
                f"  PRED: {json.dumps(pred, ensure_ascii=False)}"
            )

    n = len(cases)
    rss_mb = get_rss_mb(server.proc.pid) if server.proc else None
    return EvalResult(
        label=label,
        model_size_gb=server.model_path.stat().st_size / 1e9,
        rss_mb=rss_mb,
        n=n,
        valid_json=valid / n,
        field_accuracy=acc_sum / n,
        exact_match=exact / n,
        avg_tok_per_sec=sum(tps_list) / len(tps_list) if tps_list else 0.0,
    )


def print_results(results: list[EvalResult], title: str) -> None:
    print(f"\n=== {title} ===")
    header = (
        f"{'Config':<30} {'Size':>7} {'RSS':>8} {'Valid JSON':>11} "
        f"{'Field Acc':>10} {'Exact':>8} {'Speed':>10}"
    )
    print(header)
    print("-" * len(header))
    for r in results:
        rss_str = f"{r.rss_mb:.0f} MB" if r.rss_mb is not None else "n/a"
        print(
            f"{r.label:<30} "
            f"{r.model_size_gb:>6.2f}G "
            f"{rss_str:>8} "
            f"{r.valid_json:>10.1%} "
            f"{r.field_accuracy:>9.1%} "
            f"{r.exact_match:>7.1%} "
            f"{r.avg_tok_per_sec:>7.1f} t/s"
        )


def resolve_gguf(gguf_dir: Path, subdir: str, filename: str) -> Path:
    nested = gguf_dir / subdir / filename
    return nested if nested.is_file() else gguf_dir / filename


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gguf-dir", type=Path, default=Path("gguf"))
    parser.add_argument("--smoke", action="store_true", help="Run 4 offline smoke cases")
    parser.add_argument("--dataset-n", type=int, default=20, help="Number of dataset examples (0 to skip)")
    parser.add_argument("--split", type=str, default="test_unseen", help="LiquidAI/structured-extraction split")
    parser.add_argument("--verbose-failures", action="store_true", help="Print non-exact predictions")
    args = parser.parse_args()

    f16_path = resolve_gguf(args.gguf_dir, "f16", "LFM3-1.7B-extraction-f16.gguf")
    q4_path = resolve_gguf(args.gguf_dir, "Q4_K_M", "LFM3-1.7B-extraction-Q4_K_M.gguf")
    q8_path = resolve_gguf(args.gguf_dir, "Q8_0", "LFM3-1.7B-extraction-Q8_0.gguf")

    configs: list[tuple[str, Path, bool]] = []
    if f16_path.is_file():
        configs.append(("F16 (raw)", f16_path, False))
    if q8_path.is_file():
        configs.append(("Q8_0 (raw)", q8_path, False))
    if q4_path.is_file():
        configs.append(("Q4_K_M (raw)", q4_path, False))
        configs.append(("Q4_K_M (json-schema)", q4_path, True))

    if not configs:
        print(f"No GGUF models found in {args.gguf_dir}", file=sys.stderr)
        return 1

    dataset_cases: list[dict[str, Any]] = []
    if args.dataset_n > 0:
        from datasets import load_dataset

        print(f"Loading LiquidAI/structured-extraction [{args.split}] (n={args.dataset_n})...")
        ds = load_dataset("LiquidAI/structured-extraction", split=args.split)
        ds = ds.shuffle(seed=42).select(range(min(args.dataset_n, len(ds))))
        dataset_cases = [dict(row) for row in ds]

    smoke_results: list[EvalResult] = []
    dataset_results: list[EvalResult] = []

    # Group runs by model path so each llama-server only boots once.
    grouped: dict[Path, list[tuple[str, bool]]] = {}
    for label, path, constrained in configs:
        grouped.setdefault(path, []).append((label, constrained))

    for path, runs in grouped.items():
        print(f"\nStarting llama-server for {path.name}...")
        with LlamaServer(path) as server:
            for label, constrained in runs:
                if args.smoke:
                    smoke_results.append(
                        evaluate_cases(
                            server,
                            OFFLINE_SMOKE_CASES,
                            label,
                            constrained=constrained,
                            verbose_failures=args.verbose_failures,
                        )
                    )
                if dataset_cases:
                    dataset_results.append(
                        evaluate_cases(
                            server,
                            dataset_cases,
                            label,
                            constrained=constrained,
                            verbose_failures=args.verbose_failures,
                        )
                    )

    if smoke_results:
        print_results(smoke_results, f"Offline Smoke Test (n={len(OFFLINE_SMOKE_CASES)})")
    if dataset_results:
        print_results(dataset_results, f"LiquidAI/structured-extraction [{args.split}] (n={len(dataset_cases)})")

    return 0


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    raise SystemExit(main())
