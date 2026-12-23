#!/usr/bin/env python3
"""Shared prompt formatting, JSON parsing, and extraction scoring helpers."""

from __future__ import annotations

import json
import math
from typing import Any

from jsonschema import ValidationError, validate

DATASET_ID = "LiquidAI/structured-extraction"
DATASET_REVISION = "8e75ddc465f0785ff1030eb2e0aecfce695e3130"
BASE_MODEL_ID = "LiquidAI/LFM3-1.7B"
BASE_MODEL_REVISION = "f382538cba9c99c6706a608e91c567c7b530b751"
V1_MERGED_ID = "akrett/LFM3-1.7B-extraction"
V1_MERGED_REVISION = "a26500406a4eaabc2e0f373a1e55fc83a42708a4"
V1_GGUF_ID = "akrett/LFM3-1.7B-extraction-GGUF"
V1_GGUF_REVISION = "ac0e1af355fe0a3ebb3b0643fd5fab18f2240f11"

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


def build_messages(example: dict[str, Any]) -> list[dict[str, str]]:
    """Build system + user chat messages matching the SFT training format."""
    return [
        {"role": "system", "content": SYSTEM_PROMPT.format(schema=example["schema"])},
        {"role": "user", "content": example["document"]},
    ]


def canonical_extraction_json(example: dict[str, Any]) -> str:
    """Serialize gold extraction into compact single-line JSON."""
    return json.dumps(json.loads(example["extraction"]), ensure_ascii=False)


def parse_json_tolerant(text: str) -> dict[str, Any] | None:
    """Parse a JSON object, tolerating optional Markdown code fences (legacy metric)."""
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = stripped.split("\n", 1)[-1].rsplit("```", 1)[0].strip()
    try:
        value = json.loads(stripped)
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, dict) else None


def parse_json_strict(text: str) -> dict[str, Any] | None:
    """Parse a raw JSON object with no Markdown fences or surrounding prose."""
    stripped = text.strip()
    if not (stripped.startswith("{") and stripped.endswith("}")):
        return None
    try:
        value = json.loads(stripped)
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, dict) else None


def flatten(value: Any, path: str = "") -> dict[str, Any]:
    """Flatten nested JSON leaves into {path: value}, keeping empty lists as [] leaves."""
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


def same_normalized(a: Any, b: Any) -> bool:
    """Legacy normalized equality: collapsed whitespace + case-insensitive strings."""
    if isinstance(a, bool) or isinstance(b, bool):
        return a is b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return math.isfinite(a) and math.isfinite(b) and abs(a - b) < 1e-6
    if isinstance(a, str) and isinstance(b, str):
        return " ".join(a.split()).casefold() == " ".join(b.split()).casefold()
    return a == b


def same_strict(a: Any, b: Any) -> bool:
    """Strict equality: exact string match and distinct bool vs int/float types."""
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a is b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return math.isfinite(a) and math.isfinite(b) and abs(a - b) < 1e-6
    if isinstance(a, str) and isinstance(b, str):
        return a == b
    return type(a) is type(b) and a == b


def _field_accuracy(prediction: dict[str, Any], gold: dict[str, Any], comparator: Any) -> float:
    gold_fields, predicted_fields = flatten(gold), flatten(prediction)
    paths = set(gold_fields) | set(predicted_fields)
    if not paths:
        return 1.0
    matches = sum(
        p in gold_fields and p in predicted_fields and comparator(gold_fields[p], predicted_fields[p])
        for p in paths
    )
    return matches / len(paths)


def score_normalized(prediction: dict[str, Any], gold: dict[str, Any]) -> float:
    """Legacy normalized field accuracy matching copy_of_lfm3_sft_with_trl-2.py."""
    return _field_accuracy(prediction, gold, same_normalized)


def score_strict(prediction: dict[str, Any], gold: dict[str, Any]) -> float:
    """Case-sensitive, type-strict field accuracy."""
    return _field_accuracy(prediction, gold, same_strict)


def strict_json_equal(a: Any, b: Any) -> bool:
    """Recursive type-aware JSON equality."""
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(strict_json_equal(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(strict_json_equal(x, y) for x, y in zip(a, b))
    return same_strict(a, b)


def check_schema_compliance(prediction: dict[str, Any], schema_str: str) -> bool:
    """Return True if parsed JSON object validates against the example JSON schema."""
    try:
        schema_obj = json.loads(schema_str)
        validate(instance=prediction, schema=schema_obj)
        return True
    except (json.JSONDecodeError, ValidationError, TypeError):
        return False


def evaluate_prediction(
    raw_text: str,
    gold_str: str,
    schema_str: str,
    finish_reason: str | None = None,
    infra_error: bool = False,
) -> dict[str, Any]:
    """Compute both legacy normalized and strict extraction metrics for one prediction."""
    gold = json.loads(gold_str)
    parsed_tolerant = None if infra_error else parse_json_tolerant(raw_text)
    parsed_strict = None if infra_error else parse_json_strict(raw_text)

    valid_json = parsed_tolerant is not None
    strict_json = parsed_strict is not None
    truncated = finish_reason == "length"

    if parsed_tolerant is not None:
        field_acc = score_normalized(parsed_tolerant, gold)
        exact_norm = field_acc == 1.0
        schema_ok = check_schema_compliance(parsed_tolerant, schema_str)
    else:
        field_acc = 0.0
        exact_norm = False
        schema_ok = False

    if parsed_strict is not None:
        strict_acc = score_strict(parsed_strict, gold)
        strict_exact = strict_json_equal(parsed_strict, gold)
    else:
        strict_acc = 0.0
        strict_exact = False

    return {
        "valid_json": valid_json,
        "strict_json": strict_json,
        "schema_compliance": schema_ok,
        "field_accuracy": field_acc,
        "strict_field_accuracy": strict_acc,
        "exact_match": exact_norm,
        "strict_exact_match": strict_exact,
        "truncated": truncated,
        "infra_error": infra_error,
        "parsed_tolerant": parsed_tolerant,
    }
