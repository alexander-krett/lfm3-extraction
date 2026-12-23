#!/usr/bin/env python3
"""Deterministic, leak-free validation and imatrix calibration split builder.

Validation (200 examples) and calibration (default 300 examples) are sampled
exclusively from the `train` split of LiquidAI/structured-extraction, keeping
`test` (500) and `test_unseen` (300) strictly isolated for final evaluation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from extraction_eval import DATASET_ID, DATASET_REVISION


def _example_id(row: dict[str, Any], index: int) -> str:
    """Return stable example identifier for deduplication and split persistence."""
    for key in ("id", "example_id", "uuid"):
        if key in row and row[key] is not None:
            return str(row[key])
    payload = json.dumps(
        {
            "doc_type": row.get("doc_type", ""),
            "language": row.get("language", ""),
            "document": row.get("document", ""),
            "schema": row.get("schema", ""),
        },
        ensure_ascii=False,
        sort_keys=True,
    ).encode("utf-8")
    digest = hashlib.sha256(payload).hexdigest()[:16]
    return f"{index:05d}_{digest}"


def _allocate_quotas(counts: dict[str, int], target: int) -> dict[str, int]:
    """Allocate integer quotas proportionally with largest-remainder rounding."""
    total = sum(counts.values())
    if target <= 0 or total == 0:
        return {k: 0 for k in counts}
    target = min(target, total)

    exact = {k: (counts[k] * target) / total for k in counts}
    quotas = {k: min(counts[k], int(exact[k])) for k in counts}
    remainder = target - sum(quotas.values())

    # Deterministic tie-break by largest fractional remainder, then key name.
    order = sorted(
        counts.keys(),
        key=lambda k: (-(exact[k] - quotas[k]), k),
    )
    for key in order:
        if remainder == 0:
            break
        if quotas[key] < counts[key]:
            quotas[key] += 1
            remainder -= 1
    return quotas


def stratified_sample_indices(
    records: list[dict[str, Any]],
    n: int,
    seed: int = 42,
    length_key: str | None = None,
) -> list[int]:
    """Stratify primarily by doc_type, secondarily balance by language (and optional length bin).

    Handles rare (doc_type, language) pairs deterministically without failing when
    n < number of populated (doc_type, language) combinations.
    """
    if n >= len(records):
        return list(range(len(records)))
    if n <= 0:
        return []

    rng = random.Random(seed)
    by_doc_type: dict[str, list[int]] = defaultdict(list)
    for idx, rec in enumerate(records):
        by_doc_type[str(rec.get("doc_type", "unknown"))].append(idx)

    doc_counts = {dt: len(idxs) for dt, idxs in by_doc_type.items()}
    doc_quotas = _allocate_quotas(doc_counts, n)

    # Global language targets to gently balance underrepresented languages across doc_types.
    lang_counts = Counter(str(rec.get("language", "unknown")) for rec in records)
    global_lang_used: Counter[str] = Counter()
    selected: list[int] = []

    for dt in sorted(by_doc_type.keys()):
        quota = doc_quotas[dt]
        if quota == 0:
            continue
        candidates = list(by_doc_type[dt])
        rng.shuffle(candidates)

        # Group within doc_type by language (and optionally length tercile) so we spread picks.
        by_lang: dict[str, list[int]] = defaultdict(list)
        for idx in candidates:
            by_lang[str(records[idx].get("language", "unknown"))].append(idx)

        if length_key is not None:
            for lang, lang_idxs in by_lang.items():
                lang_idxs.sort(key=lambda i: records[i][length_key])

        chosen_dt: list[int] = []
        # Round-robin across languages ordered by lowest global usage ratio first.
        while len(chosen_dt) < quota:
            avail_langs = [lang for lang, idxs in by_lang.items() if idxs]
            if not avail_langs:
                break
            avail_langs.sort(
                key=lambda l: (global_lang_used[l] / max(1, lang_counts[l]), l)
            )
            for lang in avail_langs:
                if len(chosen_dt) >= quota:
                    break
                lang_idxs = by_lang[lang]
                if not lang_idxs:
                    continue
                if length_key is not None and len(lang_idxs) >= 3:
                    # Pick spread across short/medium/long deterministically.
                    pos = (len(chosen_dt) * len(lang_idxs)) // quota
                    pick = lang_idxs.pop(min(pos, len(lang_idxs) - 1))
                else:
                    pick = lang_idxs.pop(0)
                chosen_dt.append(pick)
                global_lang_used[lang] += 1

        selected.extend(chosen_dt)

    selected.sort()
    return selected


def build_split_records(dataset_train: Any) -> list[dict[str, Any]]:
    """Extract lightweight metadata records for every train example."""
    records: list[dict[str, Any]] = []
    for idx, row in enumerate(dataset_train):
        doc_len = len(row.get("document", "")) + len(row.get("schema", "")) + len(row.get("extraction", ""))
        records.append(
            {
                "train_index": idx,
                "id": _example_id(row, idx),
                "doc_type": str(row.get("doc_type", "unknown")),
                "language": str(row.get("language", "unknown")),
                "char_len": doc_len,
            }
        )
    return records


def summarize_distribution(records: list[dict[str, Any]], indices: list[int]) -> dict[str, Any]:
    """Compute doc_type, language, and char-length distribution summary."""
    subset = [records[i] for i in indices]
    if not subset:
        return {"count": 0, "doc_types": {}, "languages": {}, "char_len": {}}
    lengths = sorted(r["char_len"] for r in subset)
    n = len(lengths)
    return {
        "count": n,
        "unique_doc_types": len({r["doc_type"] for r in subset}),
        "unique_languages": len({r["language"] for r in subset}),
        "doc_types": dict(sorted(Counter(r["doc_type"] for r in subset).items())),
        "languages": dict(sorted(Counter(r["language"] for r in subset).items())),
        "char_len": {
            "min": lengths[0],
            "p50": lengths[n // 2],
            "p95": lengths[min(n - 1, int(0.95 * n))],
            "max": lengths[-1],
        },
    }


def create_or_load_splits(
    dataset_train: Any,
    output_dir: Path,
    val_size: int = 200,
    calib_size: int = 300,
    seed: int = 42,
) -> dict[str, Any]:
    """Create deterministic train_sft / val / calibration splits and persist them."""
    output_dir.mkdir(parents=True, exist_ok=True)
    split_file = output_dir / "splits_manifest.json"
    records = build_split_records(dataset_train)

    if split_file.is_file():
        existing = json.loads(split_file.read_text(encoding="utf-8"))
        if (
            existing.get("dataset_id") == DATASET_ID
            and existing.get("dataset_revision") == DATASET_REVISION
            and existing.get("train_total") == len(records)
            and existing.get("val_size") == val_size
            and existing.get("calib_size") == calib_size
            and existing.get("seed") == seed
        ):
            return existing

    val_indices = stratified_sample_indices(records, n=val_size, seed=seed)
    val_set = set(val_indices)
    train_sft_indices = [i for i in range(len(records)) if i not in val_set]

    # Sample calibration exclusively from train_sft, balanced by doc_type, language, and length.
    train_sft_records = [records[i] for i in train_sft_indices]
    calib_rel = stratified_sample_indices(
        train_sft_records,
        n=calib_size,
        seed=seed + 1,
        length_key="char_len",
    )
    calib_indices = [train_sft_indices[i] for i in calib_rel]

    assert not (set(val_indices) & set(train_sft_indices)), "Overlap between train_sft and val!"
    assert set(calib_indices).issubset(set(train_sft_indices)), "Calibration must be subset of train_sft!"

    manifest = {
        "dataset_id": DATASET_ID,
        "dataset_revision": DATASET_REVISION,
        "seed": seed,
        "train_total": len(records),
        "val_size": len(val_indices),
        "train_sft_size": len(train_sft_indices),
        "calib_size": len(calib_indices),
        "val_indices": val_indices,
        "val_ids": [records[i]["id"] for i in val_indices],
        "train_sft_indices": train_sft_indices,
        "calib_indices": calib_indices,
        "calib_ids": [records[i]["id"] for i in calib_indices],
        "distributions": {
            "train_full": summarize_distribution(records, list(range(len(records)))),
            "train_sft": summarize_distribution(records, train_sft_indices),
            "val": summarize_distribution(records, val_indices),
            "calibration": summarize_distribution(records, calib_indices),
        },
    }
    split_file.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    (output_dir / "val_ids.json").write_text(
        json.dumps({"val_indices": val_indices, "val_ids": manifest["val_ids"]}, indent=2),
        encoding="utf-8",
    )
    (output_dir / "calib_ids.json").write_text(
        json.dumps({"calib_indices": calib_indices, "calib_ids": manifest["calib_ids"]}, indent=2),
        encoding="utf-8",
    )
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("splits"))
    parser.add_argument("--val-size", type=int, default=200)
    parser.add_argument("--calib-size", type=int, default=300)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    from datasets import load_dataset

    ds_train = load_dataset(DATASET_ID, revision=DATASET_REVISION, split="train")
    manifest = create_or_load_splits(
        ds_train,
        output_dir=args.output_dir,
        val_size=args.val_size,
        calib_size=args.calib_size,
        seed=args.seed,
    )
    for name, dist in manifest["distributions"].items():
        print(
            f"{name:<12}: n={dist['count']:>4}, doc_types={dist['unique_doc_types']:>2}, "
            f"langs={dist['unique_languages']:>2}, char_len={dist['char_len']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
