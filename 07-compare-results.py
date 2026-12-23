#!/usr/bin/env python3
"""Compare v1.0 vs v2.0 evaluations with paired bootstrap, McNemar tests, and release gates."""

from __future__ import annotations

import argparse
import csv
import json
import numpy as np
from integrity import validate_records, save_json
from extraction_eval import DATASET_ID, DATASET_REVISION
from pathlib import Path
from typing import Any

from scipy.stats import binomtest


def load_predictions_dir(eval_dir: Path) -> dict[tuple[str, str], dict[str, dict[str, Any]]]:
    """Load predictions keyed by (config_id, split) -> {example_id: record}, deduplicated."""
    pred_dir = eval_dir / "predictions"
    if not pred_dir.is_dir():
        raise FileNotFoundError(f"Predictions directory not found: {pred_dir}")

    loaded: dict[tuple[str, str], dict[str, dict[str, Any]]] = {}
    duplicates = 0
    for jsonl in sorted(pred_dir.glob("*.jsonl")):
        with jsonl.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                key = (str(rec["config_id"]), str(rec["split"]))
                bucket = loaded.setdefault(key, {})
                ex_id = str(rec["id"])
                if ex_id in bucket:
                    duplicates += 1
                else:
                    bucket[ex_id] = rec
    if duplicates:
        raise ValueError(f"{duplicates} duplicate records in {eval_dir}")
    return loaded


def align_combined(
    data: dict[tuple[str, str], dict[str, dict[str, Any]]],
    config_id: str,
    splits: tuple[str, ...] = ("test", "test_unseen"),
) -> dict[str, dict[str, dict[str, Any]]]:
    """Return {split: {id: record}} for a given config_id."""
    return {sp: data.get((config_id, sp), {}) for sp in splits}


def paired_bootstrap_diff(
    a_by_split: dict[str, dict[str, dict[str, Any]]],
    b_by_split: dict[str, dict[str, dict[str, Any]]],
    metric: str,
    n_resamples: int = 10000,
    seed: int = 42,
    scale: float = 100.0,
) -> dict[str, float] | None:
    """Stratified paired bootstrap preserving split proportions for (B - A)."""
    paired_splits: list[list[tuple[float, float]]] = []
    for sp in a_by_split:
        common_ids = sorted(set(a_by_split[sp]) & set(b_by_split[sp]))
        pairs: list[tuple[float, float]] = []
        for ex_id in common_ids:
            va = a_by_split[sp][ex_id].get(metric)
            vb = b_by_split[sp][ex_id].get(metric)
            if va is not None and vb is not None:
                pairs.append((float(va), float(vb)))
        if pairs:
            paired_splits.append(pairs)

    total_n = sum(len(p) for p in paired_splits)
    if total_n == 0:
        return None

    mean_a = sum(va for sp in paired_splits for va, _ in sp) / total_n
    mean_b = sum(vb for sp in paired_splits for _, vb in sp) / total_n
    diff_point = (mean_b - mean_a) * scale

    rng = np.random.default_rng(seed)
    diffs = np.zeros(n_resamples)
    for sp in paired_splits:
        delta = np.array([b - a for a, b in sp])
        for start in range(0, n_resamples, 256):
            block = diffs[start:start + 256]
            block += rng.choice(delta, (len(block), len(delta))).sum(axis=1)
    lo, hi = np.quantile(diffs * scale / total_n, [0.025, 0.975])
    return {
        "n": total_n,
        "a": mean_a * scale,
        "b": mean_b * scale,
        "delta": diff_point,
        "ci_low": lo,
        "ci_high": hi,
    }


def mcnemar_exact(
    a_by_split: dict[str, dict[str, dict[str, Any]]],
    b_by_split: dict[str, dict[str, dict[str, Any]]],
    metric: str,
) -> dict[str, Any] | None:
    """Exact two-sided McNemar binomial test on paired binary outcomes (B vs A)."""
    b01 = 0  # A wrong, B right
    b10 = 0  # A right, B wrong
    n_total = 0
    a_true = 0
    b_true = 0
    for sp in a_by_split:
        for ex_id in sorted(set(a_by_split[sp]) & set(b_by_split[sp])):
            va = bool(a_by_split[sp][ex_id][metric])
            vb = bool(b_by_split[sp][ex_id][metric])
            n_total += 1
            a_true += int(va)
            b_true += int(vb)
            if not va and vb:
                b01 += 1
            elif va and not vb:
                b10 += 1

    if n_total == 0:
        return None
    discordant = b01 + b10
    p_val = float(binomtest(b01, discordant, 0.5).pvalue) if discordant > 0 else 1.0
    return {
        "n": n_total,
        "a_pct": 100.0 * a_true / n_total,
        "b_pct": 100.0 * b_true / n_total,
        "delta_pp": 100.0 * (b_true - a_true) / n_total,
        "b_only": b01,
        "a_only": b10,
        "p_value": p_val,
    }


def metric_mean(by_split: dict[str, dict[str, dict[str, Any]]], metric: str) -> float:
    vals = [float(r[metric]) for sp in by_split.values() for r in sp.values() if r.get(metric) is not None]
    return (sum(vals) / len(vals)) if vals else 0.0


def check_gates(
    v1_data: dict[tuple[str, str], dict[str, dict[str, Any]]],
    v2_data: dict[tuple[str, str], dict[str, dict[str, Any]]],
    v2_summaries: dict[tuple[str, str], dict[str, Any]],
) -> dict[str, Any]:
    """Evaluate formal model-level and per-quant release acceptance gates."""
    v1_f16 = align_combined(v1_data, "F16")
    v2_f16 = align_combined(v2_data, "F16")
    v1_unseen = {"test_unseen": v1_data.get(("F16", "test_unseen"), {})}
    v2_unseen = {"test_unseen": v2_data.get(("F16", "test_unseen"), {})}

    def pct(x: float) -> float:
        return 100.0 * x

    f16_fld_delta = pct(metric_mean(v2_f16, "field_accuracy") - metric_mean(v1_f16, "field_accuracy"))
    f16_unseen_delta = pct(
        metric_mean(v2_unseen, "field_accuracy") - metric_mean(v1_unseen, "field_accuracy")
    )
    f16_strict_fld_delta = pct(
        metric_mean(v2_f16, "strict_field_accuracy") - metric_mean(v1_f16, "strict_field_accuracy")
    )
    f16_strict_ex_delta = pct(
        metric_mean(v2_f16, "strict_exact_match") - metric_mean(v1_f16, "strict_exact_match")
    )

    model_gates = {
        "F16_overall_field_acc_ge_0pp": {"value": round(f16_fld_delta, 3), "pass": f16_fld_delta >= 0.0},
        "F16_unseen_field_acc_ge_-0.5pp": {
            "value": round(f16_unseen_delta, 3),
            "pass": f16_unseen_delta >= -0.5,
        },
        "F16_strict_field_acc_ge_-0.5pp": {
            "value": round(f16_strict_fld_delta, 3),
            "pass": f16_strict_fld_delta >= -0.5,
        },
        "F16_strict_exact_ge_-1.0pp": {
            "value": round(f16_strict_ex_delta, 3),
            "pass": f16_strict_ex_delta >= -1.0,
        },
    }

    quant_gates: dict[str, Any] = {}
    v2_configs = sorted({cfg for cfg, _ in v2_data.keys() if "+schema" not in cfg})
    v2_f16_fld = pct(metric_mean(v2_f16, "field_accuracy"))

    for cfg in v2_configs:
        comb = align_combined(v2_data, cfg)
        n_docs = sum(len(d) for d in comb.values())
        infra_errs = sum(int(bool(r["infra_error"])) for d in comb.values() for r in d.values())
        valid_json = pct(metric_mean(comb, "valid_json"))
        schema_ok = pct(metric_mean(comb, "schema_compliance"))
        fld_drop = pct(metric_mean(comb, "field_accuracy")) - v2_f16_fld

        checks = {
            "coverage_800": {"value": n_docs, "pass": n_docs == 800},
            "infra_errors_0": {"value": infra_errs, "pass": infra_errs == 0},
            "valid_json_ge_99": {"value": round(valid_json, 2), "pass": valid_json >= 99.0},
            "schema_compliance_ge_98": {"value": round(schema_ok, 2), "pass": schema_ok >= 98.0},
        }
        if cfg == "Q4_K_M-imatrix":
            checks["drop_vs_F16_ge_-0.5pp"] = {"value": round(fld_drop, 2), "pass": fld_drop >= -0.5}
        elif cfg == "IQ3_M-imatrix":
            checks["drop_vs_F16_ge_-2.0pp"] = {"value": round(fld_drop, 2), "pass": fld_drop >= -2.0}

        s_test = v2_summaries.get((cfg, "test"), {})
        s_unseen = v2_summaries.get((cfg, "test_unseen"), {})
        quant_gates[cfg] = {
            "all_passed": all(c["pass"] for c in checks.values()),
            "checks": checks,
            "size_gb": s_test.get("model_size_gb") or s_unseen.get("model_size_gb"),
            "avg_tg_tok_per_sec": s_unseen.get("avg_tg_tok_per_sec") or s_test.get("avg_tg_tok_per_sec"),
            "field_accuracy_pct": round(pct(metric_mean(comb, "field_accuracy")), 2),
        }

    return {"model_gates": model_gates, "quant_gates": quant_gates}


def load_summary_map(eval_dir: Path) -> dict[tuple[str, str], dict[str, Any]]:
    path = eval_dir / "summary.json"
    if not path.is_file():
        return {}
    rows = json.loads(path.read_text(encoding="utf-8"))
    return {(r["config_id"], r["split"]): r for r in rows}


V1 = {"F16", "Q8_0", "Q4_K_M", "Q4_K_M+schema", "v1-HF-BF16"}
MATCHED = ("Q2_K", "Q3_K_M", "Q4_K_M")
CONSTRAINED = ("Q4_K_M", "IQ4_XS", "Q3_K_M", "IQ3_M")
V2 = ({"F16", "Q8_0"} | {q+"-std" for q in MATCHED}
      | {q+"-imatrix" for q in (*MATCHED, "Q6_K", "Q5_K_M", "IQ4_XS", "IQ3_M")}
      | {q+"-imatrix+schema" for q in CONSTRAINED})


def require_coverage(data, configs, expected):
    for cfg in configs:
        for split, ids in expected.items():
            validate_records(list(data.get((cfg, split), {}).values()), ids, cfg, split)


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def pareto(data, summaries):
    rows = []
    for cfg in sorted(V2):
        values = align_combined(data, cfg)
        latency = np.array([r["latency_ms"] for sp in values.values() for r in sp.values()])
        rows.append(dict(config=cfg, constrained=cfg.endswith("+schema"),
                         size_gb=summaries[cfg, "test"]["model_size_gb"],
                         accuracy=metric_mean(values, "field_accuracy"),
                         median_ms=float(np.median(latency)), p95_ms=float(np.percentile(latency, 95)),
                         docs_per_min=60000 / float(latency.mean())))
    def dominates(a, b):
        if a["constrained"] != b["constrained"]:
            return False
        keys = ("size_gb", "median_ms", "accuracy")
        return (a["size_gb"] <= b["size_gb"] and a["median_ms"] <= b["median_ms"]
                and a["accuracy"] >= b["accuracy"] and any(a[k] != b[k] for k in keys))
    for row in rows:
        row["pareto"] = not any(dominates(other, row) for other in rows)
    return rows


def main():
    from datasets import load_dataset
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("v1-dir", "v2-dir", "v2-hf-dir", "output-dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--bootstrap-n", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    expected = {}
    for split, size in (("test", 500), ("test_unseen", 300)):
        ds = load_dataset(DATASET_ID, revision=DATASET_REVISION, split=split)
        expected[split] = set(ds["id"])
        if len(expected[split]) != size:
            raise ValueError("Unexpected reference IDs")
    for directory in (args.v1_dir, args.v2_dir):
        manifest = json.loads((directory / "manifest_gguf.json").read_text())
        if manifest["stream_decoder_version"] != 2 or manifest["dataset_revision"] != DATASET_REVISION:
            raise ValueError("Untrusted evaluation manifest")
    v1, v2, hf = map(load_predictions_dir, (args.v1_dir, args.v2_dir, args.v2_hf_dir))
    require_coverage(v1, V1, expected)
    require_coverage(v2, V2, expected)
    require_coverage(hf, {"v2-HF-BF16"}, expected)
    summaries = load_summary_map(args.v2_dir)
    gates = check_gates(v1, v2, summaries)
    gates["model_passed"] = (all(g["pass"] for g in gates["model_gates"].values())
                             and gates["quant_gates"]["F16"]["all_passed"])
    save_json(out / "release_gates.json", gates)
    write_csv(out / "pareto.csv", pareto(v2, summaries))

    pairs = [(v1, "v1-HF-BF16", hf, "v2-HF-BF16"), (v1, "F16", v2, "F16"),
             (v1, "Q8_0", v2, "Q8_0"), (v1, "Q4_K_M", v2, "Q4_K_M-std"),
             (v1, "Q4_K_M", v1, "Q4_K_M+schema")]
    pairs += [(v2, q+"-std", v2, q+"-imatrix") for q in MATCHED]
    pairs += [(v2, "F16", v2, q) for q in sorted(V2 - {"F16"})]
    pairs += [(v2, q+"-imatrix", v2, q+"-imatrix+schema") for q in CONSTRAINED]
    comparisons, rows = [], []
    lines = ["# Paired benchmark", "", f"Model gates passed = {gates['model_passed']}", "",
             "| Reference | Candidate | Field accuracy | Delta (pp) | 95% CI (pp) | Exact match p |",
             "|---|---|---:|---:|---:|---:|"]
    for src, ca, dest, cb in pairs:
        a, b = align_combined(src, ca), align_combined(dest, cb)
        item = dict(reference=("v1/" if src is v1 else "v2/")+ca,
                    candidate=("v1/" if dest is v1 else "v2/")+cb)
        for metric in ("field_accuracy", "strict_field_accuracy", "latency_ms"):
            if metric == "latency_ms" and dest is hf:
                continue
            item[metric] = paired_bootstrap_diff(a, b, metric, args.bootstrap_n, args.seed,
                                                  1 if metric == "latency_ms" else 100)
        for metric in ("exact_match", "strict_exact_match", "valid_json", "schema_compliance"):
            item[metric] = mcnemar_exact(a, b, metric)
        comparisons.append(item)
        field = item["field_accuracy"]
        rows.append(dict(reference=item["reference"], candidate=item["candidate"], **field,
                         exact_p=item["exact_match"]["p_value"]))
        lines.append("| {reference} | {candidate} | {b:.2f}% | {delta:+.2f} | "
                     "[{ci_low:+.2f}, {ci_high:+.2f}] | {exact_p:.4g} |".format(**rows[-1]))
    save_json(out / "comparison.json", dict(comparisons=comparisons, gates=gates))
    write_csv(out / "comparison.csv", rows)
    (out / "comparison.md").write_text("\n".join(lines)+"\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
