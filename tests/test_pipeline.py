#!/usr/bin/env python3
"""Unit tests for splits, extraction metrics, resumable JSONL recovery, and comparison logic."""

from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from extraction_eval import evaluate_prediction, parse_json_strict, parse_json_tolerant, strict_json_equal
from splits import create_or_load_splits
from verify_extraction import check_resume_manifest, discover_gguf_models, load_existing_predictions


def _load_compare_module():
    spec = importlib.util.spec_from_file_location("compare_results", ROOT / "07-compare-results.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestExtractionEval(unittest.TestCase):
    def test_fenced_vs_strict_json_and_case_sensitivity(self) -> None:
        schema = json.dumps(
            {
                "type": "object",
                "properties": {
                    "order_id": {"type": "string"},
                    "paid": {"type": "boolean"},
                    "amount": {"type": "number"},
                },
                "required": ["order_id", "paid", "amount"],
                "additionalProperties": False,
            }
        )
        gold = json.dumps({"order_id": "ABC-123", "paid": True, "amount": 10.0})

        # Markdown-fenced output passes legacy valid_json/exact_match, fails strict_json & strict_field_accuracy!
        fenced = '```json\n{"order_id": "abc-123", "paid": true, "amount": 10.0}\n```'
        m = evaluate_prediction(fenced, gold, schema, finish_reason="stop")
        self.assertTrue(m["valid_json"])
        self.assertFalse(m["strict_json"])
        self.assertTrue(m["schema_compliance"])
        self.assertAlmostEqual(m["field_accuracy"], 1.0)
        self.assertAlmostEqual(m["strict_field_accuracy"], 0.0)
        self.assertTrue(m["exact_match"])
        self.assertFalse(m["strict_exact_match"])

        # Raw unfenced JSON with wrong case passes strict_json and normalized exact_match, gets 2/3 strict_field_accuracy.
        raw_case = '{"order_id": "abc-123", "paid": true, "amount": 10.0}'
        m_case = evaluate_prediction(raw_case, gold, schema, finish_reason="stop")
        self.assertTrue(m_case["strict_json"])
        self.assertAlmostEqual(m_case["strict_field_accuracy"], 2 / 3)
        self.assertFalse(m_case["strict_exact_match"])

        # Raw exact JSON passes both normalized and strict.
        raw_exact = '{"order_id": "ABC-123", "paid": true, "amount": 10.0}'
        m2 = evaluate_prediction(raw_exact, gold, schema, finish_reason="stop")
        self.assertTrue(m2["strict_json"])
        self.assertTrue(m2["strict_exact_match"])

    def test_bool_vs_int_distinction(self) -> None:
        self.assertFalse(strict_json_equal({"a": True}, {"a": 1}))
        self.assertTrue(strict_json_equal({"a": 10}, {"a": 10.0}))


class TestSplits(unittest.TestCase):
    def test_stratification_with_rare_combos_and_isolation(self) -> None:
        # 30 doc_types x 16 languages synthetic train set of 600 rows (some rare pairs)
        rows = []
        for i in range(600):
            dt = f"doc_{i % 30}"
            lang = f"lang_{(i * 7 + (i // 30)) % 16}"
            rows.append(
                {
                    "doc_type": dt,
                    "language": lang,
                    "document": f"Document text {i} " * (1 + (i % 5)),
                    "schema": '{"type":"object","properties":{"x":{"type":"string"}}}',
                    "extraction": json.dumps({"x": str(i)}),
                }
            )

        with tempfile.TemporaryDirectory() as tmp:
            manifest = create_or_load_splits(rows, Path(tmp), val_size=50, calib_size=60, seed=42)
            val_idx = set(manifest["val_indices"])
            train_sft_idx = set(manifest["train_sft_indices"])
            calib_idx = set(manifest["calib_indices"])

            self.assertEqual(len(val_idx), 50)
            self.assertEqual(len(train_sft_idx), 550)
            self.assertEqual(len(calib_idx), 60)
            self.assertEqual(len(val_idx & train_sft_idx), 0)
            self.assertTrue(calib_idx.issubset(train_sft_idx))
            # All 30 doc types should appear in val_size=50
            self.assertEqual(manifest["distributions"]["val"]["unique_doc_types"], 30)


class TestResumeAndDiscovery(unittest.TestCase):
    def test_truncated_jsonl_recovery_and_dedup(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "pred.jsonl"
            line1 = json.dumps({"id": "001", "exact_match": True}) + "\n"
            line2 = json.dumps({"id": "001", "exact_match": True}) + "\n"  # duplicate
            line3 = '{"id": "002", "exact_ma'  # truncated trailing line
            p.write_text(line1 + line2 + line3, encoding="utf-8")

            recs, repaired = load_existing_predictions(p)
            self.assertEqual(repaired, 1)
            self.assertEqual(list(recs.keys()), ["001"])
            # Truncated tail removed cleanly so subsequent append produces valid JSONL
            self.assertEqual(p.read_text(encoding="utf-8"), line1 + line2)

    def test_manifest_mismatch_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d / "manifest.json").write_text(
                json.dumps({"dataset_id": "a", "dataset_revision": "r1", "ctx_size": 4096, "max_tokens": 1024, "cache_prompt": True}),
                encoding="utf-8",
            )
            with self.assertRaises(RuntimeError):
                check_resume_manifest(
                    d,
                    {"dataset_id": "a", "dataset_revision": "r2", "ctx_size": 4096, "max_tokens": 1024, "cache_prompt": True},
                    force=False,
                )

    def test_unique_gguf_discovery(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            g = Path(tmp)
            for rel in [
                "f16/LFM3-1.7B-extraction-F16.gguf",
                "std/Q8_0/LFM3-1.7B-extraction-Q8_0.gguf",
                "std/Q4_K_M/LFM3-1.7B-extraction-Q4_K_M-std.gguf",
                "imatrix/Q4_K_M/LFM3-1.7B-extraction-Q4_K_M-imatrix.gguf",
                "imatrix/IQ3_M/LFM3-1.7B-extraction-IQ3_M-imatrix.gguf",
            ]:
                fp = g / rel
                fp.parent.mkdir(parents=True, exist_ok=True)
                fp.write_bytes(b"GGUF")

            discovered = discover_gguf_models(g, config_filter=None, constrained_set={"Q4_K_M-imatrix"})
            ids = [d[0] for d in discovered]
            self.assertEqual(
                sorted(ids),
                sorted(["F16", "Q8_0", "Q4_K_M-std", "Q4_K_M-imatrix", "Q4_K_M-imatrix+schema", "IQ3_M-imatrix"]),
            )


class TestStatisticalComparison(unittest.TestCase):
    def test_bootstrap_and_mcnemar(self) -> None:
        cmp_mod = _load_compare_module()
        a = {
            "test": {f"t{i}": {"field_accuracy": 0.9, "exact_match": i < 8} for i in range(10)},
            "test_unseen": {f"u{i}": {"field_accuracy": 0.8, "exact_match": i < 6} for i in range(10)},
        }
        b = {
            "test": {f"t{i}": {"field_accuracy": 1.0, "exact_match": True} for i in range(10)},
            "test_unseen": {f"u{i}": {"field_accuracy": 0.9, "exact_match": i < 8} for i in range(10)},
        }
        boot = cmp_mod.paired_bootstrap_diff(a, b, "field_accuracy", n_resamples=500, seed=42)
        mcn = cmp_mod.mcnemar_exact(a, b, "exact_match")
        self.assertIsNotNone(boot)
        self.assertIsNotNone(mcn)
        self.assertAlmostEqual(boot["delta"], 10.0, places=4)
        self.assertGreater(boot["ci_low"], 0.0)
        self.assertAlmostEqual(mcn["delta_pp"], 20.0, places=4)




class TestReport(unittest.TestCase):
    def test_report(self):
        from unittest.mock import patch
        from contextlib import redirect_stdout
        from io import StringIO
        from extraction_eval import DATASET_REVISION
        module = _load_compare_module()
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            args = ['compare', '--bootstrap-n', '10', '--output-dir', str(root)]
            ids = {sp: [f'{sp}-{i}' for i in range(n)] for sp, n in [('test',500), ('test_unseen',300)]}
            with self.assertRaises(ValueError):
                module.require_coverage({}, module.V1, ids)
            for label, configs in [('v1', module.V1), ('v2', module.V2), ('v2-hf', {'v2-HF-BF16'})]:
                base = root / label
                args.extend([f'--{label}-dir', str(base)])
                (base/'predictions').mkdir(parents=True)
                (base/'manifest_gguf.json').write_text(json.dumps(dict(
                    stream_decoder_version=2, dataset_revision=DATASET_REVISION)))
                summary = []
                with (base/'predictions/all.jsonl').open('w') as f:
                    for cfg in configs:
                        for sp, keys in ids.items():
                            summary.append(dict(config_id=cfg, split=sp, model_size_gb=1))
                            for key in keys:
                                row = dict(config_id=cfg, split=sp, id=key, infra_error=False,
                                           field_accuracy=.9, strict_field_accuracy=.8, exact_match=True,
                                           strict_exact_match=True, latency_ms=2, valid_json=True,
                                           schema_compliance=True)
                                print(json.dumps(row), file=f)
                (base/'summary.json').write_text(json.dumps(summary))
            with patch.object(sys, 'argv', args), redirect_stdout(StringIO()), patch(
                'datasets.load_dataset', side_effect=lambda *a, **kw: {'id':ids[kw['split']]}
            ):
                module.main()
            self.assertTrue(json.loads((root/'release_gates.json').read_text())['model_passed'])
            self.assertEqual(len((root/'pareto.csv').read_text().splitlines()), 17)


if __name__ == "__main__":
    unittest.main()
