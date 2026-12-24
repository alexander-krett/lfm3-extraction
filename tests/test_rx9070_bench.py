"""Unit tests for RX 9070 DFlash2/DSpark and 350M evaluation scripts."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from bench_rx9070 import bench_spec_rx9070 as spec
from bench_rx9070 import eval_350m as m350
from extraction_eval import SYSTEM_PROMPT


class TestSpecBench(unittest.TestCase):
    def test_matrix_shape(self) -> None:
        matrix = spec.build_raw_matrix()
        self.assertEqual(len(matrix), 15)  # 3 targets x 5 drafters
        ids = {c.id for c in matrix}
        self.assertEqual(len(ids), 15)
        self.assertIn("v1_q4__dflash2_q4", ids)
        self.assertIn("base_q4__dspark_q8", ids)

    def test_parse_log_spec_stats(self) -> None:
        sample = (
            "slot update: draft acceptance = 78.50% (11 / 14)\n"
            "mean accepted length = 6.2\n"
            "n_drafted = 10, n_accept = 8\n"
            "n_drafted = 20, n_accept = 16\n"
        )
        stats = spec.parse_log_spec_stats(sample)
        self.assertEqual(stats["log_draft_accepted"], 11)
        self.assertEqual(stats["log_draft_total"], 14)
        self.assertAlmostEqual(stats["log_mean_accepted"], 6.2)
        self.assertEqual(stats["log_n_drafted"], 30)
        self.assertEqual(stats["log_n_accepted"], 24)

    def test_compute_summary_and_parity(self) -> None:
        cfg = spec.build_raw_matrix()[1]  # v1_q4__dflash2_q4
        rows = [
            {
                "id": "a",
                "raw_text": '{"x": 1}',
                "infra_error": False,
                "valid_json": True,
                "strict_json": True,
                "schema_compliance": True,
                "field_accuracy": 1.0,
                "strict_field_accuracy": 1.0,
                "exact_match": True,
                "strict_exact_match": True,
                "truncated": False,
                "ttft_ms": 20.0,
                "latency_ms": 100.0,
                "pp_tok_per_sec": 1000.0,
                "tg_tok_per_sec": 400.0,
                "draft_n": 20,
                "draft_n_accepted": 15,
            },
            {
                "id": "b",
                "raw_text": '{"x": 2}',
                "infra_error": False,
                "valid_json": True,
                "strict_json": True,
                "schema_compliance": True,
                "field_accuracy": 1.0,
                "strict_field_accuracy": 1.0,
                "exact_match": True,
                "strict_exact_match": True,
                "truncated": False,
                "ttft_ms": 30.0,
                "latency_ms": 200.0,
                "pp_tok_per_sec": 1200.0,
                "tg_tok_per_sec": 500.0,
                "draft_n": 10,
                "draft_n_accepted": 9,
            },
        ]
        base = {
            "a": {"id": "a", "raw_text": '{"x": 1}', "infra_error": False},
            "b": {"id": "b", "raw_text": '{"x": 3}', "infra_error": False},
        }
        s = spec.compute_summary(cfg, rows, {"status": "ok", "flash_attn": "on", "peak_rss_mib": 1500.0}, base)
        self.assertAlmostEqual(s["draft_accept_rate"], 24 / 30)
        self.assertEqual(s["draft_accept_source"], "timings")
        self.assertAlmostEqual(s["greedy_text_parity_vs_none"], 0.5)
        self.assertIn("v1_q4__dflash2_q4", spec.render_markdown([s]))


class TestEval350m(unittest.TestCase):
    def test_prompt_variants(self) -> None:
        ex = {"schema": '{"type": "object"}', "document": "Hello"}
        shared = m350.build_messages_variant(ex, "shared10")
        native = m350.build_messages_variant(ex, "native_extract")
        self.assertEqual(shared[0]["content"], SYSTEM_PROMPT.format(schema=ex["schema"]))
        self.assertTrue(native[0]["content"].startswith("Return data as a JSON object"))
        self.assertEqual(shared[1]["content"], "Hello")
        self.assertEqual(native[1]["content"], "Hello")
        with self.assertRaises(ValueError):
            m350.build_messages_variant(ex, "invalid")

    def test_safe_name_and_summary_md(self) -> None:
        self.assertEqual(m350.safe_name("lfm25_350m_q4__shared10+schema"), "lfm25_350m_q4__shared10_plus_schema")
        cfg = {
            "config_id": "lfm25_350m_q4__shared10",
            "model_path": "/tmp/nonexistent.gguf",
            "prompt_variant": "shared10",
            "constrained": False,
        }
        rows = [
            {
                "infra_error": False,
                "valid_json": True,
                "strict_json": True,
                "schema_compliance": True,
                "field_accuracy": 0.9,
                "strict_field_accuracy": 0.8,
                "exact_match": False,
                "strict_exact_match": False,
                "truncated": False,
                "ttft_ms": 12.0,
                "latency_ms": 80.0,
                "pp_tok_per_sec": 2000.0,
                "tg_tok_per_sec": 350.0,
            }
        ]
        s = m350.summarize(cfg, "test_unseen", rows, {"disable_reasoning": True})
        self.assertEqual(s["n"], 1)
        self.assertAlmostEqual(s["field_accuracy"], 0.9)
        md = m350.render_markdown([s])
        self.assertIn("lfm25_350m_q4__shared10", md)
        self.assertIn("90.00% / 80.00%", md)


if __name__ == "__main__":
    unittest.main()
