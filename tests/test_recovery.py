import json
import unittest
from unittest.mock import Mock
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

import requests
from integrity import validate_records
from verify_extraction import LlamaServer, OFFLINE_SMOKE_CASES, check_resume_manifest


class Streaming(unittest.TestCase):
    def stream(self, content, end=b'data: [DONE]\n\n'):
        server = Mock(max_tokens=1024, cache_prompt=True)
        event = {'choices': [{'delta': {'content': content}, 'finish_reason': 'stop'}]}
        raw = b'data: ' + json.dumps(event, ensure_ascii=False).encode() + b'\n\n' + end
        resp = requests.Response()
        resp.status_code = 200
        resp.encoding = 'ISO-8859-1'
        resp.raw = BytesIO(raw)
        resp.iter_content = lambda *a, **kw: (bytes([b]) for b in raw)
        server.session.post.return_value = resp
        return LlamaServer.extract_stream(server, OFFLINE_SMOKE_CASES[0])

    def test_utf8_fragmented(self):
        text = '宅 三宅 सौम्या Hôtel OGÓRKI España العربية 中文 한글 日本語 Türkçe Việt ไทย русский Português Deutsch italiano Nederlands English'
        self.assertEqual(self.stream(text)['raw_text'], text)
        self.assertEqual(self.stream('{')['raw_text'], '{')

    def test_incomplete(self):
        for content, end in [('x', b''), ('', b'data: [DONE]\n'), ('x', b'data: {\n')]:
            with self.assertRaises(ValueError):
                self.stream(content, end)

    def test_legacy_manifest(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp)
            (p/'manifest_gguf.json').write_text('{}')
            with self.assertRaises(RuntimeError):
                check_resume_manifest(p, {'stream_decoder_version': 2}, True, 'manifest_gguf.json')

    def test_coverage(self):
        row = dict(id='a', config_id='F16', split='test', infra_error=False)
        for rows in ([], [row, row], [dict(row, infra_error=True)]):
            with self.assertRaises(ValueError):
                validate_records(rows, {'a'}, 'F16', 'test')


class Recovery(unittest.TestCase):
    def test_only_retry_infrastructure(self):
        from unittest.mock import patch
        from verify_extraction import evaluate_split_with_server
        with TemporaryDirectory() as temp, patch("verify_extraction.get_amd_vram_mb", return_value=None):
            root = Path(temp)
            model = root / 'model.gguf'
            model.touch()
            server = Mock(model_path=model, proc=None)
            response = dict(raw_text='{', finish_reason='stop', prompt_tokens=2, completion_tokens=1,
                            ttft_ms=1, latency_ms=2, pp_tok_per_sec=3, tg_tok_per_sec=4)
            server.extract_stream.side_effect = [ValueError("broken"), response, response]
            cases = [dict(row, id=str(i)) for i, row in enumerate(OFFLINE_SMOKE_CASES[:2])]
            args = server, cases, "F16", "test", False, root, True, 0, 0, True
            self.assertEqual(evaluate_split_with_server(*args).failure_rate, .5)
            self.assertEqual(evaluate_split_with_server(*args).failure_rate, 0)
            self.assertEqual(server.extract_stream.call_count, 3)
            self.assertEqual(len((root/'predictions/F16_test.jsonl').read_bytes().splitlines()), 2)

    def test_duplicate_upload(self):
        from push_to_hf import resolve_gguf_files
        with TemporaryDirectory() as temp:
            root = Path(temp)
            for name in ('a', 'b'):
                (root/name).mkdir()
                (root/name/'Q4.gguf').touch()
            with self.assertRaises(ValueError):
                resolve_gguf_files(root, ['Q4'], True)
