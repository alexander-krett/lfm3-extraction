"""Durable benchmark artifacts and coverage checks."""
import hashlib
import json
from pathlib import Path


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def atomic_text(path, text):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(text, encoding='utf-8')
    tmp.replace(path)


def save_json(path, data):
    atomic_text(path, json.dumps(data, ensure_ascii=False, indent=2) + '\n')


def save_records(path, rows):
    atomic_text(path, ''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in rows))


def validate_records(rows, ids, config, split):
    actual = {str(r['id']) for r in rows}
    if len(rows) != len(actual) or actual != set(ids) or not rows:
        raise ValueError(f'{config}/{split}: incomplete, duplicate or unexpected IDs')
    for r in rows:
        if r['config_id'] != config or r['split'] != split or r['infra_error']:
            raise ValueError(f"{config}/{split}: invalid record {r['id']}")
