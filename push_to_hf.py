#!/usr/bin/env python3
"""Publish merged SafeTensors and GGUF extraction models to Hugging Face."""

from __future__ import annotations

import argparse
from pathlib import Path

from huggingface_hub import HfApi

DEFAULT_MERGED_REPO = "akrett/LFM3-1.7B-extraction"
DEFAULT_GGUF_REPO = "akrett/LFM3-1.7B-extraction-GGUF"

GGUF_FILES = [
    Path("gguf/f16/LFM3-1.7B-extraction-f16.gguf"),
    Path("gguf/Q8_0/LFM3-1.7B-extraction-Q8_0.gguf"),
    Path("gguf/Q4_K_M/LFM3-1.7B-extraction-Q4_K_M.gguf"),
]


def ensure_repo(api: HfApi, repo_id: str, private: bool, dry_run: bool) -> None:
    if dry_run:
        print(f"[dry-run] create_repo({repo_id!r}, private={private}, exist_ok=True)")
        return
    api.create_repo(repo_id=repo_id, repo_type="model", private=private, exist_ok=True)


def tag_repo(api: HfApi, repo_id: str, tag: str | None, dry_run: bool) -> None:
    if not tag:
        return
    if dry_run:
        print(f"[dry-run] create_tag({repo_id!r}, tag={tag!r})")
        return
    api.create_tag(repo_id=repo_id, tag=tag, repo_type="model", exist_ok=True)
    print(f"Tagged {repo_id} @ {tag}")


def push_merged(
    api: HfApi,
    repo_id: str,
    merged_dir: Path,
    card_path: Path,
    tag: str | None,
    private: bool,
    dry_run: bool,
) -> None:
    if not merged_dir.is_dir():
        raise FileNotFoundError(f"Merged model directory not found: {merged_dir}")
    if not card_path.is_file():
        raise FileNotFoundError(f"Model card not found: {card_path}")

    ensure_repo(api, repo_id, private=private, dry_run=dry_run)
    if dry_run:
        files = sorted(p.name for p in merged_dir.iterdir() if p.is_file())
        print(f"[dry-run] upload_folder({merged_dir} -> {repo_id}): {files}")
        print(f"[dry-run] upload_file({card_path} -> {repo_id}/README.md)")
        tag_repo(api, repo_id, tag=tag, dry_run=True)
        return

    print(f"Uploading {merged_dir} -> {repo_id}...")
    api.upload_folder(
        repo_id=repo_id,
        repo_type="model",
        folder_path=str(merged_dir),
        commit_message=f"Upload merged FP16 weights ({tag or 'main'})",
    )
    print(f"Uploading {card_path} -> {repo_id}/README.md...")
    api.upload_file(
        repo_id=repo_id,
        repo_type="model",
        path_or_fileobj=str(card_path),
        path_in_repo="README.md",
        commit_message=f"Update model card ({tag or 'main'})",
    )
    tag_repo(api, repo_id, tag=tag, dry_run=False)


def push_gguf(
    api: HfApi,
    repo_id: str,
    gguf_files: list[Path],
    card_path: Path,
    tag: str | None,
    private: bool,
    dry_run: bool,
) -> None:
    for path in gguf_files:
        if not path.is_file():
            raise FileNotFoundError(f"GGUF file not found: {path}")
    if not card_path.is_file():
        raise FileNotFoundError(f"Model card not found: {card_path}")

    ensure_repo(api, repo_id, private=private, dry_run=dry_run)
    if dry_run:
        for path in gguf_files:
            size_gb = path.stat().st_size / 1e9
            print(f"[dry-run] upload_file({path} -> {repo_id}/{path.name}, {size_gb:.2f} GB)")
        print(f"[dry-run] upload_file({card_path} -> {repo_id}/README.md)")
        tag_repo(api, repo_id, tag=tag, dry_run=True)
        return

    for path in gguf_files:
        size_gb = path.stat().st_size / 1e9
        print(f"Uploading {path} ({size_gb:.2f} GB) -> {repo_id}/{path.name}...")
        api.upload_file(
            repo_id=repo_id,
            repo_type="model",
            path_or_fileobj=str(path),
            path_in_repo=path.name,
            commit_message=f"Upload {path.name} ({tag or 'main'})",
        )
    print(f"Uploading {card_path} -> {repo_id}/README.md...")
    api.upload_file(
        repo_id=repo_id,
        repo_type="model",
        path_or_fileobj=str(card_path),
        path_in_repo="README.md",
        commit_message=f"Update GGUF model card ({tag or 'main'})",
    )
    tag_repo(api, repo_id, tag=tag, dry_run=False)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", choices=["all", "merged", "gguf"], default="all")
    parser.add_argument("--merged-repo", default=DEFAULT_MERGED_REPO)
    parser.add_argument("--gguf-repo", default=DEFAULT_GGUF_REPO)
    parser.add_argument("--merged-dir", type=Path, default=Path("LFM3-1.7B-extraction-merged"))
    parser.add_argument("--tag", default="v1.0", help="Release tag to create (pass '' to skip)")
    parser.add_argument("--private", action="store_true", help="Create private repositories")
    parser.add_argument("--dry-run", action="store_true", help="Print actions without uploading")
    args = parser.parse_args()

    api = HfApi()
    user = api.whoami()["name"] if not args.dry_run else "akrett (dry-run)"
    print(f"Authenticated Hugging Face user: {user}")
    tag = args.tag.strip() or None

    if args.only in ("all", "merged"):
        push_merged(
            api=api,
            repo_id=args.merged_repo,
            merged_dir=args.merged_dir,
            card_path=Path("hf_cards/README_merged.md"),
            tag=tag,
            private=args.private,
            dry_run=args.dry_run,
        )

    if args.only in ("all", "gguf"):
        push_gguf(
            api=api,
            repo_id=args.gguf_repo,
            gguf_files=GGUF_FILES,
            card_path=Path("hf_cards/README_gguf.md"),
            tag=tag,
            private=args.private,
            dry_run=args.dry_run,
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
