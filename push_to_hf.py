#!/usr/bin/env python3
"""Publish clean merged SafeTensors and recommended GGUF extraction models to Hugging Face."""

from __future__ import annotations

import argparse
from pathlib import Path

from huggingface_hub import HfApi

DEFAULT_MERGED_REPO = "akrett/LFM3-1.7B-extraction"
DEFAULT_GGUF_REPO = "akrett/LFM3-1.7B-extraction-GGUF"

# Only recommended deployment variants are published by default (skip -std experimental controls).
DEFAULT_DEPLOY_PATTERNS = [
    "f16/LFM3-1.7B-extraction-F16.gguf",
    "std/Q8_0/LFM3-1.7B-extraction-Q8_0.gguf",
    "imatrix/Q6_K/LFM3-1.7B-extraction-Q6_K-imatrix.gguf",
    "imatrix/Q5_K_M/LFM3-1.7B-extraction-Q5_K_M-imatrix.gguf",
    "imatrix/Q4_K_M/LFM3-1.7B-extraction-Q4_K_M-imatrix.gguf",
    "imatrix/IQ4_XS/LFM3-1.7B-extraction-IQ4_XS-imatrix.gguf",
    "imatrix/Q3_K_M/LFM3-1.7B-extraction-Q3_K_M-imatrix.gguf",
    "imatrix/IQ3_M/LFM3-1.7B-extraction-IQ3_M-imatrix.gguf",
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


def resolve_gguf_files(gguf_dir: Path, quants: list[str] | None, include_std: bool) -> list[Path]:
    """Select GGUF files to publish without uploading experimental -std controls unless asked."""
    all_ggufs = sorted(gguf_dir.rglob("*.gguf"))
    if quants:
        want = set(quants)
        selected = [p for p in all_ggufs if any(q in p.name for q in want)]
    else:
        selected = [gguf_dir / rel for rel in DEFAULT_DEPLOY_PATTERNS if (gguf_dir / rel).is_file()]
        if not selected:
            # Fallback to all non-std GGUFs
            selected = [p for p in all_ggufs if include_std or "-std.gguf" not in p.name]

    names = [p.name for p in selected]
    if len(names) != len(set(names)):
        raise ValueError(f"Duplicate GGUF filenames detected in upload set: {names}")
    return selected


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
    if not (merged_dir / "config.json").is_file():
        raise FileNotFoundError(f"Refusing to upload {merged_dir}: missing config.json (pass the clean merged/ dir)")
    if not card_path.is_file():
        raise FileNotFoundError(f"Model card not found: {card_path}")

    ensure_repo(api, repo_id, private=private, dry_run=dry_run)
    if dry_run:
        files = sorted(p.name for p in merged_dir.iterdir() if p.is_file() and p.suffix != ".sha256")
        print(f"[dry-run] upload_folder({merged_dir} -> {repo_id}): {files}")
        print(f"[dry-run] upload_file({card_path} -> {repo_id}/README.md)")
        tag_repo(api, repo_id, tag=tag, dry_run=True)
        return

    print(f"Uploading {merged_dir} -> {repo_id}...")
    api.upload_folder(
        repo_id=repo_id,
        repo_type="model",
        folder_path=str(merged_dir),
        ignore_patterns=["*.sha256"],
        commit_message=f"Upload merged BF16/FP16 weights ({tag or 'main'})",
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
    if not gguf_files:
        raise FileNotFoundError("No GGUF files selected for upload.")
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
    parser.add_argument("--gguf-dir", type=Path, default=Path("gguf"))
    parser.add_argument("--quants", type=str, default="", help="Comma-separated filename substrings to upload")
    parser.add_argument("--include-std", action="store_true", help="Also allow -std control GGUFs")
    parser.add_argument("--merged-card", type=Path, default=Path("hf_cards/README_merged.md"))
    parser.add_argument("--gguf-card", type=Path, default=Path("hf_cards/README_gguf.md"))
    parser.add_argument("--tag", default="v2.0", help="Release tag to create (pass '' to skip)")
    parser.add_argument("--private", action="store_true", help="Create private repositories")
    parser.add_argument("--dry-run", action="store_true", help="Print actions without uploading")
    args = parser.parse_args()

    if args.only in ("all", "gguf"):
        quants = [q.strip() for q in args.quants.split(",") if q.strip()] or None
        gguf_files = resolve_gguf_files(args.gguf_dir, quants=quants, include_std=args.include_std)
        if not gguf_files:
            raise FileNotFoundError("No GGUF files selected")
    api = HfApi()
    user = api.whoami()["name"] if not args.dry_run else "akrett (dry-run)"
    print(f"Authenticated Hugging Face user: {user}")
    tag = args.tag.strip() or None

    if args.only in ("all", "merged"):
        push_merged(
            api=api,
            repo_id=args.merged_repo,
            merged_dir=args.merged_dir,
            card_path=args.merged_card,
            tag=tag,
            private=args.private,
            dry_run=args.dry_run,
        )

    if args.only in ("all", "gguf"):
        push_gguf(
            api=api,
            repo_id=args.gguf_repo,
            gguf_files=gguf_files,
            card_path=args.gguf_card,
            tag=tag,
            private=args.private,
            dry_run=args.dry_run,
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
