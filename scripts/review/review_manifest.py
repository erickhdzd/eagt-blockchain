"""Freeze and verify SHA-256 manifests of review inputs and caches (read-only).

Run from the project root.

Freeze once, when you trust the current files:

    python -m scripts.review.review_manifest freeze

Verify at any later time (exit code 1 if anything changed or is missing):

    python -m scripts.review.review_manifest verify

By default, the manifest covers the Elliptic++ modeling index, the three
novel-wallet masks and every structural cache found under results/ (files
named features.npz, features.csv or features_partial.csv). Extra files or
globs can be added with --include. The manifest also records, for each
cache, whether it is older than the newest source file of src/ and
scripts/, which flags caches that may predate a code change.

Nothing is modified except the manifest file itself, and an existing
manifest is never overwritten.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

from scripts.review._review_common import SPLITS, environment_versions, sha256_file

DEFAULT_INDEX = "splits/elliptic_pp_actors_temporal_v1_modeling.csv"
DEFAULT_MASK_DIR = "__review__"
CACHE_NAMES: tuple[str, ...] = ("features.npz", "features.csv", "features_partial.csv")
CODE_DIRS: tuple[str, ...] = ("src", "scripts")


def collect(
    root: Path, index: str, mask_dir: str, include: list[str]
) -> tuple[list[Path], list[Path], list[str]]:
    """Return (frozen inputs, caches, names that were expected but not found)."""
    wanted = [root / index] + [
        root / mask_dir / f"novel_wallet_{split}_ids.txt" for split in SPLITS
    ]
    missing = [path.relative_to(root).as_posix() for path in wanted if not path.is_file()]
    inputs = [path for path in wanted if path.is_file()]
    for pattern in include:
        matches = sorted(p for p in root.glob(pattern) if p.is_file())
        if not matches:
            missing.append(pattern)
        inputs += matches
    caches = sorted(
        p for name in CACHE_NAMES for p in (root / "results").rglob(name) if p.is_file()
    )
    return inputs, caches, missing


def newest_code_mtime(root: Path) -> float:
    times = [p.stat().st_mtime for d in CODE_DIRS for p in (root / d).rglob("*.py") if p.is_file()]
    return max(times, default=0.0)


def describe(path: Path) -> dict[str, object]:
    stat = path.stat()
    return {
        "bytes": stat.st_size,
        "sha256": sha256_file(path),
        "modified_utc": datetime.fromtimestamp(stat.st_mtime, UTC).isoformat(),
    }


def count_lines(path: Path) -> int:
    return sum(1 for line in path.read_text(encoding="utf-8").split() if line.strip())


def freeze(root: Path, manifest: Path, args: argparse.Namespace) -> int:
    if manifest.exists():
        print(f"{manifest} already exists; verify it or choose another --manifest")
        return 1
    inputs, caches, missing = collect(root, args.index, args.mask_dir, args.include)
    if missing:
        print("Not found (nothing frozen):\n  " + "\n  ".join(missing))
        return 1
    code_time = newest_code_mtime(root)
    mask_rows = {
        split: count_lines(root / args.mask_dir / f"novel_wallet_{split}_ids.txt")
        for split in SPLITS
    }
    cache_info = {
        p.relative_to(root).as_posix(): {
            **describe(p),
            "older_than_newest_code": p.stat().st_mtime < code_time,
        }
        for p in caches
    }
    payload = {
        "created_utc": datetime.now(UTC).isoformat(),
        "environment": environment_versions(),
        "inputs": {p.relative_to(root).as_posix(): describe(p) for p in inputs},
        "mask_rows": mask_rows,
        "caches": cache_info,
    }
    manifest.parent.mkdir(parents=True, exist_ok=True)
    with manifest.open("x", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    print(f"Frozen {len(inputs)} inputs and {len(caches)} caches in {manifest}")
    print("Mask rows: " + ", ".join(f"{k}={v}" for k, v in mask_rows.items()))
    stale = [name for name, info in cache_info.items() if info["older_than_newest_code"]]
    if stale:
        print(
            "Caches older than the newest .py in src/ or scripts/ (review before trusting):\n  "
            + "\n  ".join(stale)
        )
    return 0


def verify(root: Path, manifest: Path) -> int:
    if not manifest.is_file():
        print(f"{manifest} not found; run 'freeze' first")
        return 1
    frozen = json.loads(manifest.read_text(encoding="utf-8"))
    problems = 0
    for section in ("inputs", "caches"):
        for name, info in frozen[section].items():
            path = root / name
            if not path.is_file():
                print(f"MISSING  {name}")
                problems += 1
            elif sha256_file(path) != info["sha256"]:
                print(f"CHANGED  {name}")
                problems += 1
            else:
                print(f"OK       {name}")
    current_caches = {
        p.relative_to(root).as_posix()
        for name in CACHE_NAMES
        for p in (root / "results").rglob(name)
        if p.is_file()
    }
    for name in sorted(current_caches - set(frozen["caches"])):
        print(f"NEW      {name} (cache not in the manifest)")
        problems += 1
    print("All frozen files unchanged." if problems == 0 else f"{problems} problem(s) found.")
    return 0 if problems == 0 else 1


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("action", choices=("freeze", "verify"))
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Default: <root>/results/review_analysis/review_manifest.json",
    )
    parser.add_argument("--index", default=DEFAULT_INDEX)
    parser.add_argument("--mask-dir", default=DEFAULT_MASK_DIR)
    parser.add_argument(
        "--include",
        action="append",
        default=[],
        help="Extra file or glob relative to the root (repeatable).",
    )
    args = parser.parse_args()
    root: Path = args.project_root.resolve()
    manifest: Path = (
        args.manifest or root / "results/review_analysis/review_manifest.json"
    ).resolve()
    sys.exit(freeze(root, manifest, args) if args.action == "freeze" else verify(root, manifest))


if __name__ == "__main__":
    main()
