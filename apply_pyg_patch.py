"""Verify or install the exact archived PyG compatibility patch in the active venv."""

import argparse
import hashlib
import importlib.metadata as metadata
import json
import os
import sys
from pathlib import Path


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true", help="Install verified patch bytes.")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    evidence = root / "pyg_patch_evidence"
    manifest = json.loads((evidence / "manifest.json").read_text(encoding="utf-8"))
    if sys.version_info[:3] != (3, 15, 3) or sys.prefix == sys.base_prefix:
        raise SystemExit("Activate a Python 3.15.3 virtual environment.")
    if metadata.version("torch").split("+")[0] != manifest["torch"]:
        raise SystemExit("Unexpected torch version.")
    dist = metadata.distribution("torch-geometric")
    if dist.version != manifest["torch_geometric"]:
        raise SystemExit("Unexpected PyG version.")
    pending: list[tuple[Path, bytes, bytes]] = []
    for entry in manifest["files"]:
        rel = entry["path"]
        original = (evidence / "original" / (rel + ".txt")).read_bytes()
        patched = (evidence / "patched" / (rel + ".txt")).read_bytes()
        if digest(original) != entry["original_sha256"]:
            raise SystemExit(f"Invalid original evidence: {rel}")
        if digest(patched) != entry["patched_sha256"]:
            raise SystemExit(f"Invalid patched evidence: {rel}")
        if rel.startswith("project/"):
            target = root / rel.removeprefix("project/")
            if digest(target.read_bytes()) != (
                "ca9f5e6e42b6908146b781a9388cde6fff91a4aaf57f842b4b72282e2915e1f4"
            ):
                raise SystemExit(f"Unexpected canonical project file: {target}")
            continue
        target = Path(str(dist.locate_file(rel))).resolve()
        if not target.is_relative_to(Path(sys.prefix).resolve()):
            raise SystemExit(f"PyG file outside active venv: {target}")
        current = target.read_bytes()
        if current == patched:
            continue
        if current != original:
            raise SystemExit(f"Unknown dependency bytes: {target}")
        pending.append((target, original, patched))
    if pending and not args.apply:
        raise SystemExit("Patch required: python apply_pyg_patch.py --apply")
    completed: list[tuple[Path, bytes]] = []
    try:
        for target, original, patched in pending:
            replace(target, patched)
            completed.append((target, original))
        for target, _, patched in pending:
            if target.read_bytes() != patched:
                raise RuntimeError(f"Post-write mismatch: {target}")
    except BaseException:
        for target, original in reversed(completed):
            replace(target, original)
        raise
    print(f"PyG patch verified; files changed: {len(completed)}")


def replace(target: Path, data: bytes) -> None:
    temporary = target.with_name(target.name + ".eagt-patch-tmp")
    with temporary.open("xb") as handle:
        handle.write(data)
    try:
        os.chmod(temporary, target.stat().st_mode & 0o777)
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
