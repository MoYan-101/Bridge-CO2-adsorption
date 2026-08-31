#!/usr/bin/env python3
"""Write deterministic SHA-256 checksums for distributed release files."""

from __future__ import annotations

import hashlib
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "checksums.sha256"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    paths = sorted(
        path
        for path in ROOT.rglob("*")
        if path.is_file()
        and path != OUTPUT
        and ".git" not in path.parts
        and "results/reproduced" not in path.as_posix()
        and "__pycache__" not in path.parts
    )
    OUTPUT.write_text(
        "".join(f"{sha256(path)}  {path.relative_to(ROOT).as_posix()}\n" for path in paths),
        encoding="utf-8",
    )
    print(f"Wrote {len(paths)} checksums to {OUTPUT.name}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
