#!/usr/bin/env python3
"""Validate the separately installed machine-scientist backend and priors."""

from __future__ import annotations

import argparse
import hashlib
import subprocess
from pathlib import Path


EXPECTED_COMMIT = "c790f7cf35b5327deaf6e1a7fc9d4f02f6fb7fd9"
EXPECTED_PRIORS = {
    "nv3.np3": "d4aa2d74c72b37c0840c6fb55d349728d9a86b4b6bde41442d96136bd41e2778",
    "nv6.np6": "5415ee9f7b4addf8297e646ac330da6bf03d784c44fe5966958ed2afeeb2574a",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, nargs="?", default=Path("external/machine-scientist"))
    args = parser.parse_args()
    backend = args.path.resolve()
    if not backend.is_dir():
        raise FileNotFoundError(f"machine-scientist checkout not found: {backend}")

    if (backend / ".git").exists():
        commit = subprocess.run(
            ["git", "-C", str(backend), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        if commit != EXPECTED_COMMIT:
            raise AssertionError(f"Expected backend commit {EXPECTED_COMMIT}, got {commit}")

    prior_dir = backend / "Prior"
    for token, expected in EXPECTED_PRIORS.items():
        matches = sorted(prior_dir.glob(f"*{token}*.dat"))
        if not matches:
            raise FileNotFoundError(f"No prior matching {token} under {prior_dir}")
        actual = sha256(matches[-1])
        if actual != expected:
            raise AssertionError(f"Prior {matches[-1].name} has SHA-256 {actual}, expected {expected}")
    print("machine-scientist backend and required priors match the recorded release.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
