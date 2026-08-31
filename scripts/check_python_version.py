"""Fail fast unless the workflow is running on its locked Python minor version."""

from __future__ import annotations

import sys


REQUIRED = (3, 11)


def main() -> int:
    actual = sys.version_info[:2]
    if actual != REQUIRED:
        print(
            "[ERROR] This workflow is locked to Python "
            f"{REQUIRED[0]}.{REQUIRED[1]}; current interpreter is "
            f"{actual[0]}.{actual[1]} ({sys.executable}).",
            file=sys.stderr,
        )
        print(
            "[HINT] Create the environment from environment.yml, or install "
            "requirements.txt with a Python 3.11 interpreter.",
            file=sys.stderr,
        )
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
