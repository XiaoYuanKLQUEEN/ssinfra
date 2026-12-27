"""Allow invoking SocietyIR CLI via `python -m societyir <command>`."""

from __future__ import annotations

import sys

from societyir.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
