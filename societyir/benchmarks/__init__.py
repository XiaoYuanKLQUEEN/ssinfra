"""SocietyIR v1.0-rc1 Canonical Benchmark Suite & Read-Only Evaluation Runner."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

BENCHMARKS_DIR: Path = Path(__file__).resolve().parent

ALL_SIX_BENCHMARKS: tuple[tuple[str, str], ...] = (
    ("stock_exchange_twinmarket", "stock_exchange_twinmarket.societyir.json"),
    ("medical_insurance_reform", "medical_insurance_reform.societyir.json"),
    ("labor_housing_matching", "labor_housing_matching.societyir.json"),
    ("collective_governance_ostrom", "collective_governance_ostrom.societyir.json"),
    ("xiaohongshu_media_feed", "xiaohongshu_media_feed.societyir.json"),
    ("opinion_complex_contagion", "opinion_complex_contagion.societyir.json"),
)


def load_benchmark_spec(filename: str) -> dict[str, Any]:
    """Load a canonical `.societyir.json` benchmark specification strictly read-only."""
    path = BENCHMARKS_DIR / filename
    if not path.is_file():
        raise FileNotFoundError(f"Benchmark specification not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


__all__ = [
    "ALL_SIX_BENCHMARKS",
    "BENCHMARKS_DIR",
    "load_benchmark_spec",
]
