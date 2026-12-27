"""SocietyIR v1.0-beta schema, core IR types, and pure terminating expression DSL."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from societyir.schema.expr_dsl import (
    ALLOWED_BUILTINS,
    FORBIDDEN_NAMES,
    SafeExprError,
    SafeExprEvaluator,
    check_unit_compatibility,
)
from societyir.schema.types import (
    CANONICAL_KERNEL_IDS,
    CORE_OPS,
    KERNEL_FAMILIES,
    KERNEL_ID_TO_FAMILY,
    LANGUAGE_OPS,
    OP_EFFECT_MAP,
    RUNTIME_OPS,
    CapitalKind,
    Certificate,
    DeterminismLevel,
    EffectKind,
    ExecutionPolicy,
    Fact,
    Intent,
    JournalEntry,
    JournalLeg,
    KernelProperties,
    LedgerKind,
    Mutation,
    Outcome,
    ResolutionPlan,
    ScheduledEvent,
    StalenessClass,
    UnitSpec,
    to_serializable,
)

SCHEMA_PATH: Path = Path(__file__).resolve().parent / "societyir_v1.schema.json"


def load_schema() -> dict[str, Any]:
    """Load the SocietyIR v1.0 JSON Schema Draft 2020-12 document."""
    with SCHEMA_PATH.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def __getattr__(name: str) -> Any:
    if name == "SuperdenseTime":
        from societyir.schema import types as _types

        return getattr(_types, "SuperdenseTime")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "ALLOWED_BUILTINS",
    "CANONICAL_KERNEL_IDS",
    "CORE_OPS",
    "CapitalKind",
    "Certificate",
    "DeterminismLevel",
    "EffectKind",
    "ExecutionPolicy",
    "FORBIDDEN_NAMES",
    "Fact",
    "Intent",
    "JournalEntry",
    "JournalLeg",
    "KERNEL_FAMILIES",
    "KERNEL_ID_TO_FAMILY",
    "KernelProperties",
    "LANGUAGE_OPS",
    "LedgerKind",
    "Mutation",
    "OP_EFFECT_MAP",
    "Outcome",
    "RUNTIME_OPS",
    "ResolutionPlan",
    "SCHEMA_PATH",
    "SafeExprError",
    "SafeExprEvaluator",
    "ScheduledEvent",
    "StalenessClass",
    "UnitSpec",
    "check_unit_compatibility",
    "load_schema",
    "to_serializable",
]
