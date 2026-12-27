"""SocietyIR v1.0-beta Compiler, Hygienic Macro Desugarer, Effect Checker & Static Validator."""

from societyir.compiler.desugar import (
    MACRO_REGISTRY,
    CompileError,
    MacroDefinition,
    MacroExpansionBundle,
    desugar_macros,
    list_builtin_macros,
    normalize_kernel_id,
)
from societyir.compiler.typecheck_effects import (
    EffectReport,
    NodeEffectSummary,
    WriteSkewConflict,
    build_type_environment,
    infer_and_check_effects,
)
from societyir.compiler.validator import (
    CompiledWorld,
    compile_world,
)

__all__ = [
    "CompileError",
    "CompiledWorld",
    "EffectReport",
    "MACRO_REGISTRY",
    "MacroDefinition",
    "MacroExpansionBundle",
    "NodeEffectSummary",
    "WriteSkewConflict",
    "build_type_environment",
    "compile_world",
    "desugar_macros",
    "infer_and_check_effects",
    "list_builtin_macros",
    "normalize_kernel_id",
]
