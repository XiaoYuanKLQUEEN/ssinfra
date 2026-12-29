"""Pure, total, terminating AST expression DSL and static dimensional checker for SocietyIR.

Guarantees:
- Zero use of Python eval() or exec().
- Zero access to dunder attributes/names or arbitrary Python object methods.
- Strict node count, AST depth, and collection size bounds guaranteeing termination.
- Exact fixed-point friendly arithmetic (+, -, *, //, %, floor_div, mul_bp, round_floor).
- Static dimensional/unit compatibility checking (e.g., rejecting Money[CNY] + Money[USD]).
"""

from __future__ import annotations

import ast
from collections.abc import Mapping, Sequence
from dataclasses import fields, is_dataclass
import math
import re
from typing import Any


class SafeExprError(ValueError):
    """Raised on syntax, safety, budget, runtime, or dimensional unit errors in SafeExpr."""


# ---------------------------------------------------------------------------
# Static Allowlists & Denylists
# ---------------------------------------------------------------------------

ALLOWED_BUILTINS: frozenset[str] = frozenset(
    {
        "min",
        "max",
        "abs",
        "len",
        "sum",
        "any",
        "all",
        "clamp",
        "floor_div",
        "ceil_div",
        "mul_bp",
        "round_floor",
        "to_str",
    }
)

FORBIDDEN_NAMES: frozenset[str] = frozenset(
    {
        "__import__",
        "__builtins__",
        "__loader__",
        "__spec__",
        "__name__",
        "__file__",
        "__package__",
        "eval",
        "exec",
        "compile",
        "open",
        "input",
        "breakpoint",
        "getattr",
        "setattr",
        "delattr",
        "hasattr",
        "globals",
        "locals",
        "vars",
        "dir",
        "type",
        "object",
        "super",
        "classmethod",
        "staticmethod",
        "property",
        "memoryview",
        "bytearray",
    }
)

_ALLOWED_BINOPS = (ast.Add, ast.Sub, ast.Mult, ast.FloorDiv, ast.Mod)
_ALLOWED_UNARYOPS = (ast.UAdd, ast.USub, ast.Not)
_ALLOWED_BOOLOPS = (ast.And, ast.Or)
_ALLOWED_CMPOPS = (
    ast.Eq,
    ast.NotEq,
    ast.Lt,
    ast.LtE,
    ast.Gt,
    ast.GtE,
    ast.In,
    ast.NotIn,
)

MAX_INT_BITS: int = 256

_DIMENSIONLESS_UNITS: frozenset[str] = frozenset(
    {"scalar", "dimensionless", "ratio", "number", "int", "float"}
)
_BP_UNITS: frozenset[str] = frozenset({"bp", "rate[bp]", "basispoints", "basis_points"})
_QUOTIENT_UNIT_RE = re.compile(r"^(?:[A-Za-z_][A-Za-z0-9_]*\[)?([^/\[\]]+)/([^/\[\]]+)(?:\])?$")
_TAGGED_UNIT_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)\[([^\[\]]+)\]$")

_LITERAL_SCALAR: str = "__LITERAL_SCALAR__"
_UNKNOWN_UNIT: str = "__UNKNOWN_UNIT__"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _is_numeric(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _check_finite(value: Any) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        raise SafeExprError(f"Non-finite numeric value encountered: {value!r}")
    return value


def _check_number(value: Any, max_int_bits: int = MAX_INT_BITS) -> Any:
    if isinstance(value, int) and not isinstance(value, bool):
        if value.bit_length() > max_int_bits:
            raise SafeExprError(
                f"Integer magnitude ({value.bit_length()} bits) exceeds MAX_INT_BITS={max_int_bits}"
            )
        return value
    if isinstance(value, float):
        return _check_finite(value)
    return value


def _check_identifier_safe(name: str, kind: str) -> None:
    if not name:
        raise SafeExprError(f"Empty {kind} is not allowed")
    if "__" in name or name.startswith("_"):
        raise SafeExprError(f"Private or dunder {kind} '{name}' is forbidden")
    if name in FORBIDDEN_NAMES:
        raise SafeExprError(f"Forbidden {kind} '{name}'")


def _dotted_path(node: ast.AST) -> str | None:
    """Return dotted name string (e.g. 'self.cash') if node is a pure Name/Attribute chain."""
    parts: list[str] = []
    cur: ast.AST = node
    while isinstance(cur, ast.Attribute):
        parts.append(cur.attr)
        cur = cur.value
    if isinstance(cur, ast.Name):
        parts.append(cur.id)
        parts.reverse()
        return ".".join(parts)
    return None


def _resolve_static_path(node: ast.AST) -> str | None:
    """Return canonical dotted path for Name / Attribute / string-Subscript chains.

    Ensures ``Subscript(Name('self'), Constant('shares'))`` resolves identically
    to ``Attribute(Name('self'), 'shares')`` -> ``'self.shares'``.
    """
    parts: list[str] = []
    cur: ast.AST = node
    while True:
        if isinstance(cur, ast.Attribute):
            parts.append(cur.attr)
            cur = cur.value
        elif (
            isinstance(cur, ast.Subscript)
            and isinstance(cur.slice, ast.Constant)
            and isinstance(cur.slice.value, str)
        ):
            parts.append(cur.slice.value)
            cur = cur.value
        else:
            break
    if isinstance(cur, ast.Name):
        parts.append(cur.id)
        parts.reverse()
        return ".".join(parts)
    return None


# ---------------------------------------------------------------------------
# Pure Terminating AST Evaluator
# ---------------------------------------------------------------------------


class SafeExprEvaluator:
    """Pure, total, terminating AST expression evaluator with strict resource budgets."""

    def __init__(
        self,
        max_nodes: int = 128,
        max_depth: int = 16,
        max_collection: int = 10000,
        max_expr_chars: int = 16384,
        max_int_bits: int = MAX_INT_BITS,
    ) -> None:
        if max_nodes < 1 or max_depth < 1 or max_collection < 1 or max_int_bits < 1:
            raise ValueError("Budget limits must be positive integers")
        self.max_nodes = max_nodes
        self.max_depth = max_depth
        self.max_collection = max_collection
        self.max_expr_chars = max_expr_chars
        self.max_int_bits = max_int_bits

    # -- Parsing & Static Validation ----------------------------------------

    def parse(self, expr: str) -> ast.Expression:
        """Parse and statically validate an expression against safety and budget limits."""
        if not isinstance(expr, str) or not expr.strip():
            raise SafeExprError("Expression must be a non-empty string")
        if len(expr) > self.max_expr_chars:
            raise SafeExprError(
                f"Expression length {len(expr)} exceeds max_expr_chars={self.max_expr_chars}"
            )
        # Pre-parse bracket nesting guard to avoid parser recursion blowup
        nest_depth = 0
        max_bracket_depth = max(self.max_depth * 4, 64)
        for ch in expr:
            if ch in "([{":
                nest_depth += 1
                if nest_depth > max_bracket_depth:
                    raise SafeExprError(
                        f"Expression nesting depth exceeds budget (max_depth={self.max_depth})"
                    )
            elif ch in ")]}":
                nest_depth = max(0, nest_depth - 1)
        try:
            tree = ast.parse(expr, mode="eval")
        except SyntaxError as exc:
            raise SafeExprError(f"Syntax error in expression: {exc.msg}") from exc
        except (RecursionError, MemoryError, ValueError, TypeError) as exc:
            raise SafeExprError(f"Expression failed parser safety guard: {exc}") from exc

        node_count = 0

        def _validate_node(node: ast.AST, depth: int) -> None:
            nonlocal node_count
            node_count += 1
            if node_count > self.max_nodes:
                raise SafeExprError(
                    f"Expression AST exceeds max_nodes={self.max_nodes}"
                )
            if depth > self.max_depth:
                raise SafeExprError(
                    f"Expression AST exceeds max_depth={self.max_depth}"
                )

            if isinstance(node, ast.Expression):
                _validate_node(node.body, depth + 1)
                return

            if isinstance(node, ast.Constant):
                val = node.value
                if val is None or isinstance(val, bool):
                    return
                if isinstance(val, int):
                    _check_number(val, self.max_int_bits)
                    return
                if isinstance(val, float):
                    _check_finite(val)
                    return
                if isinstance(val, str):
                    if len(val) > self.max_collection:
                        raise SafeExprError(
                            f"String literal length {len(val)} exceeds max_collection={self.max_collection}"
                        )
                    return
                raise SafeExprError(f"Unsupported literal type: {type(val).__name__}")

            if isinstance(node, ast.Name):
                if not isinstance(node.ctx, ast.Load):
                    raise SafeExprError("Only load context is permitted for names")
                _check_identifier_safe(node.id, "identifier")
                return

            if isinstance(node, ast.Attribute):
                if not isinstance(node.ctx, ast.Load):
                    raise SafeExprError("Only load context is permitted for attributes")
                _check_identifier_safe(node.attr, "attribute")
                _validate_node(node.value, depth + 1)
                return

            if isinstance(node, ast.Subscript):
                if not isinstance(node.ctx, ast.Load):
                    raise SafeExprError("Only load context is permitted for subscripts")
                if isinstance(node.slice, ast.Slice):
                    raise SafeExprError("Slice notation is not permitted in SafeExpr")
                _validate_node(node.value, depth + 1)
                _validate_node(node.slice, depth + 1)
                return

            if isinstance(node, (ast.List, ast.Tuple)):
                if len(node.elts) > self.max_collection:
                    raise SafeExprError(
                        f"Literal container size {len(node.elts)} exceeds max_collection={self.max_collection}"
                    )
                for elt in node.elts:
                    _validate_node(elt, depth + 1)
                return

            if isinstance(node, ast.UnaryOp):
                if not isinstance(node.op, _ALLOWED_UNARYOPS):
                    raise SafeExprError(f"Unary operator {type(node.op).__name__} is not permitted")
                _validate_node(node.operand, depth + 1)
                return

            if isinstance(node, ast.BinOp):
                if not isinstance(node.op, _ALLOWED_BINOPS):
                    if isinstance(node.op, ast.Div):
                        raise SafeExprError(
                            "Operator '/' is not permitted; use '//', 'floor_div', or 'mul_bp'"
                        )
                    raise SafeExprError(f"Binary operator {type(node.op).__name__} is not permitted")
                _validate_node(node.left, depth + 1)
                _validate_node(node.right, depth + 1)
                return

            if isinstance(node, ast.BoolOp):
                if not isinstance(node.op, _ALLOWED_BOOLOPS):
                    raise SafeExprError(f"Boolean operator {type(node.op).__name__} is not permitted")
                for val in node.values:
                    _validate_node(val, depth + 1)
                return

            if isinstance(node, ast.Compare):
                _validate_node(node.left, depth + 1)
                for op in node.ops:
                    if not isinstance(op, _ALLOWED_CMPOPS):
                        raise SafeExprError(
                            f"Comparison operator {type(op).__name__} is not permitted"
                        )
                for comparator in node.comparators:
                    _validate_node(comparator, depth + 1)
                return

            if isinstance(node, ast.IfExp):
                _validate_node(node.test, depth + 1)
                _validate_node(node.body, depth + 1)
                _validate_node(node.orelse, depth + 1)
                return

            if isinstance(node, ast.Call):
                if not isinstance(node.func, ast.Name):
                    raise SafeExprError("Only direct calls to allowlisted pure builtins are permitted")
                _check_identifier_safe(node.func.id, "function")
                if node.func.id not in ALLOWED_BUILTINS:
                    raise SafeExprError(f"Function '{node.func.id}' is not in allowlisted builtins")
                if node.keywords:
                    raise SafeExprError("Keyword arguments are not permitted in SafeExpr calls")
                for arg in node.args:
                    if isinstance(arg, ast.Starred):
                        raise SafeExprError("Starred arguments are not permitted in SafeExpr calls")
                    _validate_node(arg, depth + 1)
                return

            raise SafeExprError(f"AST construct '{type(node).__name__}' is not permitted in SafeExpr")

        _validate_node(tree, 0)
        return tree

    def validate(self, expr: str) -> None:
        """Validate expression syntax and safety constraints without executing it."""
        self.parse(expr)

    def referenced_paths(self, expr: str) -> frozenset[str]:
        """Extract all referenced variable names and dotted attribute paths."""
        tree = self.parse(expr)
        refs: set[str] = set()

        def _collect(node: ast.AST) -> None:
            if isinstance(node, ast.Call):
                for arg in node.args:
                    _collect(arg)
                return
            if isinstance(node, (ast.Attribute, ast.Name)):
                path = _dotted_path(node)
                if path is not None:
                    refs.add(path)
                    return
            for child in ast.iter_child_nodes(node):
                _collect(child)

        _collect(tree.body)
        return frozenset(refs)

    # -- Evaluation ---------------------------------------------------------

    def evaluate(self, expr: str, env: Mapping[str, Any] | None = None) -> Any:
        """Parse, validate, and purely evaluate `expr` against mapping `env`."""
        tree = self.parse(expr)
        context: Mapping[str, Any] = env if env is not None else {}
        if not isinstance(context, Mapping):
            raise SafeExprError("Evaluation environment must be a Mapping")
        try:
            result = self._eval_node(tree.body, context)
            return _check_number(result, self.max_int_bits) if _is_numeric(result) else result
        except SafeExprError:
            raise
        except (TypeError, OverflowError, ZeroDivisionError, ValueError, RecursionError) as exc:
            raise SafeExprError(f"Expression evaluation failed: {exc}") from exc

    def _check_collection_size(self, obj: Any) -> int:
        if isinstance(obj, (list, tuple, set, frozenset, dict, Mapping, str)):
            n = len(obj)
            if n > self.max_collection:
                raise SafeExprError(
                    f"Collection size {n} exceeds max_collection={self.max_collection}"
                )
            return n
        raise SafeExprError(f"Expected bounded collection, got {type(obj).__name__}")

    def _eval_node(self, node: ast.AST, env: Mapping[str, Any]) -> Any:
        if isinstance(node, ast.Constant):
            return _check_number(node.value, self.max_int_bits) if _is_numeric(node.value) else node.value

        if isinstance(node, ast.Name):
            if node.id in env:
                val = env[node.id]
                return _check_number(val, self.max_int_bits) if _is_numeric(val) else val
            raise SafeExprError(f"Undefined variable '{node.id}'")

        if isinstance(node, ast.Attribute):
            # Allow flat dotted key fallback (e.g., env={'self.cash': 100}) if root missing
            full_path = _dotted_path(node)
            if full_path is not None and full_path in env:
                root_name = full_path.split(".", 1)[0]
                if root_name not in env:
                    val = env[full_path]
                    return _check_number(val, self.max_int_bits) if _is_numeric(val) else val
            base = self._eval_node(node.value, env)
            val = self._resolve_attr(base, node.attr)
            return _check_number(val, self.max_int_bits) if _is_numeric(val) else val

        if isinstance(node, ast.Subscript):
            container = self._eval_node(node.value, env)
            key = self._eval_node(node.slice, env)
            if isinstance(container, Mapping):
                if isinstance(key, str) and (key.startswith("_") or "__" in key):
                    raise SafeExprError(f"Private or dunder key '{key}' is forbidden")
                try:
                    present = key in container
                except TypeError as exc:
                    raise SafeExprError(f"Unhashable or invalid mapping key {key!r}: {exc}") from exc
                if not present:
                    raise SafeExprError(f"Key {key!r} not found")
                try:
                    val = container[key]
                except (KeyError, TypeError) as exc:
                    raise SafeExprError(f"Mapping subscript failed for key {key!r}: {exc}") from exc
                return _check_number(val, self.max_int_bits) if _is_numeric(val) else val
            if isinstance(container, Sequence) and not isinstance(container, (bytes, bytearray)):
                self._check_collection_size(container)
                if not isinstance(key, int) or isinstance(key, bool):
                    raise SafeExprError("Sequence index must be an integer")
                _check_number(key, self.max_int_bits)
                try:
                    val = container[key]
                except (IndexError, TypeError, OverflowError) as exc:
                    raise SafeExprError(f"Index {key} out of bounds") from exc
                return _check_number(val, self.max_int_bits) if _is_numeric(val) else val
            raise SafeExprError(f"Cannot subscript object of type {type(container).__name__}")

        if isinstance(node, ast.List):
            return [self._eval_node(elt, env) for elt in node.elts]

        if isinstance(node, ast.Tuple):
            return tuple(self._eval_node(elt, env) for elt in node.elts)

        if isinstance(node, ast.UnaryOp):
            operand = self._eval_node(node.operand, env)
            if isinstance(node.op, ast.Not):
                return not bool(operand)
            if not _is_numeric(operand):
                raise SafeExprError(
                    f"Unary numeric operator requires numeric operand, got {type(operand).__name__}"
                )
            try:
                if isinstance(node.op, ast.USub):
                    return _check_number(-operand, self.max_int_bits)
                if isinstance(node.op, ast.UAdd):
                    return _check_number(+operand, self.max_int_bits)
            except (OverflowError, TypeError) as exc:
                raise SafeExprError(f"Unary numeric error: {exc}") from exc
            raise SafeExprError(f"Unsupported unary operator {type(node.op).__name__}")

        if isinstance(node, ast.BinOp):
            left = self._eval_node(node.left, env)
            right = self._eval_node(node.right, env)
            return self._eval_binop(node.op, left, right)

        if isinstance(node, ast.BoolOp):
            if isinstance(node.op, ast.And):
                result: Any = True
                for val_node in node.values:
                    result = self._eval_node(val_node, env)
                    if not bool(result):
                        return result
                return result
            if isinstance(node.op, ast.Or):
                result = False
                for val_node in node.values:
                    result = self._eval_node(val_node, env)
                    if bool(result):
                        return result
                return result
            raise SafeExprError(f"Unsupported boolean operator {type(node.op).__name__}")

        if isinstance(node, ast.Compare):
            left = self._eval_node(node.left, env)
            for op, comp_node in zip(node.ops, node.comparators):
                right = self._eval_node(comp_node, env)
                if not self._eval_cmp(op, left, right):
                    return False
                left = right
            return True

        if isinstance(node, ast.IfExp):
            cond = self._eval_node(node.test, env)
            if bool(cond):
                return self._eval_node(node.body, env)
            return self._eval_node(node.orelse, env)

        if isinstance(node, ast.Call):
            assert isinstance(node.func, ast.Name)
            args = [self._eval_node(arg, env) for arg in node.args]
            return self._eval_builtin(node.func.id, args)

        raise SafeExprError(f"Unsupported AST node {type(node).__name__}")

    def _resolve_attr(self, base: Any, attr: str) -> Any:
        _check_identifier_safe(attr, "attribute")
        if isinstance(base, Mapping):
            if attr not in base:
                raise SafeExprError(f"Unknown attribute/key '{attr}'")
            return base[attr]
        if is_dataclass(base) and not isinstance(base, type):
            public_fields = {f.name for f in fields(base) if not f.name.startswith("_")}
            if attr in public_fields:
                return getattr(base, attr)
            raise SafeExprError(f"Unknown dataclass field '{attr}'")
        raise SafeExprError(
            f"Attribute lookup '{attr}' is only permitted on mappings and dataclasses, "
            f"not {type(base).__name__}"
        )

    def _eval_binop(self, op: ast.operator, left: Any, right: Any) -> Any:
        if isinstance(op, ast.Add):
            if _is_numeric(left) and _is_numeric(right):
                _check_number(left, self.max_int_bits)
                _check_number(right, self.max_int_bits)
                try:
                    return _check_number(left + right, self.max_int_bits)
                except (OverflowError, TypeError) as exc:
                    raise SafeExprError(f"Numeric overflow in '+': {exc}") from exc
            if isinstance(left, str) and isinstance(right, str):
                if len(left) + len(right) > self.max_collection:
                    raise SafeExprError("String concatenation exceeds max_collection")
                return left + right
            raise SafeExprError(
                f"Incompatible operand types for '+': {type(left).__name__}, {type(right).__name__}"
            )

        if not (_is_numeric(left) and _is_numeric(right)):
            raise SafeExprError(
                f"Numeric operands required for {type(op).__name__}, "
                f"got {type(left).__name__} and {type(right).__name__}"
            )

        _check_number(left, self.max_int_bits)
        _check_number(right, self.max_int_bits)

        try:
            if isinstance(op, ast.Sub):
                return _check_number(left - right, self.max_int_bits)
            if isinstance(op, ast.Mult):
                return _check_number(left * right, self.max_int_bits)
            if isinstance(op, ast.FloorDiv):
                if right == 0:
                    raise SafeExprError("Division by zero")
                return _check_number(left // right, self.max_int_bits)
            if isinstance(op, ast.Mod):
                if right == 0:
                    raise SafeExprError("Modulo by zero")
                return _check_number(left % right, self.max_int_bits)
        except ZeroDivisionError as exc:
            raise SafeExprError("Division by zero") from exc
        except (OverflowError, TypeError) as exc:
            raise SafeExprError(f"Numeric error: {exc}") from exc

        raise SafeExprError(f"Unsupported binary operator {type(op).__name__}")

    def _eval_cmp(self, op: ast.cmpop, left: Any, right: Any) -> bool:
        try:
            if isinstance(op, ast.Eq):
                return bool(left == right)
            if isinstance(op, ast.NotEq):
                return bool(left != right)
        except (TypeError, OverflowError) as exc:
            raise SafeExprError(f"Comparison error: {exc}") from exc
        if isinstance(op, (ast.In, ast.NotIn)):
            self._check_collection_size(right)
            try:
                member = left in right
            except (TypeError, OverflowError) as exc:
                raise SafeExprError(f"Invalid membership test: {exc}") from exc
            return bool(member) if isinstance(op, ast.In) else not bool(member)
        try:
            if isinstance(op, ast.Lt):
                return bool(left < right)
            if isinstance(op, ast.LtE):
                return bool(left <= right)
            if isinstance(op, ast.Gt):
                return bool(left > right)
            if isinstance(op, ast.GtE):
                return bool(left >= right)
        except (TypeError, OverflowError) as exc:
            raise SafeExprError(
                f"Incompatible types for comparison: {type(left).__name__} vs {type(right).__name__}"
            ) from exc
        raise SafeExprError(f"Unsupported comparison operator {type(op).__name__}")

    def _eval_builtin(self, name: str, args: list[Any]) -> Any:
        if name == "abs":
            if len(args) != 1 or not _is_numeric(args[0]):
                raise SafeExprError("abs() expects exactly 1 numeric argument")
            try:
                return _check_number(abs(args[0]), self.max_int_bits)
            except (OverflowError, TypeError) as exc:
                raise SafeExprError(f"abs() numeric error: {exc}") from exc

        if name == "len":
            if len(args) != 1:
                raise SafeExprError("len() expects exactly 1 argument")
            return self._check_collection_size(args[0])

        if name in ("min", "max"):
            if len(args) == 0:
                raise SafeExprError(f"{name}() expects at least 1 argument")
            if len(args) == 1:
                seq = args[0]
                n = self._check_collection_size(seq)
                if n == 0:
                    raise SafeExprError(f"{name}() arg is an empty sequence")
                items = list(seq.values()) if isinstance(seq, Mapping) else list(seq)
            else:
                items = args
            try:
                res = min(items) if name == "min" else max(items)
                return _check_number(res, self.max_int_bits) if _is_numeric(res) else res
            except (TypeError, OverflowError) as exc:
                raise SafeExprError(f"{name}() received incomparable arguments: {exc}") from exc

        if name == "sum":
            if len(args) not in (1, 2):
                raise SafeExprError("sum() expects 1 or 2 arguments")
            seq = args[0]
            self._check_collection_size(seq)
            if isinstance(seq, str):
                raise SafeExprError("sum() does not accept strings")
            start = args[1] if len(args) == 2 else 0
            if not _is_numeric(start):
                raise SafeExprError("sum() start value must be numeric")
            total: int | float = _check_number(start, self.max_int_bits)
            for item in seq:
                if not _is_numeric(item):
                    raise SafeExprError(f"sum() requires numeric items, got {type(item).__name__}")
                _check_number(item, self.max_int_bits)
                try:
                    total = _check_number(total + item, self.max_int_bits)
                except (OverflowError, TypeError) as exc:
                    raise SafeExprError(f"sum() numeric overflow: {exc}") from exc
            return total

        if name in ("any", "all"):
            if len(args) != 1:
                raise SafeExprError(f"{name}() expects exactly 1 argument")
            seq = args[0]
            self._check_collection_size(seq)
            return any(seq) if name == "any" else all(seq)

        if name == "clamp":
            if len(args) != 3 or not all(_is_numeric(a) for a in args):
                raise SafeExprError("clamp(val, lo, hi) expects 3 numeric arguments")
            val, lo, hi = (_check_number(a, self.max_int_bits) for a in args)
            if lo > hi:
                raise SafeExprError(f"clamp() requires lo <= hi, got lo={lo}, hi={hi}")
            if val < lo:
                return lo
            if val > hi:
                return hi
            return val

        if name == "floor_div":
            if len(args) != 2 or not (_is_numeric(args[0]) and _is_numeric(args[1])):
                raise SafeExprError("floor_div(a, b) expects 2 numeric arguments")
            if args[1] == 0:
                raise SafeExprError("Division by zero in floor_div()")
            try:
                return _check_number(args[0] // args[1], self.max_int_bits)
            except (ZeroDivisionError, OverflowError, TypeError) as exc:
                raise SafeExprError(f"floor_div() error: {exc}") from exc

        if name == "ceil_div":
            if len(args) != 2 or any(isinstance(a, bool) or not isinstance(a, int) for a in args):
                raise SafeExprError("ceil_div(a, b) expects 2 integer arguments")
            a_val = _check_number(args[0], self.max_int_bits)
            b_val = _check_number(args[1], self.max_int_bits)
            if b_val <= 0:
                raise SafeExprError(f"ceil_div(a, b) requires divisor b > 0, got {b_val}")
            try:
                return _check_number(-(-a_val // b_val), self.max_int_bits)
            except (ZeroDivisionError, OverflowError, TypeError) as exc:
                raise SafeExprError(f"ceil_div() error: {exc}") from exc

        if name == "mul_bp":
            if len(args) != 2 or not (_is_numeric(args[0]) and _is_numeric(args[1])):
                raise SafeExprError("mul_bp(val, bp) expects 2 numeric arguments")
            val, bp = _check_number(args[0], self.max_int_bits), _check_number(args[1], self.max_int_bits)
            try:
                prod = _check_number(val * bp, self.max_int_bits)
                return _check_number(prod // 10000, self.max_int_bits)
            except (OverflowError, TypeError) as exc:
                raise SafeExprError(f"mul_bp() numeric overflow: {exc}") from exc

        if name == "round_floor":
            if len(args) == 1:
                if not _is_numeric(args[0]):
                    raise SafeExprError("round_floor(x) expects a numeric argument")
                _check_number(args[0], self.max_int_bits)
                try:
                    return _check_number(math.floor(args[0]), self.max_int_bits)
                except (OverflowError, ValueError, TypeError) as exc:
                    raise SafeExprError(f"round_floor() error: {exc}") from exc
            if len(args) == 2:
                if not (_is_numeric(args[0]) and _is_numeric(args[1])):
                    raise SafeExprError("round_floor(a, b) expects 2 numeric arguments")
                if args[1] == 0:
                    raise SafeExprError("Division by zero in round_floor()")
                try:
                    return _check_number(args[0] // args[1], self.max_int_bits)
                except (ZeroDivisionError, OverflowError, TypeError) as exc:
                    raise SafeExprError(f"round_floor() error: {exc}") from exc
            raise SafeExprError("round_floor() expects 1 or 2 numeric arguments")

        if name == "to_str":
            if len(args) != 1:
                raise SafeExprError("to_str() expects exactly 1 argument")
            val = args[0]
            if isinstance(val, bool):
                out_s = "true" if val else "false"
            elif isinstance(val, int):
                _check_number(val, self.max_int_bits)
                out_s = str(val)
            elif isinstance(val, float):
                _check_finite(val)
                out_s = "0.0" if val == 0.0 else str(val)
            elif isinstance(val, str):
                out_s = val
            else:
                raise SafeExprError(
                    f"to_str() only accepts int, bool, float, or str, got {type(val).__name__}"
                )
            return out_s[:64]

        raise SafeExprError(f"Unknown builtin '{name}'")

    def check_unit_compatibility(
        self, expr: str, var_units: Mapping[str, str]
    ) -> str | None:
        """Static dimensional checker bound to this evaluator's safety budgets."""
        return check_unit_compatibility(expr, var_units, evaluator=self)


# ---------------------------------------------------------------------------
# Static Dimensional / Unit Compatibility Checker
# ---------------------------------------------------------------------------


def _is_dimensionless(unit: str | None) -> bool:
    if unit is None or unit == "" or unit == _LITERAL_SCALAR:
        return True
    if unit == _UNKNOWN_UNIT:
        return False
    return unit.strip().lower() in _DIMENSIONLESS_UNITS


def _is_bp_unit(unit: str | None) -> bool:
    if unit is None or unit == _LITERAL_SCALAR:
        return True
    if unit == _UNKNOWN_UNIT:
        return False
    low = unit.strip().lower()
    return low in _BP_UNITS or low in _DIMENSIONLESS_UNITS


def _is_unitful(unit: str | None) -> bool:
    if unit is None or unit in (_LITERAL_SCALAR, _UNKNOWN_UNIT, "Bool", "Str"):
        return False
    return not _is_dimensionless(unit)


def _inner_unit(unit: str) -> str:
    m = _TAGGED_UNIT_RE.match(unit)
    return m.group(2) if m else unit


def _combine_mul_units(u1: str, u2: str) -> str:
    if _is_dimensionless(u1) or _is_bp_unit(u1):
        return u2
    if _is_dimensionless(u2) or _is_bp_unit(u2):
        return u1
    if u1 == _UNKNOWN_UNIT or u2 == _UNKNOWN_UNIT:
        return _UNKNOWN_UNIT
    # Support simple quotient cancellation e.g. Price[CNY/Shares] * Count[Shares] -> Money[CNY]
    m1 = _QUOTIENT_UNIT_RE.match(u1)
    if m1 and m1.group(2) == _inner_unit(u2):
        return f"Money[{m1.group(1)}]" if u1.startswith("Price[") else m1.group(1)
    m2 = _QUOTIENT_UNIT_RE.match(u2)
    if m2 and m2.group(2) == _inner_unit(u1):
        return f"Money[{m2.group(1)}]" if u2.startswith("Price[") else m2.group(1)
    return f"({u1}*{u2})"


def _combine_div_units(u1: str, u2: str) -> str:
    if _is_dimensionless(u2):
        return u1
    if u1 == _LITERAL_SCALAR:
        return _UNKNOWN_UNIT if u2 == _UNKNOWN_UNIT else f"(1/{u2})"
    if u1 == _UNKNOWN_UNIT or u2 == _UNKNOWN_UNIT:
        return _UNKNOWN_UNIT
    if u1 == u2:
        return _LITERAL_SCALAR
    return f"({u1}/{u2})"


def check_unit_compatibility(
    expr: str,
    var_units: Mapping[str, str],
    evaluator: SafeExprEvaluator | None = None,
) -> str | None:
    """Statically infer and verify dimensional unit compatibility of `expr`.

    Rejects incompatible unit operations such as:
    - Money[CNY] + Money[USD]
    - Money[CNY] + Count[Shares]
    - self.cash + self["shares"] (Subscript resolved identically to Attribute)
    - self.cash + unknown_var (Unknown distinguished from LiteralScalar when var_units non-empty)
    - Money[CNY] == Money[USD]
    - clamp(Money[CNY], Money[USD], Money[CNY])
    - mul_bp(Money[CNY], Money[USD])

    Returns the inferred unit string (or None for untyped scalar/dimensionless).
    Raises SafeExprError on any dimensional mismatch or unsafe expression.
    """
    ev = evaluator if evaluator is not None else SafeExprEvaluator()
    tree = ev.parse(expr)
    has_typed_env = bool(var_units)

    def _require_same(u1: str, u2: str, context: str) -> str:
        if u1 == _LITERAL_SCALAR:
            return u2
        if u2 == _LITERAL_SCALAR:
            return u1
        if u1 == u2:
            return u1
        if u1 == _UNKNOWN_UNIT:
            if has_typed_env and _is_unitful(u2):
                raise SafeExprError(
                    f"Incompatible units in {context}: unknown variable unit cannot mix with '{u2}'"
                )
            return u2
        if u2 == _UNKNOWN_UNIT:
            if has_typed_env and _is_unitful(u1):
                raise SafeExprError(
                    f"Incompatible units in {context}: '{u1}' cannot mix with unknown variable unit"
                )
            return u1
        raise SafeExprError(f"Incompatible units in {context}: '{u1}' vs '{u2}'")

    def _infer(node: ast.AST) -> str:
        if isinstance(node, ast.Constant):
            val = node.value
            if isinstance(val, bool):
                return "Bool"
            if isinstance(val, str):
                return "Str"
            return _LITERAL_SCALAR  # numeric literal or None is dimensionally polymorphic

        if isinstance(node, (ast.Name, ast.Attribute)):
            path = _resolve_static_path(node)
            if path is not None and path in var_units:
                return var_units[path]
            if isinstance(node, ast.Attribute):
                _infer(node.value)
            return _UNKNOWN_UNIT

        if isinstance(node, ast.Subscript):
            _infer(node.slice)
            path = _resolve_static_path(node)
            if path is not None and path in var_units:
                return var_units[path]
            _infer(node.value)
            return _UNKNOWN_UNIT

        if isinstance(node, (ast.List, ast.Tuple)):
            elem_unit: str = _LITERAL_SCALAR
            for elt in node.elts:
                u = _infer(elt)
                elem_unit = _require_same(elem_unit, u, "collection literal")
            return elem_unit

        if isinstance(node, ast.UnaryOp):
            u = _infer(node.operand)
            if isinstance(node.op, ast.Not):
                return "Bool"
            if u in ("Bool", "Str"):
                raise SafeExprError(f"Unary numeric operator cannot apply to unit '{u}'")
            return u

        if isinstance(node, ast.BinOp):
            u1 = _infer(node.left)
            u2 = _infer(node.right)
            if isinstance(node.op, ast.Add):
                return _require_same(u1, u2, "addition '+'")
            if isinstance(node.op, ast.Sub):
                if u1 == "Str" or u2 == "Str":
                    raise SafeExprError("Cannot subtract Str units")
                return _require_same(u1, u2, "subtraction '-'")
            if isinstance(node.op, ast.Mult):
                if u1 in ("Bool", "Str") or u2 in ("Bool", "Str"):
                    raise SafeExprError(f"Cannot multiply unit '{u1}' by '{u2}'")
                return _combine_mul_units(u1, u2)
            if isinstance(node.op, ast.FloorDiv):
                if u1 in ("Bool", "Str") or u2 in ("Bool", "Str"):
                    raise SafeExprError(f"Cannot divide unit '{u1}' by '{u2}'")
                return _combine_div_units(u1, u2)
            if isinstance(node.op, ast.Mod):
                if u1 in ("Bool", "Str") or u2 in ("Bool", "Str"):
                    raise SafeExprError(f"Cannot apply modulo to unit '{u1}' and '{u2}'")
                return _require_same(u1, u2, "modulo '%'")
            raise SafeExprError(f"Unsupported operator {type(node.op).__name__}")

        if isinstance(node, ast.BoolOp):
            for val in node.values:
                _infer(val)
            return "Bool"

        if isinstance(node, ast.Compare):
            left_u = _infer(node.left)
            for op, comp in zip(node.ops, node.comparators):
                right_u = _infer(comp)
                if isinstance(op, (ast.In, ast.NotIn)):
                    _require_same(left_u, right_u, "membership test")
                else:
                    _require_same(left_u, right_u, f"comparison '{type(op).__name__}'")
                left_u = right_u
            return "Bool"

        if isinstance(node, ast.IfExp):
            _infer(node.test)
            body_u = _infer(node.body)
            else_u = _infer(node.orelse)
            return _require_same(body_u, else_u, "conditional expression")

        if isinstance(node, ast.Call):
            assert isinstance(node.func, ast.Name)
            fname = node.func.id
            arg_units = [_infer(a) for a in node.args]

            if fname == "abs":
                if len(arg_units) != 1:
                    raise SafeExprError("abs() expects 1 argument")
                return arg_units[0]

            if fname == "len":
                if len(arg_units) != 1:
                    raise SafeExprError("len() expects 1 argument")
                return _LITERAL_SCALAR

            if fname in ("any", "all"):
                if len(arg_units) != 1:
                    raise SafeExprError(f"{fname}() expects 1 argument")
                return "Bool"

            if fname in ("min", "max"):
                if not arg_units:
                    raise SafeExprError(f"{fname}() expects at least 1 argument")
                common: str = _LITERAL_SCALAR
                for u in arg_units:
                    common = _require_same(common, u, f"{fname}()")
                return common

            if fname == "sum":
                if len(arg_units) not in (1, 2):
                    raise SafeExprError("sum() expects 1 or 2 arguments")
                if len(arg_units) == 2:
                    return _require_same(arg_units[0], arg_units[1], "sum()")
                return arg_units[0]

            if fname == "clamp":
                if len(arg_units) != 3:
                    raise SafeExprError("clamp() expects 3 arguments")
                common = _require_same(arg_units[0], arg_units[1], "clamp()")
                return _require_same(common, arg_units[2], "clamp()")

            if fname in ("floor_div", "ceil_div"):
                if len(arg_units) != 2:
                    raise SafeExprError(f"{fname}() expects 2 arguments")
                return _combine_div_units(arg_units[0], arg_units[1])

            if fname == "mul_bp":
                if len(arg_units) != 2:
                    raise SafeExprError("mul_bp() expects 2 arguments")
                val_u, bp_u = arg_units
                if bp_u == _UNKNOWN_UNIT:
                    if has_typed_env and _is_unitful(val_u):
                        raise SafeExprError(
                            "mul_bp() second argument has unknown unit when scaling unitful quantity"
                        )
                elif not _is_bp_unit(bp_u):
                    raise SafeExprError(
                        f"mul_bp() second argument must be basis points or dimensionless, got '{bp_u}'"
                    )
                return val_u

            if fname == "round_floor":
                if len(arg_units) == 1:
                    return arg_units[0]
                if len(arg_units) == 2:
                    return _combine_div_units(arg_units[0], arg_units[1])
                raise SafeExprError("round_floor() expects 1 or 2 arguments")

            if fname == "to_str":
                if len(arg_units) != 1:
                    raise SafeExprError("to_str() expects 1 argument")
                return "Str"

            raise SafeExprError(f"Unknown builtin '{fname}'")

        raise SafeExprError(f"Unsupported AST node '{type(node).__name__}'")

    inferred = _infer(tree.body)
    if inferred in (_LITERAL_SCALAR, _UNKNOWN_UNIT):
        return None
    return inferred


__all__ = [
    "ALLOWED_BUILTINS",
    "FORBIDDEN_NAMES",
    "MAX_INT_BITS",
    "SafeExprError",
    "SafeExprEvaluator",
    "check_unit_compatibility",
]
