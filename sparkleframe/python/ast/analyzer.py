"""Analyze phase: resolve an unresolved :class:`~sparkleframe.python.ast.expressions.Expression`
against a schema.

This is the middle phase of build → analyze → evaluate (see ``docs/design/python-engine-ast.md``).
Because resolution happens *here* — where the schema is in hand — the "dtype unknown at build
time" state that limits the Polars engine cannot occur.

:func:`analyze` walks the unresolved tree and returns a **new** tree of the same node classes
with each node's ``data_type`` slot filled and coercion :class:`Cast` nodes inserted where Spark
would. The original build tree is left untouched; "resolved" means every returned node has
``data_type is not None``. Column references are bound to a position in the frame's row tuples,
so frames with duplicate column names (after a join) resolve exactly like Spark: a ``df["x"]``
reference picks the column that came from ``df``, and an unqualified ambiguous name raises.

Per-function rules live in :mod:`sparkleframe.python.ast.function_registry`; implementing a feature
there (plus its evaluate routine) is what lets its id be deleted from ``PYTHON_NOT_IMPLEMENTED`` in
``sparkleframe/tests/parity/gaps.py``.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Sequence, Union

from sparkleframe.python._errors import not_implemented_yet
from sparkleframe.python.ast import coercion
from sparkleframe.python.ast.expressions import (
    Alias,
    AttributeReference,
    BinaryExpression,
    CaseWhen,
    Cast,
    Expression,
    FunctionCall,
    LambdaFunction,
    LambdaVariable,
    Literal,
    SortOrder,
    Star,
    UnaryExpression,
    WindowExpression,
)
from sparkleframe.python.ast.function_registry import lookup
from sparkleframe.python.types import (
    BooleanType,
    ByteType,
    DecimalType,
    DoubleType,
    IntegerType,
    LongType,
    MapType,
    NullType,
    ShortType,
    StringType,
    parse_ddl_type,
)


class AnalysisException(Exception):
    """Raised for Spark analysis errors (unresolved / ambiguous columns)."""


def analyze(
    expr: Expression,
    schema: Any,
    plan_sets: Optional[Sequence[frozenset]] = None,
    positions: Optional[Dict[str, List[int]]] = None,
) -> Expression:
    """Resolve ``expr``'s output types against ``schema`` and return the resolved tree.

    Args:
        expr: The unresolved expression produced by the build phase.
        schema: The engine ``StructType`` of the frame the expression is applied to.
        plan_sets: Per column, the ids of the frames it can be referenced through (``df["x"]``).
        positions: ``column_positions(schema)``, when the caller resolves several expressions against it.
    """
    return _Analyzer(schema, plan_sets, positions).resolve(expr)


def column_positions(schema: Any) -> Dict[str, List[int]]:
    """The positions of each column name of ``schema``: several for a name a join repeated."""
    positions: Dict[str, List[int]] = {}
    for index, field in enumerate(schema.fields):
        positions.setdefault(field.name, []).append(index)
    return positions


class _Analyzer:
    def __init__(
        self,
        schema: Any,
        plan_sets: Optional[Sequence[frozenset]],
        positions: Optional[Dict[str, List[int]]] = None,
    ) -> None:
        self.schema = schema
        self.plan_sets = plan_sets
        self.positions = positions
        self.lambda_depth = 0

    def resolve(self, expr: Expression) -> Expression:
        handler = _HANDLERS.get(type(expr))
        if handler is None:
            detail = f"{type(expr).__name__} {getattr(expr, 'op', '')}".strip()
            not_implemented_yet(f"the analyze phase for {detail}")
        return handler(self, expr)

    # --- columns -------------------------------------------------------------
    def _attribute(self, expr: AttributeReference) -> Expression:
        if expr.index is not None and expr.data_type is not None:
            return expr  # already bound by the DataFrame layer (star expansion, pass-through columns)
        if self.schema is None:
            raise AnalysisException(f"Cannot resolve column {expr.name!r}: no schema in hand")
        index = self._column_index(expr.name, expr.plan_id)
        if index is not None:
            return self._bound(expr.name, expr.plan_id, index)
        parts = _split_name(expr.name)
        if len(parts) > 1 and self._has_qualifier(parts[0]):
            index = self._column_index(parts[1], parts[0])
            if index is not None:
                return self._nested(self._bound(parts[1], expr.plan_id, index), parts[2:])
        if len(parts) > 1:
            base_index = self._column_index(parts[0], expr.plan_id)
            if base_index is not None:
                return self._nested(self._bound(parts[0], expr.plan_id, base_index), parts[1:])
        raise AnalysisException(
            f"[UNRESOLVED_COLUMN.WITH_SUGGESTION] A column, variable, or function parameter with name "
            f"`{expr.name}` cannot be resolved. Did you mean one of the following? "
            f"[{', '.join(f'`{f.name}`' for f in self.schema.fields)}]."
        )

    def _bound(self, name: str, plan_id: Optional[int], index: int) -> AttributeReference:
        resolved = AttributeReference(self.schema.fields[index].name, plan_id)
        resolved.index = index
        resolved.data_type = self.schema.fields[index].dataType
        return resolved

    def _has_qualifier(self, name: str) -> bool:
        """Whether ``name`` is a ``DataFrame.alias`` some column can be referenced through."""
        return self.plan_sets is not None and any(name in s for s in self.plan_sets)

    def _column_index(self, name: str, plan_id: Optional[Union[int, str]]) -> Optional[int]:
        fields = self.schema.fields
        unquoted = name[1:-1] if len(name) > 1 and name.startswith("`") and name.endswith("`") else name
        if self.positions is None:
            self.positions = column_positions(self.schema)
        candidates = self.positions.get(unquoted, [])
        if not candidates:
            candidates = [i for i, f in enumerate(fields) if f.name.lower() == unquoted.lower()]
        if isinstance(plan_id, str):  # an alias qualifier: only that frame's columns
            candidates = [i for i in candidates if plan_id in self.plan_sets[i]]
        elif plan_id is not None and self.plan_sets is not None:
            narrowed = [i for i in candidates if plan_id in self.plan_sets[i]]
            candidates = narrowed or candidates
        if len(candidates) > 1:
            raise AnalysisException(
                f"[AMBIGUOUS_REFERENCE] Reference `{name}` is ambiguous, could be: "
                f"[{', '.join(f'`{fields[i].name}`' for i in candidates)}]."
            )
        return candidates[0] if candidates else None

    def _nested(self, base: Expression, parts: List[str]) -> Expression:
        resolved = base
        for part in parts:
            if isinstance(resolved.data_type, MapType):
                resolved = self.resolve(FunctionCall("get_item", [_Resolved(resolved), Literal(part)]))
            else:
                resolved = self.resolve(FunctionCall("get_field", [_Resolved(resolved)], {"name": part}))
        return resolved

    # --- simple nodes --------------------------------------------------------
    def _literal(self, expr: Literal) -> Expression:
        return expr if expr.data_type else Literal(expr.value, data_type=coercion.infer_literal_type(expr.value))

    def _alias(self, expr: Alias) -> Expression:
        child = self.resolve(expr.child)
        resolved = Alias(child, expr.name)
        resolved.data_type = child.data_type
        return resolved

    def _cast(self, expr: Cast) -> Expression:
        child = self.resolve(expr.child)
        target = parse_ddl_type(expr.target_type) if isinstance(expr.target_type, str) else expr.target_type
        mismatch = coercion.ansi_cast_error(child.data_type, target)
        if mismatch is not None:
            source_name, target_name = child.data_type.simpleString().upper(), target.simpleString().upper()
            raise AnalysisException(
                f'[DATATYPE_MISMATCH.{mismatch}] Cannot resolve "CAST({expr.child!r} AS {target_name})" due to data '
                f'type mismatch: cannot cast "{source_name}" to "{target_name}" with ANSI mode on.'
            )
        resolved = Cast(child, target, strict=expr.strict)
        resolved.data_type = target
        return resolved

    def _sort_order(self, expr: SortOrder) -> Expression:
        child = self.resolve(expr.child)
        if not coercion.is_orderable(child.data_type):
            raise AnalysisException(
                f'[DATATYPE_MISMATCH.INVALID_ORDERING_TYPE] Cannot resolve "{expr.child!r}" due to data type '
                f"mismatch: The `sortorder` does not support ordering on type "
                f'"{child.data_type.simpleString().upper()}".'
            )
        resolved = SortOrder(child, expr.ascending, expr.nulls_first)
        resolved.data_type = child.data_type
        return resolved

    def _lambda_variable(self, expr: LambdaVariable) -> Expression:
        return expr

    def _passthrough(self, expr: "_Resolved") -> Expression:
        return expr.resolved

    # --- operators -----------------------------------------------------------
    def _binary(self, expr: BinaryExpression) -> Expression:
        left = self.resolve(expr.left)
        right = self.resolve(expr.right)
        op = expr.op
        if op in ("+", "-", "*", "/"):
            left_dt, right_dt = _narrow_literal(left, right), _narrow_literal(right, left)
            result_dt, left_cast, right_cast = coercion.coerce_arithmetic(op, left_dt, right_dt)
            if left_cast is None and left_dt is not left.data_type:
                left_cast = left_dt
            if right_cast is None and right_dt is not right.data_type:
                right_cast = right_dt
        elif op == "**":
            result_dt, left_cast, right_cast = coercion.coerce_pow(left.data_type, right.data_type)
        elif op in ("==", "!=", "<", "<=", ">", ">=", "<=>"):
            result_dt, left_cast, right_cast = coercion.coerce_comparison(left.data_type, right.data_type)
        elif op in ("and", "or"):
            result_dt, left_cast, right_cast = coercion.coerce_logical(op, left.data_type, right.data_type)
        else:
            not_implemented_yet(f"the analyze phase for BinaryExpression {op}")
        resolved = BinaryExpression(op, _with_cast(left, left_cast), _with_cast(right, right_cast))
        resolved.data_type = result_dt
        return resolved

    def _unary(self, expr: UnaryExpression) -> Expression:
        child = self.resolve(expr.child)
        op = expr.op
        if op == "not":
            result_dt, child_cast = coercion.coerce_not(child.data_type)
            child = _with_cast(child, child_cast)
        elif op in ("isnull", "isnotnull"):
            result_dt = BooleanType()
        elif op in ("neg", "pos"):
            if isinstance(child.data_type, (StringType, NullType)):
                child = _with_cast(child, DoubleType())
            elif not (coercion.is_numeric(child.data_type) or isinstance(child.data_type, DecimalType)):
                raise TypeError(
                    f'[DATATYPE_MISMATCH.UNEXPECTED_INPUT_TYPE] Cannot resolve "(- {expr.child!r})": the parameter '
                    f'requires a numeric type, however it has the type "{child.data_type.simpleString().upper()}".'
                )
            result_dt = child.data_type
        else:
            not_implemented_yet(f"the analyze phase for UnaryExpression {op}")
        resolved = UnaryExpression(op, child)
        resolved.data_type = result_dt
        return resolved

    def _case_when(self, expr: CaseWhen) -> Expression:
        conditions = []
        for condition, _ in expr.branches:
            resolved_condition = self.resolve(condition)
            if isinstance(resolved_condition.data_type, NullType):
                resolved_condition = _with_cast(resolved_condition, BooleanType())
            elif not isinstance(resolved_condition.data_type, BooleanType):
                raise TypeError(
                    f'[DATATYPE_MISMATCH.UNEXPECTED_INPUT_TYPE] Cannot resolve "CASE WHEN": the WHEN expressions '
                    f'require the "BOOLEAN" type, however it has the type '
                    f'"{resolved_condition.data_type.simpleString().upper()}".'
                )
            conditions.append(resolved_condition)
        values = [self.resolve(value) for _, value in expr.branches]
        otherwise = self.resolve(expr.otherwise) if expr.otherwise is not None else None
        types = [v.data_type for v in values] + ([otherwise.data_type] if otherwise is not None else [])
        common = coercion.find_wider_common_type(types)
        if common is None:
            raise TypeError(
                f'[DATATYPE_MISMATCH.DATA_DIFF_TYPES] Cannot resolve "CASE WHEN" due to data type mismatch: Input to '
                f"`casewhen` should all be the same type, but it's "
                f"[{', '.join(t.simpleString().upper() for t in types)}]."
            )
        values = [_with_cast(v, None if v.data_type == common else common) for v in values]
        if otherwise is not None:
            otherwise = _with_cast(otherwise, None if otherwise.data_type == common else common)
        resolved = CaseWhen(list(zip(conditions, values)), otherwise)
        resolved.data_type = common
        return resolved

    # --- functions -----------------------------------------------------------
    def _function(self, expr: FunctionCall) -> Expression:
        spec = lookup(expr.name)
        args = [a if isinstance(a, (LambdaFunction, Star)) else self.resolve(a) for a in expr.args]
        resolved = FunctionCall(expr.name, args, expr.options)
        resolved.data_type = spec.resolve(resolved, self)
        resolved.constant = (
            spec.kind == "scalar" and bool(resolved.children) and all(map(_is_constant, resolved.children))
        )
        return resolved

    def analyze_lambda(self, func: LambdaFunction, params: List[LambdaVariable]) -> Expression:
        """Build and resolve a lambda body with ``params`` typed and bound to fresh scope slots."""
        from sparkleframe.python.column import Column, _to_expression

        for offset, param in enumerate(params):
            param.slot = self.lambda_depth + offset
        self.lambda_depth += len(params)
        try:
            body = func.func(*[Column(p) for p in params])
            return self.resolve(_to_expression(body))
        finally:
            self.lambda_depth -= len(params)

    def _window(self, expr: WindowExpression) -> Expression:
        function = self.resolve(expr.function)
        kind = lookup(function.name).kind if isinstance(function, FunctionCall) else None
        if kind not in ("window", "offset", "aggregate"):
            not_implemented_yet(f"window function {function!r}")
        partition_by = [self.resolve(p) for p in expr.partition_by]
        order_by = [self.resolve(o) for o in expr.order_by]
        if kind == "window" and not order_by:
            raise AnalysisException(
                f"[WINDOW_FUNCTION_WITHOUT_ORDER_CLAUSE] Window function {function.name}() requires an ORDER BY "
                f"clause in the window specification."
            )
        if kind == "offset" and not order_by:
            raise AnalysisException(
                f"Window function {function.name}() requires window to be ordered, please add ORDER BY clause."
            )
        frame = _window_frame(function.name, kind, expr.frame, order_by)
        resolved = WindowExpression(function, partition_by, order_by, frame)
        resolved.data_type = function.data_type
        return resolved

    def _star(self, expr: Star) -> Expression:
        raise AnalysisException("[INVALID_USAGE_OF_STAR_OR_REGEX] Invalid usage of '*' in expression.")


# PySpark's ``Window`` turns a bound at or past these into ``unboundedPreceding`` / ``unboundedFollowing``.
UNBOUNDED_PRECEDING = -(2**63)
UNBOUNDED_FOLLOWING = 2**63 - 1


def _window_frame(name: str, kind: str, frame: Optional[tuple], order_by: List[Expression]) -> Optional[tuple]:
    """Validate the spec's frame for a ``kind`` window function and return the frame it runs over.

    Ranking functions only run over ``ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW`` and offset functions
    over no frame, so a different explicit frame is an error, as in Spark. Aggregates run over the spec's frame,
    or Spark's default: ``RANGE BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW`` when the window is ordered, the
    whole partition when it is not.
    """
    if frame is not None:
        frame_type, start, end = frame
        frame = (
            frame_type,
            UNBOUNDED_PRECEDING if start <= UNBOUNDED_PRECEDING + 1 else start,
            UNBOUNDED_FOLLOWING if end >= UNBOUNDED_FOLLOWING else end,
        )
    if kind == "window":
        if frame is not None and frame != ("rows", UNBOUNDED_PRECEDING, 0):
            raise AnalysisException(
                f"Window Frame {_frame_sql(frame)} must match the required frame ROWS BETWEEN UNBOUNDED PRECEDING "
                f"AND CURRENT ROW."
            )
        return None
    if kind == "offset":
        if frame is not None:
            raise AnalysisException(f"Cannot specify window frame for {name} function.")
        return None
    if frame is None:
        return ("range", UNBOUNDED_PRECEDING, 0) if order_by else ("rows", UNBOUNDED_PRECEDING, UNBOUNDED_FOLLOWING)
    frame_type, start, end = frame
    if start > end:
        raise AnalysisException(
            f'[DATATYPE_MISMATCH.SPECIFIED_WINDOW_FRAME_WRONG_COMPARISON] Cannot resolve "{_frame_sql(frame)}" due '
            f"to data type mismatch: The lower bound of a window frame must be less than or equal to the upper bound."
        )
    if frame_type == "range" and any(
        bound not in (UNBOUNDED_PRECEDING, 0, UNBOUNDED_FOLLOWING) for bound in (start, end)
    ):
        if len(order_by) != 1:
            raise AnalysisException(
                f'[DATATYPE_MISMATCH.RANGE_FRAME_MULTI_ORDER] Cannot resolve "{_frame_sql(frame)}" due to data type '
                f"mismatch: A range window frame with value boundaries cannot be used in a window specification with "
                f"multiple order by expressions."
            )
        not_implemented_yet("window range frames with value offsets")
    return frame


def _frame_sql(frame: tuple) -> str:
    frame_type, start, end = frame

    def bound(value: int) -> str:
        if value == UNBOUNDED_PRECEDING:
            return "UNBOUNDED PRECEDING"
        if value == UNBOUNDED_FOLLOWING:
            return "UNBOUNDED FOLLOWING"
        if value == 0:
            return "CURRENT ROW"
        return f"{value} FOLLOWING"

    return f"{frame_type.upper()} BETWEEN {bound(start)} AND {bound(end)}"


class _Resolved(Expression):
    """Wraps an already-resolved node so it can be fed back through :meth:`_Analyzer.resolve`."""

    def __init__(self, resolved: Expression) -> None:
        super().__init__()
        self.resolved = resolved


_HANDLERS: Dict[type, Callable[[_Analyzer, Any], Expression]] = {
    AttributeReference: _Analyzer._attribute,
    Literal: _Analyzer._literal,
    Alias: _Analyzer._alias,
    Cast: _Analyzer._cast,
    BinaryExpression: _Analyzer._binary,
    UnaryExpression: _Analyzer._unary,
    CaseWhen: _Analyzer._case_when,
    FunctionCall: _Analyzer._function,
    SortOrder: _Analyzer._sort_order,
    WindowExpression: _Analyzer._window,
    LambdaVariable: _Analyzer._lambda_variable,
    Star: _Analyzer._star,
    _Resolved: _Analyzer._passthrough,
}


def _is_constant(expr: Expression) -> bool:
    """Whether a resolved argument has the same value on every row. Functions without arguments never count: the
    non-deterministic ones (``rand``, ``uuid``, ``monotonically_increasing_id``) are among them."""
    while isinstance(expr, (Alias, Cast)):
        expr = expr.child
    return isinstance(expr, Literal) or (isinstance(expr, FunctionCall) and expr.constant)


def _split_name(name: str) -> List[str]:
    """Split ``a.b.c`` on dots outside back-ticks (``a.`b.c``` is two parts)."""
    parts: List[str] = []
    current: List[str] = []
    quoted = False
    for ch in name:
        if ch == "`":
            quoted = not quoted
        elif ch == "." and not quoted:
            parts.append("".join(current))
            current = []
        else:
            current.append(ch)
    parts.append("".join(current))
    return parts


def _narrow_literal(operand: Expression, other: Expression) -> Any:
    """Spark's ``DecimalPrecision`` rule: an integral literal next to a decimal uses its own digits.

    ``price / 100`` is ``decimal / decimal(3,0)``, not ``decimal / decimal(10,0)``.
    """
    if (
        isinstance(operand, Literal)
        and isinstance(operand.data_type, (ByteType, ShortType, IntegerType, LongType))
        and isinstance(other.data_type, DecimalType)
        and operand.value is not None
    ):
        return coercion.literal_decimal_type(operand.value)
    return operand.data_type


def _with_cast(resolved: Expression, target_dt: Any) -> Expression:
    """Wrap ``resolved`` in a strict :class:`Cast` to ``target_dt`` (or return it unchanged)."""
    if target_dt is None:
        return resolved
    cast = Cast(resolved, target_dt, strict=True)
    cast.data_type = target_dt
    return cast
