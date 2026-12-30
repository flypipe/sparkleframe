"""Unit tests for the evaluate phase: run resolved trees over sample rows."""

import pytest
from sparkleframe.python.types import DoubleType, IntegerType, LongType, StringType, StructField, StructType

import sparkleframe.python.functions as F
from sparkleframe.python.ast.analyzer import analyze
from sparkleframe.python.ast.evaluator import evaluate
from sparkleframe.python.ast.expressions import (
    Alias,
    AttributeReference,
    BinaryExpression,
    Cast,
    Literal,
    Star,
)


def _schema(*fields):
    return StructType([StructField(name, dtype) for name, dtype in fields])


class TestEvaluate:
    def test_attribute_reference_reads_field(self):
        rows = [{"a": 1}, {"a": 2}]
        assert evaluate(AttributeReference("a"), rows) == [1, 2]

    def test_literal_broadcasts(self):
        rows = [{"a": 1}, {"a": 2}]
        assert evaluate(Literal(7), rows) == [7, 7]

    def test_col_plus_col(self):
        rows = [{"a": 1, "b": 10}, {"a": 2, "b": 20}]
        resolved = analyze(
            BinaryExpression("+", AttributeReference("a"), AttributeReference("b")),
            _schema(("a", IntegerType()), ("b", IntegerType())),
        )
        assert evaluate(resolved, rows) == [11, 22]

    def test_alias_passthrough(self):
        rows = [{"a": 5}]
        assert evaluate(Alias(AttributeReference("a"), "x"), rows) == [5]

    def test_cast_string_to_double(self):
        rows = [{"s": "3.14"}, {"s": "0.5"}]
        assert evaluate(Cast(AttributeReference("s"), DoubleType(), strict=True), rows) == [3.14, 0.5]

    def test_cast_numeric_widening(self):
        rows = [{"a": 1}, {"a": 2}]
        assert evaluate(Cast(AttributeReference("a"), LongType(), strict=True), rows) == [1, 2]

    def test_double_plus_string_resolved(self):
        rows = [{"d": 1.0, "s": "3.14"}, {"d": 2.5, "s": "0.5"}]
        resolved = analyze(
            BinaryExpression("+", AttributeReference("d"), AttributeReference("s")),
            _schema(("d", DoubleType()), ("s", StringType())),
        )
        assert evaluate(resolved, rows) == [pytest.approx(4.14), pytest.approx(3.0)]

    def test_null_operand_yields_null(self):
        rows = [{"a": None, "b": 1}]
        resolved = analyze(
            BinaryExpression("+", AttributeReference("a"), AttributeReference("b")),
            _schema(("a", IntegerType()), ("b", IntegerType())),
        )
        assert evaluate(resolved, rows) == [None]

    def test_unsupported_node_raises(self):
        with pytest.raises(NotImplementedError):
            evaluate(Star(), [{"a": 1}])


class TestConstantCalls:
    """A function call whose arguments are all literals is evaluated once per query, on the first row reaching it."""

    def _resolved(self, column):
        return analyze(column._expr, _schema(("a", IntegerType())))

    def test_evaluated_once_for_all_rows(self):
        table = F.create_map(F.lit("k"), F.lit(1))
        first, second = evaluate(self._resolved(table), [{"a": 1}, {"a": 2}])
        assert first == {"k": 1}
        assert first is second

    def test_marks_only_calls_that_depend_on_no_row(self):
        assert self._resolved(F.concat(F.lit("x"), F.lit("y"))).constant
        assert self._resolved(F.concat(F.lit("x"), F.lower(F.lit("Y")))).constant
        assert not self._resolved(F.concat(F.lit("x"), F.col("a"))).constant

    @pytest.mark.parametrize("function", [F.rand, F.uuid, F.monotonically_increasing_id])
    def test_non_deterministic_calls_vary_by_row(self, function):
        expr = self._resolved(F.concat(F.lit("x"), function().cast("string")))
        assert not expr.constant
        first, second = evaluate(expr, [{"a": 1}, {"a": 2}])
        assert first != second

    def test_error_raises_only_when_a_row_reaches_it(self):
        duplicated = F.create_map(F.lit("k"), F.lit(1), F.lit("k"), F.lit(2))
        expr = self._resolved(F.when(F.col("a") == 1, duplicated["k"]).otherwise(F.lit(0)))
        assert evaluate(expr, [{"a": 2}, {"a": 3}]) == [0, 0]
        with pytest.raises(ValueError, match="DUPLICATED_MAP_KEY"):
            evaluate(expr, [{"a": 2}, {"a": 1}])
