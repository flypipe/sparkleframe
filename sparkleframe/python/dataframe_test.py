"""Unit tests for ``DataFrame``: the constructor stores state; every action is a slot that raises.

Scope rules for this file:
- Tests the orchestration contract that only ``select`` owns: projection, output order,
  output names, resolved output dtypes, argument handling, and unimplemented slots.
- Does NOT re-assert arithmetic or coercion *values* — those are owned by ``evaluator_test``,
  ``coercion_test``, and the engine-vs-Spark ``arithmetic_parity_test`` (which is strictly
  stronger than a colocated value assertion).
- Fixtures use ≥2 columns whenever a property could otherwise pass vacuously.
"""

import pytest
from sparkleframe.python.types import IntegerType, LongType, StructField, StructType

import sparkleframe.python.functions as F
from sparkleframe.python.ast.analyzer import AnalysisException
from sparkleframe.python.dataframe import DataFrame


class TestDataFrameConstruction:
    def test_stores_tuple_rows_and_schema(self):
        schema = StructType([StructField("a", IntegerType()), StructField("b", IntegerType())])
        rows = [(1, 2), (3, 4)]
        df = DataFrame(rows, schema=schema)
        assert df._rows == rows
        assert df._schema is schema

    def test_dict_rows_are_ordered_by_schema(self):
        schema = StructType([StructField("a", IntegerType()), StructField("b", IntegerType())])
        df = DataFrame([{"b": 2, "a": 1}], schema=schema)
        assert df._rows == [(1, 2)]

    def test_names_only_schema_infers_types(self):
        df = DataFrame([(1, "x")], schema=["n", "s"])
        assert df.dtypes == [("n", "bigint"), ("s", "string")]

    def test_none_data_becomes_empty(self):
        df = DataFrame(None)
        assert df._rows == []
        assert df._schema is None


class TestToRecords:
    def test_to_records_zips_schema_field_names_to_row_tuples(self):
        schema = StructType([StructField("a", IntegerType()), StructField("b", IntegerType())])
        df = DataFrame([(1, 10), (2, 20)], schema)
        assert df.to_records() == [{"a": 1, "b": 10}, {"a": 2, "b": 20}]


class TestSelectOrchestration:
    """``select`` owns: projection, output order, output names, output dtypes, arg handling.

    Value-level correctness is owned by ``arithmetic_parity_test`` (vs real Spark) and the
    AST-phase unit tests. These tests must not re-assert arithmetic or coercion values.
    """

    @staticmethod
    def _three_col_int_df() -> DataFrame:
        schema = StructType(
            [
                StructField("a", IntegerType()),
                StructField("b", IntegerType()),
                StructField("c", IntegerType()),
            ]
        )
        return DataFrame([(1, 10, 100), (2, 20, 200)], schema)

    def test_select_subset_drops_unreferenced_columns(self):
        out = self._three_col_int_df().select("a", "c")
        assert [f.name for f in out._schema.fields] == ["a", "c"]
        assert out.to_records() == [{"a": 1, "c": 100}, {"a": 2, "c": 200}]

    def test_select_output_order_follows_select_args_not_schema_order(self):
        out = self._three_col_int_df().select("c", "a")
        assert [f.name for f in out._schema.fields] == ["c", "a"]

    def test_select_single_string_arg_projects_named_column(self):
        out = self._three_col_int_df().select("b")
        assert [f.name for f in out._schema.fields] == ["b"]
        assert out.to_records() == [{"b": 10}, {"b": 20}]

    def test_select_alias_overrides_field_name_in_output_schema(self):
        out = self._three_col_int_df().select(F.col("a").alias("x"), "b")
        assert [f.name for f in out._schema.fields] == ["x", "b"]

    def test_select_mixes_expression_and_bare_column(self):
        out = self._three_col_int_df().select((F.col("a") + F.col("b")).alias("sum"), "c")
        assert [f.name for f in out._schema.fields] == ["sum", "c"]

    def test_select_resolves_output_dtype_from_analyze(self):
        """Int + Long → Long: proves ``select`` actually ran the analyze phase.

        The *value* of the sum is owned by parity / evaluator tests. We only assert dtype
        resolution here, and we pick a coercion case (Int+Long) distinct from coercion_test's
        primary table so this isn't a duplicate of that file either.
        """
        schema = StructType([StructField("i", IntegerType()), StructField("l", LongType())])
        df = DataFrame([(1, 2)], schema)
        out = df.select((F.col("i") + F.col("l")).alias("r"))
        assert isinstance(out._schema["r"].dataType, LongType)

    def test_select_accepts_a_list_of_names(self):
        out = self._three_col_int_df().select(["c", "a"])
        assert out.columns == ["c", "a"]

    def test_select_non_column_arg_raises(self):
        with pytest.raises(TypeError, match="NOT_LIST_OF_COLUMN_OR_STR"):
            self._three_col_int_df().select(5)


class TestCopiedColumns:
    """Columns a projection copies skip the analyzer; they must keep its name, type and lineage rules."""

    _SCHEMA = StructType([StructField("a", IntegerType(), False), StructField("B", LongType(), True, {"k": 1})])

    def test_copied_and_computed_columns_keep_their_order(self):
        out = DataFrame([(1, 2)], self._SCHEMA).select("B", (F.col("a") + 1).alias("next"), F.col("a").alias("x"))
        assert out.columns == ["B", "next", "x"]
        assert out._rows == [(2, 2, 1)]

    def test_copied_fields_are_nullable_and_drop_metadata(self):
        out = DataFrame([(1, 2)], self._SCHEMA).withColumn("c", F.lit(1))
        assert [(f.name, f.nullable, f.metadata) for f in out.schema.fields] == [
            ("a", True, {}),
            ("B", True, {}),
            ("c", True, {}),
        ]

    def test_with_column_replaces_in_place_whatever_the_case(self):
        out = DataFrame([(1, 2)], self._SCHEMA).withColumn("b", F.col("a"))
        assert out.columns == ["a", "b"]
        assert out._rows == [(1, 1)]

    def test_plain_copy_keeps_the_source_reference_and_an_alias_drops_it(self):
        df = DataFrame([(1, 2)], self._SCHEMA)
        kept, aliased = df.select("a"), df.select(F.col("a").alias("a"))
        assert df._plan_id in kept._plan_sets[0]
        assert df._plan_id not in aliased._plan_sets[0]

    def test_repeated_name_stays_ambiguous(self):
        df = DataFrame([(1, 2)], self._SCHEMA)
        both = df.crossJoin(DataFrame([(3, 4)], self._SCHEMA))
        with pytest.raises(AnalysisException, match="AMBIGUOUS_REFERENCE"):
            both.select("a")

    def test_frame_without_a_schema_raises_the_analysis_error(self):
        with pytest.raises(AnalysisException, match="no schema in hand"):
            DataFrame(None).select("a")
