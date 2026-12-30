"""Shared Spark-parity tests for window functions: ranking (``row_number`` / ``dense_rank``), offset (``lag``)
and aggregates over window frames (``sum`` / ``last``).

Mirrors the datahub nba pipeline usage: ``Window.partitionBy(...).orderBy(<1..3 sort keys>)`` with
``.desc()`` / ``.desc_nulls_last()`` / ``.asc_nulls_last()``, followed by the ``rn == 1`` pick-one
filter. Spark gives no order guarantee among ties for ``row_number``, so ``row_number`` cases use
sort keys that are unique within each partition, and ties are exercised with ``dense_rank``.

``Window`` is reached through the engine adapter (``engine.Window``), like ``engine.functions``.
"""

import pyspark.sql.functions as SF
import pytest
from pyspark.sql import Window as SparkWindow
from pyspark.sql.types import BooleanType as SparkBooleanType
from pyspark.sql.types import DoubleType as SparkDoubleType
from pyspark.sql.types import LongType as SparkLongType
from pyspark.sql.types import StringType as SparkStringType
from pyspark.sql.types import StructField as SparkStructField
from pyspark.sql.types import StructType as SparkStructType

from sparkleframe.tests.parity.oracle import assert_matches_spark

_LONG = SparkLongType()
_STR = SparkStringType()


def _schema(*fields):
    return SparkStructType([SparkStructField(name, dtype, True) for name, dtype in fields])


def _sort_key(functions, name: str, ordering: str):
    """``F.col(name).<ordering>()`` for either side (``ordering`` is a Column sort-method name)."""
    return getattr(functions.col(name), ordering)()


# Unique (ts) per partition so row_number is deterministic; includes a null partition key.
_EVENTS_SCHEMA = _schema(("grp", _STR), ("ts", _LONG), ("val", _STR))
_EVENTS_ROWS = [
    ("a", 1, "a1"),
    ("a", 3, "a3"),
    ("a", 2, "a2"),
    ("b", 10, "b10"),
    ("b", 5, "b5"),
    ("c", 7, "c7"),
    (None, 4, "n4"),
    (None, 8, "n8"),
]


# ----------------------------------------------------------------------------- #
# row_number: partition + order, pick-one, multi-key
# ----------------------------------------------------------------------------- #


@pytest.mark.feature("window.row_number.partition_and_order")
@pytest.mark.parametrize("ordering", ["asc", "desc"])
def test_row_number_partition_and_order(engine, spark, ordering):
    F, W = engine.functions, engine.Window
    actual = engine.build_df(_EVENTS_ROWS, _EVENTS_SCHEMA).withColumn(
        "rn", F.row_number().over(W.partitionBy("grp").orderBy(_sort_key(F, "ts", ordering)))
    )
    expected = spark.createDataFrame(_EVENTS_ROWS, _EVENTS_SCHEMA).withColumn(
        "rn", SF.row_number().over(SparkWindow.partitionBy("grp").orderBy(_sort_key(SF, "ts", ordering)))
    )
    assert_matches_spark(actual, expected, engine)

    # Malformed: ordering by a column that does not exist is an analysis error in Spark.
    with pytest.raises(Exception, match="UNRESOLVED_COLUMN"):
        spark.createDataFrame(_EVENTS_ROWS, _EVENTS_SCHEMA).withColumn(
            "rn", SF.row_number().over(SparkWindow.partitionBy("grp").orderBy(SF.col("missing")))
        ).collect()
    with pytest.raises(Exception):
        engine.to_records(
            engine.build_df(_EVENTS_ROWS, _EVENTS_SCHEMA).withColumn(
                "rn", F.row_number().over(W.partitionBy("grp").orderBy(F.col("missing")))
            )
        )


@pytest.mark.feature("window.row_number.partition_and_order")
def test_row_number_pick_one_latest_per_partition(engine, spark):
    F, W = engine.functions, engine.Window
    actual = (
        engine.build_df(_EVENTS_ROWS, _EVENTS_SCHEMA)
        .withColumn("rn", F.row_number().over(W.partitionBy("grp").orderBy(F.col("ts").desc())))
        .filter(F.col("rn") == 1)
        .drop("rn")
    )
    expected = (
        spark.createDataFrame(_EVENTS_ROWS, _EVENTS_SCHEMA)
        .withColumn("rn", SF.row_number().over(SparkWindow.partitionBy("grp").orderBy(SF.col("ts").desc())))
        .filter(SF.col("rn") == 1)
        .drop("rn")
    )
    assert_matches_spark(actual, expected, engine)

    # Malformed: partitioning by a column that does not exist is an analysis error in Spark.
    with pytest.raises(Exception, match="UNRESOLVED_COLUMN"):
        spark.createDataFrame(_EVENTS_ROWS, _EVENTS_SCHEMA).withColumn(
            "rn", SF.row_number().over(SparkWindow.partitionBy("missing").orderBy(SF.col("ts").desc()))
        ).collect()
    with pytest.raises(Exception):
        engine.to_records(
            engine.build_df(_EVENTS_ROWS, _EVENTS_SCHEMA).withColumn(
                "rn", F.row_number().over(W.partitionBy("missing").orderBy(F.col("ts").desc()))
            )
        )


# Multi-key: ties on k1 broken by k2 (desc), remaining ties broken by k3 -> unique per partition.
_MULTI_SCHEMA = _schema(("p1", _STR), ("p2", _LONG), ("k1", _LONG), ("k2", _LONG), ("k3", _STR))
_MULTI_ROWS = [
    ("x", 1, 1, 5, "a"),
    ("x", 1, 1, 5, "b"),
    ("x", 1, 1, 9, "c"),
    ("x", 1, 2, 1, "d"),
    ("x", 2, 1, 1, "e"),
    ("x", 2, 1, 2, "f"),
    ("y", 1, 3, 3, "g"),
    (None, None, 1, 1, "h"),
    (None, None, 1, 2, "i"),
]


@pytest.mark.feature("window.row_number.partition_and_order")
@pytest.mark.parametrize(
    "orderings",
    [("asc",), ("asc", "desc"), ("asc", "desc", "asc"), ("desc_nulls_last", "asc_nulls_last", "desc")],
    ids=lambda o: "-".join(o),
)
def test_row_number_multi_key_ordering(engine, spark, orderings):
    F, W = engine.functions, engine.Window
    keys = ["k1", "k2", "k3"][: len(orderings)]
    # With fewer than 3 keys some (k1, k2) ties remain; pick-one is only asserted when keys are unique.
    actual_w = W.partitionBy("p1", "p2").orderBy(*[_sort_key(F, k, o) for k, o in zip(keys, orderings)])
    spark_w = SparkWindow.partitionBy("p1", "p2").orderBy(*[_sort_key(SF, k, o) for k, o in zip(keys, orderings)])
    actual = engine.build_df(_MULTI_ROWS, _MULTI_SCHEMA).withColumn("rn", F.row_number().over(actual_w))
    expected = spark.createDataFrame(_MULTI_ROWS, _MULTI_SCHEMA).withColumn("rn", SF.row_number().over(spark_w))
    if len(keys) == 3:
        assert_matches_spark(actual, expected, engine)
        assert_matches_spark(
            actual.filter(F.col("rn") == 1).drop("rn"), expected.filter(SF.col("rn") == 1).drop("rn"), engine
        )
    else:
        # Ties among the sort keys: only the multiset of (partition, rn) is deterministic.
        assert_matches_spark(actual.select("p1", "p2", "rn"), expected.select("p1", "p2", "rn"), engine)

    # Malformed: one of the sort keys does not exist.
    with pytest.raises(Exception, match="UNRESOLVED_COLUMN"):
        spark.createDataFrame(_MULTI_ROWS, _MULTI_SCHEMA).withColumn(
            "rn", SF.row_number().over(SparkWindow.partitionBy("p1").orderBy(SF.col("k1"), SF.col("nope").desc()))
        ).collect()
    with pytest.raises(Exception):
        engine.to_records(
            engine.build_df(_MULTI_ROWS, _MULTI_SCHEMA).withColumn(
                "rn", F.row_number().over(W.partitionBy("p1").orderBy(F.col("k1"), F.col("nope").desc()))
            )
        )


# ----------------------------------------------------------------------------- #
# dense_rank: ties (including tied null sort keys and a null partition)
# ----------------------------------------------------------------------------- #

_TIES_SCHEMA = _schema(("grp", _STR), ("score", _LONG), ("val", _STR))
_TIES_ROWS = [
    ("a", 10, "a1"),
    ("a", 10, "a2"),
    ("a", 7, "a3"),
    ("a", 7, "a4"),
    ("a", 3, "a5"),
    ("b", 5, "b1"),
    ("b", None, "b2"),
    ("b", None, "b3"),
    (None, 1, "n1"),
    (None, 1, "n2"),
    (None, 2, "n3"),
]


@pytest.mark.feature("window.dense_rank.ties")
@pytest.mark.parametrize("ordering", ["asc", "desc", "desc_nulls_last", "asc_nulls_last"])
def test_dense_rank_ties(engine, spark, ordering):
    F, W = engine.functions, engine.Window
    actual = engine.build_df(_TIES_ROWS, _TIES_SCHEMA).withColumn(
        "dr", F.dense_rank().over(W.partitionBy("grp").orderBy(_sort_key(F, "score", ordering)))
    )
    expected = spark.createDataFrame(_TIES_ROWS, _TIES_SCHEMA).withColumn(
        "dr", SF.dense_rank().over(SparkWindow.partitionBy("grp").orderBy(_sort_key(SF, "score", ordering)))
    )
    assert_matches_spark(actual, expected, engine)
    # dense_rank == 1 keeps every row tied for first (deterministic, unlike row_number).
    assert_matches_spark(actual.filter(F.col("dr") == 1), expected.filter(SF.col("dr") == 1), engine)

    # Malformed: dense_rank without ORDER BY is rejected by Spark's analyzer.
    with pytest.raises(Exception, match="requires window to be ordered"):
        spark.createDataFrame(_TIES_ROWS, _TIES_SCHEMA).withColumn(
            "dr", SF.dense_rank().over(SparkWindow.partitionBy("grp"))
        ).collect()
    with pytest.raises(Exception):
        engine.to_records(
            engine.build_df(_TIES_ROWS, _TIES_SCHEMA).withColumn("dr", F.dense_rank().over(W.partitionBy("grp")))
        )


@pytest.mark.feature("window.dense_rank.ties")
def test_dense_rank_ties_multi_key(engine, spark):
    F, W = engine.functions, engine.Window
    actual = engine.build_df(_MULTI_ROWS, _MULTI_SCHEMA).withColumn(
        "dr", F.dense_rank().over(W.partitionBy("p1", "p2").orderBy(F.col("k1"), F.col("k2").desc()))
    )
    expected = spark.createDataFrame(_MULTI_ROWS, _MULTI_SCHEMA).withColumn(
        "dr", SF.dense_rank().over(SparkWindow.partitionBy("p1", "p2").orderBy(SF.col("k1"), SF.col("k2").desc()))
    )
    assert_matches_spark(actual, expected, engine)

    # Malformed: an ORDER BY key that does not exist.
    with pytest.raises(Exception, match="UNRESOLVED_COLUMN"):
        spark.createDataFrame(_MULTI_ROWS, _MULTI_SCHEMA).withColumn(
            "dr", SF.dense_rank().over(SparkWindow.partitionBy("p1").orderBy(SF.col("nope")))
        ).collect()
    with pytest.raises(Exception):
        engine.to_records(
            engine.build_df(_MULTI_ROWS, _MULTI_SCHEMA).withColumn(
                "dr", F.dense_rank().over(W.partitionBy("p1").orderBy(F.col("nope")))
            )
        )


# ----------------------------------------------------------------------------- #
# Null ordering of sort keys
# ----------------------------------------------------------------------------- #

# One null sort key per partition, other keys unique -> row_number is deterministic under every null ordering.
_NULLS_SCHEMA = _schema(("grp", _STR), ("ts", _LONG), ("val", _STR))
_NULLS_ROWS = [
    ("a", 2, "a2"),
    ("a", None, "a_null"),
    ("a", 5, "a5"),
    ("a", 1, "a1"),
    ("b", None, "b_null"),
    ("b", 9, "b9"),
    ("c", None, "c_null"),
    (None, None, "n_null"),
    (None, 3, "n3"),
]

_NULL_ORDERINGS = ["asc", "desc", "asc_nulls_first", "asc_nulls_last", "desc_nulls_first", "desc_nulls_last"]


@pytest.mark.feature("window.order_by.desc_nulls_last")
@pytest.mark.parametrize("ordering", _NULL_ORDERINGS)
def test_order_by_null_ordering_row_number(engine, spark, ordering):
    F, W = engine.functions, engine.Window
    actual = engine.build_df(_NULLS_ROWS, _NULLS_SCHEMA).withColumn(
        "rn", F.row_number().over(W.partitionBy("grp").orderBy(_sort_key(F, "ts", ordering)))
    )
    expected = spark.createDataFrame(_NULLS_ROWS, _NULLS_SCHEMA).withColumn(
        "rn", SF.row_number().over(SparkWindow.partitionBy("grp").orderBy(_sort_key(SF, "ts", ordering)))
    )
    assert_matches_spark(actual, expected, engine)
    # Pick-one: whether the null row wins depends entirely on the null ordering.
    assert_matches_spark(actual.filter(F.col("rn") == 1), expected.filter(SF.col("rn") == 1), engine)

    # Malformed: sorting a missing column with the same null ordering.
    with pytest.raises(Exception, match="UNRESOLVED_COLUMN"):
        spark.createDataFrame(_NULLS_ROWS, _NULLS_SCHEMA).withColumn(
            "rn", SF.row_number().over(SparkWindow.partitionBy("grp").orderBy(_sort_key(SF, "missing", ordering)))
        ).collect()
    with pytest.raises(Exception):
        engine.to_records(
            engine.build_df(_NULLS_ROWS, _NULLS_SCHEMA).withColumn(
                "rn", F.row_number().over(W.partitionBy("grp").orderBy(_sort_key(F, "missing", ordering)))
            )
        )


@pytest.mark.feature("window.order_by.desc_nulls_last")
def test_order_by_desc_nulls_last_then_asc_nulls_last(engine, spark):
    # Two keys, nulls in both: (k1 desc_nulls_last, k2 asc_nulls_last, k3 desc) is unique per partition.
    F, W = engine.functions, engine.Window
    schema = _schema(("grp", _STR), ("k1", _LONG), ("k2", _LONG), ("k3", _STR))
    rows = [
        ("a", None, None, "a"),
        ("a", None, 1, "b"),
        ("a", 2, None, "c"),
        ("a", 2, 1, "d"),
        ("a", 2, 1, "e"),
        ("a", 3, 0, "f"),
        ("b", None, None, "g"),
        ("b", None, None, "h"),
        (None, 1, None, "i"),
        (None, 1, 4, "j"),
    ]
    actual_w = W.partitionBy("grp").orderBy(
        F.col("k1").desc_nulls_last(), F.col("k2").asc_nulls_last(), F.col("k3").desc()
    )
    spark_w = SparkWindow.partitionBy("grp").orderBy(
        SF.col("k1").desc_nulls_last(), SF.col("k2").asc_nulls_last(), SF.col("k3").desc()
    )
    actual = engine.build_df(rows, schema).withColumn("rn", F.row_number().over(actual_w))
    expected = spark.createDataFrame(rows, schema).withColumn("rn", SF.row_number().over(spark_w))
    assert_matches_spark(actual, expected, engine)
    assert_matches_spark(
        actual.filter(F.col("rn") == 1).drop("rn"), expected.filter(SF.col("rn") == 1).drop("rn"), engine
    )

    # Malformed: row_number over a spec with partition only (null ordering never applied) must raise.
    with pytest.raises(Exception, match="requires window to be ordered"):
        spark_df = spark.createDataFrame(rows, schema)
        spark_df.withColumn("rn", SF.row_number().over(SparkWindow.partitionBy("grp"))).collect()
    with pytest.raises(Exception):
        engine.to_records(engine.build_df(rows, schema).withColumn("rn", F.row_number().over(W.partitionBy("grp"))))


# ----------------------------------------------------------------------------- #
# Ranking without ORDER BY
# ----------------------------------------------------------------------------- #


@pytest.mark.feature("window.row_number.without_order_raises")
@pytest.mark.parametrize("fn", ["row_number", "dense_rank"])
def test_ranking_without_order_raises(engine, spark, fn):
    F, W = engine.functions, engine.Window

    # Valid: the same function with an ORDER BY (and a global, unpartitioned window) works.
    actual = engine.build_df(_EVENTS_ROWS, _EVENTS_SCHEMA).withColumn(
        "r", getattr(F, fn)().over(W.orderBy(F.col("ts").desc()))
    )
    expected = spark.createDataFrame(_EVENTS_ROWS, _EVENTS_SCHEMA).withColumn(
        "r", getattr(SF, fn)().over(SparkWindow.orderBy(SF.col("ts").desc()))
    )
    assert_matches_spark(actual, expected, engine)

    # Malformed: partitioned window with no ORDER BY.
    with pytest.raises(Exception, match="requires window to be ordered"):
        spark.createDataFrame(_EVENTS_ROWS, _EVENTS_SCHEMA).withColumn(
            "r", getattr(SF, fn)().over(SparkWindow.partitionBy("grp"))
        ).collect()
    with pytest.raises(Exception):
        engine.to_records(
            engine.build_df(_EVENTS_ROWS, _EVENTS_SCHEMA).withColumn("r", getattr(F, fn)().over(W.partitionBy("grp")))
        )

    # Malformed: multi-column partition, still no ORDER BY.
    with pytest.raises(Exception, match="requires window to be ordered"):
        spark.createDataFrame(_EVENTS_ROWS, _EVENTS_SCHEMA).withColumn(
            "r", getattr(SF, fn)().over(SparkWindow.partitionBy("grp", "val"))
        ).collect()
    with pytest.raises(Exception):
        engine.to_records(
            engine.build_df(_EVENTS_ROWS, _EVENTS_SCHEMA).withColumn(
                "r", getattr(F, fn)().over(W.partitionBy("grp", "val"))
            )
        )


# ----------------------------------------------------------------------------- #
# Aggregates over window frames
# ----------------------------------------------------------------------------- #

# Ties on ``t`` within partition ``a`` (RANGE peers), nulls in ``v``, and a null partition key.
_AGG_SCHEMA = _schema(("g", _STR), ("t", _LONG), ("v", _LONG), ("d", SparkDoubleType()))
_AGG_ROWS = [
    ("a", 1, None, 1.5),
    ("a", 2, 10, None),
    ("a", 2, 4, 3.0),
    ("a", 3, None, 2.5),
    ("b", 1, 5, 0.5),
    ("b", 4, 6, None),
    (None, 1, 7, 1.0),
]


@pytest.mark.feature("window.aggregate.default_frame")
@pytest.mark.parametrize("ordered", [True, False], ids=["ordered", "unordered"])
def test_aggregate_over_default_frame(engine, spark, ordered):
    """Ordered: RANGE BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW (ties are peers); unordered: the partition."""
    F, W = engine.functions, engine.Window
    actual_w = W.partitionBy("g").orderBy("t") if ordered else W.partitionBy("g")
    spark_w = SparkWindow.partitionBy("g").orderBy("t") if ordered else SparkWindow.partitionBy("g")
    actual = engine.build_df(_AGG_ROWS, _AGG_SCHEMA).select(
        "g", "t", "v", F.sum("v").over(actual_w).alias("s"), F.sum("d").over(actual_w).alias("sd")
    )
    expected = spark.createDataFrame(_AGG_ROWS, _AGG_SCHEMA).select(
        "g", "t", "v", SF.sum("v").over(spark_w).alias("s"), SF.sum("d").over(spark_w).alias("sd")
    )
    assert_matches_spark(actual, expected, engine)

    # Malformed: summing a column that does not exist is an analysis error.
    with pytest.raises(Exception, match="UNRESOLVED_COLUMN"):
        spark.createDataFrame(_AGG_ROWS, _AGG_SCHEMA).select(SF.sum("nope").over(spark_w)).collect()
    with pytest.raises(Exception):
        engine.to_records(engine.build_df(_AGG_ROWS, _AGG_SCHEMA).select(F.sum("nope").over(actual_w)))


# Unique ``t`` per partition, so every ROWS frame is deterministic.
_ROWS_FRAME_ROWS = [
    ("a", 1, None, 1.5),
    ("a", 2, 10, None),
    ("a", 3, None, 2.5),
    ("a", 4, 4, 3.0),
    ("b", 1, 5, 0.5),
    (None, 1, 7, 1.0),
]
_UNBOUNDED_PRECEDING = -(2**63)
_UNBOUNDED_FOLLOWING = 2**63 - 1


@pytest.mark.feature("window.aggregate.rows_frame")
@pytest.mark.parametrize(
    "start,end",
    [(_UNBOUNDED_PRECEDING, -1), (_UNBOUNDED_PRECEDING, 0), (-1, 1), (0, _UNBOUNDED_FOLLOWING), (1, 2)],
    ids=["preceding_rows", "running", "neighbours", "current_to_end", "following_rows"],
)
def test_aggregates_over_rows_frame(engine, spark, start, end):
    F, W = engine.functions, engine.Window
    actual_w = W.partitionBy("g").orderBy("t").rowsBetween(start, end)
    spark_w = SparkWindow.partitionBy("g").orderBy("t").rowsBetween(start, end)
    actual = engine.build_df(_ROWS_FRAME_ROWS, _AGG_SCHEMA).select(
        "g",
        "t",
        F.sum("v").over(actual_w).alias("s"),
        F.last("v").over(actual_w).alias("l"),
        F.last("v", ignorenulls=True).over(actual_w).alias("l_ign"),
        F.first("d", ignorenulls=True).over(actual_w).alias("f_ign"),
        F.count("v").over(actual_w).alias("c"),
    )
    expected = spark.createDataFrame(_ROWS_FRAME_ROWS, _AGG_SCHEMA).select(
        "g",
        "t",
        SF.sum("v").over(spark_w).alias("s"),
        SF.last("v").over(spark_w).alias("l"),
        SF.last("v", ignorenulls=True).over(spark_w).alias("l_ign"),
        SF.first("d", ignorenulls=True).over(spark_w).alias("f_ign"),
        SF.count("v").over(spark_w).alias("c"),
    )
    assert_matches_spark(actual, expected, engine)


@pytest.mark.feature("window.aggregate.rows_frame")
def test_frame_lower_bound_above_upper_raises(engine, spark):
    F, W = engine.functions, engine.Window
    with pytest.raises(Exception, match="SPECIFIED_WINDOW_FRAME_WRONG_COMPARISON"):
        spark.createDataFrame(_ROWS_FRAME_ROWS, _AGG_SCHEMA).select(
            SF.sum("v").over(SparkWindow.partitionBy("g").orderBy("t").rowsBetween(1, -1))
        ).collect()
    with pytest.raises(Exception, match="SPECIFIED_WINDOW_FRAME_WRONG_COMPARISON"):
        engine.to_records(
            engine.build_df(_ROWS_FRAME_ROWS, _AGG_SCHEMA).select(
                F.sum("v").over(W.partitionBy("g").orderBy("t").rowsBetween(1, -1))
            )
        )


@pytest.mark.feature("window.aggregate.last_struct_as_of_lookup")
def test_last_struct_over_preceding_rows_as_of_lookup(engine, spark):
    """An as-of lookup: value rows and date markers in one time-ordered sequence per
    entity (a marker before a row of the same time), each marker taking the latest non-null struct before it."""
    F, W = engine.functions, engine.Window
    schema = _schema(("id", _STR), ("at", _LONG), ("is_marker", SparkBooleanType()), ("v", _LONG), ("d", _STR))
    rows = [
        ("p1", 1, False, 10, "x"),
        ("p1", 3, False, None, None),
        ("p1", 3, True, None, None),
        ("p1", 5, True, None, None),
        ("p1", 5, False, 20, "y"),
        ("p1", 9, True, None, None),
        ("p2", 2, True, None, None),
        ("p2", 4, False, 1, None),
        ("p2", 6, True, None, None),
    ]

    def lookup(functions, window, df):
        row = functions.when(~functions.col("is_marker"), functions.struct("v", "d"))
        spec = (
            window.partitionBy("id")
            .orderBy(functions.col("at"), functions.col("is_marker").cast("boolean").desc())
            .rowsBetween(window.unboundedPreceding, -1)
        )
        latest = functions.last(row, ignorenulls=True).over(spec)
        return (
            df.select(
                "id",
                "at",
                "is_marker",
                latest.alias("latest"),
                latest.getField("v").alias("v"),
                functions.last("d", ignorenulls=True).over(spec).alias("d"),
            )
            .filter(functions.col("is_marker") & functions.col("latest").isNotNull())
            .select("id", "at", "v", "d")
        )

    actual = lookup(F, W, engine.build_df(rows, schema))
    expected = lookup(SF, SparkWindow, spark.createDataFrame(rows, schema))
    assert_matches_spark(actual, expected, engine)


# ----------------------------------------------------------------------------- #
# lag
# ----------------------------------------------------------------------------- #


@pytest.mark.feature("window.lag")
@pytest.mark.parametrize("offset,default", [(1, None), (2, -1), (-1, 0)], ids=["previous", "two_back", "next"])
def test_lag(engine, spark, offset, default):
    F, W = engine.functions, engine.Window
    actual = engine.build_df(_ROWS_FRAME_ROWS, _AGG_SCHEMA).select(
        "g", "t", F.lag("v", offset, default).over(W.partitionBy("g").orderBy("t")).alias("prev")
    )
    expected = spark.createDataFrame(_ROWS_FRAME_ROWS, _AGG_SCHEMA).select(
        "g", "t", SF.lag("v", offset, default).over(SparkWindow.partitionBy("g").orderBy("t")).alias("prev")
    )
    assert_matches_spark(actual, expected, engine)


@pytest.mark.feature("window.lag")
def test_lag_malformed_raises(engine, spark):
    F, W = engine.functions, engine.Window
    spark_df = spark.createDataFrame(_ROWS_FRAME_ROWS, _AGG_SCHEMA)
    df = engine.build_df(_ROWS_FRAME_ROWS, _AGG_SCHEMA)
    # No ORDER BY.
    with pytest.raises(Exception, match="requires window to be ordered"):
        spark_df.select(SF.lag("v").over(SparkWindow.partitionBy("g"))).collect()
    with pytest.raises(Exception, match="requires window to be ordered"):
        engine.to_records(df.select(F.lag("v").over(W.partitionBy("g"))))
    # An explicit frame.
    with pytest.raises(Exception, match="Cannot specify window frame for lag function"):
        spark_df.select(SF.lag("v").over(SparkWindow.partitionBy("g").orderBy("t").rowsBetween(-5, 0))).collect()
    with pytest.raises(Exception, match="Cannot specify window frame for lag function"):
        engine.to_records(df.select(F.lag("v").over(W.partitionBy("g").orderBy("t").rowsBetween(-5, 0))))
    # A default that can't be cast to the column's type (ANSI cast).
    with pytest.raises(Exception, match="CAST_INVALID_INPUT"):
        spark_df.select(SF.lag("v", 1, "x").over(SparkWindow.partitionBy("g").orderBy("t"))).collect()
    with pytest.raises(Exception, match="CAST_INVALID_INPUT"):
        engine.to_records(df.select(F.lag("v", 1, "x").over(W.partitionBy("g").orderBy("t"))))


@pytest.mark.feature("window.many_functions_over_equal_specs")
def test_many_functions_over_equal_specs_against_spark(engine, spark):
    """Functions of one projection over the same window, and over ones that differ only in direction or partition."""

    def build(M, W):
        ascending = W.partitionBy("grp").orderBy("ts").rowsBetween(W.unboundedPreceding, 0)
        return [
            M.col("grp"),
            M.col("ts"),
            M.sum("ts").over(ascending).alias("running"),
            M.last("val", ignorenulls=True).over(ascending).alias("latest"),
            M.row_number().over(W.partitionBy("grp").orderBy("ts")).alias("rn"),
            M.row_number().over(W.partitionBy("grp").orderBy(M.col("ts").desc())).alias("rn_desc"),
            M.row_number().over(W.partitionBy(M.col("ts") > 4).orderBy("ts")).alias("rn_other_partition"),
            M.row_number().over(W.partitionBy("grp").orderBy(M.col("ts").cast("string"))).alias("rn_as_text"),
        ]

    actual = engine.build_df(_EVENTS_ROWS, _EVENTS_SCHEMA).select(*build(engine.functions, engine.Window))
    expected = spark.createDataFrame(_EVENTS_ROWS, _EVENTS_SCHEMA).select(*build(SF, SparkWindow))
    assert_matches_spark(actual, expected, engine)

    # Malformed: a valid first window does not hide an unresolved column in the second.
    def malformed(M, W):
        return [M.row_number().over(W.partitionBy("grp").orderBy(name)).alias(name) for name in ("ts", "missing")]

    with pytest.raises(Exception, match="UNRESOLVED_COLUMN"):
        spark.createDataFrame(_EVENTS_ROWS, _EVENTS_SCHEMA).select(*malformed(SF, SparkWindow)).collect()
    with pytest.raises(Exception):
        frame = engine.build_df(_EVENTS_ROWS, _EVENTS_SCHEMA)
        engine.to_records(frame.select(*malformed(engine.functions, engine.Window)))
