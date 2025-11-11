# tests/test_pyspark_static_features.py
import textwrap
import json

from spark_static_features import analyze_source  # adjust if your module name differs


def features_from(code: str):
    return analyze_source(textwrap.dedent(code))


def test_caching_persist_and_reuse_counts():
    code = """
    from pyspark import StorageLevel

    def job(spark):
        df = spark.read.parquet("/in")
        df = df.filter("x > 0")
        df.cache()
        df.persist(StorageLevel.MEMORY_ONLY)
        df.count()
        df.show(1)
        df.write.format("parquet").save("/out")
    """
    f = features_from(code)
    assert f["caches"] == 1
    assert f["persists"] == 1
    assert f["unpersists"] == 0
    assert f["cache_storage_levels"].get("MEMORY_ONLY", 0) == 1

    # actions: count + show + write.save
    assert f["actions_total"] == 3
    assert f["actions_by_df"].get("df") == 3
    assert f["actions_reuse_max_on_single_df"] == 3

    # boolean tags
    assert f["has_caching"] is True
    assert f["has_repeated_actions_on_same_df"] is True
    assert f["has_iterative_training_hint"] is False
    assert f["has_heavy_shuffle_hints"] in (False, 0)  # no sorts/joins/repartition


def test_unpersist_is_counted():
    code = """
    def job(spark):
        df = spark.read.csv("/in")
        df.cache()
        df.unpersist()
    """
    f = features_from(code)
    assert f["caches"] == 1
    assert f["unpersists"] == 1


def test_sorts_joins_broadcastjoin_repartition_coalesce():
    code = """
    from pyspark.sql.functions import broadcast

    def job(spark):
        df1 = spark.read.parquet("a")
        df2 = spark.read.parquet("b")
        j = df1.join(broadcast(df2), "id")
        j = j.orderBy("ts")
        j = j.repartition(100)
        j = j.coalesce(10)
        j.count()
    """
    f = features_from(code)
    assert f["joins"] == 1
    assert f["broadcast_joins"] == 1
    assert f["sorts"] == 1
    assert f["repartitions"] == 1
    assert f["coalesces"] == 1
    assert f["has_heavy_shuffle_hints"] is True


def test_actions_in_loops_and_iterative_loops_with_fit():
    code = """
    from pyspark.ml.classification import LogisticRegression

    def job(spark):
        df = spark.read.parquet("x")
        for epoch in range(5):
            lr = LogisticRegression(maxIter=3)
            model = lr.fit(df)
            df.count()
    """
    f = features_from(code)
    # Static AST sees 1 fit() call node, but it's inside a loop → iterative hint
    assert f["fit_calls"] == 1
    assert f["iterative_loops"] == 1
    assert f["actions_in_loops"] == 1
    assert f["has_iterative_training_hint"] is True


def test_udf_defs_and_broadcast_vars():
    code = """
    from pyspark.sql.functions import udf

    def job(spark):
        df = spark.read.parquet("x")
        my_udf = udf(lambda x: x + 1)
        spark.udf.register("my_udf", my_udf)
        bc = spark.sparkContext.broadcast([1, 2, 3])
        df.count()
    """
    f = features_from(code)
    # udf(...) + spark.udf.register(...) should count as UDF definitions
    assert f["udf_defs"] >= 2
    assert f["broadcast_vars"] == 1


def test_ml_estimators_detection_by_constructor_name():
    code = """
    from pyspark.ml.clustering import KMeans

    def job(spark):
        df = spark.read.parquet("x")
        km = KMeans(k=5)
        df.count()
    """
    f = features_from(code)
    assert "KMeans" in f["ml_estimators_detected"]


def test_write_action_detected_by_save_chain():
    code = """
    def job(spark):
        df = spark.read.csv("x")
        df.write.format("parquet").mode("overwrite").save("/out")
    """
    f = features_from(code)
    assert f["actions_total"] == 1
    assert f["actions_by_df"].get("df") == 1
    assert f["actions_reuse_max_on_single_df"] == 1


def test_multiple_dataframes_actions_by_df_and_reuse_max():
    code = """
    def job(spark):
        a = spark.read.csv("a")
        b = spark.read.csv("b")
        a.count()
        b.count()
        b.show(1)
        b.write.format("parquet").save("/out2")
    """
    f = features_from(code)
    assert f["actions_total"] == 4
    assert f["actions_by_df"].get("a") == 1
    assert f["actions_by_df"].get("b") == 3
    assert f["actions_reuse_max_on_single_df"] == 3


def test_has_flags_on_shuffle_without_caching_or_iteration():
    code = """
    def job(spark):
        df = spark.read.parquet("x")
        other = spark.read.parquet("y")
        out = df.join(other, "id").sort("id")
        out.count()
    """
    f = features_from(code)
    assert f["has_caching"] is False
    assert f["has_iterative_training_hint"] is False
    assert f["has_heavy_shuffle_hints"] is True
    assert f["actions_reuse_max_on_single_df"] == 1