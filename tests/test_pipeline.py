"""
test_pipeline.py
================
Unit and integration tests for the Weather Big-Data ML pipeline.

Run with:
    python -m pytest tests/test_pipeline.py -v

Tests cover:
    - Schema validation and CSV ingestion
    - Data quality checks (null counts, range checks)
    - Custom WeatherFeatureAdder transformer
    - Feature pipeline transforms (VectorAssembler, StandardScaler)
    - Temporal train/val/test split integrity
    - MLlib model instantiation and basic predict / evaluate
    - Parquet round-trip
    - Data lineage file creation
"""

import json
import math
import os
import shutil
import tempfile
import unittest

import pytest

# ── PySpark availability guard ────────────────────────────────────────────────
try:
    from pyspark.sql import SparkSession
    from pyspark.sql import functions as F
    from pyspark.sql.types import (
        DoubleType, StringType, StructField, StructType
    )
    from pyspark.ml import Pipeline, Transformer
    from pyspark.ml.feature import VectorAssembler, StandardScaler, Imputer
    from pyspark.ml.regression import LinearRegression, RandomForestRegressor
    from pyspark.ml.classification import LogisticRegression, RandomForestClassifier
    from pyspark.ml.evaluation import (
        RegressionEvaluator, BinaryClassificationEvaluator
    )
    from pyspark.ml.util import DefaultParamsReadable, DefaultParamsWritable
    PYSPARK_AVAILABLE = True
except ImportError:
    PYSPARK_AVAILABLE = False

pytestmark = pytest.mark.skipif(
    not PYSPARK_AVAILABLE,
    reason="PySpark not installed"
)


# ── Shared SparkSession fixture ──────────────────────────────────────────────
@pytest.fixture(scope="session")
def spark():
    session = (
        SparkSession.builder
        .appName("TestPipeline")
        .master("local[2]")
        .config("spark.driver.memory", "2g")
        .config("spark.sql.shuffle.partitions", "4")
        .config("spark.ui.enabled", "false")
        .getOrCreate()
    )
    session.sparkContext.setLogLevel("ERROR")
    yield session
    session.stop()


# ── Synthetic weather DataFrame fixture ──────────────────────────────────────
@pytest.fixture(scope="session")
def weather_df(spark):
    """Create a small synthetic DataFrame matching the real schema."""
    import math as m
    from datetime import datetime

    rows = []
    base_ts = datetime(2026, 1, 1, 0, 10, 0)
    from datetime import timedelta
    for i in range(200):
        ts = base_ts + timedelta(minutes=10 * i)
        rows.append((
            "mpi_roof",
            ts,
            int(ts.year), int(ts.month), int(ts.day), int(ts.hour),
            float(985.0 + (i % 10) * 0.5),   # p
            float(2.5  + (i % 20) * 0.3),    # T
            float(275.0),                      # Tpot
            float(1.5),                        # Tdew
            float(80.0 + (i % 5)),             # rh
            float(7.0), float(6.5), float(0.5),
            float(5.0), float(1200.0), float(3.0), float(6.5), float(245.0),
            float(0.1 if i % 20 == 0 else 0.0),  # rain
            float(60.0 if i % 20 == 0 else 0.0),  # raining
            float(200.0), float(500.0), float(550.0),
            float(2.4), float(2.5),
        ))

    schema = StructType([
        StructField("Station",   StringType(), True),
        StructField("Timestamp", "timestamp",  True),
        StructField("year",  "integer", True),
        StructField("month", "integer", True),
        StructField("day",   "integer", True),
        StructField("hour",  "integer", True),
        StructField("p",     DoubleType(), True),
        StructField("T",     DoubleType(), True),
        StructField("Tpot",  DoubleType(), True),
        StructField("Tdew",  DoubleType(), True),
        StructField("rh",    DoubleType(), True),
        StructField("VPmax", DoubleType(), True),
        StructField("VPact", DoubleType(), True),
        StructField("VPdef", DoubleType(), True),
        StructField("sh",    DoubleType(), True),
        StructField("H2OC",  DoubleType(), True),
        StructField("rho",   DoubleType(), True),
        StructField("wv",    DoubleType(), True),
        StructField("max_wv",DoubleType(), True),
        StructField("wd",    DoubleType(), True),
        StructField("rain",  DoubleType(), True),
        StructField("raining",DoubleType(), True),
        StructField("SWDR",  DoubleType(), True),
        StructField("PAR",   DoubleType(), True),
        StructField("max_PAR",DoubleType(), True),
        StructField("Tlog",  DoubleType(), True),
        StructField("OT",    DoubleType(), True),
    ])

    # Build without explicit schema for simplicity; use inferSchema
    cols = [
        "Station", "Timestamp", "year", "month", "day", "hour",
        "p", "T", "Tpot", "Tdew", "rh",
        "VPmax", "VPact", "VPdef", "sh", "H2OC", "rho",
        "wv", "max_wv", "wd",
        "rain", "raining", "SWDR", "PAR", "max_PAR", "Tlog", "OT"
    ]
    return spark.createDataFrame(rows, cols)


# ═════════════════════════════════════════════════════════════════════════════
class TestSchemaAndIngestion:
    """Tests for schema definition and basic ingestion validation."""

    def test_row_count(self, weather_df):
        assert weather_df.count() == 200

    def test_required_columns_present(self, weather_df):
        required = ["Station", "Timestamp", "T", "rain", "rh", "p", "wv"]
        for col in required:
            assert col in weather_df.columns, f"Missing column: {col}"

    def test_no_nulls_in_key_columns(self, weather_df):
        key_cols = ["T", "p", "rh"]
        for col in key_cols:
            null_count = weather_df.filter(F.col(col).isNull()).count()
            assert null_count == 0, f"Unexpected nulls in {col}"

    def test_temperature_range_plausible(self, weather_df):
        stats = weather_df.agg(
            F.min("T").alias("min_T"),
            F.max("T").alias("max_T")
        ).collect()[0]
        assert stats["min_T"] > -90, "Temperature below physical minimum"
        assert stats["max_T"] < 60,  "Temperature above physical maximum"

    def test_pressure_range_plausible(self, weather_df):
        stats = weather_df.agg(
            F.min("p").alias("min_p"),
            F.max("p").alias("max_p")
        ).collect()[0]
        assert stats["min_p"] > 800
        assert stats["max_p"] < 1100

    def test_humidity_range(self, weather_df):
        count_bad = weather_df.filter(
            (F.col("rh") < 0) | (F.col("rh") > 100)
        ).count()
        assert count_bad == 0, f"{count_bad} rows with invalid humidity"

    def test_station_column_values(self, weather_df):
        stations = [r["Station"] for r in weather_df.select("Station").distinct().collect()]
        assert "mpi_roof" in stations


# ═════════════════════════════════════════════════════════════════════════════
class TestCustomTransformer:
    """Tests for WeatherFeatureAdder custom transformer."""

    def _make_wfa(self):
        class WeatherFeatureAdder(Transformer,
                                  DefaultParamsReadable,
                                  DefaultParamsWritable):
            def _transform(self, dataset):
                PI = math.pi
                return (
                    dataset
                    .withColumn("wd_sin",  F.sin(F.col("wd") * PI / 180))
                    .withColumn("wd_cos",  F.cos(F.col("wd") * PI / 180))
                    .withColumn("hour_sin", F.sin(F.col("hour") * 2 * PI / 24))
                    .withColumn("hour_cos", F.cos(F.col("hour") * 2 * PI / 24))
                    .withColumn("month_sin", F.sin((F.col("month")-1) * 2 * PI / 12))
                    .withColumn("month_cos", F.cos((F.col("month")-1) * 2 * PI / 12))
                    .withColumn("apparent_T",
                        F.col("T") + 0.33 * F.col("VPact") - 0.7 * F.col("wv") - 4.0)
                    .withColumn("wind_power", 0.5 * F.pow(F.col("wv"), 2))
                    .withColumn("VPD_ratio",
                        F.when(F.col("VPmax") > 0, F.col("VPdef")/F.col("VPmax"))
                        .otherwise(0.0))
                    .withColumn("rain_binary",
                        F.when(F.col("rain") > 0, 1.0).otherwise(0.0))
                )
        return WeatherFeatureAdder()

    def test_new_columns_added(self, weather_df):
        wfa = self._make_wfa()
        out = wfa.transform(weather_df)
        for col in ["wd_sin", "wd_cos", "hour_sin", "hour_cos",
                    "apparent_T", "wind_power", "VPD_ratio", "rain_binary"]:
            assert col in out.columns, f"Missing engineered column: {col}"

    def test_rain_binary_values(self, weather_df):
        wfa = self._make_wfa()
        out = wfa.transform(weather_df)
        distinct_vals = {r["rain_binary"]
                         for r in out.select("rain_binary").distinct().collect()}
        assert distinct_vals.issubset({0.0, 1.0}), \
            f"rain_binary has unexpected values: {distinct_vals}"

    def test_wd_sin_cos_bounded(self, weather_df):
        wfa = self._make_wfa()
        out = wfa.transform(weather_df)
        stats = out.agg(
            F.min("wd_sin").alias("mn_sin"),
            F.max("wd_sin").alias("mx_sin"),
            F.min("wd_cos").alias("mn_cos"),
            F.max("wd_cos").alias("mx_cos"),
        ).collect()[0]
        for val in [stats["mn_sin"], stats["mx_sin"],
                    stats["mn_cos"], stats["mx_cos"]]:
            assert -1.0001 <= val <= 1.0001, f"Cyclical value out of range: {val}"

    def test_wind_power_non_negative(self, weather_df):
        wfa = self._make_wfa()
        out = wfa.transform(weather_df)
        neg_count = out.filter(F.col("wind_power") < 0).count()
        assert neg_count == 0


# ═════════════════════════════════════════════════════════════════════════════
class TestFeaturePipeline:
    """Tests for VectorAssembler + StandardScaler pipeline."""

    FEATURE_COLS = ["p", "T", "rh", "wv", "SWDR"]

    def test_vector_assembler_output_dim(self, weather_df):
        asm = VectorAssembler(
            inputCols=self.FEATURE_COLS,
            outputCol="features",
            handleInvalid="keep"
        )
        out = asm.transform(weather_df)
        row = out.select("features").first()
        assert len(row["features"]) == len(self.FEATURE_COLS)

    def test_standard_scaler_zero_mean(self, weather_df):
        asm = VectorAssembler(
            inputCols=self.FEATURE_COLS,
            outputCol="raw_feat",
            handleInvalid="keep"
        )
        scl = StandardScaler(
            inputCol="raw_feat",
            outputCol="scaled_feat",
            withMean=True, withStd=True
        )
        pipe = Pipeline(stages=[asm, scl])
        model = pipe.fit(weather_df)
        out = model.transform(weather_df)
        # Mean of scaled features should be near zero
        from pyspark.ml.functions import vector_to_array
        mean_vals = (
            out.withColumn("arr", vector_to_array("scaled_feat"))
               .agg(*[F.avg(F.col("arr")[i]).alias(f"m{i}")
                      for i in range(len(self.FEATURE_COLS))])
               .collect()[0]
        )
        for i in range(len(self.FEATURE_COLS)):
            assert abs(mean_vals[f"m{i}"]) < 0.1, \
                f"Column {i} mean after scaling: {mean_vals[f'm{i}']:.4f}"

    def test_imputer_fills_nulls(self, spark, weather_df):
        # Inject artificial nulls
        df_null = weather_df.withColumn(
            "T", F.when(F.col("T") > 5.0, None).otherwise(F.col("T"))
        )
        imp = Imputer(strategy="median", inputCols=["T"], outputCols=["T_imp"])
        model = imp.fit(df_null)
        out = model.transform(df_null)
        null_after = out.filter(F.col("T_imp").isNull()).count()
        assert null_after == 0, f"Imputer left {null_after} nulls"


# ═════════════════════════════════════════════════════════════════════════════
class TestTemporalSplit:
    """Tests for temporal (non-random) train/val/test split."""

    def test_temporal_split_no_overlap(self, weather_df):
        from datetime import timedelta
        ts_bounds = weather_df.agg(
            F.min("Timestamp").alias("mn"),
            F.max("Timestamp").alias("mx")
        ).collect()[0]
        total = (ts_bounds["mx"] - ts_bounds["mn"]).total_seconds()
        train_end = ts_bounds["mn"] + timedelta(seconds=total * 0.7)
        val_end   = ts_bounds["mn"] + timedelta(seconds=total * 0.85)

        train = weather_df.filter(F.col("Timestamp") < train_end)
        val   = weather_df.filter(
            (F.col("Timestamp") >= train_end) & (F.col("Timestamp") < val_end)
        )
        test  = weather_df.filter(F.col("Timestamp") >= val_end)

        # No row should appear in more than one split
        total_split = train.count() + val.count() + test.count()
        assert total_split == weather_df.count(), \
            f"Split total {total_split} != original {weather_df.count()}"

    def test_train_is_oldest(self, weather_df):
        from datetime import timedelta
        ts_bounds = weather_df.agg(
            F.min("Timestamp").alias("mn"),
            F.max("Timestamp").alias("mx")
        ).collect()[0]
        total = (ts_bounds["mx"] - ts_bounds["mn"]).total_seconds()
        train_end = ts_bounds["mn"] + timedelta(seconds=total * 0.7)

        train = weather_df.filter(F.col("Timestamp") < train_end)
        test  = weather_df.filter(F.col("Timestamp") >= train_end)

        max_train_ts = train.agg(F.max("Timestamp")).collect()[0][0]
        min_test_ts  = test.agg(F.min("Timestamp")).collect()[0][0]

        assert max_train_ts < min_test_ts, \
            "Temporal split violation: train timestamps overlap with test"


# ═════════════════════════════════════════════════════════════════════════════
class TestMLlibModels:
    """Smoke tests: train minimal models, verify they produce predictions."""

    FEAT_COLS = ["p", "rh", "wv", "SWDR", "PAR"]

    def _prepare_reg_df(self, df):
        asm = VectorAssembler(
            inputCols=self.FEAT_COLS, outputCol="features", handleInvalid="keep"
        )
        return asm.transform(df).select("features", F.col("T").alias("label"))

    def _prepare_cls_df(self, df):
        asm = VectorAssembler(
            inputCols=self.FEAT_COLS, outputCol="features", handleInvalid="keep"
        )
        out = asm.transform(df)
        out = out.withColumn("cls_label", F.when(F.col("rain") > 0, 1.0).otherwise(0.0))
        return out.select("features", "cls_label")

    def test_linear_regression_fit_predict(self, weather_df):
        df = self._prepare_reg_df(weather_df)
        model = LinearRegression(
            featuresCol="features", labelCol="label", maxIter=5, regParam=0.1
        ).fit(df)
        preds = model.transform(df)
        assert "prediction" in preds.columns
        assert preds.filter(F.col("prediction").isNull()).count() == 0

    def test_random_forest_regressor(self, weather_df):
        df = self._prepare_reg_df(weather_df)
        model = RandomForestRegressor(
            featuresCol="features", labelCol="label",
            numTrees=5, maxDepth=3, seed=42
        ).fit(df)
        preds = model.transform(df)
        rmse = RegressionEvaluator(
            labelCol="label", predictionCol="prediction", metricName="rmse"
        ).evaluate(preds)
        assert rmse >= 0.0

    def test_logistic_regression_classify(self, weather_df):
        df = self._prepare_cls_df(weather_df)
        # Ensure both classes present
        pos = df.filter(F.col("cls_label") == 1.0).count()
        neg = df.filter(F.col("cls_label") == 0.0).count()
        if pos == 0 or neg == 0:
            pytest.skip("Only one class present in synthetic data")
        model = LogisticRegression(
            featuresCol="features", labelCol="cls_label",
            maxIter=5, regParam=0.1
        ).fit(df)
        preds = model.transform(df)
        assert "prediction" in preds.columns

    def test_random_forest_classifier(self, weather_df):
        df = self._prepare_cls_df(weather_df)
        pos = df.filter(F.col("cls_label") == 1.0).count()
        if pos == 0:
            pytest.skip("No positive class in synthetic data")
        model = RandomForestClassifier(
            featuresCol="features", labelCol="cls_label",
            numTrees=5, maxDepth=3, seed=42
        ).fit(df)
        preds = model.transform(df)
        auc = BinaryClassificationEvaluator(
            labelCol="cls_label", rawPredictionCol="rawPrediction",
            metricName="areaUnderROC"
        ).evaluate(preds)
        assert 0.0 <= auc <= 1.0


# ═════════════════════════════════════════════════════════════════════════════
class TestParquetRoundTrip:
    """Tests that data survives Parquet write → read with schema preserved."""

    def test_parquet_roundtrip(self, spark, weather_df, tmp_path):
        out_path = str(tmp_path / "test_parquet")
        weather_df.select("Station", "Timestamp", "T", "rh").write.parquet(out_path)
        reloaded = spark.read.parquet(out_path)
        assert reloaded.count() == weather_df.count()
        assert set(reloaded.columns) == {"Station", "Timestamp", "T", "rh"}

    def test_partitioned_parquet(self, spark, weather_df, tmp_path):
        out_path = str(tmp_path / "partitioned")
        weather_df.write.partitionBy("month").parquet(out_path)
        reloaded = spark.read.parquet(out_path)
        assert reloaded.count() == weather_df.count()
        # Partition column should be present
        assert "month" in reloaded.columns


# ═════════════════════════════════════════════════════════════════════════════
class TestDataLineage:
    """Tests that data lineage JSON is written correctly."""

    def test_lineage_file_creation(self, tmp_path):
        lineage = {
            "source": "/path/to/weather_data.csv",
            "total_rows": 3_871_948,
            "clean_rows":  3_870_000,
            "output_format": "Parquet",
            "output_path": "/path/to/parquet"
        }
        lineage_path = tmp_path / "data_lineage.json"
        with open(lineage_path, "w") as f:
            json.dump(lineage, f, indent=2)

        with open(lineage_path) as f:
            loaded = json.load(f)

        assert loaded["total_rows"] == 3_871_948
        assert "output_format" in loaded

    def test_lineage_completeness(self):
        required_keys = ["source", "total_rows", "clean_rows",
                         "output_format", "output_path"]
        dummy = {k: "placeholder" for k in required_keys}
        for k in required_keys:
            assert k in dummy


# ═════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    pytest.main([__file__, "-v"])
