#!/usr/bin/env python3
"""
run_pipeline.py
===============
End-to-end orchestrator that invokes every stage of the weather
Big-Data ML pipeline via PySpark.

Usage:
    python scripts/run_pipeline.py [--stage all|ingest|features|train|evaluate]

Stages:
    ingest    – Read CSV, validate, write Parquet
    features  – Feature engineering, splits, pipeline artefacts
    train     – Train all MLlib models + sklearn baselines
    evaluate  – Full evaluation, plots, Tableau exports
    all       – Run every stage in sequence (default)
"""

import argparse
import logging
import os
import sys
import time

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  [%(levelname)s]  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger("WeatherPipeline")

# ── Constants ─────────────────────────────────────────────────────────────────
BASE_DIR     = "/home/sayan/Bhavayaraj"
RAW_CSV      = os.path.join(BASE_DIR, "weather_data.csv")
PARQUET_DIR  = os.path.join(BASE_DIR, "project", "data", "parquet_weather")
FEAT_DIR     = os.path.join(BASE_DIR, "project", "data", "features")
MODELS_DIR   = os.path.join(BASE_DIR, "project", "data", "models")
RESULTS_DIR  = os.path.join(BASE_DIR, "project", "data", "results")
PLOTS_DIR    = os.path.join(BASE_DIR, "project", "data", "plots")
PIPELINE_DIR = os.path.join(BASE_DIR, "project", "data", "pipeline_artefacts")
SAMPLE_DIR   = os.path.join(BASE_DIR, "project", "data", "samples")
TABLEAU_DIR  = SAMPLE_DIR


# ── Helper: create SparkSession ───────────────────────────────────────────────
def get_spark(app_name: str):
    from pyspark.sql import SparkSession

    spark = (
        SparkSession.builder
        .appName(app_name)
        .config("spark.driver.memory", "4g")
        .config("spark.executor.memory", "4g")
        .config("spark.executor.cores", "4")
        .config("spark.serializer", "org.apache.spark.serializer.KryoSerializer")
        .config("spark.sql.adaptive.enabled", "true")
        .config("spark.sql.adaptive.coalescePartitions.enabled", "true")
        .config("spark.sql.parquet.compression.codec", "gzip")
        .config("spark.sql.shuffle.partitions", "200")
        .config("spark.default.parallelism", "8")
        .config("spark.sql.legacy.timeParserPolicy", "LEGACY")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")
    return spark


# ──────────────────────────────────────────────────────────────────────────────
# STAGE 1 — Data Ingestion
# ──────────────────────────────────────────────────────────────────────────────
def stage_ingest():
    import json
    from pyspark.sql import functions as F
    from pyspark.sql.types import (
        StructType, StructField, StringType, DoubleType
    )

    log.info("=== STAGE: DATA INGESTION ===")
    spark = get_spark("WeatherIngest")

    RAW_COLUMNS = [
        "Station", "DateTime",
        "p", "T", "Tpot", "Tdew", "rh",
        "VPmax", "VPact", "VPdef",
        "sh", "H2OC", "rho",
        "wv", "max_wv", "wd",
        "rain", "raining",
        "SWDR", "PAR", "max_PAR",
        "Tlog", "OT",
    ]
    schema = StructType(
        [StructField("Station", StringType(), True),
         StructField("DateTime", StringType(), True)] +
        [StructField(c, DoubleType(), True) for c in RAW_COLUMNS[2:]]
    )

    log.info("Reading CSV: %s", RAW_CSV)
    t0 = time.time()
    raw_df = (
        spark.read.format("csv")
        .option("header", "true")
        .option("inferSchema", "false")
        .option("mode", "DROPMALFORMED")
        .option("ignoreLeadingWhiteSpace", "true")
        .option("ignoreTrailingWhiteSpace", "true")
        .schema(schema)
        .load(RAW_CSV)
    )
    raw_df = raw_df.withColumn(
        "Timestamp",
        F.to_timestamp(F.col("DateTime"), "dd.MM.yyyy HH:mm:ss")
    )
    raw_df.cache()
    total = raw_df.count()
    log.info("Loaded %d rows in %.1fs", total, time.time() - t0)

    # Validation
    bad_ts = raw_df.filter(F.col("Timestamp").isNull()).count()
    log.info("Rows with bad timestamps: %d", bad_ts)

    clean_df = (
        raw_df
        .filter(F.col("Timestamp").isNotNull())
        .filter(F.col("T").isNotNull())
        .withColumn("year",  F.year("Timestamp"))
        .withColumn("month", F.month("Timestamp"))
        .withColumn("day",   F.dayofmonth("Timestamp"))
        .withColumn("hour",  F.hour("Timestamp"))
        .drop("DateTime")
    )

    os.makedirs(PARQUET_DIR, exist_ok=True)
    t0 = time.time()
    (
        clean_df
        .repartition("year", "month")
        .write.mode("overwrite")
        .partitionBy("year", "month")
        .parquet(PARQUET_DIR)
    )
    log.info("Parquet written in %.1fs → %s", time.time() - t0, PARQUET_DIR)

    os.makedirs(SAMPLE_DIR, exist_ok=True)
    fraction = 10_000 / total
    (
        clean_df.sample(withReplacement=False, fraction=fraction, seed=42)
        .coalesce(1)
        .write.mode("overwrite")
        .option("header", "true")
        .csv(os.path.join(SAMPLE_DIR, "weather_sample.csv"))
    )

    lineage = {
        "source": RAW_CSV,
        "total_rows": total,
        "clean_rows": clean_df.count(),
        "output_format": "Parquet (gzip, year/month partitions)",
        "output_path": PARQUET_DIR,
    }
    os.makedirs(os.path.join(BASE_DIR, "project", "data", "schemas"), exist_ok=True)
    with open(os.path.join(BASE_DIR, "project", "data", "schemas", "data_lineage.json"), "w") as f:
        json.dump(lineage, f, indent=2)

    raw_df.unpersist()
    log.info("Ingestion complete.")


# ──────────────────────────────────────────────────────────────────────────────
# STAGE 2 — Feature Engineering
# ──────────────────────────────────────────────────────────────────────────────
def stage_features():
    import math
    from datetime import timedelta
    from pyspark.sql import Window
    from pyspark.sql import functions as F
    from pyspark.ml import Pipeline, Transformer
    from pyspark.ml.feature import Imputer, VectorAssembler, StandardScaler
    from pyspark.ml.util import DefaultParamsReadable, DefaultParamsWritable

    log.info("=== STAGE: FEATURE ENGINEERING ===")
    spark = get_spark("WeatherFeatures")
    df = spark.read.parquet(PARQUET_DIR)
    log.info("Loaded %d rows from Parquet", df.count())

    NUMERIC_COLS = [
        "p", "T", "Tpot", "Tdew", "rh",
        "VPmax", "VPact", "VPdef",
        "sh", "H2OC", "rho",
        "wv", "max_wv", "wd",
        "rain", "raining",
        "SWDR", "PAR", "max_PAR",
        "Tlog", "OT",
    ]

    # Median imputation
    IMPUTED = [c + "_imp" for c in NUMERIC_COLS]
    imputer = Imputer(strategy="median", inputCols=NUMERIC_COLS, outputCols=IMPUTED)
    imp_model = imputer.fit(df)
    df = imp_model.transform(df)
    for orig, imp in zip(NUMERIC_COLS, IMPUTED):
        df = df.drop(orig).withColumnRenamed(imp, orig)

    # Custom transformer
    class WeatherFeatureAdder(Transformer, DefaultParamsReadable, DefaultParamsWritable):
        def _transform(self, dataset):
            PI = math.pi
            return (
                dataset
                .withColumn("wd_sin",    F.sin(F.col("wd") * PI / 180))
                .withColumn("wd_cos",    F.cos(F.col("wd") * PI / 180))
                .withColumn("hour_sin",  F.sin(F.col("hour") * 2 * PI / 24))
                .withColumn("hour_cos",  F.cos(F.col("hour") * 2 * PI / 24))
                .withColumn("month_sin", F.sin((F.col("month") - 1) * 2 * PI / 12))
                .withColumn("month_cos", F.cos((F.col("month") - 1) * 2 * PI / 12))
                .withColumn("apparent_T",
                    F.col("T") + 0.33 * F.col("VPact") - 0.7 * F.col("wv") - 4.0)
                .withColumn("wind_power", 0.5 * F.pow(F.col("wv"), 2))
                .withColumn("VPD_ratio",
                    F.when(F.col("VPmax") > 0,
                           F.col("VPdef") / F.col("VPmax")).otherwise(0.0))
                .withColumn("rain_binary",
                    F.when(F.col("rain") > 0, 1.0).otherwise(0.0))
            )

    df = WeatherFeatureAdder().transform(df)

    # Lag features
    w_ts = Window.partitionBy("Station").orderBy("Timestamp")
    df = (
        df
        .withColumn("T_lag1",   F.lag("T", 1).over(w_ts))
        .withColumn("T_lag6",   F.lag("T", 6).over(w_ts))
        .withColumn("T_lag144", F.lag("T", 144).over(w_ts))
        .withColumn("T_roll6_mean", F.avg("T").over(w_ts.rowsBetween(-6, 0)))
        .withColumn("T_roll6_std",  F.stddev("T").over(w_ts.rowsBetween(-6, 0)))
        .withColumn("T_delta_1h",   F.col("T") - F.lag("T", 6).over(w_ts))
    )
    df = df.filter(
        F.col("T_lag1").isNotNull() &
        F.col("T_lag6").isNotNull() &
        F.col("T_lag144").isNotNull()
    )

    # Broadcast join
    station_meta = spark.createDataFrame(
        [("mpi_roof", 47.476, 11.063, 985.0, "Max Planck Institute")],
        ["Station", "latitude", "longitude", "elevation_m", "institute"]
    )
    from pyspark.sql import functions as F2
    df = df.join(F2.broadcast(station_meta), on="Station", how="left")

    # Feature sets
    REG_FEATS = [
        "p", "Tpot", "Tdew", "rh", "VPmax", "VPact", "VPdef",
        "sh", "H2OC", "rho", "wv", "max_wv", "SWDR", "PAR",
        "wd_sin", "wd_cos", "hour_sin", "hour_cos",
        "month_sin", "month_cos",
        "apparent_T", "wind_power", "VPD_ratio",
        "T_lag1", "T_lag6", "T_lag144",
        "T_roll6_mean", "T_roll6_std", "T_delta_1h",
    ]
    CLS_FEATS = [
        "T", "p", "rh", "VPact", "VPdef",
        "wv", "max_wv", "SWDR", "PAR",
        "wd_sin", "wd_cos", "hour_sin", "hour_cos",
        "month_sin", "month_cos",
        "wind_power", "VPD_ratio",
        "T_lag1", "T_lag6", "T_roll6_mean",
    ]

    reg_asm = VectorAssembler(inputCols=REG_FEATS, outputCol="raw_features", handleInvalid="keep")
    reg_scl = StandardScaler(inputCol="raw_features", outputCol="features", withMean=True, withStd=True)
    cls_asm = VectorAssembler(inputCols=CLS_FEATS, outputCol="raw_cls_features", handleInvalid="keep")
    cls_scl = StandardScaler(inputCol="raw_cls_features", outputCol="cls_features", withMean=True, withStd=True)

    # Temporal split
    ts_bounds = df.agg(F.min("Timestamp").alias("mn"), F.max("Timestamp").alias("mx")).collect()[0]
    total_dur = (ts_bounds["mx"] - ts_bounds["mn"]).total_seconds()
    train_end = ts_bounds["mn"] + timedelta(seconds=total_dur * 0.70)
    val_end   = ts_bounds["mn"] + timedelta(seconds=total_dur * 0.85)

    train_df = df.filter(F.col("Timestamp") < train_end)
    val_df   = df.filter((F.col("Timestamp") >= train_end) & (F.col("Timestamp") < val_end))
    test_df  = df.filter(F.col("Timestamp") >= val_end)

    reg_pipe = Pipeline(stages=[reg_asm, reg_scl]).fit(train_df)
    cls_pipe = Pipeline(stages=[cls_asm, cls_scl]).fit(train_df)

    def transform_split(sdf, rm, cm, label="T", cls_label="rain_binary"):
        sdf = rm.transform(sdf)
        sdf = cm.transform(sdf)
        return sdf.select(
            "Station", "Timestamp", "year", "month", "day", "hour",
            "features", "cls_features",
            F.col(label).alias("label"),
            F.col(cls_label).alias("cls_label"),
            "T", "rh", "wv", "rain", "SWDR", "p",
            "T_lag1",
        )

    os.makedirs(FEAT_DIR, exist_ok=True)
    for sdf, name in [
        (transform_split(train_df, reg_pipe, cls_pipe), "train"),
        (transform_split(val_df,   reg_pipe, cls_pipe), "val"),
        (transform_split(test_df,  reg_pipe, cls_pipe), "test"),
    ]:
        sdf.write.mode("overwrite").parquet(os.path.join(FEAT_DIR, name))
        log.info("Saved %s split", name)

    os.makedirs(PIPELINE_DIR, exist_ok=True)
    reg_pipe.write().overwrite().save(os.path.join(PIPELINE_DIR, "reg_pipeline"))
    cls_pipe.write().overwrite().save(os.path.join(PIPELINE_DIR, "cls_pipeline"))
    log.info("Feature engineering complete.")


# ──────────────────────────────────────────────────────────────────────────────
# STAGE 3 — Model Training
# ──────────────────────────────────────────────────────────────────────────────
def stage_train():
    import json
    from pyspark.sql import functions as F
    from pyspark.ml.regression    import LinearRegression, RandomForestRegressor, GBTRegressor
    from pyspark.ml.classification import LogisticRegression, RandomForestClassifier, GBTClassifier
    from pyspark.ml.evaluation    import RegressionEvaluator, BinaryClassificationEvaluator
    from pyspark.ml.tuning        import CrossValidator, ParamGridBuilder

    log.info("=== STAGE: MODEL TRAINING ===")
    spark = get_spark("WeatherTraining")

    CHECKPOINT_DIR = os.path.join(BASE_DIR, "project", "data", "checkpoints")
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    spark.sparkContext.setCheckpointDir(CHECKPOINT_DIR)

    train_df = spark.read.parquet(os.path.join(FEAT_DIR, "train")).cache()
    test_df  = spark.read.parquet(os.path.join(FEAT_DIR, "test")).cache()
    log.info("Train %d | Test %d", train_df.count(), test_df.count())

    reg_eval = RegressionEvaluator(labelCol="label", predictionCol="prediction", metricName="rmse")
    cls_eval = BinaryClassificationEvaluator(labelCol="cls_label", rawPredictionCol="rawPrediction",
                                              metricName="areaUnderROC")

    os.makedirs(MODELS_DIR, exist_ok=True)
    results = {}

    def fit_eval_save(name, model, train, test, evaluator, feat_col, model_dir):
        t0 = time.time()
        fitted = model.fit(train)
        t_train = time.time() - t0
        preds  = fitted.transform(test)
        metric = evaluator.evaluate(preds)
        log.info("  %-30s  metric=%.4f  time=%.1fs", name, metric, t_train)
        fitted.write().overwrite().save(model_dir)
        return metric

    # Regression
    results["LR_reg"]  = fit_eval_save("LinearRegression", 
        LinearRegression(featuresCol="features", labelCol="label", maxIter=100, regParam=0.01),
        train_df, test_df, reg_eval, "features",
        os.path.join(MODELS_DIR, "mllib_lr_reg"))

    results["RF_reg"]  = fit_eval_save("RandomForestRegressor",
        RandomForestRegressor(featuresCol="features", labelCol="label", numTrees=100, maxDepth=10, seed=42),
        train_df, test_df, reg_eval, "features",
        os.path.join(MODELS_DIR, "mllib_rf_reg"))

    gbt_reg = GBTRegressor(featuresCol="features", labelCol="label", maxDepth=5, maxIter=50, seed=42)
    grid_r  = ParamGridBuilder().addGrid(gbt_reg.maxDepth, [4,5]).addGrid(gbt_reg.stepSize, [0.05, 0.1]).build()
    cv_r    = CrossValidator(estimator=gbt_reg, estimatorParamMaps=grid_r,
                              evaluator=reg_eval, numFolds=3, parallelism=4, seed=42)
    cv_r_model = cv_r.fit(train_df)
    cv_r_model.bestModel.write().overwrite().save(os.path.join(MODELS_DIR, "mllib_gbt_reg"))
    results["GBT_reg"] = reg_eval.evaluate(cv_r_model.bestModel.transform(test_df))
    log.info("  GBT Regressor (CV)  metric=%.4f", results["GBT_reg"])

    # Classification
    results["LR_cls"] = fit_eval_save("LogisticRegression",
        LogisticRegression(featuresCol="cls_features", labelCol="cls_label", maxIter=100, regParam=0.01),
        train_df, test_df, cls_eval, "cls_features",
        os.path.join(MODELS_DIR, "mllib_lr_cls"))

    results["RF_cls"] = fit_eval_save("RandomForestClassifier",
        RandomForestClassifier(featuresCol="cls_features", labelCol="cls_label", numTrees=100, maxDepth=10, seed=42),
        train_df, test_df, cls_eval, "cls_features",
        os.path.join(MODELS_DIR, "mllib_rf_cls"))

    gbt_cls = GBTClassifier(featuresCol="cls_features", labelCol="cls_label", maxDepth=5, maxIter=50, seed=42)
    grid_c  = ParamGridBuilder().addGrid(gbt_cls.maxDepth, [4,5]).addGrid(gbt_cls.stepSize, [0.05, 0.1]).build()
    cv_c    = CrossValidator(estimator=gbt_cls, estimatorParamMaps=grid_c,
                              evaluator=cls_eval, numFolds=3, parallelism=4, seed=42)
    cv_c_model = cv_c.fit(train_df)
    cv_c_model.bestModel.write().overwrite().save(os.path.join(MODELS_DIR, "mllib_gbt_cls"))
    results["GBT_cls"] = cls_eval.evaluate(cv_c_model.bestModel.transform(test_df))
    log.info("  GBT Classifier (CV)  metric=%.4f", results["GBT_cls"])

    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(os.path.join(RESULTS_DIR, "all_model_results.json"), "w") as f:
        json.dump(results, f, indent=2)

    train_df.unpersist()
    test_df.unpersist()
    log.info("Training complete.")


# ──────────────────────────────────────────────────────────────────────────────
# STAGE 4 — Evaluation (delegate to notebook-style function)
# ──────────────────────────────────────────────────────────────────────────────
def stage_evaluate():
    """Runs a trimmed evaluation: loads models, scores test set, saves metrics."""
    import json
    from pyspark.ml.regression      import LinearRegressionModel, RandomForestRegressionModel, GBTRegressionModel
    from pyspark.ml.classification  import LogisticRegressionModel, RandomForestClassificationModel, GBTClassificationModel
    from pyspark.ml.evaluation      import RegressionEvaluator, BinaryClassificationEvaluator, MulticlassClassificationEvaluator

    log.info("=== STAGE: EVALUATION ===")
    spark = get_spark("WeatherEval")

    test_df = spark.read.parquet(os.path.join(FEAT_DIR, "test")).cache()

    reg_rmse = RegressionEvaluator(labelCol="label", predictionCol="prediction", metricName="rmse")
    reg_r2   = RegressionEvaluator(labelCol="label", predictionCol="prediction", metricName="r2")
    cls_auc  = BinaryClassificationEvaluator(labelCol="cls_label", rawPredictionCol="rawPrediction", metricName="areaUnderROC")
    cls_acc  = MulticlassClassificationEvaluator(labelCol="cls_label", predictionCol="prediction", metricName="accuracy")

    eval_summary = {}

    for mname, loader, eval_fn, stat_name in [
        ("LinearRegression",   LinearRegressionModel,           reg_rmse, "RMSE"),
        ("RandomForestReg",    RandomForestRegressionModel,     reg_rmse, "RMSE"),
        ("GBTRegressor",       GBTRegressionModel,              reg_rmse, "RMSE"),
        ("LogisticRegression", LogisticRegressionModel,         cls_auc,  "AUC"),
        ("RandomForestCls",    RandomForestClassificationModel, cls_auc,  "AUC"),
        ("GBTClassifier",      GBTClassificationModel,          cls_auc,  "AUC"),
    ]:
        mdir_key = {
            "LinearRegression": "mllib_lr_reg",
            "RandomForestReg":  "mllib_rf_reg",
            "GBTRegressor":     "mllib_gbt_reg",
            "LogisticRegression": "mllib_lr_cls",
            "RandomForestCls":  "mllib_rf_cls",
            "GBTClassifier":    "mllib_gbt_cls",
        }[mname]
        model = loader.load(os.path.join(MODELS_DIR, mdir_key))
        preds = model.transform(test_df)
        metric = eval_fn.evaluate(preds)
        eval_summary[mname] = {stat_name: round(metric, 4)}
        log.info("  %-22s  %s = %.4f", mname, stat_name, metric)

    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(os.path.join(RESULTS_DIR, "evaluation_summary_script.json"), "w") as f:
        json.dump(eval_summary, f, indent=2)

    test_df.unpersist()
    log.info("Evaluation complete → %s", RESULTS_DIR)


# ──────────────────────────────────────────────────────────────────────────────
# Entry point
# ──────────────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="Weather Big Data ML Pipeline")
    parser.add_argument(
        "--stage",
        choices=["all", "ingest", "features", "train", "evaluate"],
        default="all",
        help="Pipeline stage to run (default: all)",
    )
    args = parser.parse_args()

    pipeline_map = {
        "ingest":   stage_ingest,
        "features": stage_features,
        "train":    stage_train,
        "evaluate": stage_evaluate,
    }

    stages_to_run = (
        list(pipeline_map.keys()) if args.stage == "all" else [args.stage]
    )

    t_total = time.time()
    for stage_name in stages_to_run:
        t0 = time.time()
        log.info(">>> Starting stage: %s", stage_name)
        pipeline_map[stage_name]()
        log.info("<<< Stage %s done in %.1fs", stage_name, time.time() - t0)

    log.info("Total pipeline time: %.1fs", time.time() - t_total)


if __name__ == "__main__":
    main()
