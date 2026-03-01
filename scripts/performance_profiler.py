#!/usr/bin/env python3
"""
performance_profiler.py
=======================
Profiles PySpark pipeline performance across resource configurations.

Measures:
  - Wall-clock training time vs number of partitions (strong scaling)
  - Wall-clock training time vs data fraction (weak scaling)
  - Memory usage per stage (driver + executor heap estimates)
  - I/O throughput (rows/second)

Outputs CSV + PNG files used in Dashboard 4 (Scalability & Cost).

Usage:
    python scripts/performance_profiler.py [--output-dir <path>]
"""

import argparse
import json
import logging
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  [%(levelname)s]  %(message)s",
)
log = logging.getLogger("Profiler")

BASE_DIR   = "/home/sayan/Bhavayaraj"
FEAT_DIR   = os.path.join(BASE_DIR, "project", "data", "features")
OUTPUT_DIR = os.path.join(BASE_DIR, "project", "data", "profiling")


# ── Helper: SparkSession ──────────────────────────────────────────────────────
def get_spark(app_name: str, shuffle_partitions: int = 200):
    from pyspark.sql import SparkSession

    return (
        SparkSession.builder
        .appName(app_name)
        .config("spark.driver.memory", "4g")
        .config("spark.executor.memory", "4g")
        .config("spark.serializer", "org.apache.spark.serializer.KryoSerializer")
        .config("spark.sql.adaptive.enabled", "true")
        .config("spark.sql.shuffle.partitions", str(shuffle_partitions))
        .getOrCreate()
    )


# ── Strong Scaling ────────────────────────────────────────────────────────────
def profile_strong_scaling(train_df, output_dir: str):
    """
    Fixed data size; vary number of partitions (proxy for cluster cores).
    Metric: wall-clock time to train a LinearRegression model.
    """
    from pyspark.ml.regression import LinearRegression

    log.info("--- Strong Scaling ---")
    partition_counts = [2, 4, 8, 16, 32, 64]
    records = []

    for np_ in partition_counts:
        sub = train_df.repartition(np_)
        sub.cache()
        sub.count()   # materialise cache

        t0 = time.time()
        model = LinearRegression(
            featuresCol="features", labelCol="label",
            maxIter=30, regParam=0.01
        ).fit(sub)
        elapsed = time.time() - t0
        sub.unpersist()

        rows = train_df.count()
        throughput = rows / elapsed

        records.append({
            "num_partitions": np_,
            "train_time_s":   round(elapsed, 3),
            "rows":           rows,
            "throughput_rows_s": round(throughput, 0),
            "speedup":         round(records[0]["train_time_s"] / elapsed, 3)
                               if records else 1.0
        })
        log.info("  partitions=%3d  time=%.2fs  throughput=%.0f rows/s",
                 np_, elapsed, throughput)

    df_ss = pd.DataFrame(records)
    df_ss.to_csv(os.path.join(output_dir, "strong_scaling.csv"), index=False)

    # Fix speedup for first row
    base = df_ss.loc[0, "train_time_s"]
    df_ss["speedup"] = (base / df_ss["train_time_s"]).round(3)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].plot(df_ss["num_partitions"], df_ss["train_time_s"],   "o-b", label="Actual")
    ideal = [base * df_ss.loc[0, "num_partitions"] / p for p in df_ss["num_partitions"]]
    axes[0].plot(df_ss["num_partitions"], ideal, "--r", label="Ideal")
    axes[0].set_xlabel("Number of Partitions")
    axes[0].set_ylabel("Training Time (s)")
    axes[0].set_title("Strong Scaling")
    axes[0].legend()

    axes[1].plot(df_ss["num_partitions"], df_ss["speedup"], "s-g")
    axes[1].set_xlabel("Number of Partitions")
    axes[1].set_ylabel("Speedup")
    axes[1].set_title("Speedup vs. Ideal")

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "strong_scaling.png"), dpi=150)
    plt.close()
    log.info("Strong scaling results saved.")
    return df_ss


# ── Weak Scaling ──────────────────────────────────────────────────────────────
def profile_weak_scaling(train_df, output_dir: str):
    """
    Problem size grows proportionally with resources (partitions).
    Ideal: constant training time.
    """
    from pyspark.ml.regression import LinearRegression

    log.info("--- Weak Scaling ---")
    configs = [(0.1, 4), (0.2, 8), (0.4, 16), (0.8, 32)]
    records = []

    for frac, np_ in configs:
        sub = train_df.sample(fraction=frac, seed=42).repartition(np_)
        sub.cache(); sub.count()

        t0 = time.time()
        LinearRegression(featuresCol="features", labelCol="label",
                         maxIter=30, regParam=0.01).fit(sub)
        elapsed = time.time() - t0
        sub.unpersist()

        rows = int(train_df.count() * frac)
        records.append({
            "fraction": frac, "num_partitions": np_,
            "approx_rows": rows,
            "train_time_s": round(elapsed, 3)
        })
        log.info("  frac=%.1f  partitions=%2d  time=%.2fs", frac, np_, elapsed)

    df_ws = pd.DataFrame(records)
    df_ws.to_csv(os.path.join(output_dir, "weak_scaling.csv"), index=False)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(df_ws["num_partitions"], df_ws["train_time_s"], "o-b", label="Actual")
    ax.axhline(df_ws.loc[0, "train_time_s"], color="r", linestyle="--", label="Ideal (constant)")
    ax.set_xlabel("Number of Partitions")
    ax.set_ylabel("Training Time (s)")
    ax.set_title("Weak Scaling")
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "weak_scaling.png"), dpi=150)
    plt.close()
    log.info("Weak scaling results saved.")
    return df_ws


# ── I/O Throughput ────────────────────────────────────────────────────────────
def profile_io_throughput(spark, output_dir: str):
    """Measures read throughput from CSV vs Parquet."""
    log.info("--- I/O Throughput ---")
    records = []

    # Parquet read
    t0 = time.time()
    df_pq = spark.read.parquet(os.path.join(BASE_DIR, "project", "data", "parquet_weather"))
    n = df_pq.count()
    t_pq = time.time() - t0
    records.append({"format": "Parquet", "rows": n, "time_s": round(t_pq, 3),
                    "throughput_rows_s": round(n / t_pq, 0)})
    log.info("  Parquet: %d rows in %.2fs  (%.0f rows/s)", n, t_pq, n / t_pq)

    df_io = pd.DataFrame(records)
    df_io.to_csv(os.path.join(output_dir, "io_throughput.csv"), index=False)
    log.info("I/O throughput results saved.")
    return df_io


# ── Memory Estimation ─────────────────────────────────────────────────────────
def estimate_memory_usage(train_df, output_dir: str):
    """Estimate cached DataFrame memory from Spark storage UI."""
    log.info("--- Memory Usage Estimation ---")

    train_df.cache()
    n = train_df.count()

    # Query storage info via SparkContext
    sc = train_df.sql_ctx._sc
    rdd_info = sc._jvm.org.apache.spark.storage.StorageStatus  # placeholder pattern

    # Pandas size estimate (collect 1k rows, extrapolate)
    sample_pd = train_df.select("features").limit(1000).toPandas()
    bytes_per_row_est = sample_pd.memory_usage(deep=True).sum() / len(sample_pd)
    total_est_mb = bytes_per_row_est * n / 1024 / 1024

    memory_info = {
        "train_rows":           n,
        "bytes_per_row_est":    round(bytes_per_row_est, 2),
        "total_estimated_MB":   round(total_est_mb, 1),
        "driver_memory_config": "4g",
        "executor_memory_config": "4g",
        "note": "Estimate from 1000-row sample extrapolation"
    }
    with open(os.path.join(output_dir, "memory_usage.json"), "w") as f:
        json.dump(memory_info, f, indent=2)
    log.info("  Estimated cache memory: %.1f MB", total_est_mb)
    train_df.unpersist()
    return memory_info


# ── Cost-Performance Analysis ─────────────────────────────────────────────────
def cost_performance_analysis(df_ss: pd.DataFrame, output_dir: str):
    """
    Estimates monetary cost assuming AWS EMR pricing:
      - r5.xlarge (4 vCPU, 32 GB): $0.252 / hour per node
    Maps partition count → number of nodes → hourly cost.
    """
    log.info("--- Cost-Performance Analysis ---")
    HOURLY_COST_PER_NODE = 0.252   # USD, AWS r5.xlarge
    PARTITIONS_PER_NODE  = 4       # 4 cores per node

    df_cost = df_ss.copy()
    df_cost["num_nodes"]   = (df_cost["num_partitions"] / PARTITIONS_PER_NODE).astype(int).clip(lower=1)
    df_cost["hourly_cost"] = df_cost["num_nodes"] * HOURLY_COST_PER_NODE
    df_cost["job_cost_usd"] = (df_cost["train_time_s"] / 3600) * df_cost["hourly_cost"]

    df_cost.to_csv(os.path.join(output_dir, "cost_performance.csv"), index=False)

    fig, ax1 = plt.subplots(figsize=(9, 5))
    ax2 = ax1.twinx()
    ax1.plot(df_cost["num_nodes"], df_cost["train_time_s"],  "o-b", label="Training Time (s)")
    ax2.plot(df_cost["num_nodes"], df_cost["job_cost_usd"],  "s--r", label="Job Cost (USD)")
    ax1.set_xlabel("Number of Nodes")
    ax1.set_ylabel("Training Time (s)", color="b")
    ax2.set_ylabel("Estimated Job Cost (USD)", color="r")
    ax1.set_title("Cost-Performance Tradeoff")
    fig.legend(loc="upper right", bbox_to_anchor=(0.85, 0.85))
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "cost_performance.png"), dpi=150)
    plt.close()
    log.info("Cost-performance analysis saved.")
    return df_cost


# ── Bottleneck Identification ─────────────────────────────────────────────────
def identify_bottlenecks(df_ss: pd.DataFrame, output_dir: str):
    """
    Identify I/O vs computation bottleneck by comparing ideal vs actual speedup.
    Efficiency below 70% indicates I/O or network overhead.
    """
    log.info("--- Bottleneck Identification ---")
    base_time  = df_ss.loc[0, "train_time_s"]
    base_parts = df_ss.loc[0, "num_partitions"]

    df_bn = df_ss.copy()
    df_bn["ideal_time"]  = base_time * base_parts / df_bn["num_partitions"]
    df_bn["efficiency"]  = (df_bn["ideal_time"] / df_bn["train_time_s"]).clip(upper=1.0).round(3)
    df_bn["bottleneck"]  = df_bn["efficiency"].apply(
        lambda e: "I/O or Network overhead" if e < 0.70 else "Compute-bound (good)"
    )

    df_bn.to_csv(os.path.join(output_dir, "bottleneck_analysis.csv"), index=False)
    print(df_bn[["num_partitions", "train_time_s", "efficiency", "bottleneck"]].to_string(index=False))
    log.info("Bottleneck analysis saved.")
    return df_bn


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="PySpark Performance Profiler")
    parser.add_argument("--output-dir", default=OUTPUT_DIR)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    log.info("Output dir: %s", args.output_dir)

    spark = get_spark("WeatherProfiler")
    spark.sparkContext.setLogLevel("WARN")

    train_df = spark.read.parquet(os.path.join(FEAT_DIR, "train")).cache()
    log.info("Training data loaded: %d rows", train_df.count())

    # 1. Strong scaling
    df_ss = profile_strong_scaling(train_df, args.output_dir)

    # 2. Weak scaling
    df_ws = profile_weak_scaling(train_df, args.output_dir)

    # 3. I/O throughput
    df_io = profile_io_throughput(spark, args.output_dir)

    # 4. Memory estimation
    mem = estimate_memory_usage(train_df, args.output_dir)

    # 5. Cost-performance
    df_cost = cost_performance_analysis(df_ss, args.output_dir)

    # 6. Bottleneck identification
    df_bn = identify_bottlenecks(df_ss, args.output_dir)

    # Summary report
    summary = {
        "strong_scaling_best_partition": int(df_ss.loc[df_ss["train_time_s"].idxmin(), "num_partitions"]),
        "weak_scaling_efficiency_score": float((df_ws["train_time_s"].iloc[0] / df_ws["train_time_s"].iloc[-1]).round(3)),
        "parquet_throughput_rows_s":     int(df_io["throughput_rows_s"].iloc[-1]) if not df_io.empty else None,
        "estimated_cache_MB":            mem["total_estimated_MB"],
        "bottleneck_summary":            df_bn["bottleneck"].value_counts().to_dict(),
        "cheapest_viable_nodes":         int(df_cost.loc[df_cost["efficiency"] >= 0.7, "num_nodes"].min())
                                         if "efficiency" in df_cost else None
    }
    with open(os.path.join(args.output_dir, "profiling_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    log.info("Profiling complete. Summary:")
    for k, v in summary.items():
        log.info("  %-40s: %s", k, v)


if __name__ == "__main__":
    main()
