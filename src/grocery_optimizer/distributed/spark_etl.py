"""Bounded local Spark ETL over the Phase 2 synthetic POS and sensor files."""
from __future__ import annotations

import contextlib
import ctypes
import io
import json
import os
from pathlib import Path
import shutil
import tempfile
from typing import Any
from uuid import uuid4

import pandas as pd

from .rdd_demo import run_rdd_demo


def _set_java_home() -> str:
    """Find a JDK home for PySpark, preferring documented Spark versions."""
    pf = Path(os.environ.get("ProgramFiles", r"C:\Program Files"))
    candidates: list[Path] = []
    # Prefer JDK majors documented by the current Spark release over a newer,
    # unlisted JDK that may happen to be first on PATH.
    for major in (25, 21, 17):
        for parent in (pf / "Java", pf / "Microsoft"):
            candidates.extend(sorted(parent.glob(f"jdk-{major}*"), reverse=True))
    if os.environ.get("JAVA_HOME"):
        candidates.append(Path(os.environ["JAVA_HOME"]))
    java_dir = pf / "Java"
    if java_dir.is_dir():
        candidates.extend(sorted(java_dir.glob("jdk-*"), reverse=True))
        candidates.append(java_dir / "latest")
    candidates = list(dict.fromkeys(candidates))
    for home in candidates:
        java = home / "bin" / "java.exe"
        if java.is_file():
            os.environ["JAVA_HOME"] = str(home.resolve())
            os.environ.setdefault("PATH", str(home / "bin") + os.pathsep + os.environ.get("PATH", ""))
            return str(home.resolve())
    found = shutil.which("java")
    if found:
        return str(Path(found).resolve().parent.parent)
    raise RuntimeError("Java was not found. Install a Spark-supported JDK and set JAVA_HOME.")


def _schemas() -> dict[str, Any]:
    from pyspark.sql.types import (
        BooleanType, DoubleType, IntegerType, StringType, StructField, StructType,
        TimestampType,
    )

    def schema(fields: list[tuple[str, Any]]) -> StructType:
        return StructType([StructField(name, dtype, True) for name, dtype in fields])

    return {
        "pos": schema([
            ("event_id", StringType()), ("event_ts", TimestampType()),
            ("store_id", StringType()), ("sku_id", StringType()),
            ("qty_sold", IntegerType()), ("price_inr", DoubleType()),
            ("transaction_id", StringType()), ("markdown_fraction", DoubleType()),
            ("revenue_inr", DoubleType()), ("origin", StringType()),
        ]),
        "sensors": schema([
            ("event_id", StringType()), ("event_ts", TimestampType()),
            ("store_id", StringType()), ("storage_zone", StringType()),
            ("temp_c", DoubleType()), ("sensor_id", StringType()),
            ("humidity_pct", DoubleType()), ("event_type", StringType()),
            ("origin", StringType()),
        ]),
        "products": schema([
            ("sku_id", StringType()), ("category", StringType()),
            ("name", StringType()), ("unit", StringType()),
            ("list_price_inr", DoubleType()), ("unit_cost_inr", DoubleType()),
            ("shelf_life_days", IntegerType()), ("temp_limit_c", DoubleType()),
            ("storage_zone", StringType()), ("base_daily_demand", DoubleType()),
            ("price_elasticity", DoubleType()), ("disposal_cost_inr", DoubleType()),
            ("shelf_life_source", StringType()), ("foodkeeper_reference_days", DoubleType()),
            ("origin", StringType()),
        ]),
        "lots": schema([
            ("store_id", StringType()), ("sku_id", StringType()), ("lot_id", StringType()),
            ("received_at", TimestampType()), ("expiry_at", TimestampType()),
            ("initial_qty", IntegerType()), ("storage_zone", StringType()),
            ("unit_cost_inr", DoubleType()), ("disposal_cost_inr", DoubleType()),
            ("batch_shelf_life_days", IntegerType()), ("origin", StringType()),
        ]),
        "waste": schema([
            ("event_id", StringType()), ("event_ts", TimestampType()),
            ("store_id", StringType()), ("sku_id", StringType()), ("lot_id", StringType()),
            ("waste_type", StringType()), ("waste_qty", IntegerType()),
            ("temperature_exposure", DoubleType()), ("disposal_cost_inr", DoubleType()),
            ("quarantine_disposal", BooleanType()), ("origin", StringType()),
        ]),
    }


def _short_windows_path(path: str | Path) -> str:
    """Resolve an existing Windows 8.3 path for Spark's batch-file launcher."""
    text = str(Path(path).resolve())
    if os.name != "nt":
        return text
    buffer = ctypes.create_unicode_buffer(32768)
    length = ctypes.windll.kernel32.GetShortPathNameW(text, buffer, len(buffer))
    if length == 0:
        raise OSError(f"Windows could not resolve a short path for {text}")
    short = buffer.value
    if " " in short:
        raise RuntimeError(f"The filesystem has no short alias for Spark path: {text}")
    return short


def _configure_spark_launch(java_home: str, project_root: Path) -> dict[str, Any]:
    """Use no-space Windows path aliases for Spark, Java and gateway temp files."""
    import pyspark

    spark_home = Path(pyspark.__file__).resolve().parent
    original = {name: os.environ.get(name) for name in (
        "JAVA_HOME", "SPARK_HOME", "TEMP", "TMP", "SPARK_LOCAL_IP",
        "PYSPARK_PYTHON", "PYSPARK_DRIVER_PYTHON",
    )}
    original_tempdir = tempfile.tempdir
    temp_dir = project_root.resolve() / "tmp" / f"unit5_spark_{uuid4().hex[:10]}"
    temp_dir.mkdir(parents=True, exist_ok=False)
    short_temp = _short_windows_path(temp_dir)
    os.environ["JAVA_HOME"] = _short_windows_path(java_home)
    os.environ["SPARK_HOME"] = _short_windows_path(spark_home)
    os.environ["TEMP"] = short_temp
    os.environ["TMP"] = short_temp
    os.environ["SPARK_LOCAL_IP"] = "127.0.0.1"
    # Spark starts Python workers in child processes. Pin both launchers to
    # this venv's executable instead of Windows' disabled Store alias.
    python_executable = os.sys.executable
    os.environ["PYSPARK_PYTHON"] = python_executable
    os.environ["PYSPARK_DRIVER_PYTHON"] = python_executable
    tempfile.tempdir = short_temp
    return {"original": original, "original_tempdir": original_tempdir, "temp_dir": temp_dir}


def _restore_spark_launch(state: dict[str, Any]) -> None:
    """Restore environment and remove only this run's temporary aliases/files."""
    for name, value in state["original"].items():
        if value is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = value
    tempfile.tempdir = state["original_tempdir"]
    shutil.rmtree(state["temp_dir"], ignore_errors=True)


def _records(frame: Any) -> list[dict[str, Any]]:
    return [row.asDict(recursive=True) for row in frame.collect()]


def _write_frame(frame: Any, path: Path) -> None:
    """Persist collected results with PyArrow, avoiding Hadoop's Windows file committer."""
    records = _records(frame)
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records).to_parquet(path.with_suffix(".parquet"), index=False)


def run_spark_etl(project_root: str | Path) -> dict[str, Any]:
    """Run local Spark ETL, RDD comparison, Pandas validation and plan capture."""
    from pyspark.sql import SparkSession, functions as F

    root = Path(project_root).resolve()
    java_home = _set_java_home()
    launch_state = _configure_spark_launch(java_home, root)
    os.environ.setdefault("PYSPARK_PYTHON", os.sys.executable)
    spark = None
    try:
        spark = (
            SparkSession.builder.master("local[2]")
            .appName("Project24-Unit5")
            .config("spark.ui.enabled", "false")
            .config("spark.sql.shuffle.partitions", "2")
            .config("spark.default.parallelism", "2")
            .config("spark.sql.session.timeZone", "Asia/Kolkata")
            .config("spark.driver.host", "127.0.0.1")
            .getOrCreate()
        )
        spark.sparkContext.setLogLevel("ERROR")
        raw = root / "data" / "raw" / "synthetic"
        schema = _schemas()
        pos = spark.read.schema(schema["pos"]).option("header", True).option("mode", "FAILFAST").csv(str(raw / "pos.csv"))
        sensors = spark.read.schema(schema["sensors"]).option("mode", "FAILFAST").json(str(raw / "sensors.jsonl"))
        products = spark.read.schema(schema["products"]).option("header", True).option("mode", "FAILFAST").csv(str(raw / "products.csv"))
        lots = spark.read.schema(schema["lots"]).option("header", True).option("mode", "FAILFAST").csv(str(raw / "lots.csv"))
        waste = spark.read.schema(schema["waste"]).option("header", True).option("mode", "FAILFAST").csv(str(raw / "waste_events.csv"))

        required = {
            "pos": (pos, ["event_id", "event_ts", "store_id", "sku_id", "qty_sold", "revenue_inr"]),
            "sensors": (sensors, ["event_id", "event_ts", "store_id", "storage_zone", "temp_c"]),
            "products": (products, ["sku_id", "category", "storage_zone", "temp_limit_c"]),
            "lots": (lots, ["store_id", "sku_id", "lot_id", "received_at", "expiry_at", "initial_qty"]),
            "waste_events": (waste, ["event_id", "event_ts", "lot_id", "waste_qty"]),
        }
        validation: dict[str, Any] = {}
        for name, (frame, keys) in required.items():
            null_condition = None
            for key in keys:
                condition = F.col(key).isNull()
                null_condition = condition if null_condition is None else (null_condition | condition)
            null_rows = frame.filter(null_condition).count() if null_condition is not None else 0
            id_column = "event_id" if "event_id" in frame.columns else "lot_id" if "lot_id" in frame.columns else "sku_id"
            duplicate_rows = frame.count() - frame.select(id_column).distinct().count()
            validation[name] = {"rows": frame.count(), "null_key_rows": int(null_rows), "duplicate_identifier_rows": int(duplicate_rows)}
            if null_rows or duplicate_rows:
                raise ValueError(f"Spark validation failed for {name}: {validation[name]}")

        pos_date = pos.withColumn("sale_date", F.to_date("event_ts"))
        daily_sales = (
            pos_date.groupBy("store_id", "sku_id", "sale_date")
            .agg(F.sum("qty_sold").alias("quantity_sold"), F.sum("revenue_inr").alias("revenue_inr"), F.count("*").alias("pos_lines"))
        )
        daily_revenue = pos_date.groupBy("store_id", "sale_date").agg(F.sum("revenue_inr").alias("revenue_inr"), F.sum("qty_sold").alias("quantity_sold"))
        category_sales = (
            pos_date.join(products.select("sku_id", "category"), on="sku_id", how="inner")
            .groupBy("category").agg(F.sum("qty_sold").alias("quantity_sold"), F.sum("revenue_inr").alias("revenue_inr"))
            .orderBy(F.desc("quantity_sold"), "category")
        )
        sensor_hour = F.date_trunc("hour", F.col("event_ts"))
        hourly_sensor = (
            sensors.withColumn("event_hour", sensor_hour)
            .groupBy("store_id", "storage_zone", "event_hour")
            .agg(F.avg("temp_c").alias("avg_temp_c"), F.min("temp_c").alias("min_temp_c"), F.max("temp_c").alias("max_temp_c"), F.count("*").alias("readings"))
        )
        hourly_product_temperature = (
            sensors.join(products.select("sku_id", "storage_zone", "temp_limit_c"), on="storage_zone", how="inner")
            .withColumn("event_hour", F.date_trunc("hour", F.col("event_ts")))
            .groupBy("store_id", "sku_id", "storage_zone", "temp_limit_c", "event_hour")
            .agg(
                F.avg("temp_c").alias("avg_temp_c"), F.min("temp_c").alias("min_temp_c"),
                F.max("temp_c").alias("max_temp_c"), F.count("*").alias("readings"),
                F.sum(F.when(F.col("temp_c") > F.col("temp_limit_c"), 1).otherwise(0)).alias("excursion_readings"),
            )
            .withColumn("temperature_excursion", F.col("excursion_readings") > 0)
        )

        # Compare the distributed daily groupby to an independent Pandas groupby.
        pos_pd = pd.read_csv(raw / "pos.csv")
        pos_pd["sale_date"] = pd.to_datetime(pos_pd["event_ts"], utc=True).dt.tz_convert("Asia/Kolkata").dt.date
        pandas_daily = (
            pos_pd.groupby(["store_id", "sku_id", "sale_date"], as_index=False)
            .agg(quantity_sold=("qty_sold", "sum"), revenue_inr=("revenue_inr", "sum"), pos_lines=("event_id", "size"))
            .sort_values(["store_id", "sku_id", "sale_date"]).reset_index(drop=True)
        )
        spark_daily = pd.DataFrame(_records(daily_sales.orderBy("store_id", "sku_id", "sale_date")))
        if not spark_daily.empty:
            spark_daily["sale_date"] = pd.to_datetime(spark_daily["sale_date"]).dt.date
        pandas_daily = pandas_daily.sort_values(["store_id", "sku_id", "sale_date"]).reset_index(drop=True)
        columns = ["store_id", "sku_id", "sale_date", "quantity_sold", "revenue_inr", "pos_lines"]
        validation_merge = pandas_daily[columns].merge(spark_daily[columns], on=["store_id", "sku_id", "sale_date"], suffixes=("_pandas", "_spark"), validate="one_to_one")
        quantities_agree = validation_merge["quantity_sold_pandas"].equals(validation_merge["quantity_sold_spark"])
        lines_agree = validation_merge["pos_lines_pandas"].equals(validation_merge["pos_lines_spark"])
        revenue_agree = bool((validation_merge["revenue_inr_pandas"] - validation_merge["revenue_inr_spark"]).abs().max() < 1e-6)
        pandas_spark_agree = bool(quantities_agree and lines_agree and revenue_agree and len(validation_merge) == len(pandas_daily))
        if not pandas_spark_agree:
            raise AssertionError("Spark daily POS totals do not match the Pandas reference")

        rdd_summary = run_rdd_demo(pos)
        query = (
            pos.filter(F.col("qty_sold") > 0)
            .select("store_id", "sku_id", "qty_sold", "revenue_inr")
            .join(products.select("sku_id", "category"), on="sku_id", how="inner")
            .groupBy("store_id", "category")
            .agg(F.sum("qty_sold").alias("quantity_sold"), F.sum("revenue_inr").alias("revenue_inr"))
        )
        plan_capture = io.StringIO()
        with contextlib.redirect_stdout(plan_capture):
            query.explain("extended")
        plan = plan_capture.getvalue()
        plan_path = root / "reports" / "unit5" / "spark_execution_plan.txt"
        plan_path.parent.mkdir(parents=True, exist_ok=True)
        plan_path.write_text(plan + "\n# Project 24 context: source POS and products are marked synthetic.\n", encoding="utf-8")

        output = root / "data" / "processed" / "unit5" / "spark"
        output.mkdir(parents=True, exist_ok=True)
        for name, frame in {
            "daily_sales": daily_sales, "daily_revenue": daily_revenue,
            "category_sales": category_sales, "hourly_sensor": hourly_sensor,
            "hourly_product_temperature": hourly_product_temperature,
        }.items():
            _write_frame(frame, output / name)
        category_pd = pd.DataFrame(_records(category_sales))
        figures = root / "outputs" / "figures" / "unit5"
        figures.mkdir(parents=True, exist_ok=True)
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(8, 4.5))
        if not category_pd.empty:
            ax.bar(category_pd["category"], category_pd["quantity_sold"], color="#2f7e70")
        ax.set(title="Synthetic POS quantity by product category", xlabel="Category", ylabel="Units sold")
        ax.tick_params(axis="x", rotation=25)
        fig.tight_layout()
        fig.savefig(figures / "spark_category_sales.png", dpi=150)
        plt.close(fig)

        summary = {
            "status": "complete", "spark_version": spark.version, "master": "local[2]",
            "java_home": java_home, "session_timezone": spark.conf.get("spark.sql.session.timeZone"),
            "provenance": "Phase 2 synthetic data; timestamps parsed as Asia/Kolkata local instants",
            "input_rows": validation,
            "result_rows": {
                "daily_store_sku_sales": daily_sales.count(), "daily_store_revenue": daily_revenue.count(),
                "category_sales": category_sales.count(), "hourly_sensor_summaries": hourly_sensor.count(),
                "hourly_product_temperature": hourly_product_temperature.count(),
            },
            "pandas_daily_aggregation_agrees": pandas_spark_agree,
            "pandas_reference_rows": len(pandas_daily), "spark_reference_rows": len(spark_daily),
            "rdd": rdd_summary, "execution_plan": str(plan_path.relative_to(root)),
            "execution_plan_sections": {
                key: key in plan for key in ["Parsed Logical Plan", "Analyzed Logical Plan", "Optimized Logical Plan", "Physical Plan"]
            },
            "outputs": str(output.relative_to(root)),
            "figure": str((figures / "spark_category_sales.png").relative_to(root)),
        }
        summary_path = root / "reports" / "unit5" / "spark_summary.json"
        summary_path.write_text(json.dumps(summary, indent=2, default=str) + "\n", encoding="utf-8")
        return summary
    finally:
        try:
            if spark is not None:
                spark.stop()
        finally:
            _restore_spark_launch(launch_state)
