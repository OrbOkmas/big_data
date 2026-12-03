"""Bronze ingestion for Finance domain (`fx_rates`, `invoices`, `expenses`)."""

from __future__ import annotations

import argparse

from delta.tables import DeltaTable
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import StringType, StructField, StructType

from spark_jobs.common.spark_session import (
    get_lakehouse_root,
    get_landing_root,
    get_spark_session,
    join_path,
)

FX_RATES_RAW_SCHEMA = StructType(
    [
        StructField("rate_date", StringType(), nullable=True),
        StructField("currency_from", StringType(), nullable=True),
        StructField("currency_to", StringType(), nullable=True),
        StructField("rate", StringType(), nullable=True),
    ]
)

INVOICES_RAW_SCHEMA = StructType(
    [
        StructField("inv_id", StringType(), nullable=True),
        StructField("client_id", StringType(), nullable=True),
        StructField("project_id", StringType(), nullable=True),
        StructField("amount", StringType(), nullable=True),
        StructField("currency", StringType(), nullable=True),
        StructField("issued_at", StringType(), nullable=True),
        StructField("paid_at", StringType(), nullable=True),
    ]
)

EXPENSES_RAW_SCHEMA = StructType(
    [
        StructField("exp_id", StringType(), nullable=True),
        StructField("department", StringType(), nullable=True),
        StructField("category", StringType(), nullable=True),
        StructField("amount", StringType(), nullable=True),
        StructField("currency", StringType(), nullable=True),
        StructField("expense_date", StringType(), nullable=True),
    ]
)


def _path_exists(spark: SparkSession, path_str: str) -> bool:
    jvm = spark._jvm  # noqa: SLF001
    hadoop_path = jvm.org.apache.hadoop.fs.Path(path_str)
    fs = hadoop_path.getFileSystem(spark._jsc.hadoopConfiguration())  # noqa: SLF001
    return bool(fs.exists(hadoop_path))


def _with_bronze_metadata(df: DataFrame, batch_date: str) -> DataFrame:
    return (
        df.withColumn("_batch_date", F.to_date(F.lit(batch_date)))
        .withColumn("_ingested_at", F.current_timestamp())
        .withColumn("_source_file", F.input_file_name())
    )


def _write_daily_partition(df: DataFrame, target_path: str, batch_date: str) -> None:
    (
        df.write.format("delta")
        .mode("overwrite")
        .partitionBy("_batch_date")
        .option("replaceWhere", f"_batch_date = '{batch_date}'")
        .save(target_path)
    )


def ingest_fx_rates(
    spark: SparkSession,
    batch_date: str,
    landing_root: str | None = None,
    lakehouse_root: str | None = None,
) -> DataFrame | None:
    """Ingest weekday `fx_rates` JSON into `bronze/fx_rates`, skipping weekends gracefully."""
    resolved_landing = get_landing_root(landing_root)
    resolved_lakehouse = get_lakehouse_root(lakehouse_root)

    source_path = join_path(resolved_landing, "fx_rates", f"date={batch_date}", "part-000.json")
    target_path = join_path(resolved_lakehouse, "bronze", "fx_rates")

    if not _path_exists(spark, source_path):
        if DeltaTable.isDeltaTable(spark, target_path):
            DeltaTable.forPath(spark, target_path).delete(f"_batch_date = '{batch_date}'")
        print(f"No fx_rates file for batch_date={batch_date} (weekend/holiday); skipping.")
        return None

    raw_df = spark.read.option("multiLine", "true").schema(FX_RATES_RAW_SCHEMA).json(source_path)
    bronze_df = _with_bronze_metadata(raw_df, batch_date)
    _write_daily_partition(bronze_df, target_path, batch_date)
    return bronze_df


def ingest_invoices(
    spark: SparkSession,
    batch_date: str,
    landing_root: str | None = None,
    lakehouse_root: str | None = None,
) -> DataFrame:
    """Ingest daily `invoices` JSONL preserving raw date strings into `bronze/invoices`."""
    resolved_landing = get_landing_root(landing_root)
    resolved_lakehouse = get_lakehouse_root(lakehouse_root)

    source_path = join_path(resolved_landing, "invoices", f"date={batch_date}", "part-000.jsonl")
    target_path = join_path(resolved_lakehouse, "bronze", "invoices")

    raw_df = spark.read.schema(INVOICES_RAW_SCHEMA).json(source_path)
    bronze_df = _with_bronze_metadata(raw_df, batch_date)
    _write_daily_partition(bronze_df, target_path, batch_date)
    return bronze_df


def ingest_expenses(
    spark: SparkSession,
    batch_date: str,
    landing_root: str | None = None,
    lakehouse_root: str | None = None,
) -> DataFrame:
    """Ingest daily `expenses` CSV into `bronze/expenses`."""
    resolved_landing = get_landing_root(landing_root)
    resolved_lakehouse = get_lakehouse_root(lakehouse_root)

    source_path = join_path(resolved_landing, "expenses", f"date={batch_date}", "part-000.csv")
    target_path = join_path(resolved_lakehouse, "bronze", "expenses")

    raw_df = spark.read.option("header", "true").schema(EXPENSES_RAW_SCHEMA).csv(source_path)
    bronze_df = _with_bronze_metadata(raw_df, batch_date)
    _write_daily_partition(bronze_df, target_path, batch_date)
    return bronze_df


def run(
    spark: SparkSession,
    batch_date: str,
    landing_root: str | None = None,
    lakehouse_root: str | None = None,
) -> tuple[DataFrame | None, DataFrame, DataFrame]:
    """Ingest Finance datasets (`fx_rates`, `invoices`, `expenses`) into Bronze Delta."""
    fx_df = ingest_fx_rates(spark, batch_date, landing_root, lakehouse_root)
    invoices_df = ingest_invoices(spark, batch_date, landing_root, lakehouse_root)
    expenses_df = ingest_expenses(spark, batch_date, landing_root, lakehouse_root)
    return fx_df, invoices_df, expenses_df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Ingest Finance datasets into Bronze Delta.")
    parser.add_argument("--batch-date", required=True, help="Logical batch date (YYYY-MM-DD).")
    parser.add_argument("--landing-root", default=None, help="Override Landing Zone path.")
    parser.add_argument("--lakehouse-root", default=None, help="Override Lakehouse root path.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    spark = get_spark_session("bronze-ingest-finance")
    try:
        fx_df, invoices_df, expenses_df = run(
            spark, args.batch_date, args.landing_root, args.lakehouse_root
        )
        fx_count = fx_df.count() if fx_df is not None else 0
        print(
            f"Ingested {fx_count} fx_rates, {invoices_df.count()} invoices, and "
            f"{expenses_df.count()} expenses for batch_date={args.batch_date}"
        )
    finally:
        spark.stop()
