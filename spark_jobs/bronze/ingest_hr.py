"""Bronze ingestion for HR domain (`employees` CSV and `timesheets` Parquet)."""

from __future__ import annotations

import argparse

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import StringType, StructField, StructType

from spark_jobs.common.spark_session import (
    get_lakehouse_root,
    get_landing_root,
    get_spark_session,
    join_path,
)

EMPLOYEES_RAW_SCHEMA = StructType(
    [
        StructField("emp_id", StringType(), nullable=True),
        StructField("full_name", StringType(), nullable=True),
        StructField("department", StringType(), nullable=True),
        StructField("role", StringType(), nullable=True),
        StructField("seniority_level", StringType(), nullable=True),
        StructField("hourly_rate_eur", StringType(), nullable=True),
        StructField("hire_date", StringType(), nullable=True),
        StructField("last_promotion_date", StringType(), nullable=True),
        StructField("work_mode", StringType(), nullable=True),
        StructField("distance_km", StringType(), nullable=True),
        StructField("manager_id", StringType(), nullable=True),
        StructField("is_active", StringType(), nullable=True),
        StructField("termination_date", StringType(), nullable=True),
        StructField("churn_type", StringType(), nullable=True),
        StructField("snapshot_date", StringType(), nullable=True),
    ]
)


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


def ingest_employees(
    spark: SparkSession,
    batch_date: str,
    landing_root: str | None = None,
    lakehouse_root: str | None = None,
) -> DataFrame:
    """Ingest daily `employees` CSV snapshot into `bronze/employees`."""
    resolved_landing = get_landing_root(landing_root)
    resolved_lakehouse = get_lakehouse_root(lakehouse_root)

    source_path = join_path(resolved_landing, "employees", f"date={batch_date}", "part-000.csv")
    target_path = join_path(resolved_lakehouse, "bronze", "employees")

    raw_df = spark.read.option("header", "true").schema(EMPLOYEES_RAW_SCHEMA).csv(source_path)
    bronze_df = _with_bronze_metadata(raw_df, batch_date)
    _write_daily_partition(bronze_df, target_path, batch_date)
    return bronze_df


def ingest_timesheets(
    spark: SparkSession,
    batch_date: str,
    landing_root: str | None = None,
    lakehouse_root: str | None = None,
) -> DataFrame:
    """Ingest daily `timesheets` Parquet batch into `bronze/timesheets`."""
    resolved_landing = get_landing_root(landing_root)
    resolved_lakehouse = get_lakehouse_root(lakehouse_root)

    source_path = join_path(
        resolved_landing, "timesheets", f"date={batch_date}", "part-000.parquet"
    )
    target_path = join_path(resolved_lakehouse, "bronze", "timesheets")

    raw_df = spark.read.parquet(source_path)
    bronze_df = _with_bronze_metadata(raw_df, batch_date)
    _write_daily_partition(bronze_df, target_path, batch_date)
    return bronze_df


def run(
    spark: SparkSession,
    batch_date: str,
    landing_root: str | None = None,
    lakehouse_root: str | None = None,
) -> tuple[DataFrame, DataFrame]:
    """Ingest daily HR datasets (`employees`, `timesheets`) into Bronze Delta."""
    employees_df = ingest_employees(spark, batch_date, landing_root, lakehouse_root)
    timesheets_df = ingest_timesheets(spark, batch_date, landing_root, lakehouse_root)
    return employees_df, timesheets_df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Ingest HR datasets into Bronze Delta.")
    parser.add_argument("--batch-date", required=True, help="Logical batch date (YYYY-MM-DD).")
    parser.add_argument("--landing-root", default=None, help="Override Landing Zone path.")
    parser.add_argument("--lakehouse-root", default=None, help="Override Lakehouse root path.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    spark = get_spark_session("bronze-ingest-hr")
    try:
        employees_df, timesheets_df = run(
            spark, args.batch_date, args.landing_root, args.lakehouse_root
        )
        print(
            f"Ingested {employees_df.count()} employees and {timesheets_df.count()} "
            f"timesheets for batch_date={args.batch_date}"
        )
    finally:
        spark.stop()
