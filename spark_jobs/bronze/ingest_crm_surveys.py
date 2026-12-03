"""Bronze ingestion for `crm_events` and `employee_surveys` (JSONL batches)."""

from __future__ import annotations

import argparse

from delta.tables import DeltaTable
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import ArrayType, IntegerType, StringType, StructField, StructType

from spark_jobs.common.spark_session import (
    get_lakehouse_root,
    get_landing_root,
    get_spark_session,
    join_path,
)

CRM_EVENTS_RAW_SCHEMA = StructType(
    [
        StructField("event_id", StringType(), nullable=True),
        StructField("client_id", StringType(), nullable=True),
        StructField("event_type", StringType(), nullable=True),
        StructField("timestamp", StringType(), nullable=True),
        StructField("payload", StringType(), nullable=True),
    ]
)

SURVEY_ANSWER_RAW_SCHEMA = StructType(
    [
        StructField("question_id", StringType(), nullable=True),
        StructField("dimension", StringType(), nullable=True),
        StructField("numeric_score", IntegerType(), nullable=True),
        StructField("written_answer", StringType(), nullable=True),
    ]
)

EMPLOYEE_SURVEYS_RAW_SCHEMA = StructType(
    [
        StructField("survey_id", StringType(), nullable=True),
        StructField("emp_id", StringType(), nullable=True),
        StructField("submitted_at", StringType(), nullable=True),
        StructField("enps_score", IntegerType(), nullable=True),
        StructField("overall_comment", StringType(), nullable=True),
        StructField("answers", ArrayType(SURVEY_ANSWER_RAW_SCHEMA), nullable=True),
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


def ingest_crm_events(
    spark: SparkSession,
    batch_date: str,
    landing_root: str | None = None,
    lakehouse_root: str | None = None,
) -> DataFrame:
    """Ingest daily `crm_events` JSONL keeping raw JSON `payload` string intact."""
    resolved_landing = get_landing_root(landing_root)
    resolved_lakehouse = get_lakehouse_root(lakehouse_root)

    source_path = join_path(resolved_landing, "crm_events", f"date={batch_date}", "part-000.jsonl")
    target_path = join_path(resolved_lakehouse, "bronze", "crm_events")

    raw_df = spark.read.schema(CRM_EVENTS_RAW_SCHEMA).json(source_path)
    bronze_df = _with_bronze_metadata(raw_df, batch_date)
    _write_daily_partition(bronze_df, target_path, batch_date)
    return bronze_df


def ingest_employee_surveys(
    spark: SparkSession,
    batch_date: str,
    landing_root: str | None = None,
    lakehouse_root: str | None = None,
) -> DataFrame | None:
    """Ingest pulse `employee_surveys` JSONL when present for `batch_date`."""
    resolved_landing = get_landing_root(landing_root)
    resolved_lakehouse = get_lakehouse_root(lakehouse_root)

    source_path = join_path(
        resolved_landing, "employee_surveys", f"date={batch_date}", "part-000.jsonl"
    )
    target_path = join_path(resolved_lakehouse, "bronze", "employee_surveys")

    if not _path_exists(spark, source_path):
        if DeltaTable.isDeltaTable(spark, target_path):
            DeltaTable.forPath(spark, target_path).delete(f"_batch_date = '{batch_date}'")
        print(f"No employee_surveys file for batch_date={batch_date}; skipping.")
        return None

    raw_df = spark.read.schema(EMPLOYEE_SURVEYS_RAW_SCHEMA).json(source_path)
    bronze_df = _with_bronze_metadata(raw_df, batch_date)
    _write_daily_partition(bronze_df, target_path, batch_date)
    return bronze_df


def run(
    spark: SparkSession,
    batch_date: str,
    landing_root: str | None = None,
    lakehouse_root: str | None = None,
) -> tuple[DataFrame, DataFrame | None]:
    """Ingest CRM & Survey datasets (`crm_events`, `employee_surveys`) into Bronze Delta."""
    crm_df = ingest_crm_events(spark, batch_date, landing_root, lakehouse_root)
    surveys_df = ingest_employee_surveys(spark, batch_date, landing_root, lakehouse_root)
    return crm_df, surveys_df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Ingest CRM & Survey datasets into Bronze Delta.")
    parser.add_argument("--batch-date", required=True, help="Logical batch date (YYYY-MM-DD).")
    parser.add_argument("--landing-root", default=None, help="Override Landing Zone path.")
    parser.add_argument("--lakehouse-root", default=None, help="Override Lakehouse root path.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    spark = get_spark_session("bronze-ingest-crm-surveys")
    try:
        crm_df, surveys_df = run(spark, args.batch_date, args.landing_root, args.lakehouse_root)
        surveys_count = surveys_df.count() if surveys_df is not None else 0
        print(
            f"Ingested {crm_df.count()} crm_events and {surveys_count} "
            f"employee_surveys for batch_date={args.batch_date}"
        )
    finally:
        spark.stop()
