"""Bronze ingestion for `projects` and `survey_questions` (full-load reference datasets)."""

from __future__ import annotations

import argparse

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import IntegerType, StringType, StructField, StructType

from spark_jobs.common.spark_session import (
    get_lakehouse_root,
    get_landing_root,
    get_spark_session,
    join_path,
)

PROJECTS_RAW_SCHEMA = StructType(
    [
        StructField("project_id", StringType(), nullable=True),
        StructField("client_id", StringType(), nullable=True),
        StructField("budget_eur", StringType(), nullable=True),
        StructField("status", StringType(), nullable=True),
    ]
)

SURVEY_QUESTIONS_RAW_SCHEMA = StructType(
    [
        StructField("question_id", StringType(), nullable=True),
        StructField("dimension", StringType(), nullable=True),
        StructField("scale_min", IntegerType(), nullable=True),
        StructField("scale_max", IntegerType(), nullable=True),
        StructField("prompt_text", StringType(), nullable=True),
    ]
)


def _with_bronze_metadata(df: DataFrame, batch_date: str) -> DataFrame:
    return (
        df.withColumn("_batch_date", F.to_date(F.lit(batch_date)))
        .withColumn("_ingested_at", F.current_timestamp())
        .withColumn("_source_file", F.input_file_name())
    )


def ingest_projects(
    spark: SparkSession,
    batch_date: str,
    landing_root: str | None = None,
    lakehouse_root: str | None = None,
) -> DataFrame:
    """Read raw `projects.csv` and overwrite `bronze/projects` Delta."""
    resolved_landing = get_landing_root(landing_root)
    resolved_lakehouse = get_lakehouse_root(lakehouse_root)

    source_path = join_path(resolved_landing, "projects", "projects.csv")
    target_path = join_path(resolved_lakehouse, "bronze", "projects")

    raw_df = spark.read.option("header", "true").schema(PROJECTS_RAW_SCHEMA).csv(source_path)
    bronze_df = _with_bronze_metadata(raw_df, batch_date)

    (
        bronze_df.write.format("delta")
        .mode("overwrite")
        .option("overwriteSchema", "true")
        .save(target_path)
    )
    return bronze_df


def ingest_survey_questions(
    spark: SparkSession,
    batch_date: str,
    landing_root: str | None = None,
    lakehouse_root: str | None = None,
) -> DataFrame:
    """Read raw `survey_questions.json` and overwrite `bronze/survey_questions` Delta."""
    resolved_landing = get_landing_root(landing_root)
    resolved_lakehouse = get_lakehouse_root(lakehouse_root)

    source_path = join_path(resolved_landing, "survey_questions", "survey_questions.json")
    target_path = join_path(resolved_lakehouse, "bronze", "survey_questions")

    raw_df = (
        spark.read.option("multiLine", "true").schema(SURVEY_QUESTIONS_RAW_SCHEMA).json(source_path)
    )
    bronze_df = _with_bronze_metadata(raw_df, batch_date)

    (
        bronze_df.write.format("delta")
        .mode("overwrite")
        .option("overwriteSchema", "true")
        .save(target_path)
    )
    return bronze_df


def run(
    spark: SparkSession,
    batch_date: str,
    landing_root: str | None = None,
    lakehouse_root: str | None = None,
) -> tuple[DataFrame, DataFrame]:
    """Ingest full-load `projects` and `survey_questions` into Bronze Delta."""
    projects_df = ingest_projects(spark, batch_date, landing_root, lakehouse_root)
    questions_df = ingest_survey_questions(spark, batch_date, landing_root, lakehouse_root)
    return projects_df, questions_df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Ingest reference datasets into Bronze Delta.")
    parser.add_argument("--batch-date", required=True, help="Logical batch date (YYYY-MM-DD).")
    parser.add_argument("--landing-root", default=None, help="Override Landing Zone path.")
    parser.add_argument("--lakehouse-root", default=None, help="Override Lakehouse root path.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    spark = get_spark_session("bronze-ingest-reference")
    try:
        projects_df, questions_df = run(
            spark, args.batch_date, args.landing_root, args.lakehouse_root
        )
        print(
            f"Ingested {projects_df.count()} projects and {questions_df.count()} "
            f"survey_questions for batch_date={args.batch_date}"
        )
    finally:
        spark.stop()
