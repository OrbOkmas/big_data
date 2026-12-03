"""Silver transformation & quarantine job for survey responses and exploded answers."""

from __future__ import annotations

import argparse
import uuid
from datetime import date, datetime, timezone

from delta.tables import DeltaTable
from pyspark.sql import DataFrame, SparkSession, Window
from pyspark.sql import functions as F

from dq.framework import DQCheckResult, check_not_null, enforce_dq_gate, write_audit_results
from spark_jobs.common.spark_session import get_lakehouse_root, get_spark_session, join_path


def _delete_partition_if_exists(spark: SparkSession, table_path: str, batch_date: str) -> None:
    if DeltaTable.isDeltaTable(spark, table_path):
        DeltaTable.forPath(spark, table_path).delete(f"_batch_date = DATE '{batch_date}'")


def _write_partitioned_append(
    spark: SparkSession, df: DataFrame, table_path: str, batch_date: str
) -> None:
    if DeltaTable.isDeltaTable(spark, table_path):
        DeltaTable.forPath(spark, table_path).delete(f"_batch_date = DATE '{batch_date}'")
        if not df.isEmpty():
            df.write.format("delta").mode("append").partitionBy("_batch_date").save(table_path)
    else:
        df.write.format("delta").mode("overwrite").partitionBy("_batch_date").save(table_path)


def transform_surveys(
    spark: SparkSession,
    batch_date: str,
    lakehouse_root: str | None = None,
    run_id: str | None = None,
) -> tuple[DataFrame | None, DataFrame | None]:
    """Build `silver_survey_responses` and `silver_survey_answers` for `batch_date`."""
    resolved_lakehouse = get_lakehouse_root(lakehouse_root)
    resolved_run_id = run_id or f"manual-{batch_date}-{uuid.uuid4().hex[:8]}"

    bronze_surveys_path = join_path(resolved_lakehouse, "bronze", "employee_surveys")
    bronze_questions_path = join_path(resolved_lakehouse, "bronze", "survey_questions")
    silver_resp_path = join_path(resolved_lakehouse, "silver", "silver_survey_responses")
    silver_ans_path = join_path(resolved_lakehouse, "silver", "silver_survey_answers")
    quarantine_ans_path = join_path(resolved_lakehouse, "silver_quarantine", "survey_answers")
    audit_path = join_path(resolved_lakehouse, "dq", "dq_audit_results")

    if not DeltaTable.isDeltaTable(spark, bronze_surveys_path):
        print(f"No bronze/employee_surveys table yet for batch_date={batch_date}; skipping.")
        return None, None

    batch_surveys = (
        spark.read.format("delta")
        .load(bronze_surveys_path)
        .filter(F.col("_batch_date") == F.to_date(F.lit(batch_date)))
    )

    if batch_surveys.isEmpty():
        _delete_partition_if_exists(spark, silver_resp_path, batch_date)
        _delete_partition_if_exists(spark, silver_ans_path, batch_date)
        _delete_partition_if_exists(spark, quarantine_ans_path, batch_date)
        print(f"No survey submissions for batch_date={batch_date}; skipping.")
        return None, None

    dedup_win = Window.partitionBy("survey_id").orderBy(
        F.col("submitted_at").asc_nulls_last(),
        F.col("_ingested_at").desc(),
    )
    dedup_surveys = (
        batch_surveys.withColumn("survey_id", F.trim(F.col("survey_id")))
        .withColumn("emp_id", F.trim(F.col("emp_id")))
        .withColumn("_rn", F.row_number().over(dedup_win))
        .filter(F.col("_rn") == 1)
        .drop("_rn")
        .withColumn("submitted_ts", F.to_timestamp(F.col("submitted_at")))
        .withColumn("submitted_date", F.to_date(F.col("submitted_ts")))
        .withColumn(
            "enps_category",
            F.when(F.col("enps_score").between(9, 10), F.lit("Promoter"))
            .when(F.col("enps_score").between(7, 8), F.lit("Passive"))
            .when(F.col("enps_score").between(0, 6), F.lit("Detractor"))
            .otherwise(F.lit("Invalid")),
        )
    )

    responses_df = (
        dedup_surveys.filter(F.col("enps_category") != F.lit("Invalid"))
        .drop("answers", "submitted_at")
        .withColumn("_silver_updated_at", F.current_timestamp())
    )
    _write_partitioned_append(spark, responses_df, silver_resp_path, batch_date)

    questions_df = (
        spark.read.format("delta")
        .load(bronze_questions_path)
        .select("question_id", "scale_min", "scale_max", "prompt_text")
    )

    exploded_df = (
        dedup_surveys.select(
            "survey_id",
            "emp_id",
            "submitted_ts",
            "submitted_date",
            "_batch_date",
            "_ingested_at",
            "_source_file",
            F.explode("answers").alias("ans"),
        )
        .select(
            "survey_id",
            "emp_id",
            "submitted_ts",
            "submitted_date",
            F.trim(F.col("ans.question_id")).alias("question_id"),
            F.trim(F.col("ans.dimension")).alias("dimension"),
            F.col("ans.numeric_score").cast("int").alias("numeric_score"),
            F.col("ans.written_answer").alias("written_answer"),
            "_batch_date",
            "_ingested_at",
            "_source_file",
        )
        .join(F.broadcast(questions_df), on="question_id", how="left")
    )

    ans_reasons = F.array(
        F.when(F.col("scale_min").isNull(), F.lit("unknown_question_id")),
        F.when(F.col("numeric_score").isNull(), F.lit("missing_numeric_score")),
        F.when(
            F.col("scale_min").isNotNull()
            & (
                (F.col("numeric_score") < F.col("scale_min"))
                | (F.col("numeric_score") > F.col("scale_max"))
            ),
            F.lit("score_out_of_bounds"),
        ),
    )

    eval_ans = exploded_df.withColumn("dq_reasons", F.filter(ans_reasons, lambda r: r.isNotNull()))

    quarantine_ans = eval_ans.filter(F.size("dq_reasons") > 0).drop(
        "scale_min", "scale_max", "prompt_text"
    )
    valid_ans = (
        eval_ans.filter(F.size("dq_reasons") == 0)
        .drop("dq_reasons", "scale_min", "scale_max")
        .withColumn(
            "has_written_comment",
            F.col("written_answer").isNotNull() & (F.length(F.trim(F.col("written_answer"))) > 0),
        )
        .withColumn("_silver_updated_at", F.current_timestamp())
    )

    _write_partitioned_append(spark, valid_ans, silver_ans_path, batch_date)
    _write_partitioned_append(spark, quarantine_ans, quarantine_ans_path, batch_date)

    # DQ checks
    parsed_bd = date.fromisoformat(batch_date)
    total_ans = eval_ans.count()
    missing_comment_count = valid_ans.filter(~F.col("has_written_comment")).count()

    results = [
        check_not_null(
            responses_df,
            "survey_id",
            run_id=resolved_run_id,
            batch_date=batch_date,
            layer="silver",
            table_name="silver_survey_responses",
            severity="ERROR",
        ),
        check_not_null(
            valid_ans,
            "numeric_score",
            run_id=resolved_run_id,
            batch_date=batch_date,
            layer="silver",
            table_name="silver_survey_answers",
            severity="ERROR",
        ),
        DQCheckResult(
            run_id=resolved_run_id,
            batch_date=parsed_bd,
            layer="silver",
            table_name="silver_survey_answers",
            check_name="missing_written_comments",
            severity="WARN",
            status="WARN" if missing_comment_count > 0 else "PASS",
            failed_count=missing_comment_count,
            total_count=total_ans,
            checked_at=datetime.now(timezone.utc),
        ),
    ]
    write_audit_results(spark, results, audit_path)
    enforce_dq_gate(results)

    return responses_df, valid_ans


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build silver_survey_responses and silver_survey_answers."
    )
    parser.add_argument("--batch-date", required=True, help="Logical batch date (YYYY-MM-DD).")
    parser.add_argument("--lakehouse-root", default=None, help="Override Lakehouse root path.")
    parser.add_argument("--run-id", default=None, help="Orchestrator run identifier.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    spark = get_spark_session("silver-transform-surveys")
    try:
        resp_df, ans_df = transform_surveys(
            spark, args.batch_date, args.lakehouse_root, args.run_id
        )
        if resp_df is not None and ans_df is not None:
            print(
                f"Silver surveys complete for batch_date={args.batch_date}: "
                f"responses={resp_df.count()}, answers={ans_df.count()}"
            )
    finally:
        spark.stop()
