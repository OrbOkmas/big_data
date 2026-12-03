"""Silver transformation & quarantine job for `silver_timesheets`."""

from __future__ import annotations

import argparse
import uuid
from datetime import date, datetime, timezone

from delta.tables import DeltaTable
from pyspark.sql import DataFrame, SparkSession, Window
from pyspark.sql import functions as F

from dq.framework import DQCheckResult, check_not_null, enforce_dq_gate, write_audit_results
from spark_jobs.common.spark_session import get_lakehouse_root, get_spark_session, join_path


def _write_quarantine(
    spark: SparkSession, quarantine_df: DataFrame, quarantine_path: str, batch_date: str
) -> None:
    if DeltaTable.isDeltaTable(spark, quarantine_path):
        DeltaTable.forPath(spark, quarantine_path).delete(f"_batch_date = DATE '{batch_date}'")
        if not quarantine_df.isEmpty():
            (
                quarantine_df.write.format("delta")
                .mode("append")
                .partitionBy("_batch_date")
                .save(quarantine_path)
            )
    else:
        (
            quarantine_df.write.format("delta")
            .mode("overwrite")
            .partitionBy("_batch_date")
            .save(quarantine_path)
        )


def transform_timesheets(
    spark: SparkSession,
    batch_date: str,
    lakehouse_root: str | None = None,
    run_id: str | None = None,
) -> tuple[DataFrame, DataFrame]:
    """Transform `bronze/timesheets` into `silver/silver_timesheets` and quarantine invalid rows."""
    resolved_lakehouse = get_lakehouse_root(lakehouse_root)
    resolved_run_id = run_id or f"manual-{batch_date}-{uuid.uuid4().hex[:8]}"

    bronze_path = join_path(resolved_lakehouse, "bronze", "timesheets")
    emp_path = join_path(resolved_lakehouse, "silver", "silver_employees_scd2")
    silver_path = join_path(resolved_lakehouse, "silver", "silver_timesheets")
    quarantine_path = join_path(resolved_lakehouse, "silver_quarantine", "timesheets")
    audit_path = join_path(resolved_lakehouse, "dq", "dq_audit_results")

    bronze_df = (
        spark.read.format("delta")
        .load(bronze_path)
        .filter(F.col("_batch_date") == F.to_date(F.lit(batch_date)))
    )
    raw_count = bronze_df.count()

    normalized_df = (
        bronze_df.withColumn("ts_id", F.trim(F.col("ts_id")))
        .withColumn("emp_id", F.trim(F.col("emp_id")))
        .withColumn(
            "project_id",
            F.when(F.length(F.trim(F.col("project_id"))) == 0, F.lit(None)).otherwise(
                F.trim(F.col("project_id"))
            ),
        )
        .withColumn("work_date", F.to_date(F.col("work_date")))
        .withColumn("hours", F.col("hours").cast("double"))
    )

    # Deterministic ts_id tie-breaker: prefer valid hours & project_id, then lowest hours
    is_valid_candidate = (
        F.col("project_id").isNotNull() & (F.col("hours") > 0) & (F.col("hours") <= 24)
    )
    dedup_win = Window.partitionBy("ts_id").orderBy(
        F.when(is_valid_candidate, F.lit(0)).otherwise(F.lit(1)).asc(),
        F.col("work_date").asc(),
        F.col("hours").asc_nulls_last(),
        F.col("project_id").asc_nulls_last(),
    )
    dedup_df = (
        normalized_df.withColumn("_rn", F.row_number().over(dedup_win))
        .filter(F.col("_rn") == 1)
        .drop("_rn")
    )
    dedup_count = dedup_df.count()

    # Check post-termination entries against employee termination_date
    emp_term_df = (
        spark.read.format("delta")
        .load(emp_path)
        .filter(F.col("termination_date").isNotNull())
        .groupBy("emp_id")
        .agg(F.min("termination_date").alias("_emp_termination_date"))
    )

    enriched_df = dedup_df.join(emp_term_df, on="emp_id", how="left")

    is_zombie = F.col("_emp_termination_date").isNotNull() & (
        F.col("work_date") >= F.col("_emp_termination_date")
    )

    reason_exprs = F.array(
        F.when(F.col("ts_id").isNull(), F.lit("missing_ts_id")),
        F.when(F.col("project_id").isNull(), F.lit("missing_project_id")),
        F.when(F.col("hours").isNull() | (F.col("hours") <= 0), F.lit("hours_non_positive")),
        F.when(F.col("hours") > 24, F.lit("hours_exceeds_24")),
        F.when(is_zombie, F.lit("post_termination_entry")),
    )

    evaluated_df = enriched_df.withColumn(
        "dq_reasons", F.filter(reason_exprs, lambda reason: reason.isNotNull())
    ).drop("_emp_termination_date")

    quarantine_df = evaluated_df.filter(F.size("dq_reasons") > 0)
    valid_df = (
        evaluated_df.filter(F.size("dq_reasons") == 0)
        .drop("dq_reasons")
        .withColumn("_silver_updated_at", F.current_timestamp())
    )

    (
        valid_df.write.format("delta")
        .mode("overwrite")
        .partitionBy("_batch_date")
        .option("replaceWhere", f"_batch_date = '{batch_date}'")
        .save(silver_path)
    )
    _write_quarantine(spark, quarantine_df, quarantine_path, batch_date)

    # DQ checks
    parsed_bd = date.fromisoformat(batch_date)
    quarantine_count = quarantine_df.count()
    zombie_count = quarantine_df.filter(
        F.array_contains(F.col("dq_reasons"), "post_termination_entry")
    ).count()
    quarantine_ratio = (quarantine_count / dedup_count) if dedup_count > 0 else 0.0

    results = [
        check_not_null(
            valid_df,
            "ts_id",
            run_id=resolved_run_id,
            batch_date=batch_date,
            layer="silver",
            table_name="silver_timesheets",
            severity="ERROR",
        ),
        DQCheckResult(
            run_id=resolved_run_id,
            batch_date=parsed_bd,
            layer="silver",
            table_name="silver_timesheets",
            check_name="quarantine_ratio_under_8pct",
            severity="WARN",
            status="WARN" if quarantine_ratio > 0.08 else "PASS",
            failed_count=quarantine_count,
            total_count=dedup_count,
            checked_at=datetime.now(timezone.utc),
        ),
        DQCheckResult(
            run_id=resolved_run_id,
            batch_date=parsed_bd,
            layer="silver",
            table_name="silver_timesheets",
            check_name="zombie_post_termination_timesheets",
            severity="WARN",
            status="WARN" if zombie_count > 0 else "PASS",
            failed_count=zombie_count,
            total_count=raw_count,
            checked_at=datetime.now(timezone.utc),
        ),
    ]
    write_audit_results(spark, results, audit_path)
    enforce_dq_gate(results)

    return valid_df, quarantine_df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Transform bronze/timesheets into silver_timesheets."
    )
    parser.add_argument("--batch-date", required=True, help="Logical batch date (YYYY-MM-DD).")
    parser.add_argument("--lakehouse-root", default=None, help="Override Lakehouse root path.")
    parser.add_argument("--run-id", default=None, help="Orchestrator run identifier.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    spark = get_spark_session("silver-transform-timesheets")
    try:
        valid_df, quarantine_df = transform_timesheets(
            spark, args.batch_date, args.lakehouse_root, args.run_id
        )
        print(
            f"Silver timesheets complete for batch_date={args.batch_date}: "
            f"valid={valid_df.count()}, quarantined={quarantine_df.count()}"
        )
    finally:
        spark.stop()
