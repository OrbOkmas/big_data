"""Silver SCD Type 2 transformation for `silver_employees_scd2`."""

from __future__ import annotations

import argparse
import uuid
from datetime import date

from pyspark.sql import DataFrame, SparkSession, Window
from pyspark.sql import functions as F

from dq.framework import DQCheckResult, check_not_null, enforce_dq_gate, write_audit_results
from spark_jobs.common.spark_session import get_lakehouse_root, get_spark_session, join_path

TRACKED_COLS = (
    "department",
    "role",
    "hourly_rate_eur",
    "is_active",
    "termination_date",
    "churn_type",
)


def transform_employees_scd2(
    spark: SparkSession,
    batch_date: str,
    lakehouse_root: str | None = None,
    run_id: str | None = None,
) -> DataFrame:
    """Build `silver/silver_employees_scd2` from `bronze/employees` snapshots up to `batch_date`."""
    resolved_lakehouse = get_lakehouse_root(lakehouse_root)
    resolved_run_id = run_id or f"manual-{batch_date}-{uuid.uuid4().hex[:8]}"

    bronze_path = join_path(resolved_lakehouse, "bronze", "employees")
    silver_path = join_path(resolved_lakehouse, "silver", "silver_employees_scd2")
    audit_path = join_path(resolved_lakehouse, "dq", "dq_audit_results")

    raw_df = (
        spark.read.format("delta")
        .load(bronze_path)
        .filter(F.col("_batch_date") <= F.to_date(F.lit(batch_date)))
    )

    typed_df = (
        raw_df.withColumn("emp_id", F.trim(F.col("emp_id")))
        .withColumn("full_name", F.trim(F.col("full_name")))
        .withColumn("department", F.trim(F.col("department")))
        .withColumn("role", F.trim(F.col("role")))
        .withColumn("seniority_level", F.trim(F.col("seniority_level")))
        .withColumn("hourly_rate_eur", F.col("hourly_rate_eur").cast("double"))
        .withColumn("hire_date", F.to_date(F.col("hire_date")))
        .withColumn("last_promotion_date", F.to_date(F.col("last_promotion_date")))
        .withColumn("work_mode", F.trim(F.col("work_mode")))
        .withColumn("distance_km", F.col("distance_km").cast("double"))
        .withColumn(
            "manager_id",
            F.when(F.length(F.trim(F.col("manager_id"))) == 0, F.lit(None)).otherwise(
                F.trim(F.col("manager_id"))
            ),
        )
        .withColumn("is_active", F.lower(F.trim(F.col("is_active"))) == F.lit("true"))
        .withColumn("termination_date", F.to_date(F.col("termination_date")))
        .withColumn(
            "churn_type",
            F.when(F.length(F.trim(F.col("churn_type"))) == 0, F.lit(None)).otherwise(
                F.trim(F.col("churn_type"))
            ),
        )
        .withColumn("snapshot_date", F.to_date(F.col("snapshot_date")))
    )

    # Deduplicate same-day snapshots per employee deterministically
    snap_win = Window.partitionBy("emp_id", "snapshot_date").orderBy(F.col("_ingested_at").desc())
    dedup_df = (
        typed_df.withColumn("_rn", F.row_number().over(snap_win))
        .filter(F.col("_rn") == 1)
        .drop("_rn")
    )

    emp_win = Window.partitionBy("emp_id").orderBy(F.col("snapshot_date").asc())
    tracked_struct = F.struct(*[F.col(c) for c in TRACKED_COLS])
    prev_struct = F.lag(tracked_struct).over(emp_win)

    changes_df = (
        dedup_df.withColumn("_prev_tracked", prev_struct)
        .filter(F.col("_prev_tracked").isNull() | (tracked_struct != F.col("_prev_tracked")))
        .drop("_prev_tracked")
    )

    scd_win = Window.partitionBy("emp_id").orderBy(F.col("snapshot_date").asc())
    next_valid_from = F.lead(F.col("snapshot_date")).over(scd_win)

    scd2_df = (
        changes_df.withColumn("valid_from", F.col("snapshot_date"))
        .withColumn(
            "valid_to",
            F.coalesce(F.date_sub(next_valid_from, 1), F.to_date(F.lit("9999-12-31"))),
        )
        .withColumn("is_current", next_valid_from.isNull())
        .withColumn("_silver_updated_at", F.current_timestamp())
        .drop("snapshot_date", "_batch_date", "_ingested_at", "_source_file")
    )

    (
        scd2_df.write.format("delta")
        .mode("overwrite")
        .option("overwriteSchema", "true")
        .save(silver_path)
    )

    # DQ checks: PK not null, unique (emp_id, valid_from), and zero overlapping intervals
    from datetime import datetime, timezone

    parsed_bd = date.fromisoformat(batch_date)
    total_rows = scd2_df.count()
    dup_pk_count = (
        scd2_df.groupBy("emp_id", "valid_from").count().filter(F.col("count") > 1).count()
    )
    overlap_check_win = Window.partitionBy("emp_id").orderBy(F.col("valid_from").asc())
    overlap_count = (
        scd2_df.withColumn("_prev_valid_to", F.lag("valid_to").over(overlap_check_win))
        .filter(
            F.col("_prev_valid_to").isNotNull() & (F.col("valid_from") <= F.col("_prev_valid_to"))
        )
        .count()
    )

    results = [
        check_not_null(
            scd2_df,
            "emp_id",
            run_id=resolved_run_id,
            batch_date=batch_date,
            layer="silver",
            table_name="silver_employees_scd2",
            severity="ERROR",
        ),
        DQCheckResult(
            run_id=resolved_run_id,
            batch_date=parsed_bd,
            layer="silver",
            table_name="silver_employees_scd2",
            check_name="unique_emp_id_valid_from",
            severity="ERROR",
            status="PASS" if dup_pk_count == 0 else "FAIL",
            failed_count=dup_pk_count,
            total_count=total_rows,
            checked_at=datetime.now(timezone.utc),
        ),
        DQCheckResult(
            run_id=resolved_run_id,
            batch_date=parsed_bd,
            layer="silver",
            table_name="silver_employees_scd2",
            check_name="no_overlapping_scd2_intervals",
            severity="ERROR",
            status="PASS" if overlap_count == 0 else "FAIL",
            failed_count=overlap_count,
            total_count=total_rows,
            checked_at=datetime.now(timezone.utc),
        ),
    ]
    write_audit_results(spark, results, audit_path)
    enforce_dq_gate(results)

    return scd2_df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build silver_employees_scd2.")
    parser.add_argument("--batch-date", required=True, help="Logical batch date (YYYY-MM-DD).")
    parser.add_argument("--lakehouse-root", default=None, help="Override Lakehouse root path.")
    parser.add_argument("--run-id", default=None, help="Orchestrator run identifier.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    spark = get_spark_session("silver-transform-employees-scd2")
    try:
        df = transform_employees_scd2(spark, args.batch_date, args.lakehouse_root, args.run_id)
        print(f"Silver employees SCD2 complete for batch_date={args.batch_date}: rows={df.count()}")
    finally:
        spark.stop()
