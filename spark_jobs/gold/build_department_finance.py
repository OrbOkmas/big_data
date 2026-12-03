"""Gold mart builder for `gold_department_finance`."""

from __future__ import annotations

import argparse
import uuid

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

from dq.checks import check_unique_key
from dq.framework import check_not_null, enforce_dq_gate, write_audit_results
from spark_jobs.common.spark_session import get_lakehouse_root, get_spark_session, join_path


def build_department_finance(
    spark: SparkSession,
    batch_date: str,
    lakehouse_root: str | None = None,
    run_id: str | None = None,
) -> DataFrame:
    """Build `gold/gold_department_finance` at `(department, category, year_month)` grain."""
    resolved_lakehouse = get_lakehouse_root(lakehouse_root)
    resolved_run_id = run_id or f"manual-{batch_date}-{uuid.uuid4().hex[:8]}"
    cutoff = F.to_date(F.lit(batch_date))

    expenses_df = (
        spark.read.format("delta")
        .load(join_path(resolved_lakehouse, "silver", "silver_expenses"))
        .filter(F.col("_batch_date") <= cutoff)
    )
    timesheets_df = (
        spark.read.format("delta")
        .load(join_path(resolved_lakehouse, "silver", "silver_timesheets"))
        .filter(F.col("_batch_date") <= cutoff)
    )
    emp_scd2_df = spark.read.format("delta").load(
        join_path(resolved_lakehouse, "silver", "silver_employees_scd2")
    )

    exp_monthly = (
        expenses_df.withColumn("year_month", F.date_format(F.col("expense_date"), "yyyy-MM"))
        .groupBy("department", "category", "year_month")
        .agg(
            F.round(F.sum(F.col("amount_eur")), 2).alias("total_expense_eur"),
            F.count(F.col("exp_id")).alias("expense_count"),
        )
    )

    # Departmental headcount & billable utilization by year_month
    months_df = (
        exp_monthly.select("year_month")
        .distinct()
        .withColumn("month_end", F.last_day(F.to_date(F.concat(F.col("year_month"), F.lit("-01")))))
    )
    active_emp_monthly = (
        emp_scd2_df.join(
            months_df,
            (F.col("valid_from") <= F.col("month_end"))
            & (F.col("valid_to") >= F.col("month_end"))
            & F.col("is_active"),
            how="inner",
        )
        .groupBy("department", "year_month")
        .agg(F.countDistinct("emp_id").alias("active_headcount"))
    )

    dept_hours_monthly = (
        timesheets_df.alias("ts")
        .join(
            emp_scd2_df.alias("emp"),
            (F.col("ts.emp_id") == F.col("emp.emp_id"))
            & (F.col("ts.work_date") >= F.col("emp.valid_from"))
            & (F.col("ts.work_date") <= F.col("emp.valid_to")),
            how="inner",
        )
        .withColumn("year_month", F.date_format(F.col("ts.work_date"), "yyyy-MM"))
        .groupBy(F.col("emp.department").alias("department"), "year_month")
        .agg(F.round(F.sum(F.col("ts.hours")), 2).alias("dept_billable_hours"))
    )

    gold_df = (
        exp_monthly.join(active_emp_monthly, on=["department", "year_month"], how="left")
        .join(dept_hours_monthly, on=["department", "year_month"], how="left")
        .na.fill(0, subset=["active_headcount"])
        .na.fill(0.0, subset=["dept_billable_hours"])
        .withColumn(
            "billable_utilization_pct",
            F.when(
                F.col("active_headcount") > 0,
                F.round(
                    (F.col("dept_billable_hours") / (F.col("active_headcount") * 160.0)) * 100.0,
                    2,
                ),
            ).otherwise(F.lit(None).cast("double")),
        )
        .withColumn("_gold_updated_at", F.current_timestamp())
    )

    target_path = join_path(resolved_lakehouse, "gold", "gold_department_finance")
    (
        gold_df.write.format("delta")
        .mode("overwrite")
        .option("overwriteSchema", "true")
        .save(target_path)
    )

    results = [
        check_not_null(
            gold_df,
            "department",
            run_id=resolved_run_id,
            batch_date=batch_date,
            layer="gold",
            table_name="gold_department_finance",
            severity="ERROR",
        ),
        check_unique_key(
            gold_df,
            ["department", "category", "year_month"],
            run_id=resolved_run_id,
            batch_date=batch_date,
            layer="gold",
            table_name="gold_department_finance",
            severity="ERROR",
        ),
    ]
    write_audit_results(spark, results, join_path(resolved_lakehouse, "dq", "dq_audit_results"))
    enforce_dq_gate(results)

    return gold_df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build gold_department_finance.")
    parser.add_argument("--batch-date", required=True, help="Logical batch date (YYYY-MM-DD).")
    parser.add_argument("--lakehouse-root", default=None, help="Override Lakehouse root path.")
    parser.add_argument("--run-id", default=None, help="Orchestrator run identifier.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    spark = get_spark_session("gold-department-finance")
    try:
        df = build_department_finance(spark, args.batch_date, args.lakehouse_root, args.run_id)
        print(f"Gold department_finance complete for batch_date={args.batch_date}: {df.count()}")
    finally:
        spark.stop()
