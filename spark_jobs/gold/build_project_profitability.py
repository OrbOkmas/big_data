"""Gold mart builder for `gold_project_profitability`."""

from __future__ import annotations

import argparse
import uuid

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

from dq.checks import check_unique_key
from dq.framework import check_not_null, enforce_dq_gate, write_audit_results
from spark_jobs.common.spark_session import get_lakehouse_root, get_spark_session, join_path


def build_project_profitability(
    spark: SparkSession,
    batch_date: str,
    lakehouse_root: str | None = None,
    run_id: str | None = None,
) -> DataFrame:
    """Build `gold/gold_project_profitability` at `(project_id, year_month)` grain."""
    resolved_lakehouse = get_lakehouse_root(lakehouse_root)
    resolved_run_id = run_id or f"manual-{batch_date}-{uuid.uuid4().hex[:8]}"
    cutoff = F.to_date(F.lit(batch_date))

    projects_df = spark.read.format("delta").load(
        join_path(resolved_lakehouse, "silver", "silver_projects")
    )
    clients_df = spark.read.format("delta").load(
        join_path(resolved_lakehouse, "silver", "silver_clients")
    )
    invoices_df = (
        spark.read.format("delta")
        .load(join_path(resolved_lakehouse, "silver", "silver_invoices"))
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

    rev_monthly = (
        invoices_df.withColumn("year_month", F.date_format(F.col("issued_date"), "yyyy-MM"))
        .groupBy("project_id", "year_month")
        .agg(
            F.round(
                F.sum(F.when(~F.col("is_credit_note"), F.col("amount_eur")).otherwise(F.lit(0.0))),
                2,
            ).alias("invoiced_revenue_eur"),
            F.round(
                F.sum(F.when(F.col("is_credit_note"), F.col("amount_eur")).otherwise(F.lit(0.0))),
                2,
            ).alias("credit_notes_eur"),
            F.round(F.sum(F.col("amount_eur")), 2).alias("net_revenue_eur"),
        )
    )

    # Point-in-time labor cost join against SCD Type 2 employee history
    ts_costed = timesheets_df.alias("ts").join(
        emp_scd2_df.alias("emp"),
        (F.col("ts.emp_id") == F.col("emp.emp_id"))
        & (F.col("ts.work_date") >= F.col("emp.valid_from"))
        & (F.col("ts.work_date") <= F.col("emp.valid_to")),
        how="left",
    )

    labor_monthly = (
        ts_costed.withColumn("year_month", F.date_format(F.col("ts.work_date"), "yyyy-MM"))
        .groupBy(F.col("ts.project_id").alias("project_id"), "year_month")
        .agg(
            F.round(F.sum(F.col("ts.hours")), 2).alias("billable_hours"),
            F.round(F.sum(F.col("ts.hours") * F.col("emp.hourly_rate_eur")), 2).alias(
                "labor_cost_eur"
            ),
        )
    )

    combined = (
        rev_monthly.join(labor_monthly, on=["project_id", "year_month"], how="full_outer")
        .join(
            projects_df.select("project_id", "client_id", "budget_eur", "status"),
            on="project_id",
            how="left",
        )
        .join(
            clients_df.select("client_id", "client_name", F.col("tier").alias("client_tier")),
            on="client_id",
            how="left",
        )
        .na.fill(
            0.0,
            subset=[
                "invoiced_revenue_eur",
                "credit_notes_eur",
                "net_revenue_eur",
                "billable_hours",
                "labor_cost_eur",
            ],
        )
    )

    gold_df = (
        combined.withColumn(
            "gross_margin_eur",
            F.round(F.col("net_revenue_eur") - F.col("labor_cost_eur"), 2),
        )
        .withColumn(
            "gross_margin_pct",
            F.when(
                F.col("net_revenue_eur") != F.lit(0.0),
                F.round((F.col("gross_margin_eur") / F.col("net_revenue_eur")) * 100.0, 2),
            ).otherwise(F.lit(None).cast("double")),
        )
        .withColumn(
            "budget_utilization_pct",
            F.when(
                F.col("budget_eur").isNotNull() & (F.col("budget_eur") > 0.0),
                F.round((F.col("labor_cost_eur") / F.col("budget_eur")) * 100.0, 2),
            ).otherwise(F.lit(None).cast("double")),
        )
        .withColumn("_gold_updated_at", F.current_timestamp())
    )

    target_path = join_path(resolved_lakehouse, "gold", "gold_project_profitability")
    (
        gold_df.write.format("delta")
        .mode("overwrite")
        .option("overwriteSchema", "true")
        .save(target_path)
    )

    results = [
        check_not_null(
            gold_df,
            "project_id",
            run_id=resolved_run_id,
            batch_date=batch_date,
            layer="gold",
            table_name="gold_project_profitability",
            severity="ERROR",
        ),
        check_unique_key(
            gold_df,
            ["project_id", "year_month"],
            run_id=resolved_run_id,
            batch_date=batch_date,
            layer="gold",
            table_name="gold_project_profitability",
            severity="ERROR",
        ),
    ]
    write_audit_results(spark, results, join_path(resolved_lakehouse, "dq", "dq_audit_results"))
    enforce_dq_gate(results)

    return gold_df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build gold_project_profitability.")
    parser.add_argument("--batch-date", required=True, help="Logical batch date (YYYY-MM-DD).")
    parser.add_argument("--lakehouse-root", default=None, help="Override Lakehouse root path.")
    parser.add_argument("--run-id", default=None, help="Orchestrator run identifier.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    spark = get_spark_session("gold-project-profitability")
    try:
        df = build_project_profitability(spark, args.batch_date, args.lakehouse_root, args.run_id)
        print(f"Gold project_profitability complete for batch_date={args.batch_date}: {df.count()}")
    finally:
        spark.stop()
