"""Silver transformation & quarantine job for projects, invoices, and expenses."""

from __future__ import annotations

import argparse
import uuid
from datetime import date, datetime, timezone

from delta.tables import DeltaTable
from pyspark.sql import Column, DataFrame, SparkSession, Window
from pyspark.sql import functions as F

from dq.framework import DQCheckResult, check_not_null, enforce_dq_gate, write_audit_results
from spark_jobs.common.spark_session import get_lakehouse_root, get_spark_session, join_path


def _parse_mixed_date(col_name: str) -> Column:
    cleaned = F.trim(F.col(col_name))
    return F.coalesce(
        F.to_date(cleaned, "yyyy-MM-dd"),
        F.to_date(cleaned, "dd.MM.yyyy"),
    )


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


def _transform_projects(spark: SparkSession, resolved_lakehouse: str) -> DataFrame:
    bronze_path = join_path(resolved_lakehouse, "bronze", "projects")
    silver_path = join_path(resolved_lakehouse, "silver", "silver_projects")

    projects_df = (
        spark.read.format("delta")
        .load(bronze_path)
        .withColumn("project_id", F.trim(F.col("project_id")))
        .withColumn("client_id", F.trim(F.col("client_id")))
        .withColumn("budget_eur", F.col("budget_eur").cast("double"))
        .withColumn("status", F.trim(F.col("status")))
        .withColumn("_silver_updated_at", F.current_timestamp())
    )
    (
        projects_df.write.format("delta")
        .mode("overwrite")
        .option("overwriteSchema", "true")
        .save(silver_path)
    )
    return projects_df


def transform_invoices_expenses(
    spark: SparkSession,
    batch_date: str,
    lakehouse_root: str | None = None,
    run_id: str | None = None,
) -> tuple[DataFrame, DataFrame, DataFrame]:
    """Build `silver_projects`, `silver_invoices`, and `silver_expenses`."""
    resolved_lakehouse = get_lakehouse_root(lakehouse_root)
    resolved_run_id = run_id or f"manual-{batch_date}-{uuid.uuid4().hex[:8]}"

    projects_df = _transform_projects(spark, resolved_lakehouse)
    valid_project_ids = projects_df.select("project_id").distinct()

    fx_df = (
        spark.read.format("delta")
        .load(join_path(resolved_lakehouse, "silver", "silver_fx_rates_daily"))
        .filter(F.col("currency_to") == F.lit("EUR"))
        .select(
            F.col("rate_date").alias("_fx_date"),
            F.col("currency_from").alias("_fx_currency"),
            F.col("rate").alias("_fx_rate"),
        )
    )

    # 1. Invoices
    inv_bronze = (
        spark.read.format("delta")
        .load(join_path(resolved_lakehouse, "bronze", "invoices"))
        .filter(F.col("_batch_date") == F.to_date(F.lit(batch_date)))
    )
    inv_total = inv_bronze.count()

    inv_parsed = (
        inv_bronze.withColumn("inv_id", F.trim(F.col("inv_id")))
        .withColumn("client_id", F.trim(F.col("client_id")))
        .withColumn("project_id", F.trim(F.col("project_id")))
        .withColumn("amount", F.col("amount").cast("double"))
        .withColumn("currency", F.upper(F.trim(F.col("currency"))))
        .withColumn("issued_date", _parse_mixed_date("issued_at"))
        .withColumn("paid_date", _parse_mixed_date("paid_at"))
    )

    orphan_projects_df = (
        inv_parsed.select("project_id")
        .distinct()
        .join(valid_project_ids, on="project_id", how="left_anti")
        .withColumn("_is_orphan_project", F.lit(True))
    )

    inv_checked = inv_parsed.join(orphan_projects_df, on="project_id", how="left")

    inv_reasons = F.array(
        F.when(F.col("inv_id").isNull(), F.lit("missing_inv_id")),
        F.when(F.col("project_id").isNull(), F.lit("missing_project_id")),
        F.when(F.col("_is_orphan_project").isNotNull(), F.lit("orphan_project_id")),
        F.when(F.col("issued_date").isNull(), F.lit("invalid_issued_date")),
        F.when(F.col("amount").isNull(), F.lit("missing_amount")),
    )
    inv_eval = inv_checked.withColumn(
        "dq_reasons", F.filter(inv_reasons, lambda r: r.isNotNull())
    ).drop("_is_orphan_project")

    inv_quarantine = inv_eval.filter(F.size("dq_reasons") > 0)
    inv_valid_raw = inv_eval.filter(F.size("dq_reasons") == 0).drop("dq_reasons")

    inv_silver = (
        inv_valid_raw.join(
            fx_df,
            (inv_valid_raw["issued_date"] == fx_df["_fx_date"])
            & (inv_valid_raw["currency"] == fx_df["_fx_currency"]),
            how="left",
        )
        .withColumn(
            "fx_rate_to_eur",
            F.when(F.col("currency") == F.lit("EUR"), F.lit(1.0)).otherwise(F.col("_fx_rate")),
        )
        .withColumn("amount_eur", F.round(F.col("amount") * F.col("fx_rate_to_eur"), 2))
        .withColumn("is_credit_note", F.col("amount") < F.lit(0.0))
        .withColumn("net_amount_eur", F.col("amount_eur"))
        .withColumn("_silver_updated_at", F.current_timestamp())
        .drop("_fx_date", "_fx_currency", "_fx_rate")
    )

    (
        inv_silver.write.format("delta")
        .mode("overwrite")
        .partitionBy("_batch_date")
        .option("replaceWhere", f"_batch_date = '{batch_date}'")
        .save(join_path(resolved_lakehouse, "silver", "silver_invoices"))
    )
    _write_quarantine(
        spark,
        inv_quarantine,
        join_path(resolved_lakehouse, "silver_quarantine", "invoices"),
        batch_date,
    )

    # 2. Expenses
    exp_bronze = (
        spark.read.format("delta")
        .load(join_path(resolved_lakehouse, "bronze", "expenses"))
        .filter(F.col("_batch_date") == F.to_date(F.lit(batch_date)))
    )
    exp_raw_count = exp_bronze.count()

    exp_parsed = (
        exp_bronze.withColumn("exp_id", F.trim(F.col("exp_id")))
        .withColumn("department", F.trim(F.col("department")))
        .withColumn("category", F.trim(F.col("category")))
        .withColumn("amount", F.col("amount").cast("double"))
        .withColumn("currency", F.upper(F.trim(F.col("currency"))))
        .withColumn("expense_date", F.to_date(F.col("expense_date")))
    )

    exp_dedup_win = Window.partitionBy("exp_id").orderBy(
        F.col("expense_date").asc_nulls_last(),
        F.col("amount").asc_nulls_last(),
        F.col("category").asc_nulls_last(),
    )
    exp_dedup = (
        exp_parsed.withColumn("_rn", F.row_number().over(exp_dedup_win))
        .filter(F.col("_rn") == 1)
        .drop("_rn")
    )
    exp_dedup_count = exp_dedup.count()

    exp_reasons = F.array(
        F.when(F.col("exp_id").isNull(), F.lit("missing_exp_id")),
        F.when(F.col("expense_date").isNull(), F.lit("invalid_expense_date")),
        F.when(F.col("amount").isNull() | (F.col("amount") <= 0), F.lit("invalid_amount")),
    )
    exp_eval = exp_dedup.withColumn("dq_reasons", F.filter(exp_reasons, lambda r: r.isNotNull()))
    exp_quarantine = exp_eval.filter(F.size("dq_reasons") > 0)
    exp_valid_raw = exp_eval.filter(F.size("dq_reasons") == 0).drop("dq_reasons")

    exp_silver = (
        exp_valid_raw.join(
            fx_df,
            (exp_valid_raw["expense_date"] == fx_df["_fx_date"])
            & (exp_valid_raw["currency"] == fx_df["_fx_currency"]),
            how="left",
        )
        .withColumn(
            "fx_rate_to_eur",
            F.when(F.col("currency") == F.lit("EUR"), F.lit(1.0)).otherwise(F.col("_fx_rate")),
        )
        .withColumn("amount_eur", F.round(F.col("amount") * F.col("fx_rate_to_eur"), 2))
        .withColumn("_silver_updated_at", F.current_timestamp())
        .drop("_fx_date", "_fx_currency", "_fx_rate")
    )

    (
        exp_silver.write.format("delta")
        .mode("overwrite")
        .partitionBy("_batch_date")
        .option("replaceWhere", f"_batch_date = '{batch_date}'")
        .save(join_path(resolved_lakehouse, "silver", "silver_expenses"))
    )
    _write_quarantine(
        spark,
        exp_quarantine,
        join_path(resolved_lakehouse, "silver_quarantine", "expenses"),
        batch_date,
    )

    # DQ checks
    parsed_bd = date.fromisoformat(batch_date)
    orphan_count = inv_quarantine.filter(
        F.array_contains(F.col("dq_reasons"), "orphan_project_id")
    ).count()
    exp_dup_count = exp_raw_count - exp_dedup_count

    results = [
        check_not_null(
            inv_silver,
            "amount_eur",
            run_id=resolved_run_id,
            batch_date=batch_date,
            layer="silver",
            table_name="silver_invoices",
            severity="ERROR",
        ),
        check_not_null(
            exp_silver,
            "amount_eur",
            run_id=resolved_run_id,
            batch_date=batch_date,
            layer="silver",
            table_name="silver_expenses",
            severity="ERROR",
        ),
        DQCheckResult(
            run_id=resolved_run_id,
            batch_date=parsed_bd,
            layer="silver",
            table_name="silver_invoices",
            check_name="orphan_project_id_rate",
            severity="WARN",
            status="WARN" if orphan_count > 0 else "PASS",
            failed_count=orphan_count,
            total_count=inv_total,
            checked_at=datetime.now(timezone.utc),
        ),
        DQCheckResult(
            run_id=resolved_run_id,
            batch_date=parsed_bd,
            layer="silver",
            table_name="silver_expenses",
            check_name="duplicate_expense_rate",
            severity="WARN",
            status="WARN" if exp_dup_count > 0 else "PASS",
            failed_count=exp_dup_count,
            total_count=exp_raw_count,
            checked_at=datetime.now(timezone.utc),
        ),
    ]
    write_audit_results(spark, results, join_path(resolved_lakehouse, "dq", "dq_audit_results"))
    enforce_dq_gate(results)

    return inv_silver, exp_silver, inv_quarantine


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build silver_invoices and silver_expenses.")
    parser.add_argument("--batch-date", required=True, help="Logical batch date (YYYY-MM-DD).")
    parser.add_argument("--lakehouse-root", default=None, help="Override Lakehouse root path.")
    parser.add_argument("--run-id", default=None, help="Orchestrator run identifier.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    spark = get_spark_session("silver-transform-invoices-expenses")
    try:
        inv_df, exp_df, q_df = transform_invoices_expenses(
            spark, args.batch_date, args.lakehouse_root, args.run_id
        )
        print(
            f"Silver finance complete for batch_date={args.batch_date}: "
            f"invoices={inv_df.count()} (quarantined={q_df.count()}), expenses={exp_df.count()}"
        )
    finally:
        spark.stop()
