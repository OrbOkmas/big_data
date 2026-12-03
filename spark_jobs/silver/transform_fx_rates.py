"""Silver FX calendar spine & LOCF forward-fill transformation for `silver_fx_rates_daily`."""

from __future__ import annotations

import argparse
import uuid

from pyspark.sql import DataFrame, SparkSession, Window
from pyspark.sql import functions as F

from dq.framework import check_not_null, enforce_dq_gate, write_audit_results
from spark_jobs.common.spark_session import get_lakehouse_root, get_spark_session, join_path


def transform_fx_rates(
    spark: SparkSession,
    batch_date: str,
    lakehouse_root: str | None = None,
    run_id: str | None = None,
) -> DataFrame:
    """Build `silver/silver_fx_rates_daily` with calendar spine and LOCF forward-fill."""
    resolved_lakehouse = get_lakehouse_root(lakehouse_root)
    resolved_run_id = run_id or f"manual-{batch_date}-{uuid.uuid4().hex[:8]}"

    bronze_path = join_path(resolved_lakehouse, "bronze", "fx_rates")
    silver_path = join_path(resolved_lakehouse, "silver", "silver_fx_rates_daily")
    audit_path = join_path(resolved_lakehouse, "dq", "dq_audit_results")

    raw_fx = (
        spark.read.format("delta")
        .load(bronze_path)
        .filter(F.col("_batch_date") <= F.to_date(F.lit(batch_date)))
        .withColumn("rate_date", F.to_date(F.col("rate_date")))
        .withColumn("currency_from", F.upper(F.trim(F.col("currency_from"))))
        .withColumn("currency_to", F.upper(F.trim(F.col("currency_to"))))
        .withColumn("rate", F.col("rate").cast("double"))
    )

    dedup_win = Window.partitionBy("rate_date", "currency_from", "currency_to").orderBy(
        F.col("_ingested_at").desc()
    )
    clean_fx = (
        raw_fx.withColumn("_rn", F.row_number().over(dedup_win))
        .filter(F.col("_rn") == 1)
        .select("rate_date", "currency_from", "currency_to", "rate")
    )

    min_date_row = clean_fx.agg(F.min("rate_date").alias("min_dt")).collect()[0]["min_dt"]
    start_date_str = min_date_row.isoformat() if min_date_row is not None else batch_date

    dates_df = spark.sql(
        f"SELECT explode(sequence(DATE '{start_date_str}', DATE '{batch_date}', INTERVAL 1 DAY)) "
        "AS rate_date"
    )
    pairs_df = clean_fx.select("currency_from", "currency_to").distinct()
    spine_df = dates_df.crossJoin(pairs_df)

    joined_df = spine_df.join(
        clean_fx,
        on=["rate_date", "currency_from", "currency_to"],
        how="left",
    )

    locf_win = (
        Window.partitionBy("currency_from", "currency_to")
        .orderBy(F.col("rate_date").asc())
        .rowsBetween(Window.unboundedPreceding, 0)
    )

    silver_fx = (
        joined_df.withColumn("is_forward_filled", F.col("rate").isNull())
        .withColumn("rate", F.last("rate", ignorenulls=True).over(locf_win))
        .withColumn("_silver_updated_at", F.current_timestamp())
    )

    (
        silver_fx.write.format("delta")
        .mode("overwrite")
        .option("overwriteSchema", "true")
        .save(silver_path)
    )

    dq_result = check_not_null(
        silver_fx,
        "rate",
        run_id=resolved_run_id,
        batch_date=batch_date,
        layer="silver",
        table_name="silver_fx_rates_daily",
        severity="ERROR",
    )
    write_audit_results(spark, [dq_result], audit_path)
    enforce_dq_gate([dq_result])

    return silver_fx


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build silver_fx_rates_daily.")
    parser.add_argument("--batch-date", required=True, help="Logical batch date (YYYY-MM-DD).")
    parser.add_argument("--lakehouse-root", default=None, help="Override Lakehouse root path.")
    parser.add_argument("--run-id", default=None, help="Orchestrator run identifier.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    spark = get_spark_session("silver-transform-fx-rates")
    try:
        df = transform_fx_rates(spark, args.batch_date, args.lakehouse_root, args.run_id)
        print(f"Silver FX rates complete for batch_date={args.batch_date}: rows={df.count()}")
    finally:
        spark.stop()
