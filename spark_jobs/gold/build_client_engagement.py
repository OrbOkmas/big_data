"""Gold mart builder for `gold_client_engagement`."""

from __future__ import annotations

import argparse
import uuid

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

from dq.checks import check_unique_key
from dq.framework import check_not_null, enforce_dq_gate, write_audit_results
from spark_jobs.common.spark_session import get_lakehouse_root, get_spark_session, join_path


def build_client_engagement(
    spark: SparkSession,
    batch_date: str,
    lakehouse_root: str | None = None,
    run_id: str | None = None,
) -> DataFrame:
    """Build `gold/gold_client_engagement` at `(client_id, client_tier, event_type, event_date)`."""
    resolved_lakehouse = get_lakehouse_root(lakehouse_root)
    resolved_run_id = run_id or f"manual-{batch_date}-{uuid.uuid4().hex[:8]}"
    cutoff = F.to_date(F.lit(batch_date))

    events_df = (
        spark.read.format("delta")
        .load(join_path(resolved_lakehouse, "silver", "silver_crm_events"))
        .filter(F.col("_batch_date") <= cutoff)
    )

    is_critical = (F.col("event_type") == F.lit("support_ticket")) & (
        F.lower(F.coalesce(F.col("ticket_severity"), F.lit(""))).isin("critical", "high", "p1")
    )

    gold_df = (
        events_df.groupBy("client_id", "client_name", "client_tier", "event_type", "event_date")
        .agg(
            F.count(F.col("event_id")).alias("event_count"),
            F.round(
                F.avg(F.when(F.col("event_type") == F.lit("api_call"), F.col("api_latency_ms"))),
                2,
            ).alias("avg_api_latency_ms"),
            F.sum(F.when(is_critical, F.lit(1)).otherwise(F.lit(0))).alias("critical_ticket_count"),
            F.round(F.coalesce(F.sum(F.col("arr_delta_eur")), F.lit(0.0)), 2).alias(
                "pipeline_arr_delta_eur"
            ),
        )
        .withColumn("_gold_updated_at", F.current_timestamp())
    )

    target_path = join_path(resolved_lakehouse, "gold", "gold_client_engagement")
    (
        gold_df.write.format("delta")
        .mode("overwrite")
        .option("overwriteSchema", "true")
        .save(target_path)
    )

    results = [
        check_not_null(
            gold_df,
            "client_id",
            run_id=resolved_run_id,
            batch_date=batch_date,
            layer="gold",
            table_name="gold_client_engagement",
            severity="ERROR",
        ),
        check_unique_key(
            gold_df,
            ["client_id", "client_tier", "event_type", "event_date"],
            run_id=resolved_run_id,
            batch_date=batch_date,
            layer="gold",
            table_name="gold_client_engagement",
            severity="ERROR",
        ),
    ]
    write_audit_results(spark, results, join_path(resolved_lakehouse, "dq", "dq_audit_results"))
    enforce_dq_gate(results)

    return gold_df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build gold_client_engagement.")
    parser.add_argument("--batch-date", required=True, help="Logical batch date (YYYY-MM-DD).")
    parser.add_argument("--lakehouse-root", default=None, help="Override Lakehouse root path.")
    parser.add_argument("--run-id", default=None, help="Orchestrator run identifier.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    spark = get_spark_session("gold-client-engagement")
    try:
        df = build_client_engagement(spark, args.batch_date, args.lakehouse_root, args.run_id)
        print(f"Gold client_engagement complete for batch_date={args.batch_date}: {df.count()}")
    finally:
        spark.stop()
