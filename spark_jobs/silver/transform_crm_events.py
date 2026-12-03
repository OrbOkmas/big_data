"""Silver skew-optimized transformation for `silver_crm_events`."""

from __future__ import annotations

import argparse
import uuid

from delta.tables import DeltaTable
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

from dq.framework import check_not_null, enforce_dq_gate, write_audit_results
from spark_jobs.common.spark_session import get_lakehouse_root, get_spark_session, join_path

SALT_BUCKETS = 8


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


def _enrich_with_clients(
    events_df: DataFrame, clients_df: DataFrame, skew_strategy: str
) -> DataFrame:
    if skew_strategy == "broadcast":
        return events_df.join(F.broadcast(clients_df), on="client_id", how="left")

    if skew_strategy == "salted":
        salted_events = events_df.withColumn(
            "_salt", (F.pmod(F.hash(F.col("event_id")), F.lit(SALT_BUCKETS))).cast("int")
        )
        salt_range = events_df.sparkSession.range(0, SALT_BUCKETS).select(
            F.col("id").cast("int").alias("_salt")
        )
        salted_clients = clients_df.crossJoin(salt_range)
        return salted_events.join(salted_clients, on=["client_id", "_salt"], how="left").drop(
            "_salt"
        )

    # Baseline unoptimized shuffle join (for Spark UI skew comparison)
    return events_df.join(clients_df, on="client_id", how="left")


def transform_crm_events(
    spark: SparkSession,
    batch_date: str,
    lakehouse_root: str | None = None,
    run_id: str | None = None,
    skew_strategy: str = "broadcast",
) -> tuple[DataFrame, DataFrame]:
    """Build `silver/silver_crm_events` with polymorphic payload parsing and skew mitigation."""
    resolved_lakehouse = get_lakehouse_root(lakehouse_root)
    resolved_run_id = run_id or f"manual-{batch_date}-{uuid.uuid4().hex[:8]}"

    bronze_path = join_path(resolved_lakehouse, "bronze", "crm_events")
    clients_path = join_path(resolved_lakehouse, "silver", "silver_clients")
    silver_path = join_path(resolved_lakehouse, "silver", "silver_crm_events")
    quarantine_path = join_path(resolved_lakehouse, "silver_quarantine", "crm_events")
    audit_path = join_path(resolved_lakehouse, "dq", "dq_audit_results")

    bronze_df = (
        spark.read.format("delta")
        .load(bronze_path)
        .filter(F.col("_batch_date") == F.to_date(F.lit(batch_date)))
    )
    clients_df = (
        spark.read.format("delta")
        .load(clients_path)
        .select("client_id", "client_name", F.col("tier").alias("client_tier"))
    )

    parsed_df = (
        bronze_df.withColumn("event_id", F.trim(F.col("event_id")))
        .withColumn("client_id", F.trim(F.col("client_id")))
        .withColumn("event_type", F.trim(F.col("event_type")))
        .withColumn("event_ts", F.to_timestamp(F.col("timestamp")))
        .withColumn("event_date", F.to_date(F.col("event_ts")))
        .withColumn("api_latency_ms", F.get_json_object("payload", "$.latency_ms").cast("double"))
        .withColumn(
            "ticket_severity",
            F.coalesce(
                F.get_json_object("payload", "$.severity"),
                F.get_json_object("payload", "$.priority"),
            ),
        )
        .withColumn("ticket_id", F.get_json_object("payload", "$.ticket_id"))
        .withColumn(
            "arr_delta_eur",
            F.coalesce(
                F.get_json_object("payload", "$.arr_delta_eur"),
                F.get_json_object("payload", "$.arr_change_eur"),
            ).cast("double"),
        )
        .withColumn(
            "page_path",
            F.coalesce(
                F.get_json_object("payload", "$.page"),
                F.get_json_object("payload", "$.url"),
            ),
        )
        .withColumn(
            "meeting_duration_min",
            F.get_json_object("payload", "$.duration_minutes").cast("int"),
        )
        .withColumn("payload_raw", F.col("payload"))
    )

    enriched_df = _enrich_with_clients(parsed_df, clients_df, skew_strategy)

    reasons = F.array(
        F.when(F.col("event_id").isNull(), F.lit("missing_event_id")),
        F.when(F.col("event_ts").isNull(), F.lit("invalid_timestamp")),
        F.when(F.col("client_tier").isNull(), F.lit("unknown_client_id")),
    )
    evaluated_df = enriched_df.withColumn("dq_reasons", F.filter(reasons, lambda r: r.isNotNull()))

    quarantine_df = evaluated_df.filter(F.size("dq_reasons") > 0)
    valid_df = (
        evaluated_df.filter(F.size("dq_reasons") == 0)
        .drop("dq_reasons", "timestamp", "payload")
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

    dq_result = check_not_null(
        valid_df,
        "event_id",
        run_id=resolved_run_id,
        batch_date=batch_date,
        layer="silver",
        table_name="silver_crm_events",
        severity="ERROR",
    )
    write_audit_results(spark, [dq_result], audit_path)
    enforce_dq_gate([dq_result])

    return valid_df, quarantine_df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build silver_crm_events.")
    parser.add_argument("--batch-date", required=True, help="Logical batch date (YYYY-MM-DD).")
    parser.add_argument("--lakehouse-root", default=None, help="Override Lakehouse root path.")
    parser.add_argument("--run-id", default=None, help="Orchestrator run identifier.")
    parser.add_argument(
        "--skew-strategy",
        choices=["broadcast", "salted", "none"],
        default="broadcast",
        help="Join strategy for VIP_CORP_001 skew mitigation.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    extra_conf = (
        {
            "spark.sql.autoBroadcastJoinThreshold": "-1",
            "spark.sql.adaptive.skewJoin.enabled": "false",
        }
        if args.skew_strategy == "none"
        else None
    )
    spark = get_spark_session(f"silver-crm-events-{args.skew_strategy}", extra_conf=extra_conf)
    try:
        valid_df, quarantine_df = transform_crm_events(
            spark,
            args.batch_date,
            args.lakehouse_root,
            args.run_id,
            skew_strategy=args.skew_strategy,
        )
        print(
            f"Silver CRM events ({args.skew_strategy}) complete for batch_date={args.batch_date}: "
            f"valid={valid_df.count()}, quarantined={quarantine_df.count()}"
        )
    finally:
        spark.stop()
