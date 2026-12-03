"""Gold point-in-time ML feature table builder for `gold_employee_churn_features`."""

from __future__ import annotations

import argparse
import uuid

from delta.tables import DeltaTable
from pyspark.sql import DataFrame, SparkSession, Window
from pyspark.sql import functions as F

from dq.checks import check_unique_key
from dq.framework import check_not_null, enforce_dq_gate, write_audit_results
from spark_jobs.common.spark_session import get_lakehouse_root, get_spark_session, join_path

FEATURE_CUTOFF_DATE = "2026-01-17"
ALL_QUESTIONS = ("Q01", "Q02", "Q03", "Q04", "Q05", "Q06", "Q07", "Q08", "Q09", "Q10")


def build_employee_churn_features(
    spark: SparkSession,
    batch_date: str,
    lakehouse_root: str | None = None,
    run_id: str | None = None,
) -> DataFrame:
    """Build leak-free `gold/gold_employee_churn_features` cut at Day 17 / Wave 1."""
    resolved_lakehouse = get_lakehouse_root(lakehouse_root)
    resolved_run_id = run_id or f"manual-{batch_date}-{uuid.uuid4().hex[:8]}"

    feature_cutoff = F.to_date(F.lit(FEATURE_CUTOFF_DATE))
    label_horizon = F.to_date(F.lit(batch_date))

    emp_scd2 = spark.read.format("delta").load(
        join_path(resolved_lakehouse, "silver", "silver_employees_scd2")
    )

    # Point-in-time employee state at Day 17 (active at feature cutoff)
    emp_at_cutoff = emp_scd2.filter(
        (F.col("valid_from") <= feature_cutoff)
        & (F.col("valid_to") >= feature_cutoff)
        & F.col("is_active")
    )

    peer_win = Window.partitionBy("department", "seniority_level")
    emp_features = (
        emp_at_cutoff.withColumn(
            "peer_median_rate",
            F.percentile_approx(F.col("hourly_rate_eur"), 0.5).over(peer_win),
        )
        .withColumn(
            "compa_ratio",
            F.round(F.col("hourly_rate_eur") / F.col("peer_median_rate"), 4),
        )
        .withColumn(
            "tenure_years",
            F.round(F.datediff(feature_cutoff, F.col("hire_date")) / F.lit(365.25), 2),
        )
        .withColumn(
            "months_since_promotion",
            F.round(
                F.months_between(
                    feature_cutoff, F.coalesce(F.col("last_promotion_date"), F.col("hire_date"))
                ),
                1,
            ),
        )
        .select(
            "emp_id",
            "department",
            "role",
            "seniority_level",
            "hourly_rate_eur",
            "compa_ratio",
            "tenure_years",
            "months_since_promotion",
            "work_mode",
            "distance_km",
            "manager_id",
        )
    )

    # Early timesheet behavior strictly <= feature_cutoff (leak-free)
    ts_df = (
        spark.read.format("delta")
        .load(join_path(resolved_lakehouse, "silver", "silver_timesheets"))
        .filter(F.col("work_date") <= feature_cutoff)
    )

    daily_ts = ts_df.groupBy("emp_id", "work_date").agg(F.sum("hours").alias("daily_hours"))
    ts_features = daily_ts.groupBy("emp_id").agg(
        F.round(F.avg("daily_hours"), 2).alias("early_avg_daily_hours"),
        F.sum(
            F.when(F.dayofweek(F.col("work_date")).isin(1, 7), F.lit(1)).otherwise(F.lit(0))
        ).alias("early_weekend_work_days"),
        F.count("work_date").alias("early_work_days"),
    )

    # Wave 1 survey features strictly <= feature_cutoff
    resp_path = join_path(resolved_lakehouse, "silver", "silver_survey_responses")
    ans_path = join_path(resolved_lakehouse, "silver", "silver_survey_answers")

    if DeltaTable.isDeltaTable(spark, resp_path) and DeltaTable.isDeltaTable(spark, ans_path):
        wave1_resp = (
            spark.read.format("delta")
            .load(resp_path)
            .filter(F.col("submitted_date") <= feature_cutoff)
            .groupBy("emp_id")
            .agg(F.first("enps_score").alias("wave1_enps_score"))
        )
        wave1_ans = (
            spark.read.format("delta")
            .load(ans_path)
            .filter(
                (F.col("submitted_date") <= feature_cutoff)
                & F.col("question_id").isin(*ALL_QUESTIONS)
            )
            .groupBy("emp_id")
            .pivot("question_id", list(ALL_QUESTIONS))
            .agg(F.first("numeric_score"))
        )
        for q_id in ALL_QUESTIONS:
            if q_id in wave1_ans.columns:
                wave1_ans = wave1_ans.withColumnRenamed(q_id, f"wave1_{q_id.lower()}")
            else:
                wave1_ans = wave1_ans.withColumn(f"wave1_{q_id.lower()}", F.lit(None).cast("int"))
    else:
        wave1_resp = spark.createDataFrame([], "emp_id STRING, wave1_enps_score INT")
        cols_ddl = ", ".join(["emp_id STRING", *[f"wave1_{q.lower()} INT" for q in ALL_QUESTIONS]])
        wave1_ans = spark.createDataFrame([], cols_ddl)

    # Target label: churned after Day 17 up to current batch_date horizon
    future_churn = (
        emp_scd2.filter(
            (~F.col("is_active"))
            & F.col("termination_date").isNotNull()
            & (F.col("termination_date") > feature_cutoff)
            & (F.col("termination_date") <= label_horizon)
        )
        .select("emp_id")
        .distinct()
        .withColumn("churned_within_quarter", F.lit(1))
    )

    gold_df = (
        emp_features.join(ts_features, on="emp_id", how="left")
        .join(wave1_resp, on="emp_id", how="left")
        .join(wave1_ans, on="emp_id", how="left")
        .join(future_churn, on="emp_id", how="left")
        .na.fill(0.0, subset=["early_avg_daily_hours"])
        .na.fill(0, subset=["early_weekend_work_days", "early_work_days", "churned_within_quarter"])
        .withColumn("feature_cutoff_date", feature_cutoff)
        .withColumn("label_horizon_date", label_horizon)
        .withColumn("_gold_updated_at", F.current_timestamp())
    )

    target_path = join_path(resolved_lakehouse, "gold", "gold_employee_churn_features")
    (
        gold_df.write.format("delta")
        .mode("overwrite")
        .option("overwriteSchema", "true")
        .save(target_path)
    )

    results = [
        check_not_null(
            gold_df,
            "emp_id",
            run_id=resolved_run_id,
            batch_date=batch_date,
            layer="gold",
            table_name="gold_employee_churn_features",
            severity="ERROR",
        ),
        check_unique_key(
            gold_df,
            ["emp_id"],
            run_id=resolved_run_id,
            batch_date=batch_date,
            layer="gold",
            table_name="gold_employee_churn_features",
            severity="ERROR",
        ),
    ]
    write_audit_results(spark, results, join_path(resolved_lakehouse, "dq", "dq_audit_results"))
    enforce_dq_gate(results)

    return gold_df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build gold_employee_churn_features.")
    parser.add_argument("--batch-date", required=True, help="Logical batch date (YYYY-MM-DD).")
    parser.add_argument("--lakehouse-root", default=None, help="Override Lakehouse root path.")
    parser.add_argument("--run-id", default=None, help="Orchestrator run identifier.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    spark = get_spark_session("gold-employee-churn-features")
    try:
        df = build_employee_churn_features(spark, args.batch_date, args.lakehouse_root, args.run_id)
        print(
            f"Gold employee_churn_features complete for batch_date={args.batch_date}: {df.count()}"
        )
    finally:
        spark.stop()
