"""Gold mart builder for `gold_hr_enps_analytics`."""

from __future__ import annotations

import argparse
import uuid

from delta.tables import DeltaTable
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

from dq.checks import check_unique_key
from dq.framework import check_not_null, enforce_dq_gate, write_audit_results
from spark_jobs.common.spark_session import get_lakehouse_root, get_spark_session, join_path

LIKERT_QUESTIONS = ("Q02", "Q03", "Q04", "Q05", "Q06", "Q07", "Q08", "Q09", "Q10")


def build_hr_enps_analytics(
    spark: SparkSession,
    batch_date: str,
    lakehouse_root: str | None = None,
    run_id: str | None = None,
) -> DataFrame:
    """Build `gold/gold_hr_enps_analytics` mart by department, seniority, work mode, and wave."""
    resolved_lakehouse = get_lakehouse_root(lakehouse_root)
    resolved_run_id = run_id or f"manual-{batch_date}-{uuid.uuid4().hex[:8]}"
    cutoff = F.to_date(F.lit(batch_date))

    emp_scd2 = spark.read.format("delta").load(
        join_path(resolved_lakehouse, "silver", "silver_employees_scd2")
    )
    current_emp = emp_scd2.filter(F.col("is_current"))

    attrition_df = current_emp.groupBy("department", "seniority_level", "work_mode").agg(
        F.countDistinct("emp_id").alias("total_employees"),
        F.countDistinct(
            F.when(
                (~F.col("is_active"))
                & (F.col("termination_date") <= cutoff)
                & (F.col("churn_type") == F.lit("voluntary")),
                F.col("emp_id"),
            )
        ).alias("voluntary_exits"),
        F.countDistinct(
            F.when(
                (~F.col("is_active"))
                & (F.col("termination_date") <= cutoff)
                & (F.col("churn_type") == F.lit("involuntary")),
                F.col("emp_id"),
            )
        ).alias("involuntary_exits"),
    )

    resp_path = join_path(resolved_lakehouse, "silver", "silver_survey_responses")
    ans_path = join_path(resolved_lakehouse, "silver", "silver_survey_answers")

    if not DeltaTable.isDeltaTable(spark, resp_path):
        gold_df = (
            attrition_df.withColumn("survey_wave", F.lit("Wave_0"))
            .withColumn("respondent_count", F.lit(0).cast("long"))
            .withColumn("enps_score", F.lit(None).cast("double"))
        )
        for q_id in LIKERT_QUESTIONS:
            gold_df = gold_df.withColumn(f"avg_{q_id.lower()}", F.lit(None).cast("double"))
    else:
        responses_df = (
            spark.read.format("delta").load(resp_path).filter(F.col("_batch_date") <= cutoff)
        )
        answers_df = (
            spark.read.format("delta").load(ans_path).filter(F.col("_batch_date") <= cutoff)
        )

        # Assign survey wave based on 60-day cadence from 2026-01-01
        resp_with_wave = responses_df.withColumn(
            "survey_wave",
            F.concat(
                F.lit("Wave_"),
                (
                    F.floor(
                        F.datediff(F.col("submitted_date"), F.to_date(F.lit("2026-01-01"))) / 60
                    )
                    + 1
                )
                .cast("int")
                .cast("string"),
            ),
        )

        resp_emp = resp_with_wave.alias("r").join(
            emp_scd2.alias("e"),
            (F.col("r.emp_id") == F.col("e.emp_id"))
            & (F.col("r.submitted_date") >= F.col("e.valid_from"))
            & (F.col("r.submitted_date") <= F.col("e.valid_to")),
            how="inner",
        )

        enps_agg = (
            resp_emp.groupBy(
                F.col("e.department").alias("department"),
                F.col("e.seniority_level").alias("seniority_level"),
                F.col("e.work_mode").alias("work_mode"),
                F.col("r.survey_wave").alias("survey_wave"),
            )
            .agg(
                F.countDistinct("r.survey_id").alias("respondent_count"),
                F.sum(F.when(F.col("r.enps_category") == F.lit("Promoter"), 1).otherwise(0)).alias(
                    "_promoters"
                ),
                F.sum(F.when(F.col("r.enps_category") == F.lit("Detractor"), 1).otherwise(0)).alias(
                    "_detractors"
                ),
            )
            .withColumn(
                "enps_score",
                F.when(
                    F.col("respondent_count") > 0,
                    F.round(
                        ((F.col("_promoters") - F.col("_detractors")) / F.col("respondent_count"))
                        * 100.0,
                        2,
                    ),
                ).otherwise(F.lit(None).cast("double")),
            )
            .drop("_promoters", "_detractors")
        )

        ans_emp = (
            answers_df.filter(F.col("question_id").isin(*LIKERT_QUESTIONS))
            .withColumn(
                "survey_wave",
                F.concat(
                    F.lit("Wave_"),
                    (
                        F.floor(
                            F.datediff(F.col("submitted_date"), F.to_date(F.lit("2026-01-01"))) / 60
                        )
                        + 1
                    )
                    .cast("int")
                    .cast("string"),
                ),
            )
            .alias("a")
            .join(
                emp_scd2.alias("e"),
                (F.col("a.emp_id") == F.col("e.emp_id"))
                & (F.col("a.submitted_date") >= F.col("e.valid_from"))
                & (F.col("a.submitted_date") <= F.col("e.valid_to")),
                how="inner",
            )
        )

        driver_pivot = (
            ans_emp.groupBy(
                F.col("e.department").alias("department"),
                F.col("e.seniority_level").alias("seniority_level"),
                F.col("e.work_mode").alias("work_mode"),
                F.col("a.survey_wave").alias("survey_wave"),
            )
            .pivot("question_id", list(LIKERT_QUESTIONS))
            .agg(F.round(F.avg("a.numeric_score"), 2))
        )
        for q_id in LIKERT_QUESTIONS:
            if q_id in driver_pivot.columns:
                driver_pivot = driver_pivot.withColumnRenamed(q_id, f"avg_{q_id.lower()}")
            else:
                driver_pivot = driver_pivot.withColumn(
                    f"avg_{q_id.lower()}", F.lit(None).cast("double")
                )

        gold_df = enps_agg.join(
            driver_pivot,
            on=["department", "seniority_level", "work_mode", "survey_wave"],
            how="left",
        ).join(
            attrition_df,
            on=["department", "seniority_level", "work_mode"],
            how="left",
        )

    gold_df = (
        gold_df.withColumn(
            "voluntary_attrition_rate",
            F.when(
                F.col("total_employees") > 0,
                F.round((F.col("voluntary_exits") / F.col("total_employees")) * 100.0, 2),
            ).otherwise(F.lit(0.0)),
        )
        .withColumn(
            "involuntary_attrition_rate",
            F.when(
                F.col("total_employees") > 0,
                F.round((F.col("involuntary_exits") / F.col("total_employees")) * 100.0, 2),
            ).otherwise(F.lit(0.0)),
        )
        .withColumn("_gold_updated_at", F.current_timestamp())
    )

    target_path = join_path(resolved_lakehouse, "gold", "gold_hr_enps_analytics")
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
            table_name="gold_hr_enps_analytics",
            severity="ERROR",
        ),
        check_unique_key(
            gold_df,
            ["department", "seniority_level", "work_mode", "survey_wave"],
            run_id=resolved_run_id,
            batch_date=batch_date,
            layer="gold",
            table_name="gold_hr_enps_analytics",
            severity="ERROR",
        ),
    ]
    write_audit_results(spark, results, join_path(resolved_lakehouse, "dq", "dq_audit_results"))
    enforce_dq_gate(results)

    return gold_df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build gold_hr_enps_analytics.")
    parser.add_argument("--batch-date", required=True, help="Logical batch date (YYYY-MM-DD).")
    parser.add_argument("--lakehouse-root", default=None, help="Override Lakehouse root path.")
    parser.add_argument("--run-id", default=None, help="Orchestrator run identifier.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    spark = get_spark_session("gold-hr-enps-analytics")
    try:
        df = build_hr_enps_analytics(spark, args.batch_date, args.lakehouse_root, args.run_id)
        print(f"Gold hr_enps_analytics complete for batch_date={args.batch_date}: {df.count()}")
    finally:
        spark.stop()
