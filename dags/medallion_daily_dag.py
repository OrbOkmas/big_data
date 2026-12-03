"""Parameterized daily Medallion Lakehouse DAG."""

from __future__ import annotations

import logging
from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.bash import BashOperator
from airflow.utils.task_group import TaskGroup

logger = logging.getLogger(__name__)

SPARK_SUBMIT = (
    'spark-submit --master "${SPARK_MASTER_URL:-spark://spark-master:7077}" '
    "--conf spark.driver.memory=1g --conf spark.executor.memory=1g"
)


def _on_task_failure(context: dict) -> None:
    """Log structured failure context for Airflow task alerts/troubleshooting."""
    ti = context.get("task_instance")
    exc = context.get("exception")
    logger.error(
        "Task failed: dag_id=%s task_id=%s logical_date=%s run_id=%s error=%s",
        getattr(ti, "dag_id", None),
        getattr(ti, "task_id", None),
        context.get("ds"),
        context.get("run_id"),
        exc,
    )


DEFAULT_ARGS = {
    "owner": "data-engineering",
    "depends_on_past": False,
    "retries": 2,
    "retry_delay": timedelta(minutes=2),
    "execution_timeout": timedelta(minutes=30),
    "on_failure_callback": _on_task_failure,
}

SENSE_CMD = """
set -euo pipefail
ROOT="${LANDING_ROOT:-/opt/workspace/data/landing}"
DS="{{ ds }}"

for f in \
  "$ROOT/clients/clients.csv" \
  "$ROOT/projects/projects.csv" \
  "$ROOT/survey_questions/survey_questions.json" \
  "$ROOT/employees/date=$DS/part-000.csv" \
  "$ROOT/timesheets/date=$DS/part-000.parquet" \
  "$ROOT/invoices/date=$DS/part-000.jsonl" \
  "$ROOT/expenses/date=$DS/part-000.csv" \
  "$ROOT/crm_events/date=$DS/part-000.jsonl"; do
  test -f "$f" || { echo "Missing required landing file: $f"; exit 1; }
done

DOW=$(date -d "$DS" +%u)
if [ "$DOW" -le 5 ]; then
  test -f "$ROOT/fx_rates/date=$DS/part-000.json" || {
    echo "Missing weekday fx_rates file for $DS"; exit 1;
  }
fi
echo "All required landing files verified for $DS"
"""

BRONZE_GATE_PY = """
import sys
from delta.tables import DeltaTable
from pyspark.sql import functions as F
from dq.checks import check_non_empty_partition
from dq.framework import enforce_dq_gate, write_audit_results
from spark_jobs.common.spark_session import get_lakehouse_root, get_spark_session, join_path

batch_date, run_id = sys.argv[1], sys.argv[2]
root = get_lakehouse_root()
spark = get_spark_session("dq-bronze-gate")
try:
    results = []
    for tbl in ("clients", "projects", "survey_questions"):
        df = spark.read.format("delta").load(join_path(root, "bronze", tbl))
        results.append(
            check_non_empty_partition(
                df, run_id=run_id, batch_date=batch_date, layer="bronze", table_name=tbl
            )
        )
    daily_specs = [
        ("employees", False, "ERROR"),
        ("timesheets", False, "ERROR"),
        ("invoices", False, "ERROR"),
        ("expenses", False, "ERROR"),
        ("crm_events", False, "ERROR"),
        ("fx_rates", True, "ERROR"),
        ("employee_surveys", True, "WARN"),
    ]
    for tbl, allow_wknd, sev in daily_specs:
        path = join_path(root, "bronze", tbl)
        if DeltaTable.isDeltaTable(spark, path):
            df = spark.read.format("delta").load(path).filter(
                F.col("_batch_date") == F.to_date(F.lit(batch_date))
            )
        else:
            df = spark.createDataFrame([], "id STRING")
        results.append(
            check_non_empty_partition(
                df,
                run_id=run_id,
                batch_date=batch_date,
                layer="bronze",
                table_name=tbl,
                allow_weekends_empty=allow_wknd,
                severity=sev,
            )
        )
    write_audit_results(spark, results, join_path(root, "dq", "dq_audit_results"))
    enforce_dq_gate(results)
finally:
    spark.stop()
"""

SILVER_GATE_PY = """
import sys
from delta.tables import DeltaTable
from pyspark.sql import functions as F
from dq.checks import (
    check_quarantine_ratio,
    check_scd2_no_overlaps,
    check_unique_key,
    check_zero_null_eur,
)
from dq.framework import enforce_dq_gate, write_audit_results
from spark_jobs.common.spark_session import get_lakehouse_root, get_spark_session, join_path

batch_date, run_id = sys.argv[1], sys.argv[2]
root = get_lakehouse_root()
spark = get_spark_session("dq-silver-gate")
try:
    emp_df = spark.read.format("delta").load(join_path(root, "silver", "silver_employees_scd2"))
    inv_df = spark.read.format("delta").load(join_path(root, "silver", "silver_invoices")).filter(
        F.col("_batch_date") == F.to_date(F.lit(batch_date))
    )
    exp_df = spark.read.format("delta").load(join_path(root, "silver", "silver_expenses")).filter(
        F.col("_batch_date") == F.to_date(F.lit(batch_date))
    )
    ts_df = spark.read.format("delta").load(join_path(root, "silver", "silver_timesheets")).filter(
        F.col("_batch_date") == F.to_date(F.lit(batch_date))
    )
    q_ts_path = join_path(root, "silver_quarantine", "timesheets")
    q_ts_cnt = (
        spark.read.format("delta")
        .load(q_ts_path)
        .filter(F.col("_batch_date") == F.to_date(F.lit(batch_date)))
        .count()
        if DeltaTable.isDeltaTable(spark, q_ts_path)
        else 0
    )
    results = [
        check_unique_key(
            emp_df,
            ["emp_id", "valid_from"],
            run_id=run_id,
            batch_date=batch_date,
            layer="silver",
            table_name="silver_employees_scd2",
        ),
        check_scd2_no_overlaps(emp_df, run_id=run_id, batch_date=batch_date),
        check_zero_null_eur(
            inv_df,
            "amount_eur",
            run_id=run_id,
            batch_date=batch_date,
            layer="silver",
            table_name="silver_invoices",
        ),
        check_zero_null_eur(
            exp_df,
            "amount_eur",
            run_id=run_id,
            batch_date=batch_date,
            layer="silver",
            table_name="silver_expenses",
        ),
        check_quarantine_ratio(
            ts_df.count(),
            q_ts_cnt,
            run_id=run_id,
            batch_date=batch_date,
            table_name="silver_timesheets",
        ),
    ]
    write_audit_results(spark, results, join_path(root, "dq", "dq_audit_results"))
    enforce_dq_gate(results)
finally:
    spark.stop()
"""

GOLD_GATE_PY = """
import sys
from dq.checks import check_non_empty_partition, check_unique_key
from dq.framework import enforce_dq_gate, write_audit_results
from spark_jobs.common.spark_session import get_lakehouse_root, get_spark_session, join_path

batch_date, run_id = sys.argv[1], sys.argv[2]
root = get_lakehouse_root()
spark = get_spark_session("dq-gold-gate")
try:
    gold_specs = [
        ("gold_project_profitability", ["project_id", "year_month"]),
        ("gold_department_finance", ["department", "category", "year_month"]),
        ("gold_client_engagement", ["client_id", "client_tier", "event_type", "event_date"]),
        ("gold_hr_enps_analytics", ["department", "seniority_level", "work_mode", "survey_wave"]),
        ("gold_employee_churn_features", ["emp_id"]),
    ]
    results = []
    for tbl, keys in gold_specs:
        df = spark.read.format("delta").load(join_path(root, "gold", tbl))
        results.append(
            check_non_empty_partition(
                df, run_id=run_id, batch_date=batch_date, layer="gold", table_name=tbl
            )
        )
        results.append(
            check_unique_key(
                df, keys, run_id=run_id, batch_date=batch_date, layer="gold", table_name=tbl
            )
        )
    write_audit_results(spark, results, join_path(root, "dq", "dq_audit_results"))
    enforce_dq_gate(results)
finally:
    spark.stop()
"""

REPORTING_VERIFY_PY = """
from reporting.db import get_table_row_count

required = [
    "gold/gold_project_profitability",
    "gold/gold_department_finance",
    "gold/gold_client_engagement",
    "gold/gold_hr_enps_analytics",
    "gold/gold_employee_churn_features",
    "dq/dq_audit_results",
]
for rel in required:
    cnt = get_table_row_count(rel)
    if cnt is None:
        raise RuntimeError(f"Reporting check failed: missing {rel}")
    print(f"Verified {rel}: {cnt} rows")
"""


with DAG(
    dag_id="medallion_daily_pipeline",
    description="Parameterized daily Medallion Lakehouse pipeline",
    default_args=DEFAULT_ARGS,
    schedule="@daily",
    start_date=datetime(2026, 1, 1),
    catchup=False,
    max_active_runs=1,
    max_active_tasks=2,
    tags=["lakehouse", "medallion", "spark"],
) as dag:
    sense_landing_files = BashOperator(
        task_id="sense_landing_files",
        bash_command=SENSE_CMD,
    )

    with TaskGroup(group_id="bronze_ingest") as bronze_ingest:
        ingest_clients = BashOperator(
            task_id="ingest_clients",
            bash_command=(
                f"{SPARK_SUBMIT} /opt/workspace/spark_jobs/bronze/ingest_clients.py "
                '--batch-date "{{ ds }}"'
            ),
        )
        ingest_reference = BashOperator(
            task_id="ingest_reference",
            bash_command=(
                f"{SPARK_SUBMIT} /opt/workspace/spark_jobs/bronze/ingest_reference.py "
                '--batch-date "{{ ds }}"'
            ),
        )
        ingest_hr = BashOperator(
            task_id="ingest_hr",
            bash_command=(
                f"{SPARK_SUBMIT} /opt/workspace/spark_jobs/bronze/ingest_hr.py "
                '--batch-date "{{ ds }}"'
            ),
        )
        ingest_finance = BashOperator(
            task_id="ingest_finance",
            bash_command=(
                f"{SPARK_SUBMIT} /opt/workspace/spark_jobs/bronze/ingest_finance.py "
                '--batch-date "{{ ds }}"'
            ),
        )
        ingest_crm_surveys = BashOperator(
            task_id="ingest_crm_surveys",
            bash_command=(
                f"{SPARK_SUBMIT} /opt/workspace/spark_jobs/bronze/ingest_crm_surveys.py "
                '--batch-date "{{ ds }}"'
            ),
        )

    dq_bronze_gate = BashOperator(
        task_id="dq_bronze_gate",
        bash_command=(
            'PYTHONPATH=/opt/workspace python3 -c \'exec("""'
            f"{BRONZE_GATE_PY}"
            '""")\' "{{ ds }}" "{{ run_id }}"'
        ),
    )

    with TaskGroup(group_id="silver_transform") as silver_transform:
        transform_clients = BashOperator(
            task_id="transform_clients",
            bash_command=(
                f"{SPARK_SUBMIT} /opt/workspace/spark_jobs/silver/transform_clients.py "
                '--batch-date "{{ ds }}" --run-id "{{ run_id }}"'
            ),
        )
        transform_employees_scd2 = BashOperator(
            task_id="transform_employees_scd2",
            bash_command=(
                f"{SPARK_SUBMIT} /opt/workspace/spark_jobs/silver/transform_employees_scd2.py "
                '--batch-date "{{ ds }}" --run-id "{{ run_id }}"'
            ),
        )
        transform_fx_rates = BashOperator(
            task_id="transform_fx_rates",
            bash_command=(
                f"{SPARK_SUBMIT} /opt/workspace/spark_jobs/silver/transform_fx_rates.py "
                '--batch-date "{{ ds }}" --run-id "{{ run_id }}"'
            ),
        )
        transform_timesheets = BashOperator(
            task_id="transform_timesheets",
            bash_command=(
                f"{SPARK_SUBMIT} /opt/workspace/spark_jobs/silver/transform_timesheets.py "
                '--batch-date "{{ ds }}" --run-id "{{ run_id }}"'
            ),
        )
        transform_invoices_expenses = BashOperator(
            task_id="transform_invoices_expenses",
            bash_command=(
                f"{SPARK_SUBMIT} /opt/workspace/spark_jobs/silver/transform_invoices_expenses.py "
                '--batch-date "{{ ds }}" --run-id "{{ run_id }}"'
            ),
        )
        transform_crm_events = BashOperator(
            task_id="transform_crm_events",
            bash_command=(
                f"{SPARK_SUBMIT} /opt/workspace/spark_jobs/silver/transform_crm_events.py "
                '--batch-date "{{ ds }}" --run-id "{{ run_id }}"'
            ),
        )
        transform_surveys = BashOperator(
            task_id="transform_surveys",
            bash_command=(
                f"{SPARK_SUBMIT} /opt/workspace/spark_jobs/silver/transform_surveys.py "
                '--batch-date "{{ ds }}" --run-id "{{ run_id }}"'
            ),
        )

        transform_employees_scd2 >> transform_timesheets
        transform_fx_rates >> transform_invoices_expenses
        transform_clients >> transform_crm_events

    dq_silver_gate = BashOperator(
        task_id="dq_silver_gate",
        bash_command=(
            'PYTHONPATH=/opt/workspace python3 -c \'exec("""'
            f"{SILVER_GATE_PY}"
            '""")\' "{{ ds }}" "{{ run_id }}"'
        ),
    )

    with TaskGroup(group_id="gold_marts") as gold_marts:
        gold_project_profitability = BashOperator(
            task_id="gold_project_profitability",
            bash_command=(
                f"{SPARK_SUBMIT} /opt/workspace/spark_jobs/gold/build_project_profitability.py "
                '--batch-date "{{ ds }}" --run-id "{{ run_id }}"'
            ),
        )
        gold_department_finance = BashOperator(
            task_id="gold_department_finance",
            bash_command=(
                f"{SPARK_SUBMIT} /opt/workspace/spark_jobs/gold/build_department_finance.py "
                '--batch-date "{{ ds }}" --run-id "{{ run_id }}"'
            ),
        )
        gold_client_engagement = BashOperator(
            task_id="gold_client_engagement",
            bash_command=(
                f"{SPARK_SUBMIT} /opt/workspace/spark_jobs/gold/build_client_engagement.py "
                '--batch-date "{{ ds }}" --run-id "{{ run_id }}"'
            ),
        )
        gold_hr_enps_analytics = BashOperator(
            task_id="gold_hr_enps_analytics",
            bash_command=(
                f"{SPARK_SUBMIT} /opt/workspace/spark_jobs/gold/build_hr_enps_analytics.py "
                '--batch-date "{{ ds }}" --run-id "{{ run_id }}"'
            ),
        )
        gold_employee_churn_features = BashOperator(
            task_id="gold_employee_churn_features",
            bash_command=(
                f"{SPARK_SUBMIT} /opt/workspace/spark_jobs/gold/build_employee_churn_features.py "
                '--batch-date "{{ ds }}" --run-id "{{ run_id }}"'
            ),
        )

    dq_gold_gate = BashOperator(
        task_id="dq_gold_gate",
        bash_command=(
            'PYTHONPATH=/opt/workspace python3 -c \'exec("""'
            f"{GOLD_GATE_PY}"
            '""")\' "{{ ds }}" "{{ run_id }}"'
        ),
    )

    refresh_reporting_layer = BashOperator(
        task_id="refresh_reporting_layer",
        bash_command=(
            f'PYTHONPATH=/opt/workspace python3 -c \'exec("""{REPORTING_VERIFY_PY}""")\''
        ),
    )

    (
        sense_landing_files
        >> bronze_ingest
        >> dq_bronze_gate
        >> silver_transform
        >> dq_silver_gate
        >> gold_marts
        >> dq_gold_gate
        >> refresh_reporting_layer
    )
