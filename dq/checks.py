"""Reusable Bronze, Silver, and Gold Data Quality checks."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date, datetime, timezone

from pyspark.sql import DataFrame, Window
from pyspark.sql import functions as F

from dq.framework import DQCheckResult, _parse_batch_date


def _status_from_failures(failed_count: int, severity: str) -> str:
    if failed_count == 0:
        return "PASS"
    return "WARN" if severity.upper() == "WARN" else "FAIL"


def check_unique_key(
    df: DataFrame,
    key_columns: Sequence[str],
    *,
    run_id: str,
    batch_date: str | date,
    layer: str,
    table_name: str,
    severity: str = "ERROR",
) -> DQCheckResult:
    """Verify uniqueness of primary/composite keys."""
    parsed_date = _parse_batch_date(batch_date)
    total_count = df.count()
    dup_groups = df.groupBy(*key_columns).count().filter(F.col("count") > 1).count()
    cols_label = "_".join(key_columns)

    return DQCheckResult(
        run_id=run_id,
        batch_date=parsed_date,
        layer=layer,
        table_name=table_name,
        check_name=f"unique_key_{cols_label}",
        severity=severity.upper(),
        status=_status_from_failures(dup_groups, severity),
        failed_count=dup_groups,
        total_count=total_count,
        checked_at=datetime.now(timezone.utc),
    )


def check_non_empty_partition(
    df: DataFrame,
    *,
    run_id: str,
    batch_date: str | date,
    layer: str,
    table_name: str,
    allow_weekends_empty: bool = False,
    severity: str = "ERROR",
) -> DQCheckResult:
    """Verify mandatory partitions contain >0 rows (accounting for weekend fx_rates)."""
    parsed_date = _parse_batch_date(batch_date)
    row_count = df.count()
    is_weekend = parsed_date.weekday() >= 5

    if row_count == 0 and not (allow_weekends_empty and is_weekend):
        failed_count = 1
    else:
        failed_count = 0

    return DQCheckResult(
        run_id=run_id,
        batch_date=parsed_date,
        layer=layer,
        table_name=table_name,
        check_name="non_empty_partition",
        severity=severity.upper(),
        status=_status_from_failures(failed_count, severity),
        failed_count=failed_count,
        total_count=row_count,
        checked_at=datetime.now(timezone.utc),
    )


def check_scd2_no_overlaps(
    df: DataFrame,
    *,
    run_id: str,
    batch_date: str | date,
    layer: str = "silver",
    table_name: str = "silver_employees_scd2",
    severity: str = "ERROR",
) -> DQCheckResult:
    """Verify no overlapping [valid_from, valid_to] intervals per emp_id."""
    parsed_date = _parse_batch_date(batch_date)
    total_count = df.count()
    win = Window.partitionBy("emp_id").orderBy(F.col("valid_from").asc())
    overlap_count = (
        df.withColumn("_prev_valid_to", F.lag("valid_to").over(win))
        .filter(
            F.col("_prev_valid_to").isNotNull() & (F.col("valid_from") <= F.col("_prev_valid_to"))
        )
        .count()
    )

    return DQCheckResult(
        run_id=run_id,
        batch_date=parsed_date,
        layer=layer,
        table_name=table_name,
        check_name="scd2_no_overlapping_intervals",
        severity=severity.upper(),
        status=_status_from_failures(overlap_count, severity),
        failed_count=overlap_count,
        total_count=total_count,
        checked_at=datetime.now(timezone.utc),
    )


def check_zero_null_eur(
    df: DataFrame,
    eur_column: str,
    *,
    run_id: str,
    batch_date: str | date,
    layer: str,
    table_name: str,
    severity: str = "ERROR",
) -> DQCheckResult:
    """Verify zero NULL EUR amounts after FX conversion."""
    parsed_date = _parse_batch_date(batch_date)
    total_count = df.count()
    null_count = df.filter(F.col(eur_column).isNull()).count()

    return DQCheckResult(
        run_id=run_id,
        batch_date=parsed_date,
        layer=layer,
        table_name=table_name,
        check_name=f"zero_null_{eur_column}",
        severity=severity.upper(),
        status=_status_from_failures(null_count, severity),
        failed_count=null_count,
        total_count=total_count,
        checked_at=datetime.now(timezone.utc),
    )


def check_quarantine_ratio(
    valid_count: int,
    quarantined_count: int,
    *,
    max_ratio: float = 0.08,
    run_id: str,
    batch_date: str | date,
    layer: str = "silver",
    table_name: str,
    severity: str = "WARN",
) -> DQCheckResult:
    """Emit WARN when quarantined_count / (valid_count + quarantined_count) > max_ratio."""
    parsed_date = _parse_batch_date(batch_date)
    total_count = valid_count + quarantined_count
    ratio = (quarantined_count / total_count) if total_count > 0 else 0.0
    exceeded = 1 if ratio > max_ratio else 0

    return DQCheckResult(
        run_id=run_id,
        batch_date=parsed_date,
        layer=layer,
        table_name=table_name,
        check_name=f"quarantine_ratio_le_{int(max_ratio * 100)}pct",
        severity=severity.upper(),
        status=_status_from_failures(exceeded, severity),
        failed_count=quarantined_count,
        total_count=total_count,
        checked_at=datetime.now(timezone.utc),
    )
