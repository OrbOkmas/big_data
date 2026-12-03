"""Streamlit Reporting Application for the CorpTech Enterprise Lakehouse."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from reporting.db import (
    get_lakehouse_root,
    get_table_row_count,
    read_delta_table,
    table_exists,
)

EXPECTED_TABLES: list[tuple[str, str, str]] = [
    ("Reference Silver", "silver/silver_clients", "Reference starter table"),
    ("DQ Audit", "dq/dq_audit_results", "Pipeline data quality audit log"),
    ("Gold", "gold/gold_project_profitability", "Project revenue, labor cost & margin"),
    ("Gold", "gold/gold_department_finance", "Department expenses & utilization"),
    ("Gold", "gold/gold_client_engagement", "CRM events, API latency & ARR delta"),
    ("Gold", "gold/gold_hr_enps_analytics", "eNPS, Q02-Q10 drivers & attrition"),
    ("Gold", "gold/gold_employee_churn_features", "Point-in-time ML churn features"),
]

DRIVER_LABELS: dict[str, str] = {
    "avg_q02": "Q02 Work-Life Balance",
    "avg_q03": "Q03 Compensation Fairness",
    "avg_q04": "Q04 Manager Support",
    "avg_q05": "Q05 Career Growth",
    "avg_q06": "Q06 Role Clarity",
    "avg_q07": "Q07 Team Collaboration",
    "avg_q08": "Q08 Tools & Processes",
    "avg_q09": "Q09 Leadership Vision",
    "avg_q10": "Q10 Recognition",
}


def render_overview_tab() -> None:
    """Render the Lakehouse status overview home page."""
    st.subheader("Lakehouse Table Availability")
    st.caption(f"Reading Delta Lake tables from `{get_lakehouse_root().resolve()}`")

    rows: list[dict[str, object]] = []
    for layer, rel_path, description in EXPECTED_TABLES:
        exists = table_exists(rel_path)
        row_count = get_table_row_count(rel_path) if exists else None
        rows.append(
            {
                "Layer": layer,
                "Table Path": rel_path,
                "Status": "Ready" if exists else "Not built yet",
                "Row Count": row_count if row_count is not None else 0,
                "Purpose": description,
            }
        )

    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


def render_finance_tab() -> None:
    """Render View 1: Finance & Project Profitability."""
    st.subheader("Finance & Project Profitability")
    proj_df = read_delta_table("gold/gold_project_profitability")
    dept_df = read_delta_table("gold/gold_department_finance")

    if proj_df is None or dept_df is None:
        st.info("Build `gold_project_profitability` and `gold_department_finance` first.")
        return

    months = sorted(proj_df["year_month"].dropna().unique().tolist())
    tiers = sorted(proj_df["client_tier"].dropna().unique().tolist())

    c_f1, c_f2 = st.columns(2)
    sel_months = c_f1.multiselect("Filter Year-Month", months, default=months, key="fin_months")
    sel_tiers = c_f2.multiselect("Filter Client Tier", tiers, default=tiers, key="fin_tiers")

    filt_proj = proj_df[
        proj_df["year_month"].isin(sel_months) & proj_df["client_tier"].isin(sel_tiers)
    ]

    net_rev = float(filt_proj["net_revenue_eur"].sum())
    credit_notes = float(filt_proj["credit_notes_eur"].sum())
    labor_cost = float(filt_proj["labor_cost_eur"].sum())
    gross_margin = float(filt_proj["gross_margin_eur"].sum())
    margin_pct = (gross_margin / net_rev * 100.0) if net_rev != 0 else 0.0

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Net Revenue (EUR)", f"€{net_rev:,.2f}")
    m2.metric("Credit Notes (EUR)", f"€{credit_notes:,.2f}")
    m3.metric("Point-in-Time Labor Cost", f"€{labor_cost:,.2f}")
    m4.metric("Gross Margin", f"€{gross_margin:,.2f}", f"{margin_pct:.1f}%")

    proj_summary = (
        filt_proj.groupby(["project_id", "client_name", "client_tier", "status"], dropna=False)
        .agg(
            invoiced_revenue_eur=("invoiced_revenue_eur", "sum"),
            credit_notes_eur=("credit_notes_eur", "sum"),
            net_revenue_eur=("net_revenue_eur", "sum"),
            labor_cost_eur=("labor_cost_eur", "sum"),
            gross_margin_eur=("gross_margin_eur", "sum"),
            budget_eur=("budget_eur", "max"),
        )
        .reset_index()
    )
    proj_summary["budget_burn_pct"] = (
        proj_summary["labor_cost_eur"] / proj_summary["budget_eur"] * 100.0
    ).round(1)

    col_top, col_bot = st.columns(2)
    with col_top:
        st.markdown("**Top 10 Projects by Gross Margin (EUR)**")
        st.dataframe(
            proj_summary.sort_values("gross_margin_eur", ascending=False).head(10),
            use_container_width=True,
            hide_index=True,
        )
    with col_bot:
        st.markdown("**Bottom 10 Projects by Gross Margin (EUR)**")
        st.dataframe(
            proj_summary.sort_values("gross_margin_eur", ascending=True).head(10),
            use_container_width=True,
            hide_index=True,
        )

    st.markdown("**Departmental Expenses & Billable Utilization**")
    filt_dept = dept_df[dept_df["year_month"].isin(sel_months)]
    exp_by_dept = (
        filt_dept.groupby(["department", "category"], as_index=False)["total_expense_eur"]
        .sum()
        .pivot(index="department", columns="category", values="total_expense_eur")
        .fillna(0.0)
    )
    st.bar_chart(exp_by_dept)


def render_hr_tab() -> None:
    """Render View 2: HR, Attrition & eNPS Pulse."""
    st.subheader("HR, Attrition & eNPS Pulse")
    hr_df = read_delta_table("gold/gold_hr_enps_analytics")
    churn_df = read_delta_table("gold/gold_employee_churn_features")

    if hr_df is None:
        st.info("Build `gold_hr_enps_analytics` first.")
        return

    depts = sorted(hr_df["department"].dropna().unique().tolist())
    modes = sorted(hr_df["work_mode"].dropna().unique().tolist())

    c1, c2 = st.columns(2)
    sel_depts = c1.multiselect("Department", depts, default=depts, key="hr_depts")
    sel_modes = c2.multiselect("Work Mode", modes, default=modes, key="hr_modes")

    filt_hr = hr_df[hr_df["department"].isin(sel_depts) & hr_df["work_mode"].isin(sel_modes)]
    total_resp = int(filt_hr["respondent_count"].sum())
    weighted_enps = (
        float((filt_hr["enps_score"] * filt_hr["respondent_count"]).sum() / total_resp)
        if total_resp > 0
        else 0.0
    )
    avg_vol = float(filt_hr["voluntary_attrition_rate"].mean()) if not filt_hr.empty else 0.0
    avg_invol = float(filt_hr["involuntary_attrition_rate"].mean()) if not filt_hr.empty else 0.0

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Survey Respondents", f"{total_resp:,}")
    k2.metric("Weighted eNPS Score", f"{weighted_enps:+.1f}")
    k3.metric("Avg Voluntary Attrition", f"{avg_vol:.2f}%")
    k4.metric("Avg Involuntary Attrition", f"{avg_invol:.2f}%")

    col_enps, col_drivers = st.columns(2)
    with col_enps:
        st.markdown("**eNPS Score by Department & Work Mode**")
        dept_enps = (
            filt_hr.groupby(["department", "work_mode"], as_index=False)
            .apply(
                lambda g: pd.Series(
                    {
                        "enps_score": (
                            (g["enps_score"] * g["respondent_count"]).sum()
                            / g["respondent_count"].sum()
                            if g["respondent_count"].sum() > 0
                            else 0.0
                        )
                    }
                )
            )
            .pivot(index="department", columns="work_mode", values="enps_score")
        )
        st.bar_chart(dept_enps)

    with col_drivers:
        st.markdown("**Survey Driver Averages (Q02–Q10, 1–5 Scale)**")
        driver_cols = [c for c in DRIVER_LABELS if c in filt_hr.columns]
        if driver_cols and not filt_hr.empty:
            driver_means = pd.Series(
                {DRIVER_LABELS[c]: float(filt_hr[c].mean()) for c in driver_cols}
            )
            st.bar_chart(driver_means)

    if churn_df is not None and not churn_df.empty:
        st.markdown("**Attrition Rate by Compa-Ratio Bucket & Work Mode**")
        c_filt = churn_df[
            churn_df["department"].isin(sel_depts) & churn_df["work_mode"].isin(sel_modes)
        ].copy()
        c_filt["compa_bucket"] = pd.cut(
            c_filt["compa_ratio"],
            bins=[0.0, 0.9, 1.05, 10.0],
            labels=["Below Market (<0.90)", "At Market (0.90-1.05)", "Above Market (>1.05)"],
        )
        bucket_summary = c_filt.groupby(
            ["compa_bucket", "work_mode"], observed=False, as_index=False
        ).agg(
            employees=("emp_id", "count"),
            churn_rate_pct=("churned_within_quarter", lambda s: round(float(s.mean()) * 100, 2)),
        )
        st.dataframe(bucket_summary, use_container_width=True, hide_index=True)

    ans_df = read_delta_table("silver/silver_survey_answers", limit=2000)
    if ans_df is not None and "written_answer" in ans_df.columns:
        st.markdown("**Employee Written Comments Explorer**")
        comments = ans_df[ans_df["has_written_comment"] == True].copy()  # noqa: E712
        dims = sorted(comments["dimension"].dropna().unique().tolist())
        sel_dim = st.selectbox("Filter by Survey Dimension", ["All", *dims], key="hr_dim")
        keyword = st.text_input("Search comment text", key="hr_kw")
        if sel_dim != "All":
            comments = comments[comments["dimension"] == sel_dim]
        if keyword.strip():
            comments = comments[
                comments["written_answer"].str.contains(keyword.strip(), case=False, na=False)
            ]
        st.dataframe(
            comments[["submitted_date", "dimension", "numeric_score", "written_answer"]].head(50),
            use_container_width=True,
            hide_index=True,
        )


def render_crm_tab() -> None:
    """Render View 3: CRM Client Engagement."""
    st.subheader("CRM Client Engagement & VIP Skew Profile")
    crm_df = read_delta_table("gold/gold_client_engagement")

    if crm_df is None or crm_df.empty:
        st.info("Build `gold_client_engagement` first.")
        return

    tiers = sorted(crm_df["client_tier"].dropna().unique().tolist())
    sel_tiers = st.multiselect("Client Tier", tiers, default=tiers, key="crm_tiers")
    filt = crm_df[crm_df["client_tier"].isin(sel_tiers)]

    total_events = int(filt["event_count"].sum())
    vip_events = int(filt.loc[filt["client_id"] == "VIP_CORP_001", "event_count"].sum())
    vip_share = (vip_events / total_events * 100.0) if total_events > 0 else 0.0
    avg_latency = float(filt["avg_api_latency_ms"].dropna().mean())
    crit_tickets = int(filt["critical_ticket_count"].sum())

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total CRM Events", f"{total_events:,}")
    m2.metric("VIP_CORP_001 Share", f"{vip_share:.2f}%", f"{vip_events:,} events")
    m3.metric("Avg API Latency", f"{avg_latency:.1f} ms")
    m4.metric("Critical Support Tickets", f"{crit_tickets:,}")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Event Volume by Tier & Event Type**")
        tier_pivot = (
            filt.groupby(["client_tier", "event_type"], as_index=False)["event_count"]
            .sum()
            .pivot(index="client_tier", columns="event_type", values="event_count")
            .fillna(0)
        )
        st.bar_chart(tier_pivot)

    with c2:
        st.markdown("**Daily Critical Tickets & API Latency Trend**")
        daily_trend = (
            filt.groupby("event_date", as_index=False)
            .agg(
                critical_tickets=("critical_ticket_count", "sum"),
                avg_api_latency_ms=("avg_api_latency_ms", "mean"),
            )
            .sort_values("event_date")
            .set_index("event_date")
        )
        st.line_chart(daily_trend)


def render_dq_tab() -> None:
    """Render View 4: Pipeline & Data Quality Health."""
    st.subheader("Pipeline & Data Quality Health")
    audit_df = read_delta_table("dq/dq_audit_results")

    if audit_df is None or audit_df.empty:
        st.info("No `dq/dq_audit_results` records found yet.")
        return

    pass_cnt = int((audit_df["status"] == "PASS").sum())
    warn_cnt = int((audit_df["status"] == "WARN").sum())
    fail_cnt = int((audit_df["status"] == "FAIL").sum())

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total DQ Checks Logged", f"{len(audit_df):,}")
    k2.metric("PASS", f"{pass_cnt:,}")
    k3.metric("WARN (Quarantined / Soft)", f"{warn_cnt:,}")
    k4.metric("FAIL (Hard Gate)", f"{fail_cnt:,}")

    col_q, col_s = st.columns(2)
    with col_q:
        st.markdown("**Quarantine Table Row Counts**")
        q_tables = ["clients", "timesheets", "invoices", "expenses", "crm_events", "survey_answers"]
        q_rows = [
            {
                "Quarantine Table": f"silver_quarantine/{t}",
                "Quarantined Rows": get_table_row_count(f"silver_quarantine/{t}") or 0,
            }
            for t in q_tables
        ]
        st.dataframe(pd.DataFrame(q_rows), use_container_width=True, hide_index=True)

    with col_s:
        st.markdown("**Check Outcomes by Layer & Status**")
        status_pivot = (
            audit_df.groupby(["layer", "status"], as_index=False)
            .size()
            .pivot(index="layer", columns="status", values="size")
            .fillna(0)
        )
        st.bar_chart(status_pivot)

    st.markdown("**Recent DQ Audit Execution Log**")
    st.dataframe(
        audit_df.sort_values("checked_at", ascending=False).head(200),
        use_container_width=True,
        hide_index=True,
    )


def main() -> None:
    st.set_page_config(
        page_title="CorpTech Lakehouse Analytics",
        page_icon=":bar_chart:",
        layout="wide",
    )

    st.title("CorpTech Consulting — Enterprise Lakehouse")
    st.markdown(
        "Enterprise Analytics & Pipeline Health powered by **Streamlit + DuckDB (`delta_scan`)**."
    )

    with st.sidebar:
        st.header("Lakehouse Status")
        st.code(str(get_lakehouse_root()), language="text")
        if st.button("Refresh Status"):
            st.rerun()
        st.divider()
        for _, rel_path, _ in EXPECTED_TABLES:
            icon = "Ready" if table_exists(rel_path) else "Missing"
            st.text(f"[{icon}] {rel_path}")

    tab_home, tab_finance, tab_hr, tab_crm, tab_dq = st.tabs(
        [
            "Home / Overview",
            "1. Finance & Profitability",
            "2. HR, Attrition & eNPS",
            "3. CRM Engagement",
            "4. Pipeline & DQ Health",
        ]
    )

    with tab_home:
        render_overview_tab()
    with tab_finance:
        render_finance_tab()
    with tab_hr:
        render_hr_tab()
    with tab_crm:
        render_crm_tab()
    with tab_dq:
        render_dq_tab()


if __name__ == "__main__":
    main()
