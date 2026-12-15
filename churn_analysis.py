"""Student Churn & Engagement Analytics.

Run:  python src/churn_analysis.py [--data data/student_data.csv] [--as-of YYYY-MM-DD]
Outputs charts to /outputs and a KPI summary (outputs/kpi_summary.csv),
plus segmented student list (outputs/student_segments.csv).
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

ROOT = Path(__file__).resolve().parents[1]
CHURN_DAYS = 30
AT_RISK_DAYS = 15
sns.set_theme(style="whitegrid", palette="deep")


# ------------------------------------------------------------------ 1. load
def load_data(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


# --------------------------------------------------------------- 2. cleaning
def parse_dates(s: pd.Series) -> pd.Series:
    """Standardise mixed ISO (YYYY-MM-DD) and DD/MM/YYYY formats."""
    iso = pd.to_datetime(s, format="%Y-%m-%d", errors="coerce")
    dmy = pd.to_datetime(s, format="%d/%m/%Y", errors="coerce")
    return iso.fillna(dmy)


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    n0 = len(df)
    df = df.drop_duplicates()
    print(f"Removed {n0 - len(df)} duplicate rows")

    for col in ["enrollment_date", "last_activity_date"]:
        df[col] = parse_dates(df[col])
    df = df.dropna(subset=["student_id", "course_name", "enrollment_date", "last_activity_date"])

    df["city"] = df["city"].fillna("Unknown")
    df["sessions_attended"] = df["sessions_attended"].fillna(df["sessions_attended"].median())
    df["course_progress"] = df.groupby("course_name")["course_progress"].transform(
        lambda s: s.fillna(s.median()))

    # validation
    df["course_progress"] = df["course_progress"].clip(0, 100)
    df = df[df["amount_paid"] >= 0]
    df = df[df["last_activity_date"] >= df["enrollment_date"]]
    df["completed"] = df["completed"].astype(int)
    print(f"Clean dataset: {len(df):,} rows | missing values left: {int(df.isna().sum().sum())}")
    return df.reset_index(drop=True)


# ---------------------------------------------------------------- 4. churn
def add_churn(df: pd.DataFrame, as_of: pd.Timestamp) -> pd.DataFrame:
    df = df.copy()
    df["days_since_last_activity"] = (as_of - df["last_activity_date"]).dt.days
    # churn = days_since_last_activity > 30 (completers are not counted as churn)
    conditions = [
        df["completed"].eq(1),
        df["days_since_last_activity"] > CHURN_DAYS,
        df["days_since_last_activity"] > AT_RISK_DAYS,
    ]
    df["status"] = np.select(conditions, ["Completed", "Churned", "At-Risk"], default="Active")
    df["churned"] = (df["status"] == "Churned").astype(int)
    return df


# ---------------------------------------------------------- 5. segmentation
def segment_students(df: pd.DataFrame) -> pd.DataFrame:
    """Score = 40% sessions, 40% progress, 20% completion (each scaled 0-1)."""
    df = df.copy()
    sess = df["sessions_attended"] / df["sessions_attended"].quantile(0.95)
    df["engagement_score"] = (
        0.4 * sess.clip(0, 1) + 0.4 * df["course_progress"] / 100 + 0.2 * df["completed"]
    ).round(3)
    df["engagement_level"] = pd.cut(
        df["engagement_score"], bins=[-0.01, 0.35, 0.65, 1.01],
        labels=["Low Engagement", "Medium Engagement", "High Engagement"])
    return df


# --------------------------------------------------------------------- KPIs
def compute_kpis(df: pd.DataFrame) -> pd.DataFrame:
    total = df["student_id"].nunique()
    churn_rate = df["churned"].mean() * 100
    kpis = {
        "Total Students": total,
        "Total Enrollments": len(df),
        "Total Revenue": df["amount_paid"].sum(),
        "Avg Revenue Per Student": df["amount_paid"].sum() / total,
        "Churn Rate (%)": churn_rate,
        "Retention Rate (%)": 100 - churn_rate,
        "Course Completion Rate (%)": df["completed"].mean() * 100,
        "Average Course Progress (%)": df["course_progress"].mean(),
        "Repeat Enrollment Students": int((df["student_id"].value_counts() > 1).sum()),
    }
    return pd.Series(kpis, name="value").round(2).to_frame()


# -------------------------------------------------------------- 6. visuals
def save(fig, name: str, out: Path):
    fig.tight_layout()
    fig.savefig(out / name, dpi=150)
    plt.close(fig)


def make_charts(df: pd.DataFrame, out: Path):
    # churn distribution
    order = ["Active", "At-Risk", "Churned", "Completed"]
    colors = {"Active": "#2ca02c", "At-Risk": "#ff9f1c", "Churned": "#d62728", "Completed": "#1f77b4"}
    counts = df["status"].value_counts().reindex(order)
    fig, ax = plt.subplots(1, 2, figsize=(12, 5))
    ax[0].pie(counts, labels=counts.index, autopct="%1.1f%%", startangle=90,
              colors=[colors[k] for k in counts.index], wedgeprops={"edgecolor": "white"})
    ax[0].set_title("Student Status Distribution")
    sns.countplot(data=df, x="engagement_level", hue="status", hue_order=order,
                  palette=colors, ax=ax[1],
                  order=["Low Engagement", "Medium Engagement", "High Engagement"])
    ax[1].set_title("Status by Engagement Level"); ax[1].set_xlabel("")
    save(fig, "churn_distribution.png", out)

    # revenue by course
    rev = df.groupby("course_name")["amount_paid"].sum().sort_values()
    fig, ax = plt.subplots(figsize=(10, 5.5))
    bars = ax.barh(rev.index, rev.values / 1e6, color=sns.color_palette("viridis", len(rev)))
    ax.bar_label(bars, fmt="%.1fM", padding=3)
    ax.set_xlabel("Revenue (millions)"); ax.set_title("Revenue by Course")
    save(fig, "revenue_by_course.png", out)

    # monthly enrollments
    m = df.set_index("enrollment_date").resample("MS").size()
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(m.index, m.values, marker="o", lw=2.5, color="#1f77b4")
    ax.fill_between(m.index, m.values, alpha=0.15, color="#1f77b4")
    ax.set_title("Monthly Enrollments"); ax.set_ylabel("Enrollments")
    ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%b %y"))
    save(fig, "monthly_enrollments.png", out)

    # completion rate by course
    comp = (df.groupby("course_name")["completed"].mean() * 100).sort_values()
    fig, ax = plt.subplots(figsize=(10, 5.5))
    bars = ax.barh(comp.index, comp.values, color=sns.color_palette("crest", len(comp)))
    ax.bar_label(bars, fmt="%.1f%%", padding=3)
    ax.axvline(df["completed"].mean() * 100, color="red", ls="--", label="Overall")
    ax.set_xlabel("Completion rate (%)"); ax.set_title("Completion Rate by Course"); ax.legend()
    save(fig, "completion_rate.png", out)

    # engagement levels (sessions vs progress)
    fig, ax = plt.subplots(figsize=(9, 6))
    sns.scatterplot(data=df.sample(min(1500, len(df)), random_state=1), x="sessions_attended",
                    y="course_progress", hue="engagement_level", alpha=0.6, ax=ax,
                    hue_order=["Low Engagement", "Medium Engagement", "High Engagement"])
    ax.set_title("Sessions vs Progress by Engagement Level")
    save(fig, "engagement_levels.png", out)


def print_insights(df: pd.DataFrame):
    print("\n=== KEY INSIGHTS ===")
    r = df.groupby("course_name")["amount_paid"].sum().sort_values(ascending=False)
    print(f"Top revenue course: {r.index[0]} ({r.iloc[0]:,.0f})")
    c = df.groupby("course_name")["churned"].mean().sort_values(ascending=False) * 100
    print(f"Highest churn course: {c.index[0]} ({c.iloc[0]:.1f}%)")
    e = df.groupby("engagement_level", observed=True)["churned"].mean() * 100
    print("Churn rate by engagement level:\n" + e.round(1).to_string())
    ct = df.groupby("city")["churned"].mean().sort_values(ascending=False) * 100
    print(f"Highest churn city: {ct.index[0]} ({ct.iloc[0]:.1f}%)")
    print(f"Avg sessions - churned: {df.loc[df.churned == 1, 'sessions_attended'].mean():.1f} "
          f"vs retained: {df.loc[df.churned == 0, 'sessions_attended'].mean():.1f}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default=ROOT / "data" / "student_data.csv", type=Path)
    p.add_argument("--as-of", default=None, help="Reference date; default = latest activity date")
    a = p.parse_args()

    out = ROOT / "outputs"; out.mkdir(exist_ok=True)
    df = clean_data(load_data(a.data))
    as_of = pd.Timestamp(a.as_of) if a.as_of else df["last_activity_date"].max()
    print(f"Reference date: {as_of.date()}")
    df = segment_students(add_churn(df, as_of))

    kpis = compute_kpis(df)
    print("\n=== KPIs ===\n" + kpis.to_string())
    kpis.to_csv(out / "kpi_summary.csv")
    df.to_csv(out / "student_segments.csv", index=False)
    make_charts(df, out)
    print_insights(df)
    print(f"\nOutputs saved to {out}")


if __name__ == "__main__":
    main()
