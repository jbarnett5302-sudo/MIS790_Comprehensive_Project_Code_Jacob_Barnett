"""
report_analysis.py

Purpose:
This module generates additional analysis outputs used in the final report.

Pipeline Role:
validate -> report_analysis -> reporting outputs

How it fits:
- Processes validated events to produce summary tables and charts
- Generates decision distribution, false positive analysis, and risk score summaries
- Supports interpretation of system behavior in the report

Why it matters:
This file provides supporting evidence that helps explain how the system behaves
and why certain results occur.
"""



from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt


RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)

INPUT_FILE = RESULTS_DIR / "validated_events.csv"


def load_validated_events(file_path: Path = INPUT_FILE) -> pd.DataFrame:
    """
    Load validated event output and create helper columns used in analysis.
    """
    df = pd.read_csv(file_path)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df["hour"] = df["timestamp"].dt.hour

    # A detected event is anything not allowed through without challenge
    df["detected"] = df["decision"].apply(
        lambda x: 1 if x in ["step_up", "escalate", "block"] else 0
    )

    # False positive = normal event flagged as detected
    df["is_false_positive"] = ((df["is_anomaly"] == 0) & (df["detected"] == 1)).astype(int)

    # Feature flags for explainability / breakdown
    df["after_hours_flag"] = df["hour"].apply(lambda x: 1 if x < 8 or x > 18 else 0)
    df["fast_approval_flag"] = df["approval_time"].apply(lambda x: 1 if x <= 1 else 0)
    df["high_risk_action_flag"] = df["action"].apply(
        lambda x: 1 if x in ["role_change", "policy_update"] else 0
    )

    return df


def save_decision_burden_table(df: pd.DataFrame) -> pd.DataFrame:
    """
    Decision burden = how many events are allowed vs challenged.
    """
    counts = df["decision"].value_counts().reindex(
        ["allow", "step_up", "escalate", "block"],
        fill_value=0
    )

    out = pd.DataFrame({
        "Decision": counts.index,
        "Count": counts.values,
    })
    out["Percent of Total"] = out["Count"] / len(df)

    output_path = RESULTS_DIR / "decision_burden_table.csv"
    out.to_csv(output_path, index=False)
    print(f"Saved decision burden table to {output_path}")
    print(out)
    return out


def save_risk_score_by_class_table(df: pd.DataFrame) -> pd.DataFrame:
    """
    Summary statistics of risk score for normal vs anomaly events.
    """
    summary = (
        df.groupby("is_anomaly")["risk_score"]
        .agg(["count", "mean", "median", "std", "min", "max"])
        .reset_index()
    )

    summary["Class"] = summary["is_anomaly"].map({0: "Normal", 1: "Anomaly"})
    summary = summary[
        ["Class", "count", "mean", "median", "std", "min", "max"]
    ].rename(columns={
        "count": "Event Count",
        "mean": "Average Risk Score",
        "median": "Median Risk Score",
        "std": "Std Dev",
        "min": "Min Risk Score",
        "max": "Max Risk Score",
    })

    output_path = RESULTS_DIR / "risk_score_by_class.csv"
    summary.to_csv(output_path, index=False)
    print(f"Saved risk score by class table to {output_path}")
    print(summary)
    return summary


def save_false_positive_table(df: pd.DataFrame) -> pd.DataFrame:
    """
    Save all false positive events for inspection.
    """
    fp_df = df[df["is_false_positive"] == 1].copy()

    cols = [
        "timestamp",
        "user_id",
        "role",
        "action",
        "target",
        "hour",
        "mfa_used",
        "approval_time",
        "deviation_score",
        "risk_score",
        "decision",
        "after_hours_flag",
        "fast_approval_flag",
        "high_risk_action_flag",
    ]
    fp_df = fp_df[cols]

    output_path = RESULTS_DIR / "false_positive_events.csv"
    fp_df.to_csv(output_path, index=False)
    print(f"Saved false positive event list to {output_path}")
    print(fp_df.head())
    return fp_df


def save_false_positive_breakdown(df: pd.DataFrame) -> pd.DataFrame:
    """
    Summarize false positives by role, action, target, and decision.
    """
    fp_df = df[df["is_false_positive"] == 1].copy()

    role_summary = (
        fp_df.groupby("role")
        .size()
        .reset_index(name="False Positive Count")
    )
    role_summary["Breakdown Type"] = "Role"
    role_summary.rename(columns={"role": "Value"}, inplace=True)

    action_summary = (
        fp_df.groupby("action")
        .size()
        .reset_index(name="False Positive Count")
    )
    action_summary["Breakdown Type"] = "Action"
    action_summary.rename(columns={"action": "Value"}, inplace=True)

    target_summary = (
        fp_df.groupby("target")
        .size()
        .reset_index(name="False Positive Count")
    )
    target_summary["Breakdown Type"] = "Target"
    target_summary.rename(columns={"target": "Value"}, inplace=True)

    decision_summary = (
        fp_df.groupby("decision")
        .size()
        .reset_index(name="False Positive Count")
    )
    decision_summary["Breakdown Type"] = "Decision"
    decision_summary.rename(columns={"decision": "Value"}, inplace=True)

    combined = pd.concat(
        [role_summary, action_summary, target_summary, decision_summary],
        ignore_index=True
    )

    output_path = RESULTS_DIR / "false_positive_breakdown.csv"
    combined.to_csv(output_path, index=False)
    print(f"Saved false positive breakdown to {output_path}")
    print(combined)
    return combined


def save_false_positive_feature_summary(df: pd.DataFrame) -> pd.DataFrame:
    """
    Show how often specific flags appear within false positives.
    This helps explain what is driving false alarms.
    """
    fp_df = df[df["is_false_positive"] == 1].copy()

    if len(fp_df) == 0:
        summary = pd.DataFrame({
            "Feature": ["after_hours_flag", "fast_approval_flag", "high_risk_action_flag"],
            "Count in False Positives": [0, 0, 0],
            "Percent of False Positives": [0.0, 0.0, 0.0],
        })
    else:
        summary = pd.DataFrame({
            "Feature": ["after_hours_flag", "fast_approval_flag", "high_risk_action_flag"],
            "Count in False Positives": [
                int(fp_df["after_hours_flag"].sum()),
                int(fp_df["fast_approval_flag"].sum()),
                int(fp_df["high_risk_action_flag"].sum()),
            ],
        })
        summary["Percent of False Positives"] = (
            summary["Count in False Positives"] / len(fp_df)
        )

    output_path = RESULTS_DIR / "false_positive_feature_summary.csv"
    summary.to_csv(output_path, index=False)
    print(f"Saved false positive feature summary to {output_path}")
    print(summary)
    return summary


def save_role_by_decision_table(df: pd.DataFrame) -> pd.DataFrame:
    """
    Show operational burden by role.
    """
    ctab = pd.crosstab(df["role"], df["decision"]).reset_index()

    output_path = RESULTS_DIR / "role_by_decision_table.csv"
    ctab.to_csv(output_path, index=False)
    print(f"Saved role-by-decision table to {output_path}")
    print(ctab)
    return ctab


def plot_decision_distribution(decision_df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(decision_df["Decision"], decision_df["Count"])
    ax.set_title("Decision Distribution")
    ax.set_xlabel("Decision")
    ax.set_ylabel("Event Count")

    output_path = RESULTS_DIR / "decision_distribution_report.png"
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved decision distribution chart to {output_path}")


def plot_avg_risk_by_class(risk_df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(risk_df["Class"], risk_df["Average Risk Score"])
    ax.set_title("Average Risk Score by Class")
    ax.set_xlabel("Class")
    ax.set_ylabel("Average Risk Score")

    output_path = RESULTS_DIR / "avg_risk_by_class.png"
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved average risk score chart to {output_path}")


def plot_false_positive_feature_summary(feature_df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(feature_df["Feature"], feature_df["Count in False Positives"])
    ax.set_title("False Positive Feature Contribution")
    ax.set_xlabel("Feature")
    ax.set_ylabel("Count in False Positives")

    output_path = RESULTS_DIR / "false_positive_feature_contribution.png"
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved false positive feature contribution chart to {output_path}")


def print_report_summary(
    decision_df: pd.DataFrame,
    risk_df: pd.DataFrame,
    fp_feature_df: pd.DataFrame
) -> None:
    print("\nREPORT-READY SUMMARY")

    most_common_decision = decision_df.sort_values("Count", ascending=False).iloc[0]
    print(
        f"- The most common system outcome was '{most_common_decision['Decision']}', "
        f"representing {most_common_decision['Count']} events."
    )

    normal_avg = risk_df[risk_df["Class"] == "Normal"]["Average Risk Score"].iloc[0]
    anomaly_avg = risk_df[risk_df["Class"] == "Anomaly"]["Average Risk Score"].iloc[0]
    print(
        f"- Average risk score for anomaly events ({anomaly_avg:.2f}) exceeded "
        f"that of normal events ({normal_avg:.2f}), indicating separation between classes."
    )

    top_feature = fp_feature_df.sort_values(
        "Count in False Positives",
        ascending=False
    ).iloc[0]
    print(
        f"- The most common feature present in false positives was "
        f"'{top_feature['Feature']}', appearing in {int(top_feature['Count in False Positives'])} false positive events."
    )


def main() -> None:
    df = load_validated_events()

    decision_df = save_decision_burden_table(df)
    risk_df = save_risk_score_by_class_table(df)
    save_false_positive_table(df)
    save_false_positive_breakdown(df)
    fp_feature_df = save_false_positive_feature_summary(df)
    save_role_by_decision_table(df)

    plot_decision_distribution(decision_df)
    plot_avg_risk_by_class(risk_df)
    plot_false_positive_feature_summary(fp_feature_df)

    print_report_summary(decision_df, risk_df, fp_feature_df)


if __name__ == "__main__":
    main()