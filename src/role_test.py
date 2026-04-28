"""
role_test.py

Purpose:
This module evaluates system performance across different user roles.

Pipeline Role:
decision_engine -> role_test -> role-based performance analysis

How it fits:
- Applies the full decision pipeline to the dataset
- Computes detection rate, false positive rate, and average risk score per role
- Generates outputs used to analyze how the system behaves across admins,
  managers, and service accounts

Why it matters:
This file demonstrates that system behavior varies by role and supports
analysis of how impact weighting and privilege levels affect performance.
"""

from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

from src.decision_engine import apply_decisions
from src.validate import compute_metrics

RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)


def compute_role_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute metrics per role.
    """
    df = df.copy()
    df["detected"] = df["decision"].apply(
        lambda x: 1 if x in ["step_up", "escalate", "block"] else 0
    )

    rows = []

    for role, group in df.groupby("role"):
        tp = len(group[(group["is_anomaly"] == 1) & (group["detected"] == 1)])
        tn = len(group[(group["is_anomaly"] == 0) & (group["detected"] == 0)])
        fp = len(group[(group["is_anomaly"] == 0) & (group["detected"] == 1)])
        fn = len(group[(group["is_anomaly"] == 1) & (group["detected"] == 0)])

        detection_rate = tp / (tp + fn) if (tp + fn) > 0 else 0
        false_positive_rate = fp / (fp + tn) if (fp + tn) > 0 else 0
        avg_risk = group["risk_score"].mean()

        rows.append({
            "Role": role,
            "Total Events": len(group),
            "Detection Rate": detection_rate,
            "False Positive Rate": false_positive_rate,
            "Average Risk Score": avg_risk,
        })

    return pd.DataFrame(rows)


def plot_role_metrics(df: pd.DataFrame, output_path: str = "results/role_metrics.png"):
    fig, ax = plt.subplots(figsize=(7, 4))

    df.plot(
        x="Role",
        y=["Detection Rate", "False Positive Rate"],
        kind="bar",
        ax=ax
    )

    ax.set_title("Model Performance by Role")
    ax.set_ylabel("Rate")

    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()
    print(f"Saved role metrics chart to {output_path}")


def main():
    df = pd.read_csv("data/raw/events.csv")
    df = apply_decisions(df)

    role_metrics = compute_role_metrics(df)
    role_metrics.to_csv("results/role_metrics.csv", index=False)

    print("\nROLE-BASED METRICS")
    print(role_metrics)

    plot_role_metrics(role_metrics)


if __name__ == "__main__":
    main()