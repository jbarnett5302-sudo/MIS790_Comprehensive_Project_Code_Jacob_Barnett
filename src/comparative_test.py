"""
comparative_test.py

Purpose:
This module compares the adaptive model against alternative approaches.

Pipeline Role:
decision_engine -> comparative_test -> model benchmarking

How it fits:
- Evaluates static IAM, rule-based, and adaptive models on the same dataset
- Compares performance metrics across models
- Highlights strengths and weaknesses of each approach

Why it matters:
This file provides evidence that the adaptive model offers advantages
in handling behavioral anomalies compared to traditional methods.
"""




from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

from src.decision_engine import apply_decisions
from src.validate import compute_metrics


RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)


def load_events(file_path: str = "data/raw/events.csv") -> pd.DataFrame:
    df = pd.read_csv(file_path)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df["hour"] = df["timestamp"].dt.hour
    return df


def apply_static_iam_model(df: pd.DataFrame) -> pd.DataFrame:
    """
    Static IAM-style baseline:
    Only checks coarse role/action compatibility.
    No behavioral awareness.
    """
    df = df.copy()

    decisions = []

    for _, row in df.iterrows():
        if row["action"] in ["role_change", "policy_update"] and row["role"] != "admin":
            decisions.append("block")
        elif row["target"] in ["root_account", "sensitive_dataset"] and row["role"] == "manager":
            decisions.append("escalate")
        else:
            decisions.append("allow")

    df["decision"] = decisions
    return df


def apply_rule_based_model(df: pd.DataFrame) -> pd.DataFrame:
    """
    Simple rule-based model:
    Uses fixed conditions but no learned baseline.
    """
    df = df.copy()

    decisions = []

    for _, row in df.iterrows():
        after_hours = row["hour"] < 8 or row["hour"] > 18
        fast_approval = row["approval_time"] <= 1
        high_risk_action = row["action"] in ["role_change", "policy_update"]
        sensitive_target = row["target"] in ["root_account", "sensitive_dataset", "iam_policy"]

        if (after_hours and high_risk_action and sensitive_target) or (fast_approval and sensitive_target):
            decisions.append("block")
        elif (after_hours and high_risk_action) or (sensitive_target and fast_approval):
            decisions.append("escalate")
        elif after_hours or fast_approval:
            decisions.append("step_up")
        else:
            decisions.append("allow")

    df["decision"] = decisions
    return df


def evaluate_model(df: pd.DataFrame, model_name: str) -> dict:
    metrics = compute_metrics(df)

    return {
        "Model": model_name,
        "Accuracy": metrics["Accuracy"],
        "Precision": metrics["Precision"],
        "Recall / Detection Rate": metrics["Recall / Detection Rate"],
        "F1 Score": metrics["F1 Score"],
        "False Positive Rate": metrics["False Positive Rate"],
        "True Positives": metrics["True Positives"],
        "True Negatives": metrics["True Negatives"],
        "False Positives": metrics["False Positives"],
        "False Negatives": metrics["False Negatives"],
    }


def save_comparison_table(results_df: pd.DataFrame, output_path: str = "results/comparative_model_results.csv") -> None:
    results_df.to_csv(output_path, index=False)
    print(f"Saved comparison table to {output_path}")
    print(results_df)


def plot_model_comparison(results_df: pd.DataFrame, output_path: str = "results/comparative_model_metrics.png") -> None:
    plot_df = results_df.set_index("Model")[
        ["Recall / Detection Rate", "False Positive Rate", "F1 Score"]
    ]

    fig, ax = plt.subplots(figsize=(8, 4))
    plot_df.plot(kind="bar", ax=ax)
    ax.set_title("Model Comparison: Detection, False Positive Rate, and F1 Score")
    ax.set_xlabel("Model")
    ax.set_ylabel("Metric Value")
    ax.legend()

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved comparison chart to {output_path}")


def print_report_summary(results_df: pd.DataFrame) -> None:
    print("\nREPORT-READY SUMMARY")
    best_recall = results_df.sort_values("Recall / Detection Rate", ascending=False).iloc[0]
    lowest_fp = results_df.sort_values("False Positive Rate", ascending=True).iloc[0]

    print(
        f"- Highest detection rate: {best_recall['Model']} "
        f"({best_recall['Recall / Detection Rate']:.2%})."
    )
    print(
        f"- Lowest false positive rate: {lowest_fp['Model']} "
        f"({lowest_fp['False Positive Rate']:.2%})."
    )


def main() -> None:
    df = load_events()

    static_df = apply_static_iam_model(df)
    rule_df = apply_rule_based_model(df)
    adaptive_df = apply_decisions(df.copy())

    results = [
        evaluate_model(static_df, "Static IAM"),
        evaluate_model(rule_df, "Rule-Based"),
        evaluate_model(adaptive_df, "Adaptive Behavioral"),
    ]

    results_df = pd.DataFrame(results)

    save_comparison_table(results_df)
    plot_model_comparison(results_df)
    print_report_summary(results_df)


if __name__ == "__main__":
    main()