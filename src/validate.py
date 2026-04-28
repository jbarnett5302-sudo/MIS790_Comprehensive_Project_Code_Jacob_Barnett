"""
validate.py

Purpose:
This module evaluates the performance of the adaptive authorization system.

Pipeline Role:
decision_engine -> validate -> results

How it fits:
- Calculates classification metrics such as accuracy, precision, recall, and F1 score
- Generates key validation artifacts including confusion matrix, risk score distribution,
  and threshold sensitivity analysis

Why it matters:
This file provides the primary evidence that the system functions correctly
and aligns with the Validation & Testing section of the report.
"""



from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

from src.decision_engine import apply_decisions


RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)


def compute_metrics(df: pd.DataFrame) -> dict:
    """
    Compute core validation metrics.
    A detection is counted when the decision is not 'allow'.
    """
    df = df.copy()
    df["detected"] = df["decision"].apply(
        lambda x: 1 if x in ["step_up", "escalate", "block"] else 0
    )

    tp = len(df[(df["is_anomaly"] == 1) & (df["detected"] == 1)])
    tn = len(df[(df["is_anomaly"] == 0) & (df["detected"] == 0)])
    fp = len(df[(df["is_anomaly"] == 0) & (df["detected"] == 1)])
    fn = len(df[(df["is_anomaly"] == 1) & (df["detected"] == 0)])

    accuracy = (tp + tn) / len(df) if len(df) else 0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0
    false_positive_rate = fp / (fp + tn) if (fp + tn) > 0 else 0
    true_negative_rate = tn / (tn + fp) if (tn + fp) > 0 else 0

    return {
        "True Positives": tp,
        "True Negatives": tn,
        "False Positives": fp,
        "False Negatives": fn,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall / Detection Rate": recall,
        "F1 Score": f1,
        "False Positive Rate": false_positive_rate,
        "True Negative Rate": true_negative_rate,
    }


def save_metrics_table(metrics: dict, output_csv: str = "results/validation_metrics.csv") -> None:
    metrics_df = pd.DataFrame(
        {"Metric": list(metrics.keys()), "Value": list(metrics.values())}
    )
    metrics_df.to_csv(output_csv, index=False)
    print(f"Saved metrics table to {output_csv}")
    print(metrics_df)


def plot_confusion_matrix(metrics: dict, output_path: str = "results/confusion_matrix.png") -> None:
    """
    Simple confusion matrix using matplotlib only.
    """
    tp = metrics["True Positives"]
    tn = metrics["True Negatives"]
    fp = metrics["False Positives"]
    fn = metrics["False Negatives"]

    matrix = [[tn, fp], [fn, tp]]

    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(matrix)

    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Predicted Normal", "Predicted Anomaly"])
    ax.set_yticklabels(["Actual Normal", "Actual Anomaly"])
    ax.set_title("Confusion Matrix")

    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(matrix[i][j]), ha="center", va="center")

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved confusion matrix to {output_path}")


def plot_risk_score_distribution(df: pd.DataFrame, output_path: str = "results/risk_score_distribution.png") -> None:
    fig, ax = plt.subplots(figsize=(7, 4))

    normal_scores = df[df["is_anomaly"] == 0]["risk_score"]
    anomaly_scores = df[df["is_anomaly"] == 1]["risk_score"]

    ax.hist(normal_scores, bins=15, alpha=0.7, label="Normal")
    ax.hist(anomaly_scores, bins=15, alpha=0.7, label="Anomaly")
    ax.set_title("Risk Score Distribution")
    ax.set_xlabel("Risk Score")
    ax.set_ylabel("Event Count")
    ax.legend()

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved risk score distribution to {output_path}")


def plot_decision_distribution(df: pd.DataFrame, output_path: str = "results/decision_distribution.png") -> None:
    decision_counts = df["decision"].value_counts().reindex(
        ["allow", "step_up", "escalate", "block"], fill_value=0
    )

    fig, ax = plt.subplots(figsize=(6, 4))
    decision_counts.plot(kind="bar", ax=ax)
    ax.set_title("Decision Distribution")
    ax.set_xlabel("Decision")
    ax.set_ylabel("Count")

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved decision distribution to {output_path}")


def plot_decision_by_class(df: pd.DataFrame, output_path: str = "results/decision_by_class.png") -> None:
    ctab = pd.crosstab(df["decision"], df["is_anomaly"]).reindex(
        ["allow", "step_up", "escalate", "block"], fill_value=0
    )

    ctab.columns = ["Normal", "Anomaly"]

    fig, ax = plt.subplots(figsize=(7, 4))
    ctab.plot(kind="bar", stacked=True, ax=ax)
    ax.set_title("Decision Outcomes by Class")
    ax.set_xlabel("Decision")
    ax.set_ylabel("Count")

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved decision by class chart to {output_path}")


def plot_threshold_sensitivity(df: pd.DataFrame, output_path: str = "results/threshold_sensitivity.png") -> None:
    """
    Evaluate detection and false positive rate across possible thresholds
    using risk_score directly.
    """
    thresholds = sorted(df["risk_score"].unique())
    rows = []

    for threshold in thresholds:
        predicted = (df["risk_score"] >= threshold).astype(int)

        tp = len(df[(df["is_anomaly"] == 1) & (predicted == 1)])
        tn = len(df[(df["is_anomaly"] == 0) & (predicted == 0)])
        fp = len(df[(df["is_anomaly"] == 0) & (predicted == 1)])
        fn = len(df[(df["is_anomaly"] == 1) & (predicted == 0)])

        detection_rate = tp / (tp + fn) if (tp + fn) > 0 else 0
        false_positive_rate = fp / (fp + tn) if (fp + tn) > 0 else 0

        rows.append(
            {
                "threshold": threshold,
                "detection_rate": detection_rate,
                "false_positive_rate": false_positive_rate,
            }
        )

    threshold_df = pd.DataFrame(rows)
    threshold_df.to_csv("results/threshold_sensitivity.csv", index=False)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(threshold_df["threshold"], threshold_df["detection_rate"], label="Detection Rate")
    ax.plot(threshold_df["threshold"], threshold_df["false_positive_rate"], label="False Positive Rate")
    ax.set_title("Threshold Sensitivity Analysis")
    ax.set_xlabel("Risk Score Threshold")
    ax.set_ylabel("Rate")
    ax.legend()

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved threshold sensitivity chart to {output_path}")


def main() -> None:
    df = pd.read_csv("data/raw/events.csv")
    df = apply_decisions(df)

    # Save full validation output
    df.to_csv("results/validated_events.csv", index=False)
    print("Saved scored event output to results/validated_events.csv")

    metrics = compute_metrics(df)
    save_metrics_table(metrics)

    print("\nVALIDATION METRICS")
    for key, value in metrics.items():
        if isinstance(value, float):
            print(f"{key}: {value:.2%}" if "Rate" in key or key in ["Accuracy", "Precision", "F1 Score"] else f"{key}: {value:.4f}")
        else:
            print(f"{key}: {value}")

    plot_confusion_matrix(metrics)
    plot_risk_score_distribution(df)
    plot_decision_distribution(df)
    plot_decision_by_class(df)
    plot_threshold_sensitivity(df)


if __name__ == "__main__":
    main()