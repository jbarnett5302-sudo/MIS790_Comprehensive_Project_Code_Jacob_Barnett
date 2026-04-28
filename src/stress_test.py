"""
stress_test.py

Purpose:
This module evaluates system scalability and performance under increasing event volume.

Pipeline Role:
decision_engine -> stress_test -> performance evaluation

How it fits:
- Measures runtime and classification performance
- Produces outputs demonstrating how the system scales with load

Why it matters:
This file provides evidence that the system can handle larger workloads
without degradation in detection performance.
"""



from pathlib import Path
import time
import pandas as pd
import matplotlib.pyplot as plt

from src.data_generator import generate_dataset
from src.decision_engine import apply_decisions
from src.validate import compute_metrics


RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)


def run_volume_test(test_configs: list[dict]) -> pd.DataFrame:
    """
    Run the full pipeline across multiple dataset sizes and collect
    performance and runtime metrics.
    """
    rows = []

    for config in test_configs:
        normal_count = config["normal_count"]
        anomaly_count = config["anomaly_count"]

        print(f"Running test: normal={normal_count}, anomaly={anomaly_count}")

        total_events = normal_count + anomaly_count
        anomaly_rate = anomaly_count / total_events if total_events > 0 else 0

        df = generate_dataset(total_events=total_events, anomaly_rate=anomaly_rate)

        start = time.perf_counter()
        df_decided = apply_decisions(df)
        elapsed = time.perf_counter() - start

        metrics = compute_metrics(df_decided)

        # Save one larger decision distribution chart for report use
        if len(df_decided) >= 2000:
            plot_decision_distribution_at_scale(
                df_decided,
                f"{len(df_decided)} events",
                RESULTS_DIR / "decision_large.png"
            )

        rows.append(
            {
                "total_events": len(df_decided),
                "normal_events": normal_count,
                "anomaly_events": anomaly_count,
                "runtime_seconds": elapsed,
                "accuracy": metrics["Accuracy"],
                "precision": metrics["Precision"],
                "recall": metrics["Recall / Detection Rate"],
                "f1_score": metrics["F1 Score"],
                "false_positive_rate": metrics["False Positive Rate"],
                "true_negative_rate": metrics["True Negative Rate"],
                "true_positives": metrics["True Positives"],
                "true_negatives": metrics["True Negatives"],
                "false_positives": metrics["False Positives"],
                "false_negatives": metrics["False Negatives"],
            }
        )

    return pd.DataFrame(rows)


def save_report_table(
    results_df: pd.DataFrame,
    output_path: str = "results/stress_test_report_table.csv"
) -> None:
    """
    Save a simplified, report-ready stress test table.
    """
    report_df = results_df[
        ["total_events", "runtime_seconds", "recall", "false_positive_rate", "f1_score"]
    ].copy()

    report_df.rename(
        columns={
            "total_events": "Total Events",
            "runtime_seconds": "Runtime (s)",
            "recall": "Detection Rate",
            "false_positive_rate": "False Positive Rate",
            "f1_score": "F1 Score",
        },
        inplace=True,
    )

    report_df.to_csv(output_path, index=False)
    print(f"Saved report-ready table to {output_path}")
    print(report_df)


def generate_summary_text(results_df: pd.DataFrame) -> None:
    """
    Print short summary text that can be adapted for the report.
    """
    max_runtime = results_df["runtime_seconds"].max()
    min_runtime = results_df["runtime_seconds"].min()

    avg_detection = results_df["recall"].mean()
    avg_fp = results_df["false_positive_rate"].mean()

    print("\nSUMMARY FOR REPORT:")
    print(f"- Runtime increased from {min_runtime:.3f}s to {max_runtime:.3f}s as volume scaled.")
    print(f"- Detection rate remained stable at approximately {avg_detection:.2%}.")
    print(f"- False positive rate remained around {avg_fp:.2%} across test conditions.")


def plot_runtime_scaling(
    results_df: pd.DataFrame,
    output_path: str = "results/runtime_scaling.png"
) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(results_df["total_events"], results_df["runtime_seconds"], marker="o")
    ax.set_title("System Runtime Scaling with Event Volume")
    ax.set_xlabel("Total Events")
    ax.set_ylabel("Runtime (seconds)")

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved runtime scaling chart to {output_path}")


def plot_metric_scaling(
    results_df: pd.DataFrame,
    output_path: str = "results/metric_scaling.png"
) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(results_df["total_events"], results_df["recall"], marker="o", label="Detection Rate")
    ax.plot(
        results_df["total_events"],
        results_df["false_positive_rate"],
        marker="o",
        label="False Positive Rate"
    )
    ax.plot(results_df["total_events"], results_df["f1_score"], marker="o", label="F1 Score")
    ax.set_title("Detection and False Positive Rates Across Event Volumes")
    ax.set_xlabel("Total Events")
    ax.set_ylabel("Metric Value")
    ax.legend()

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved metric scaling chart to {output_path}")


def plot_decision_distribution_at_scale(
    df: pd.DataFrame,
    label: str,
    output_path: Path
) -> None:
    counts = df["decision"].value_counts().reindex(
        ["allow", "step_up", "escalate", "block"],
        fill_value=0
    )

    fig, ax = plt.subplots(figsize=(6, 4))
    counts.plot(kind="bar", ax=ax)
    ax.set_title(f"Decision Distribution ({label})")
    ax.set_xlabel("Decision")
    ax.set_ylabel("Count")

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved decision distribution chart to {output_path}")


def main() -> None:
    test_configs = [
        {"normal_count": 200, "anomaly_count": 30},
        {"normal_count": 450, "anomaly_count": 50},
        {"normal_count": 900, "anomaly_count": 100},
        {"normal_count": 2250, "anomaly_count": 250},
        {"normal_count": 4500, "anomaly_count": 500},
        {"normal_count": 9000, "anomaly_count": 1000},
        {"normal_count": 22500, "anomaly_count": 2500},
    ]

    results_df = run_volume_test(test_configs)

    raw_output = RESULTS_DIR / "stress_test_results.csv"
    results_df.to_csv(raw_output, index=False)
    print(f"\nSaved raw stress test results to {raw_output}")

    print("\nSTRESS TEST RESULTS")
    print(results_df)

    save_report_table(results_df)
    generate_summary_text(results_df)

    plot_runtime_scaling(results_df)
    plot_metric_scaling(results_df)


if __name__ == "__main__":
    main()