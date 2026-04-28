"""
realtime_test.py

Purpose:
This module simulates real-time event processing and measures system responsiveness.

Pipeline Role:
decision_engine -> realtime_test -> latency/throughput evaluation

How it fits:
- Processes events sequentially to simulate live authorization decisions
- Measures latency and throughput under steady and burst conditions
- Generates outputs used to evaluate real-time system performance

Why it matters:
This file demonstrates that the system can operate in near real-time
and maintain stable performance under dynamic event conditions.
"""




from pathlib import Path
import time
import pandas as pd
import matplotlib.pyplot as plt

from src.risk_engine import compute_deviation, build_baseline_targets, load_config
from src.decision_engine import assign_decision
from src.validate import compute_metrics


RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)


def prepare_stream_data(
    file_path: str = "data/raw/events.csv",
    baseline_fraction: float = 0.3
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Load events, sort by timestamp, and split into:
    - historical baseline set
    - streaming set
    """
    df = pd.read_csv(file_path)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values("timestamp").reset_index(drop=True)
    df["hour"] = df["timestamp"].dt.hour

    split_idx = int(len(df) * baseline_fraction)
    baseline_df = df.iloc[:split_idx].copy()
    stream_df = df.iloc[split_idx:].copy()

    return baseline_df, stream_df


def score_event_streaming(
    row: pd.Series,
    baseline_targets: dict,
    config: dict
) -> tuple[int, float, str]:
    """
    Score a single event using a prebuilt baseline.
    """
    deviation = compute_deviation(row, baseline_targets)
    impact = config["impact_weights"].get(row["role"], 1.0)
    risk_score = deviation * impact
    decision = assign_decision(risk_score, config["risk_thresholds"])

    return deviation, risk_score, decision


def simulate_realtime_stream(
    baseline_df: pd.DataFrame,
    stream_df: pd.DataFrame,
    scenario_name: str = "steady"
) -> pd.DataFrame:
    """
    Process stream_df event-by-event using a fixed baseline built from baseline_df.
    """
    config = load_config()
    baseline_targets = build_baseline_targets(baseline_df)

    results = []

    for idx, row in stream_df.iterrows():
        start = time.perf_counter()

        deviation, risk_score, decision = score_event_streaming(
            row=row,
            baseline_targets=baseline_targets,
            config=config
        )

        latency_ms = (time.perf_counter() - start) * 1000.0

        results.append(
            {
                "event_index": idx,
                "timestamp": row["timestamp"],
                "user_id": row["user_id"],
                "role": row["role"],
                "action": row["action"],
                "target": row["target"],
                "is_anomaly": row["is_anomaly"],
                "anomaly_type": row["anomaly_type"],
                "deviation_score": deviation,
                "risk_score": risk_score,
                "decision": decision,
                "latency_ms": latency_ms,
                "scenario": scenario_name,
            }
        )

    return pd.DataFrame(results)


def create_burst_stream(stream_df: pd.DataFrame, burst_size: int = 25, burst_count: int = 3) -> pd.DataFrame:
    """
    Create a burst scenario by taking anomaly events and clustering them earlier
    in the stream order. This simulates a short window of high-risk activity.
    """
    df = stream_df.copy().reset_index(drop=True)

    anomaly_df = df[df["is_anomaly"] == 1].copy()
    normal_df = df[df["is_anomaly"] == 0].copy()

    burst_events = anomaly_df.head(burst_size * burst_count).copy()
    remaining_anomalies = anomaly_df.iloc[burst_size * burst_count:].copy()

    # Build a new stream: normal prefix, then burst block, then rest
    normal_prefix = normal_df.head(max(1, len(normal_df) // 4)).copy()
    normal_suffix = normal_df.iloc[max(1, len(normal_df) // 4):].copy()

    burst_stream = pd.concat(
        [normal_prefix, burst_events, normal_suffix, remaining_anomalies],
        ignore_index=True
    )

    burst_stream["hour"] = pd.to_datetime(burst_stream["timestamp"]).dt.hour
    return burst_stream


def summarize_realtime_results(results_df: pd.DataFrame) -> dict:
    """
    Compute both latency and detection metrics for report use.
    """
    metrics_df = results_df.copy()
    metrics = compute_metrics(metrics_df)

    avg_latency = metrics_df["latency_ms"].mean()
    p95_latency = metrics_df["latency_ms"].quantile(0.95)
    max_latency = metrics_df["latency_ms"].max()

    total_runtime_sec = metrics_df["latency_ms"].sum() / 1000.0
    throughput_eps = len(metrics_df) / total_runtime_sec if total_runtime_sec > 0 else 0

    return {
        "Total Streamed Events": len(metrics_df),
        "Average Latency (ms)": avg_latency,
        "95th Percentile Latency (ms)": p95_latency,
        "Max Latency (ms)": max_latency,
        "Throughput (events/sec)": throughput_eps,
        "Accuracy": metrics["Accuracy"],
        "Precision": metrics["Precision"],
        "Detection Rate": metrics["Recall / Detection Rate"],
        "F1 Score": metrics["F1 Score"],
        "False Positive Rate": metrics["False Positive Rate"],
        "True Positives": metrics["True Positives"],
        "True Negatives": metrics["True Negatives"],
        "False Positives": metrics["False Positives"],
        "False Negatives": metrics["False Negatives"],
    }


def save_summary_table(summary: dict, output_path: str) -> None:
    summary_df = pd.DataFrame(
        {"Metric": list(summary.keys()), "Value": list(summary.values())}
    )
    summary_df.to_csv(output_path, index=False)
    print(f"Saved summary table to {output_path}")
    print(summary_df)


def save_comparison_table(steady_summary: dict, burst_summary: dict, output_path: str) -> None:
    comparison_df = pd.DataFrame(
        [
            {"Scenario": "Steady Stream", **steady_summary},
            {"Scenario": "Burst Stream", **burst_summary},
        ]
    )
    comparison_df.to_csv(output_path, index=False)
    print(f"Saved comparison table to {output_path}")
    print(comparison_df)


def plot_latency_over_events(results_df: pd.DataFrame, output_path: str, title: str) -> None:
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(range(len(results_df)), results_df["latency_ms"])
    ax.set_title(title)
    ax.set_xlabel("Streamed Event Sequence")
    ax.set_ylabel("Latency (ms)")

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved latency-over-events chart to {output_path}")


def plot_latency_distribution(results_df: pd.DataFrame, output_path: str, title: str) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(results_df["latency_ms"], bins=20)
    ax.set_title(title)
    ax.set_xlabel("Latency (ms)")
    ax.set_ylabel("Event Count")

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved latency distribution chart to {output_path}")


def plot_scenario_comparison(
    steady_summary: dict,
    burst_summary: dict,
    output_path: str = "results/realtime_scenario_comparison.png"
) -> None:
    comparison = pd.DataFrame(
        {
            "Scenario": ["Steady Stream", "Burst Stream"],
            "Average Latency (ms)": [
                steady_summary["Average Latency (ms)"],
                burst_summary["Average Latency (ms)"],
            ],
            "Detection Rate": [
                steady_summary["Detection Rate"],
                burst_summary["Detection Rate"],
            ],
            "False Positive Rate": [
                steady_summary["False Positive Rate"],
                burst_summary["False Positive Rate"],
            ],
        }
    )

    fig, ax = plt.subplots(figsize=(7, 4))
    comparison.plot(x="Scenario", y=["Average Latency (ms)"], kind="bar", ax=ax)
    ax.set_title("Average Latency by Streaming Scenario")
    ax.set_ylabel("Latency (ms)")
    ax.set_xlabel("Scenario")

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved scenario comparison chart to {output_path}")


def print_report_summary(steady_summary: dict, burst_summary: dict) -> None:
    print("\nREPORT-READY SUMMARY")
    print(
        f"- Steady stream average latency: {steady_summary['Average Latency (ms)']:.4f} ms; "
        f"95th percentile latency: {steady_summary['95th Percentile Latency (ms)']:.4f} ms."
    )
    print(
        f"- Burst stream average latency: {burst_summary['Average Latency (ms)']:.4f} ms; "
        f"95th percentile latency: {burst_summary['95th Percentile Latency (ms)']:.4f} ms."
    )
    print(
        f"- Steady detection rate: {steady_summary['Detection Rate']:.2%}; "
        f"steady false positive rate: {steady_summary['False Positive Rate']:.2%}."
    )
    print(
        f"- Burst detection rate: {burst_summary['Detection Rate']:.2%}; "
        f"burst false positive rate: {burst_summary['False Positive Rate']:.2%}."
    )


def main() -> None:
    baseline_df, stream_df = prepare_stream_data(
        file_path="data/raw/events.csv",
        baseline_fraction=0.30
    )

    print(f"Baseline events: {len(baseline_df)}")
    print(f"Streamed events: {len(stream_df)}")

    # Steady stream
    steady_results = simulate_realtime_stream(
        baseline_df=baseline_df,
        stream_df=stream_df,
        scenario_name="steady"
    )
    steady_results.to_csv("results/realtime_steady_results.csv", index=False)

    steady_summary = summarize_realtime_results(steady_results)
    save_summary_table(steady_summary, "results/realtime_steady_summary.csv")

    plot_latency_over_events(
        steady_results,
        "results/realtime_steady_latency_over_events.png",
        "Steady Stream Latency Over Event Sequence"
    )
    plot_latency_distribution(
        steady_results,
        "results/realtime_steady_latency_distribution.png",
        "Steady Stream Latency Distribution"
    )

    # Burst stream
    burst_stream_df = create_burst_stream(stream_df, burst_size=25, burst_count=3)
    burst_results = simulate_realtime_stream(
        baseline_df=baseline_df,
        stream_df=burst_stream_df,
        scenario_name="burst"
    )
    burst_results.to_csv("results/realtime_burst_results.csv", index=False)

    burst_summary = summarize_realtime_results(burst_results)
    save_summary_table(burst_summary, "results/realtime_burst_summary.csv")

    plot_latency_over_events(
        burst_results,
        "results/realtime_burst_latency_over_events.png",
        "Burst Stream Latency Over Event Sequence"
    )
    plot_latency_distribution(
        burst_results,
        "results/realtime_burst_latency_distribution.png",
        "Burst Stream Latency Distribution"
    )

    # Comparison outputs
    save_comparison_table(
        steady_summary,
        burst_summary,
        "results/realtime_scenario_comparison.csv"
    )
    plot_scenario_comparison(steady_summary, burst_summary)
    print_report_summary(steady_summary, burst_summary)


if __name__ == "__main__":
    main()