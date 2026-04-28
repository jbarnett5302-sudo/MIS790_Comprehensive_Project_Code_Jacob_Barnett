"""
ablation_test.py

Purpose:
This module evaluates the contribution of individual model features.

Pipeline Role:
decision_engine -> ablation_test -> feature analysis

How it fits:
- Removes individual features (e.g., after-hours, high-risk actions)
- Recalculates performance metrics
- Identifies which features have the greatest impact on detection and false positives

Why it matters:
This file demonstrates feature importance and supports tuning decisions
based on measurable performance tradeoffs.
"""



from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

from src.risk_engine import build_baseline_targets, load_config
from src.decision_engine import assign_decision
from src.validate import compute_metrics


RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)


def load_events(file_path: str = "data/raw/events.csv") -> pd.DataFrame:
    df = pd.read_csv(file_path)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df["hour"] = df["timestamp"].dt.hour
    return df


def compute_deviation_ablation(
    row: pd.Series,
    baseline_targets: dict,
    use_after_hours: bool = True,
    use_unusual_target: bool = True,
    use_fast_approval: bool = True,
    use_high_risk_action: bool = True,
) -> int:
    score = 0

    if use_after_hours:
        if row["hour"] < 8 or row["hour"] > 18:
            score += 1

    if use_unusual_target:
        user_targets = baseline_targets.get(row["user_id"], [])
        if row["target"] not in user_targets:
            score += 2

    if use_fast_approval:
        if row["approval_time"] <= 1:
            score += 1

    if use_high_risk_action:
        if row["action"] in ["role_change", "policy_update"]:
            score += 2

    return score


def apply_ablation_model(
    df: pd.DataFrame,
    model_name: str,
    use_after_hours: bool = True,
    use_unusual_target: bool = True,
    use_fast_approval: bool = True,
    use_high_risk_action: bool = True,
    use_impact_weighting: bool = True,
) -> pd.DataFrame:
    df = df.copy()
    config = load_config()
    baseline_targets = build_baseline_targets(df)

    deviation_scores = []
    risk_scores = []
    decisions = []

    for _, row in df.iterrows():
        deviation = compute_deviation_ablation(
            row=row,
            baseline_targets=baseline_targets,
            use_after_hours=use_after_hours,
            use_unusual_target=use_unusual_target,
            use_fast_approval=use_fast_approval,
            use_high_risk_action=use_high_risk_action,
        )

        if use_impact_weighting:
            impact = config["impact_weights"].get(row["role"], 1.0)
        else:
            impact = 1.0

        risk_score = deviation * impact
        decision = assign_decision(risk_score, config["risk_thresholds"])

        deviation_scores.append(deviation)
        risk_scores.append(risk_score)
        decisions.append(decision)

    df["deviation_score"] = deviation_scores
    df["risk_score"] = risk_scores
    df["decision"] = decisions
    df["model"] = model_name

    return df


def evaluate_ablation(df: pd.DataFrame, model_name: str) -> dict:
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


def save_results_table(results_df: pd.DataFrame, output_path: str = "results/ablation_results.csv") -> None:
    results_df.to_csv(output_path, index=False)
    print(f"Saved ablation results to {output_path}")
    print(results_df)


def plot_ablation_comparison(
    results_df: pd.DataFrame,
    output_path: str = "results/ablation_metrics.png"
) -> None:
    plot_df = results_df.set_index("Model")[
        ["Recall / Detection Rate", "False Positive Rate", "F1 Score"]
    ]

    fig, ax = plt.subplots(figsize=(10, 5))
    plot_df.plot(kind="bar", ax=ax)
    ax.set_title("Ablation Testing: Metric Comparison")
    ax.set_xlabel("Model Variant")
    ax.set_ylabel("Metric Value")
    ax.legend()

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved ablation chart to {output_path}")


def print_report_summary(results_df: pd.DataFrame) -> None:
    full_model = results_df[results_df["Model"] == "Full Model"].iloc[0]

    print("\nREPORT-READY SUMMARY")
    for _, row in results_df.iterrows():
        if row["Model"] == "Full Model":
            continue

        recall_delta = row["Recall / Detection Rate"] - full_model["Recall / Detection Rate"]
        fp_delta = row["False Positive Rate"] - full_model["False Positive Rate"]
        f1_delta = row["F1 Score"] - full_model["F1 Score"]

        print(
            f"- Removing {row['Model']} changed detection by {recall_delta:+.2%}, "
            f"false positive rate by {fp_delta:+.2%}, and F1 score by {f1_delta:+.2%} "
            f"relative to the full model."
        )


def main() -> None:
    df = load_events()

    model_variants = [
        (
            "Full Model",
            dict(
                use_after_hours=True,
                use_unusual_target=True,
                use_fast_approval=True,
                use_high_risk_action=True,
                use_impact_weighting=True,
            ),
        ),
        (
            "No After-Hours",
            dict(
                use_after_hours=False,
                use_unusual_target=True,
                use_fast_approval=True,
                use_high_risk_action=True,
                use_impact_weighting=True,
            ),
        ),
        (
            "No Unusual Target",
            dict(
                use_after_hours=True,
                use_unusual_target=False,
                use_fast_approval=True,
                use_high_risk_action=True,
                use_impact_weighting=True,
            ),
        ),
        (
            "No Fast Approval",
            dict(
                use_after_hours=True,
                use_unusual_target=True,
                use_fast_approval=False,
                use_high_risk_action=True,
                use_impact_weighting=True,
            ),
        ),
        (
            "No High-Risk Action",
            dict(
                use_after_hours=True,
                use_unusual_target=True,
                use_fast_approval=True,
                use_high_risk_action=False,
                use_impact_weighting=True,
            ),
        ),
        (
            "No Impact Weighting",
            dict(
                use_after_hours=True,
                use_unusual_target=True,
                use_fast_approval=True,
                use_high_risk_action=True,
                use_impact_weighting=False,
            ),
        ),
    ]

    results = []

    for model_name, kwargs in model_variants:
        model_df = apply_ablation_model(df, model_name=model_name, **kwargs)
        results.append(evaluate_ablation(model_df, model_name))

    results_df = pd.DataFrame(results)

    save_results_table(results_df)
    plot_ablation_comparison(results_df)
    print_report_summary(results_df)


if __name__ == "__main__":
    main()