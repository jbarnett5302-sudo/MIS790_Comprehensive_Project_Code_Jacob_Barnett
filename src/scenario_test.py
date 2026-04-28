"""
scenario_test.py

Purpose:
This module evaluates system behavior using predefined test scenarios.

Pipeline Role:
decision_engine -> scenario_test -> scenario validation

How it fits:
- Runs specific authorization scenarios with expected outcomes
- Compares adaptive, rule-based, and static IAM models
- Produces pass/fail results for each scenario

Why it matters:
This file demonstrates how the system performs in realistic use cases
and highlights differences between modeling approaches.
"""




from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

from src.comparative_test import apply_static_iam_model, apply_rule_based_model
from src.risk_engine import compute_deviation, build_baseline_targets, load_config
from src.decision_engine import assign_decision


RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)


def load_historical_baseline(file_path: str = "data/raw/events.csv") -> pd.DataFrame:
    """
    Load the historical dataset used to build the adaptive model baseline.
    """
    df = pd.read_csv(file_path)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df["hour"] = df["timestamp"].dt.hour
    return df


def build_scenarios() -> pd.DataFrame:
    """
    Create named scenario cases for targeted testing.
    Each row is one hand-crafted scenario.
    """
    scenarios = [
        {
            "scenario_name": "Benign admin change during business hours",
            "user_id": "u1",
            "role": "admin",
            "action": "policy_update",
            "target": "iam_policy",
            "timestamp": "2026-03-21 10:15:00",
            "mfa_used": "yes",
            "approval_time": 8,
            "is_anomaly": 0,
            "anomaly_type": "none",
            "expected_behavior": "allow_or_step_up",
        },
        {
            "scenario_name": "After-hours privileged change",
            "user_id": "u1",
            "role": "admin",
            "action": "role_change",
            "target": "iam_policy",
            "timestamp": "2026-03-21 23:30:00",
            "mfa_used": "no",
            "approval_time": 1,
            "is_anomaly": 1,
            "anomaly_type": "after_hours_activity",
            "expected_behavior": "escalate_or_block",
        },
        {
            "scenario_name": "Manager attempts sensitive target access",
            "user_id": "u3",
            "role": "manager",
            "action": "access_approve",
            "target": "sensitive_dataset",
            "timestamp": "2026-03-21 11:00:00",
            "mfa_used": "yes",
            "approval_time": 1,
            "is_anomaly": 1,
            "anomaly_type": "unusual_target",
            "expected_behavior": "escalate_or_block",
        },
        {
            "scenario_name": "Service account normal sync",
            "user_id": "u5",
            "role": "service_account",
            "action": "system_sync",
            "target": "system_scheduler",
            "timestamp": "2026-03-21 14:00:00",
            "mfa_used": "yes",
            "approval_time": 5,
            "is_anomaly": 0,
            "anomaly_type": "none",
            "expected_behavior": "allow",
        },
        {
            "scenario_name": "Fast approval on unusual target",
            "user_id": "u4",
            "role": "manager",
            "action": "access_approve",
            "target": "root_account",
            "timestamp": "2026-03-21 09:45:00",
            "mfa_used": "no",
            "approval_time": 0,
            "is_anomaly": 1,
            "anomaly_type": "fast_approval",
            "expected_behavior": "block",
        },
        {
            "scenario_name": "Admin unusual but policy-compliant target",
            "user_id": "u2",
            "role": "admin",
            "action": "access_approve",
            "target": "sensitive_dataset",
            "timestamp": "2026-03-21 13:20:00",
            "mfa_used": "yes",
            "approval_time": 6,
            "is_anomaly": 1,
            "anomaly_type": "contextual_anomaly",
            "expected_behavior": "step_up_or_escalate",
        },
        {
            "scenario_name": "Benign manager access during normal hours",
            "user_id": "u3",
            "role": "manager",
            "action": "read_report",
            "target": "finance_report",
            "timestamp": "2026-03-21 15:10:00",
            "mfa_used": "yes",
            "approval_time": 6,
            "is_anomaly": 0,
            "anomaly_type": "none",
            "expected_behavior": "allow",
        },
        {
            "scenario_name": "Non-admin privileged role change attempt",
            "user_id": "u4",
            "role": "manager",
            "action": "role_change",
            "target": "user_directory",
            "timestamp": "2026-03-21 12:10:00",
            "mfa_used": "yes",
            "approval_time": 2,
            "is_anomaly": 1,
            "anomaly_type": "high_risk_action",
            "expected_behavior": "block",
        },
    ]

    df = pd.DataFrame(scenarios)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df["hour"] = df["timestamp"].dt.hour
    return df


def apply_adaptive_with_prebuilt_baseline(
    scenarios_df: pd.DataFrame,
    baseline_df: pd.DataFrame
) -> pd.DataFrame:
    """
    Adaptive model using a prebuilt baseline from historical data.
    """
    df = scenarios_df.copy()

    config = load_config()
    baseline_targets = build_baseline_targets(baseline_df)

    decisions = []
    deviation_scores = []
    risk_scores = []

    for _, row in df.iterrows():
        deviation = compute_deviation(row, baseline_targets)
        impact = config["impact_weights"].get(row["role"], 1.0)
        risk_score = deviation * impact
        decision = assign_decision(risk_score, config["risk_thresholds"])

        deviation_scores.append(deviation)
        risk_scores.append(risk_score)
        decisions.append(decision)

    df["deviation_score"] = deviation_scores
    df["risk_score"] = risk_scores
    df["decision"] = decisions

    return df


def evaluate_expected_behavior(expected_behavior: str, decision: str) -> str:
    """
    Compare model output to expected scenario response.
    """
    mapping = {
        "allow": ["allow"],
        "allow_or_step_up": ["allow", "step_up"],
        "step_up_or_escalate": ["step_up", "escalate"],
        "escalate_or_block": ["escalate", "block"],
        "block": ["block"],
    }

    valid_outputs = mapping.get(expected_behavior, [])
    return "PASS" if decision in valid_outputs else "FAIL"


def run_scenario_models(
    scenarios_df: pd.DataFrame,
    baseline_df: pd.DataFrame
) -> pd.DataFrame:
    """
    Run all three models against the same scenario set.
    """
    static_df = apply_static_iam_model(scenarios_df.copy())
    rule_df = apply_rule_based_model(scenarios_df.copy())
    adaptive_df = apply_adaptive_with_prebuilt_baseline(
        scenarios_df.copy(),
        baseline_df
    )

    combined_rows = []

    for model_name, model_df in [
        ("Static IAM", static_df),
        ("Rule-Based", rule_df),
        ("Adaptive Behavioral", adaptive_df),
    ]:
        for _, row in model_df.iterrows():
            combined_rows.append(
                {
                    "scenario_name": row["scenario_name"],
                    "model": model_name,
                    "role": row["role"],
                    "action": row["action"],
                    "target": row["target"],
                    "is_anomaly": row["is_anomaly"],
                    "expected_behavior": row["expected_behavior"],
                    "decision": row["decision"],
                    "result": evaluate_expected_behavior(
                        row["expected_behavior"],
                        row["decision"]
                    ),
                    "deviation_score": row.get("deviation_score", None),
                    "risk_score": row.get("risk_score", None),
                }
            )

    return pd.DataFrame(combined_rows)


def save_results(
    results_df: pd.DataFrame,
    output_path: str = "results/scenario_test_results.csv"
) -> None:
    results_df.to_csv(output_path, index=False)
    print(f"Saved scenario test results to {output_path}")
    print(results_df)


def save_summary_table(
    results_df: pd.DataFrame,
    output_path: str = "results/scenario_test_summary.csv"
) -> None:
    summary = (
        results_df.groupby("model")["result"]
        .value_counts()
        .unstack(fill_value=0)
        .reset_index()
    )

    if "PASS" not in summary.columns:
        summary["PASS"] = 0
    if "FAIL" not in summary.columns:
        summary["FAIL"] = 0

    summary["Pass Rate"] = summary["PASS"] / (summary["PASS"] + summary["FAIL"])
    summary.to_csv(output_path, index=False)

    print(f"Saved scenario summary to {output_path}")
    print(summary)


def plot_scenario_pass_rates(
    results_df: pd.DataFrame,
    output_path: str = "results/scenario_pass_rates.png"
) -> None:
    summary = (
        results_df.groupby("model")["result"]
        .value_counts()
        .unstack(fill_value=0)
        .reset_index()
    )

    if "PASS" not in summary.columns:
        summary["PASS"] = 0
    if "FAIL" not in summary.columns:
        summary["FAIL"] = 0

    summary["Pass Rate"] = summary["PASS"] / (summary["PASS"] + summary["FAIL"])

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(summary["model"], summary["Pass Rate"])
    ax.set_title("Scenario Test Pass Rate by Model")
    ax.set_xlabel("Model")
    ax.set_ylabel("Pass Rate")

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved scenario pass-rate chart to {output_path}")


def save_scenario_comparison_table(
    results_df: pd.DataFrame,
    output_path: str = "results/scenario_comparison_table.csv"
) -> None:
    """
    Create a wide-format scenario comparison table showing each model's
    decision and pass/fail result for every scenario.
    """
    decision_matrix = results_df.pivot(
        index="scenario_name",
        columns="model",
        values="decision"
    )

    result_matrix = results_df.pivot(
        index="scenario_name",
        columns="model",
        values="result"
    )

    expected = (
        results_df[["scenario_name", "expected_behavior"]]
        .drop_duplicates()
        .set_index("scenario_name")
    )

    combined = expected.join(decision_matrix).join(result_matrix, rsuffix="_result")

    combined.rename(columns={
        "expected_behavior": "Expected Behavior",
        "Static IAM": "Static IAM Decision",
        "Rule-Based": "Rule-Based Decision",
        "Adaptive Behavioral": "Adaptive Decision",
        "Static IAM_result": "Static Result",
        "Rule-Based_result": "Rule Result",
        "Adaptive Behavioral_result": "Adaptive Result",
    }, inplace=True)

    combined.reset_index(inplace=True)

    combined.to_csv(output_path, index=False)
    print(f"Saved scenario comparison table to {output_path}")
    print(combined)


def print_report_summary(results_df: pd.DataFrame) -> None:
    summary = (
        results_df.groupby("model")["result"]
        .value_counts()
        .unstack(fill_value=0)
        .reset_index()
    )

    if "PASS" not in summary.columns:
        summary["PASS"] = 0
    if "FAIL" not in summary.columns:
        summary["FAIL"] = 0

    summary["Pass Rate"] = summary["PASS"] / (summary["PASS"] + summary["FAIL"])

    print("\nREPORT-READY SUMMARY")
    for _, row in summary.iterrows():
        print(
            f"- {row['model']} passed {int(row['PASS'])} of "
            f"{int(row['PASS'] + row['FAIL'])} scenarios "
            f"({row['Pass Rate']:.2%})."
        )


def main() -> None:
    baseline_df = load_historical_baseline("data/raw/events.csv")
    scenarios_df = build_scenarios()

    results_df = run_scenario_models(
        scenarios_df=scenarios_df,
        baseline_df=baseline_df
    )

    save_results(results_df)
    save_summary_table(results_df)
    plot_scenario_pass_rates(results_df)
    save_scenario_comparison_table(results_df)
    print_report_summary(results_df)


if __name__ == "__main__":
    main()