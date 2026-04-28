"""
main.py

Purpose:
This script serves as the main entry point for the project and runs the full
adaptive authorization workflow from dataset generation through validation.

Pipeline:
data_generator -> baseline -> risk_engine -> decision_engine -> validation/tests

How it fits:
- Generates the synthetic IAM-style dataset
- Runs the core adaptive authorization pipeline
- Executes the major validation and testing modules
- Produces the outputs used in the final report

Why it matters:
This gives one command to run in order to verify that the system
is functional, validated, and reproducible.
"""

from pathlib import Path
import pandas as pd

from src.data_generator import generate_dataset, save_dataset
from src.baseline import load_events, build_user_baseline, build_common_targets
from src.risk_engine import apply_risk_scoring
from src.decision_engine import apply_decisions

from src.validate import main as validate_main
from src.stress_test import main as stress_test_main
from src.realtime_test import main as realtime_test_main
from src.scenario_test import main as scenario_test_main
from src.comparative_test import main as comparative_test_main
from src.ablation_test import main as ablation_test_main
from src.role_test import main as role_test_main
from src.report_analysis import main as report_analysis_main

RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)


def run_core_pipeline() -> pd.DataFrame:
    """
    Run the core system pipeline:
    1. Generate dataset
    2. Build baseline summaries
    3. Apply risk scoring
    4. Apply adaptive authorization decisions

    Returns:
        pd.DataFrame: Fully processed dataset with decisions
    """
    print("STEP 1: Generating dataset...")
    dataset = generate_dataset(total_events=1000, anomaly_rate=0.05)
    save_dataset(dataset)

    print("\nSTEP 2: Building baseline summaries...")
    df_events = load_events("data/raw/events.csv")
    user_baseline = build_user_baseline(df_events)
    common_targets = build_common_targets(df_events)

    user_baseline.to_csv(RESULTS_DIR / "user_baseline.csv", index=False)
    common_targets.to_csv(RESULTS_DIR / "common_targets.csv", index=False)

    print("Saved baseline outputs:")
    print("- results/user_baseline.csv")
    print("- results/common_targets.csv")

    print("\nSTEP 3: Applying risk scoring...")
    df_scored = apply_risk_scoring(df_events)
    df_scored.to_csv(RESULTS_DIR / "risk_scored_events.csv", index=False)
    print("Saved: results/risk_scored_events.csv")

    print("\nSTEP 4: Applying decision engine...")
    df_decided = apply_decisions(df_events)
    df_decided.to_csv(RESULTS_DIR / "main_pipeline_output.csv", index=False)
    print("Saved: results/main_pipeline_output.csv")

    return df_decided


def print_pipeline_summary(df: pd.DataFrame) -> None:
    """
    Print a short summary of the processed dataset to quickly
    confirm that the system ran successfully.
    """
    print("\nPIPELINE SUMMARY")
    print(f"Total Events: {len(df)}")

    print("\nAnomaly Counts:")
    print(df["is_anomaly"].value_counts())

    print("\nDecision Distribution:")
    print(df["decision"].value_counts())

    print("\nAverage Risk Score:")
    print(round(df["risk_score"].mean(), 4))

    print("\nSample Output:")
    print(df[[
        "user_id", "role", "action", "target",
        "deviation_score", "risk_score", "decision", "is_anomaly"
    ]].head(10))


def run_validation_suite() -> None:
    """
    Run all major validation and testing modules used in the project.
    """
    print("\nSTEP 5: Running core validation...")
    validate_main()

    print("\nSTEP 6: Running stress testing...")
    stress_test_main()

    print("\nSTEP 7: Running real-time simulation...")
    realtime_test_main()

    print("\nSTEP 8: Running scenario-based testing...")
    scenario_test_main()

    print("\nSTEP 9: Running comparative testing...")
    comparative_test_main()

    print("\nSTEP 10: Running ablation testing...")
    ablation_test_main()

    print("\nSTEP 11: Running role-based testing...")
    role_test_main()

    print("\nSTEP 12: Running additional report analysis...")
    report_analysis_main()


def main() -> None:
    """
    Run the full project workflow end-to-end.
    """
    print("Running full adaptive authorization project workflow...\n")

    df_processed = run_core_pipeline()
    print_pipeline_summary(df_processed)
    run_validation_suite()

    print("\nWORKFLOW COMPLETE")
    print("All major outputs have been generated in the results/ directory.")


if __name__ == "__main__":
    main()