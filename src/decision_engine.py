"""
decision_engine.py

Purpose:
This module converts computed risk scores into adaptive authorization decisions.

Pipeline Role:
data_generator -> baseline -> risk_engine -> decision_engine -> validate/tests

How it fits:
- Takes risk-scored events from the risk engine
- Applies threshold-based logic to determine authorization outcomes
- Produces final decisions such as allow, step_up, escalate, or block
- Represents the enforcement layer of the adaptive authorization system
"""

import pandas as pd
import json
from src.risk_engine import apply_risk_scoring


def load_config():
    """
    Load decision thresholds from the configuration file.

    These thresholds define how risk scores are mapped to actions:
    - allow
    - step_up
    - escalate
    - block

    Returns:
        dict: Configuration containing risk thresholds
    """
    with open("config/config.json", "r", encoding="utf-8") as f:
        return json.load(f)


def assign_decision(risk_score, thresholds):
    """
    Map a numeric risk score to an authorization decision.

    Decision hierarchy (highest to lowest severity):
    - block
    - escalate
    - step_up
    - allow

    Args:
        risk_score (float): Computed risk score for an event
        thresholds (dict): Threshold values from config

    Returns:
        str: Authorization decision
    """
    # Highest risk events are blocked immediately.
    if risk_score >= thresholds["block"]:
        return "block"

    # Moderately high risk triggers escalation for further review.
    elif risk_score >= thresholds["escalate"]:
        return "escalate"

    # Medium risk triggers additional verification (step-up authentication).
    elif risk_score >= thresholds["step_up"]:
        return "step_up"

    # Low-risk events are allowed without interruption.
    else:
        return "allow"


def apply_decisions(df):
    """
    Apply risk scoring and assign authorization decisions to the dataset.

    This function:
    - calls the risk engine to compute deviation and risk scores
    - applies decision thresholds to each event
    - adds a 'decision' column to the dataset

    Args:
        df (pd.DataFrame): Input event dataset

    Returns:
        pd.DataFrame: Dataset with risk_score and decision columns
    """
    config = load_config()
    thresholds = config["risk_thresholds"]

    # First compute risk scores using the risk engine.
    df = apply_risk_scoring(df)

    # Then map each risk score to a decision using the configured thresholds.
    df["decision"] = df["risk_score"].apply(
        lambda x: assign_decision(x, thresholds)
    )

    return df


if __name__ == "__main__":
    """
    Standalone execution for verifying decision logic.

    This allows quick inspection of:
    - sample decisions
    - distribution of decisions
    - how anomalies are classified
    """
    df = pd.read_csv("data/raw/events.csv")
    df_decided = apply_decisions(df)

    # Display sample output with key fields.
    print(df_decided[[
        "user_id", "role", "action", "target",
        "deviation_score", "risk_score", "decision", "is_anomaly"
    ]].head(10))

    # Show how many events fall into each decision category.
    print("\nDecision counts:")
    print(df_decided["decision"].value_counts())

    # Cross-tabulation to show how anomalies are distributed across decisions.
    print("\nAnomalies by decision:")
    print(pd.crosstab(df_decided["decision"], df_decided["is_anomaly"]))

    # Save results for downstream validation and reporting.
    df_decided.to_csv("results/scored_decisions.csv", index=False)
    print("\nSaved results to results/scored_decisions.csv")