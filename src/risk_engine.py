"""
risk_engine.py

Purpose:
This module calculates behavioral deviation scores and final risk scores for IAM-style
authorization events.

Pipeline Role:
data_generator -> baseline -> risk_engine -> decision_engine -> validate/tests

How it fits:
- Reads event data and configuration settings
- Builds a simple behavioral baseline of common targets by user
- Scores each event based on deviation from expected behavior
- Applies role-based impact weighting to produce the final risk score
- Passes scored events to the decision engine for adaptive authorization outcomes
"""

import pandas as pd
import json


def load_config():
    """
    Load scoring configuration from the config file.

    This includes impact weights by role, which are used to increase or decrease
    the severity of a deviation score depending on the type of account involved.

    Returns:
        dict: Parsed JSON configuration settings
    """
    with open("config/config.json", "r") as f:
        return json.load(f)


def compute_deviation(row, baseline_targets):
    """
    Compute the behavioral deviation score for a single event.

    The score increases when an event contains signals associated with suspicious
    or unusual behavior.

    Deviation signals used:
    1. After-hours activity
    2. Unusual target for that user
    3. Fast approval behavior
    4. High-risk privileged action

    Args:
        row (pd.Series): A single event record
        baseline_targets (dict): Mapping of user_id -> common targets

    Returns:
        int: Deviation score for the event
    """
    score = 0

    # After-hours activity is treated as a weak anomaly signal because
    # legitimate users may occasionally operate outside normal hours.
    if row["hour"] < 8 or row["hour"] > 18:
        score += 1

    # Access to a target outside the user's typical target set is treated
    # as a stronger behavioral anomaly.
    user_targets = baseline_targets.get(row["user_id"], [])
    if row["target"] not in user_targets:
        score += 2

    # Extremely fast approvals may indicate risky or abnormal behavior.
    if row["approval_time"] <= 1:
        score += 1

    # Privileged actions such as role changes or policy updates are
    # treated as inherently higher risk.
    if row["action"] in ["role_change", "policy_update"]:
        score += 2

    return score


def build_baseline_targets(df):
    """
    Build a behavioral baseline of the top three most common targets per user.

    This baseline represents expected target access behavior and is used
    to determine whether a new event references an unusual target.

    Args:
        df (pd.DataFrame): Event dataset containing user_id and target columns

    Returns:
        dict: Mapping of user_id -> list of top three common targets
    """
    target_counts = (
        df.groupby(["user_id", "target"])
        .size()
        .reset_index(name="count")
        .sort_values(["user_id", "count"], ascending=[True, False])
    )

    # Keep only the top three most frequently accessed targets for each user.
    top_targets = (
        target_counts.groupby("user_id")
        .head(3)
    )

    baseline = {}
    for _, row in top_targets.iterrows():
        baseline.setdefault(row["user_id"], []).append(row["target"])

    return baseline


def apply_risk_scoring(df):
    """
    Apply deviation scoring and impact weighting to the full dataset.

    This function:
    - converts timestamps into hours for time-based anomaly checks
    - builds baseline target behavior
    - computes deviation scores for every event
    - multiplies deviation by role-based impact to create the final risk score

    Args:
        df (pd.DataFrame): Input event dataset

    Returns:
        pd.DataFrame: Dataset with deviation_score and risk_score columns added
    """
    config = load_config()

    # Convert timestamp to datetime so the hour can be extracted for
    # after-hours anomaly detection.
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df["hour"] = df["timestamp"].dt.hour

    baseline_targets = build_baseline_targets(df)

    deviation_scores = []
    final_scores = []

    for _, row in df.iterrows():
        # First compute how behaviorally unusual the event is.
        deviation = compute_deviation(row, baseline_targets)

        # Then apply role-based impact weighting so that the same deviation
        # is treated as more severe for higher-risk accounts.
        impact = config["impact_weights"].get(row["role"], 1.0)

        final_score = deviation * impact

        deviation_scores.append(deviation)
        final_scores.append(final_score)

    df["deviation_score"] = deviation_scores
    df["risk_score"] = final_scores

    return df


if __name__ == "__main__":
    """
    Standalone execution for quick verification of scoring behavior.
    """
    df = pd.read_csv("data/raw/events.csv")

    df_scored = apply_risk_scoring(df)

    print(df_scored.head())

    print("\nAverage Risk Score:")
    print(df_scored["risk_score"].mean())

    print("\nHigh Risk Events (>6):")
    print(len(df_scored[df_scored["risk_score"] > 6]))