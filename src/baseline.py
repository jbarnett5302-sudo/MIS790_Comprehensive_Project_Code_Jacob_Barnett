"""
baseline.py

Purpose:
This module builds simple behavioral baselines from the generated IAM-style event data.

Pipeline Role:
data_generator -> baseline -> risk_engine -> decision_engine -> validate/tests

How it fits:
- Reads the generated event dataset
- Summarizes normal user behavior such as average activity volume,
  common activity hours, and frequently accessed targets
- Produces baseline information that helps explain what "normal" looks like
  before deviation scoring is applied in the risk engine
"""

import pandas as pd


def load_events(file_path: str = "data/raw/events.csv") -> pd.DataFrame:
    """
    Load the generated event dataset and prepare time-based helper columns.

    This function standardizes the timestamp field and extracts hour and date
    information so later baseline calculations can summarize daily behavior
    and normal operating times.

    Args:
        file_path (str): Path to the input event dataset

    Returns:
        pd.DataFrame: Event dataset with timestamp, hour, and date columns ready
        for baseline analysis
    """
    df = pd.read_csv(file_path)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df["hour"] = df["timestamp"].dt.hour
    df["date"] = df["timestamp"].dt.date
    return df


def build_user_baseline(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build a simple per-user behavioral baseline.

    This baseline captures:
    - average daily activity volume
    - earliest typical activity hour
    - latest typical activity hour

    These values help describe what normal behavior looks like for each user
    and support later interpretation of anomalous or after-hours activity.

    Args:
        df (pd.DataFrame): Event dataset with user_id, date, and hour columns

    Returns:
        pd.DataFrame: Per-user baseline summary
    """
    # Count how many events each user produces per day.
    daily_counts = (
        df.groupby(["user_id", "date"])
        .size()
        .reset_index(name="daily_event_count")
    )

    # Average daily event count provides a simple activity-volume baseline.
    avg_daily_counts = (
        daily_counts.groupby("user_id")["daily_event_count"]
        .mean()
        .reset_index(name="avg_daily_events")
    )

    # Capture the earliest and latest hours observed for each user.
    # This provides a simple picture of typical operating hours.
    typical_hours = (
        df.groupby("user_id")["hour"]
        .agg(["min", "max"])
        .reset_index()
        .rename(columns={"min": "typical_start_hour", "max": "typical_end_hour"})
    )

    baseline = avg_daily_counts.merge(typical_hours, on="user_id", how="left")
    return baseline


def build_common_targets(df: pd.DataFrame) -> pd.DataFrame:
    """
    Identify the top three most frequently accessed targets for each user.

    Common target access is one of the key behavioral patterns used later in the
    project. If a user interacts with a target outside this common set, it can
    contribute to anomaly scoring in the risk engine.

    Args:
        df (pd.DataFrame): Event dataset containing user_id and target columns

    Returns:
        pd.DataFrame: Table of most common targets by user
    """
    target_counts = (
        df.groupby(["user_id", "target"])
        .size()
        .reset_index(name="count")
        .sort_values(["user_id", "count"], ascending=[True, False])
    )

    # Keep the top three targets per user as a compact behavioral profile.
    most_common_targets = (
        target_counts.groupby("user_id")
        .head(3)
        .reset_index(drop=True)
    )

    return most_common_targets


if __name__ == "__main__":
    """
    Standalone execution for reviewing baseline summaries.
    """
    df = load_events()

    user_baseline = build_user_baseline(df)
    common_targets = build_common_targets(df)

    print("USER BASELINE")
    print(user_baseline)

    print("\nCOMMON TARGETS")
    print(common_targets)