"""
data_generator.py

Purpose:
This module generates a synthetic IAM-style event dataset that simulates both normal
enterprise behavior and impersonation-driven anomaly scenarios.

Pipeline Role:
data_generator -> baseline -> risk_engine -> decision_engine -> validate/tests

How it fits:
- Creates the input dataset used throughout the project
- Produces realistic event fields such as user, role, action, target, timestamp, and context
- Simulates both benign activity and suspicious behavior for validation and testing
- Supports controlled experimentation by allowing dataset size and anomaly rate to be tuned
"""

import random
from datetime import datetime, timedelta
from pathlib import Path
import uuid

import pandas as pd


# ----------------------------
# Core role and behavior setup
# ----------------------------

# Each user represents a simplified enterprise identity. Roles are used later
# for behavior generation, anomaly simulation, and impact weighting.
USERS = [
    {"user_id": "u1", "role": "admin"},
    {"user_id": "u2", "role": "admin"},
    {"user_id": "u3", "role": "manager"},
    {"user_id": "u4", "role": "manager"},
    {"user_id": "u5", "role": "service_account"},
    {"user_id": "u6", "role": "service_account"},
]

# Role weights used when generating normal activity.
# These help approximate how often each role appears in the dataset.
NORMAL_ROLE_WEIGHTS = {
    "admin": 0.30,
    "manager": 0.35,
    "service_account": 0.35,
}

# Role weights used when generating anomalies.
# Admins and managers are slightly more represented in anomaly generation
# because their actions are more security-sensitive in this project context.
ANOMALY_ROLE_WEIGHTS = {
    "admin": 0.40,
    "manager": 0.35,
    "service_account": 0.25,
}

# Convenience structure used to select users by role.
ROLE_USERS = {
    "admin": [u for u in USERS if u["role"] == "admin"],
    "manager": [u for u in USERS if u["role"] == "manager"],
    "service_account": [u for u in USERS if u["role"] == "service_account"],
}

# Role-specific actions used for normal activity generation.
NORMAL_ACTIONS = {
    "admin": [
        "policy_update",
        "role_change",
        "user_create",
        "access_approve",
        "token_issue",
    ],
    "manager": [
        "access_approve",
        "read_report",
        "team_update",
    ],
    "service_account": [
        "token_issue",
        "system_sync",
        "api_call",
    ],
}

# Role-specific targets used for normal activity generation.
NORMAL_TARGETS = {
    "admin": [
        "iam_policy",
        "user_directory",
        "prod_db",
        "identity_console",
    ],
    "manager": [
        "finance_report",
        "internal_docs",
        "team_portal",
    ],
    "service_account": [
        "api_gateway",
        "system_scheduler",
        "backup_service",
    ],
}

# Higher-risk targets used when generating anomalous behavior.
ANOMALY_TARGETS = {
    "admin": [
        "root_account",
        "sensitive_dataset",
        "iam_policy",
        "prod_db",
    ],
    "manager": [
        "sensitive_dataset",
        "root_account",
        "iam_policy",
    ],
    "service_account": [
        "root_account",
        "sensitive_dataset",
        "identity_console",
        "prod_db",
    ],
}

# Role-specific anomaly types.
# These drive which suspicious behaviors are synthesized for each role.
ANOMALY_TYPES_BY_ROLE = {
    "admin": [
        "after_hours_activity",
        "unusual_target",
        "fast_approval",
        "high_risk_action",
        "burst_behavior",
    ],
    "manager": [
        "after_hours_activity",
        "unusual_target",
        "fast_approval",
        "high_risk_action",
    ],
    "service_account": [
        "after_hours_activity",
        "unusual_target",
        "service_account_misuse",
        "burst_behavior",
    ],
}

# Simplified enterprise-style private IP ranges.
SOURCE_IP_RANGES = [
    "10.12",
    "10.24",
    "172.16",
    "172.20",
    "192.168",
]

# Example geographic locations used for context fields.
LOCATIONS = [
    "San Diego",
    "Los Angeles",
    "Austin",
    "New York",
    "London",
    "Unknown",
]

# Device context varies by role to make the dataset feel more realistic.
DEVICE_TYPES = {
    "admin": [
        "admin_workstation",
        "managed_laptop",
        "vpn_session",
    ],
    "manager": [
        "managed_laptop",
        "vpn_session",
    ],
    "service_account": [
        "server_instance",
        "ci_cd_runner",
        "api_client",
    ],
}


def weighted_choice(weight_map: dict[str, float]) -> str:
    """
    Select a key from a dictionary using weighted random sampling.

    Args:
        weight_map (dict[str, float]): Mapping of label -> weight

    Returns:
        str: Chosen label
    """
    labels = list(weight_map.keys())
    weights = list(weight_map.values())
    return random.choices(labels, weights=weights, k=1)[0]


def random_private_ip() -> str:
    """
    Generate a synthetic private IP address for event context.

    Returns:
        str: Private IP-like string
    """
    prefix = random.choice(SOURCE_IP_RANGES)
    if prefix.count(".") == 1:
        return f"{prefix}.{random.randint(0, 255)}.{random.randint(1, 254)}"
    return f"{prefix}.{random.randint(1, 254)}"


def random_session_id() -> str:
    """
    Generate a compact synthetic session identifier.

    Returns:
        str: Session ID
    """
    return f"sess_{uuid.uuid4().hex[:10]}"


def random_event_id() -> str:
    """
    Generate a compact synthetic event identifier.

    Returns:
        str: Event ID
    """
    return f"evt_{uuid.uuid4().hex[:12]}"


def random_timestamp_for_role(
    start_date: datetime,
    role: str,
    business_hours: bool = True,
    span_days: int = 21
) -> datetime:
    """
    Generate a timestamp that reflects role-specific timing behavior.

    Normal activity is biased toward expected working patterns, while anomaly
    generation can force more suspicious after-hours behavior.

    Args:
        start_date (datetime): Start date for the generated time range
        role (str): User role
        business_hours (bool): Whether to bias toward normal business-hour behavior
        span_days (int): Number of days across which events are generated

    Returns:
        datetime: Generated timestamp
    """
    day_offset = random.randint(0, span_days - 1)
    base_day = start_date + timedelta(days=day_offset)

    if business_hours:
        if role == "admin":
            hour = random.choices(
                population=list(range(7, 21)),
                weights=[1, 1, 2, 3, 4, 4, 4, 4, 4, 4, 3, 3, 2, 1],
                k=1,
            )[0]
        elif role == "manager":
            hour = random.choices(
                population=list(range(8, 19)),
                weights=[1, 2, 4, 5, 5, 5, 5, 4, 3, 2, 1],
                k=1,
            )[0]
        else:
            # Service accounts are expected to operate more broadly across the day
            # because automation and background tasks do not follow strict office hours.
            hour = random.choices(
                population=list(range(0, 24)),
                weights=[
                    1, 1, 1, 1, 1, 2, 2, 3, 4, 4, 4, 4,
                    4, 4, 4, 4, 3, 3, 2, 2, 2, 1, 1, 1
                ],
                k=1,
            )[0]
    else:
        # After-hours timestamps are used for suspicious behavior generation.
        if role == "service_account":
            hour = random.choice([0, 1, 2, 3, 4, 22, 23])
        else:
            hour = random.choice([0, 1, 2, 3, 4, 5, 22, 23])

    minute = random.randint(0, 59)
    second = random.randint(0, 59)

    return base_day.replace(hour=hour, minute=minute, second=second)


def choose_user_by_role(weight_map: dict[str, float]) -> dict:
    """
    Select a user by first choosing a role according to weights,
    then selecting a user from that role.

    Args:
        weight_map (dict[str, float]): Role weight mapping

    Returns:
        dict: User record containing user_id and role
    """
    role = weighted_choice(weight_map)
    return random.choice(ROLE_USERS[role])


def build_common_context(role: str) -> dict:
    """
    Build shared event context fields such as IP, location, device type, and session ID.

    Args:
        role (str): User role

    Returns:
        dict: Context values used in each generated event
    """
    return {
        "source_ip": random_private_ip(),
        "location": random.choice(LOCATIONS),
        "device_type": random.choice(DEVICE_TYPES[role]),
        "session_id": random_session_id(),
        "result": "success",
    }


def generate_normal_event(start_date: datetime) -> dict:
    """
    Generate a single normal IAM-style event.

    Behavior is role-specific so the dataset has realistic variation across
    admins, managers, and service accounts.

    Args:
        start_date (datetime): Start date for timestamp generation

    Returns:
        dict: Normal event record
    """
    user = choose_user_by_role(NORMAL_ROLE_WEIGHTS)
    role = user["role"]

    action = random.choice(NORMAL_ACTIONS[role])
    target = random.choice(NORMAL_TARGETS[role])

    # Approval and MFA behavior are customized by role to better reflect
    # realistic enterprise access patterns.
    if role == "service_account":
        approval_time = random.randint(0, 2)
        mfa_used = "no"
    elif role == "admin":
        approval_time = random.randint(2, 12)
        mfa_used = random.choices(["yes", "no"], weights=[4, 1], k=1)[0]
    else:
        approval_time = random.randint(3, 15)
        mfa_used = random.choices(["yes", "no"], weights=[3, 1], k=1)[0]

    event = {
        "event_id": random_event_id(),
        "timestamp": random_timestamp_for_role(start_date, role, business_hours=True),
        "user_id": user["user_id"],
        "role": role,
        "action": action,
        "target": target,
        "mfa_used": mfa_used,
        "approval_time": approval_time,
        "is_anomaly": 0,
        "anomaly_type": "none",
    }

    event.update(build_common_context(role))
    return event


def generate_service_account_anomaly(start_date: datetime, user: dict) -> dict:
    """
    Generate an anomalous event specifically for service accounts.

    Service accounts are modeled differently from human users because their
    behavior is more automated and repetitive.

    Args:
        start_date (datetime): Start date for timestamp generation
        user (dict): Selected service account user

    Returns:
        dict: Anomalous service account event
    """
    anomaly_type = random.choice(ANOMALY_TYPES_BY_ROLE["service_account"])

    if anomaly_type == "service_account_misuse":
        action = random.choice(["token_issue", "api_call"])
        target = random.choice(["root_account", "sensitive_dataset", "prod_db"])
        approval_time = 0
    elif anomaly_type == "burst_behavior":
        action = random.choice(["api_call", "token_issue"])
        target = random.choice(["api_gateway", "identity_console", "sensitive_dataset"])
        approval_time = 0
    elif anomaly_type == "unusual_target":
        action = random.choice(["api_call", "system_sync"])
        target = random.choice(ANOMALY_TARGETS["service_account"])
        approval_time = 1
    else:
        action = random.choice(["token_issue", "system_sync", "api_call"])
        target = random.choice(["api_gateway", "backup_service", "prod_db"])
        approval_time = 0

    event = {
        "event_id": random_event_id(),
        "timestamp": random_timestamp_for_role(start_date, "service_account", business_hours=False),
        "user_id": user["user_id"],
        "role": "service_account",
        "action": action,
        "target": target,
        "mfa_used": "no",
        "approval_time": approval_time,
        "is_anomaly": 1,
        "anomaly_type": anomaly_type,
    }

    event.update(build_common_context("service_account"))
    return event


def generate_human_anomaly(start_date: datetime, user: dict) -> dict:
    """
    Generate an anomalous event for human users (admins or managers).

    Args:
        start_date (datetime): Start date for timestamp generation
        user (dict): Selected human user

    Returns:
        dict: Anomalous human event
    """
    role = user["role"]
    anomaly_type = random.choice(ANOMALY_TYPES_BY_ROLE[role])

    if role == "admin":
        action_pool = ["policy_update", "role_change", "access_approve", "token_issue"]
    else:
        action_pool = ["access_approve", "role_change", "read_report"]

    # Each anomaly type changes the action/target pattern so validation
    # includes multiple types of suspicious behavior rather than a single pattern.
    if anomaly_type == "high_risk_action":
        action = random.choice(["role_change", "policy_update"])
        target = random.choice(ANOMALY_TARGETS[role])
        approval_time = random.randint(0, 1)
    elif anomaly_type == "fast_approval":
        action = random.choice(action_pool)
        target = random.choice(ANOMALY_TARGETS[role])
        approval_time = random.randint(0, 1)
    elif anomaly_type == "unusual_target":
        action = random.choice(action_pool)
        target = random.choice(ANOMALY_TARGETS[role])
        approval_time = random.randint(1, 3)
    elif anomaly_type == "burst_behavior":
        action = random.choice(["access_approve", "role_change", "policy_update"])
        target = random.choice(ANOMALY_TARGETS[role])
        approval_time = random.randint(0, 2)
    else:
        action = random.choice(action_pool)
        target = random.choice(ANOMALY_TARGETS[role])
        approval_time = random.randint(0, 2)

    event = {
        "event_id": random_event_id(),
        "timestamp": random_timestamp_for_role(start_date, role, business_hours=False),
        "user_id": user["user_id"],
        "role": role,
        "action": action,
        "target": target,
        "mfa_used": random.choices(["yes", "no"], weights=[1, 3], k=1)[0],
        "approval_time": approval_time,
        "is_anomaly": 1,
        "anomaly_type": anomaly_type,
    }

    event.update(build_common_context(role))
    return event


def generate_anomaly_event(start_date: datetime) -> dict:
    """
    Generate a single anomalous event, routing to the correct anomaly generator
    based on the selected user's role.

    Args:
        start_date (datetime): Start date for timestamp generation

    Returns:
        dict: Anomalous event record
    """
    user = choose_user_by_role(ANOMALY_ROLE_WEIGHTS)

    if user["role"] == "service_account":
        return generate_service_account_anomaly(start_date, user)

    return generate_human_anomaly(start_date, user)


def inject_burst_patterns(df: pd.DataFrame, burst_fraction: float = 0.20) -> pd.DataFrame:
    """
    Cluster a subset of anomalous events into a short time window.

    This creates more realistic burst-style attack behavior for testing the
    system under concentrated suspicious activity.

    Args:
        df (pd.DataFrame): Generated event dataset
        burst_fraction (float): Fraction of anomaly events to cluster

    Returns:
        pd.DataFrame: Dataset with burst timestamps injected
    """
    df = df.copy()

    anomaly_idx = df[df["is_anomaly"] == 1].index.tolist()
    if not anomaly_idx:
        return df

    burst_count = max(1, int(len(anomaly_idx) * burst_fraction))
    chosen_idx = random.sample(anomaly_idx, min(burst_count, len(anomaly_idx)))

    burst_anchor = pd.Timestamp("2026-03-18 23:00:00")

    for i, idx in enumerate(chosen_idx):
        df.at[idx, "timestamp"] = burst_anchor + pd.Timedelta(minutes=i)

        if df.at[idx, "anomaly_type"] == "none":
            df.at[idx, "anomaly_type"] = "burst_behavior"

    return df


def generate_dataset(
    total_events: int = 1000,
    anomaly_rate: float = 0.05,
    start_date: datetime = datetime(2026, 3, 1),
) -> pd.DataFrame:
    """
    Generate the full synthetic dataset used by the project.

    The dataset size and anomaly prevalence are configurable so the same
    generator can be reused for baseline validation, stress testing, and
    other experimental scenarios.

    Args:
        total_events (int): Total number of events to generate
        anomaly_rate (float): Fraction of events that should be anomalous
        start_date (datetime): Starting date for timestamp generation

    Returns:
        pd.DataFrame: Complete synthetic event dataset
    """
    if total_events <= 0:
        raise ValueError("total_events must be greater than 0.")

    if not 0 <= anomaly_rate < 1:
        raise ValueError("anomaly_rate must be between 0 and 1.")

    anomaly_count = int(total_events * anomaly_rate)
    normal_count = total_events - anomaly_count

    events = []

    # Generate normal behavior first so anomalies can later be compared
    # against a mostly realistic baseline population.
    for _ in range(normal_count):
        events.append(generate_normal_event(start_date))

    for _ in range(anomaly_count):
        events.append(generate_anomaly_event(start_date))

    df = pd.DataFrame(events)
    df = inject_burst_patterns(df, burst_fraction=0.20)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values("timestamp").reset_index(drop=True)

    return df


def save_dataset(
    df: pd.DataFrame,
    output_path: str = "data/raw/events.csv"
) -> None:
    """
    Save the generated dataset and print summary statistics for quick verification.

    Args:
        df (pd.DataFrame): Generated dataset
        output_path (str): Save location for the CSV
    """
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)

    normal_count = int((df["is_anomaly"] == 0).sum())
    anomaly_count = int((df["is_anomaly"] == 1).sum())
    anomaly_rate = anomaly_count / len(df) if len(df) else 0

    print(f"Saved dataset to {path}")
    print(f"Total events: {len(df)}")
    print(f"Normal events: {normal_count}")
    print(f"Anomaly events: {anomaly_count}")
    print(f"Anomaly rate: {anomaly_rate:.2%}")

    print("\nRole distribution:")
    print(df["role"].value_counts())

    print("\nAnomaly distribution by role:")
    print(pd.crosstab(df["role"], df["is_anomaly"]))

    print("\nSample rows:")
    print(df.head())


if __name__ == "__main__":
    """
    Standalone execution for generating the primary project dataset.
    """
    dataset = generate_dataset(total_events=1000, anomaly_rate=0.05)
    save_dataset(dataset)