
# simulator.py

from pathlib import Path
import numpy as np
import pandas as pd


DATA_DIR = Path("data")
DATA_FILE = DATA_DIR / "usage_history.csv"

APPS = {
    "Instagram": "Social Media",
    "TikTok": "Social Media",
    "Facebook": "Social Media",
    "YouTube": "Entertainment",
    "Netflix": "Entertainment",
    "Chrome": "Browsing",
    "WhatsApp": "Communication",
    "Python IDE": "Productivity",
    "Notion": "Productivity",
    "Google Classroom": "Education",
}

GOALS = [
    "Studying Python",
    "Preparing for exams",
    "Completing an assignment",
    "Working on a project",
    "Relaxing",
    "No active task",
]

DISTRACTING_CATEGORIES = {
    "Social Media",
    "Entertainment",
    "Browsing",
}


def generate_usage_data(
    days=14,
    events_per_day=45,
    seed=42
):
    """
    Generate synthetic smartphone usage events.

    Each row represents one app usage session.
    The synthetic is_distracted label is used
    for hackathon model development.
    """

    rng = np.random.default_rng(seed)

    now = pd.Timestamp.now().floor("min")
    start = now - pd.Timedelta(days=days)

    timestamps = pd.date_range(
        start=start,
        end=now,
        periods=days * events_per_day
    )

    records = []

    for timestamp in timestamps:

        hour = timestamp.hour
        weekday = timestamp.dayofweek

        # More social-media activity during
        # study hours and evening periods.
        if 9 <= hour <= 17:
            social_probability = 0.42
        elif hour >= 19 or hour <= 1:
            social_probability = 0.50
        else:
            social_probability = 0.25

        app_names = list(APPS.keys())

        weights = np.array([
            social_probability / 3,
            social_probability / 3,
            social_probability / 3,
            0.12,
            0.08,
            0.10,
            0.12,
            0.08,
            0.05,
            0.05
        ])

        weights = weights / weights.sum()

        app = rng.choice(
            app_names,
            p=weights
        )

        category = APPS[app]

        goal = rng.choice(
            GOALS,
            p=[0.30, 0.18, 0.15, 0.15, 0.12, 0.10]
        )

        if category in DISTRACTING_CATEGORIES:
            duration = rng.lognormal(
                mean=4.0,
                sigma=0.85
            )
        else:
            duration = rng.lognormal(
                mean=3.6,
                sigma=0.65
            )

        duration = int(np.clip(duration, 10, 3600))

        # Reopen frequency increases during
        # certain distraction-prone periods.
        reopen_base = 1

        if 9 <= hour <= 17:
            reopen_base += 1

        if category == "Social Media":
            reopen_base += 2

        if goal in [
            "Studying Python",
            "Preparing for exams",
            "Completing an assignment"
        ] and category in DISTRACTING_CATEGORIES:
            reopen_base += 2

        reopen_count = int(
            np.clip(
                rng.poisson(reopen_base),
                0,
                15
            )
        )

        # Generate synthetic distraction label.
        score = 0.0

        if category in DISTRACTING_CATEGORIES:
            score += 0.30

        if duration > 600:
            score += 0.20

        if duration > 1200:
            score += 0.10

        if reopen_count >= 5:
            score += 0.25

        if reopen_count >= 8:
            score += 0.10

        if goal in [
            "Studying Python",
            "Preparing for exams",
            "Completing an assignment",
            "Working on a project"
        ] and category in DISTRACTING_CATEGORIES:
            score += 0.20

        if hour >= 22 or hour <= 5:
            score += 0.05

        # Small randomness prevents perfect rules.
        score += rng.normal(0, 0.10)

        score = np.clip(score, 0, 1)

        distracted = int(
            rng.random() < score
        )

        records.append({
            "timestamp": timestamp,
            "app_name": app,
            "category": category,
            "duration_sec": duration,
            "reopen_count_30m": reopen_count,
            "user_current_goal": goal,
            "is_distracted": distracted,
            "hour": hour,
            "day_of_week": weekday,
        })

    df = pd.DataFrame(records)

    DATA_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    df.to_csv(
        DATA_FILE,
        index=False
    )

    return df


def load_or_generate_data():
    """
    Load existing historical data.
    Generate a fresh dataset if it does not exist.
    """

    if DATA_FILE.exists():
        return pd.read_csv(
            DATA_FILE,
            parse_dates=["timestamp"]
        )

    return generate_usage_data()


if __name__ == "__main__":

    df = generate_usage_data()

    print("\nDataset generated successfully!")

    print("Shape:", df.shape)

    print("\nFirst five records:")
    print(df.head())

    print("\nDistraction distribution:")
    print(
        df["is_distracted"].value_counts(
            normalize=True
        )
    )

    print("\nSaved to:", DATA_FILE)
