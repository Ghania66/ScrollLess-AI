
def generate_nudge(app_name, duration_sec, reopens, goal, risk_level):

    minutes = duration_sec // 60

    if risk_level == "High":
        return (
            f"You have spent {minutes} minutes on {app_name} "
            f"and reopened it {reopens} times. "
            f"Your current goal is {goal}. "
            "Take a 5-minute break, put your phone aside, "
            "and return to your goal. You can do this!"
        )

    elif risk_level == "Moderate":
        return (
            f"You are spending some time on {app_name}. "
            f"Remember your goal: {goal}. "
            "Consider taking a short break before continuing."
        )

    return (
        f"Great job! Your usage pattern currently looks balanced. "
        f"Keep focusing on {goal}."
    )
