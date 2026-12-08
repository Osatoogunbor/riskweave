"""
Riskweave — Historical Risk Score Generator
===========================================
Generates 90 days of synthetic daily risk scores per service user.

Trajectory types assigned based on current risk level:
  URGENT    → deteriorating (60%) | sudden_onset (40%)
  MONITOR   → rising (40%)        | plateau (35%)   | recovering (25%)
  STABLE    → stable (65%)        | recovering (20%) | gradual_rise (15%)

Output: data/risk_history.csv  (user_id, date, risk_score)
Run AFTER train_model.py — depends on data/scored_users.csv.
"""

import pandas as pd
import numpy as np
from datetime import date, timedelta

np.random.seed(7)

SCORED_PATH = "data/scored_users.csv"
OUTPUT_PATH = "data/risk_history.csv"
TODAY = date(2026, 5, 1)   # Fixed "today" so the demo is time-stable
N_DAYS = 90


def _trajectory(uid, today_score, traj, rng):
    """Return N_DAYS scores ending exactly at today_score."""
    s = np.zeros(N_DAYS)

    if traj == "deteriorating":
        start = max(5.0, today_score - rng.uniform(28, 52))
        base = np.linspace(start, today_score, N_DAYS)
        s = base + rng.normal(0, 2.8, N_DAYS)

    elif traj == "sudden_onset":
        # Stable for first 60 days, rapid rise in last 30
        stable = max(5.0, today_score - rng.uniform(38, 58))
        s[:60] = stable + rng.normal(0, 2.2, 60)
        rise = np.linspace(stable, today_score, 30)
        s[60:] = rise + rng.normal(0, 3.5, 30)

    elif traj == "rising":
        start = max(10.0, today_score - rng.uniform(12, 28))
        base = np.linspace(start, today_score, N_DAYS)
        s = base + rng.normal(0, 2.5, N_DAYS)

    elif traj == "plateau":
        s = today_score + rng.normal(0, 5.5, N_DAYS)

    elif traj == "recovering":
        peak_day = int(rng.uniform(22, 55))
        peak = min(96.0, today_score + rng.uniform(18, 38))
        start = max(5.0, today_score - rng.uniform(4, 16))
        s[:peak_day] = (
            np.linspace(start, peak, peak_day)
            + rng.normal(0, 2.5, peak_day)
        )
        rem = N_DAYS - peak_day
        s[peak_day:] = (
            np.linspace(peak, today_score, rem)
            + rng.normal(0, 2.5, rem)
        )

    elif traj == "gradual_rise":
        start = max(5.0, today_score - rng.uniform(8, 20))
        base = np.linspace(start, today_score, N_DAYS)
        s = base + rng.normal(0, 2.0, N_DAYS)

    else:  # stable
        s = today_score + rng.normal(0, 4.0, N_DAYS)

    s[-1] = today_score  # pin last day to exact current score
    return np.clip(s, 0, 100).round(1)


def assign_trajectory(risk_score, rng):
    r = rng.random()
    if risk_score >= 70:
        return "deteriorating" if r < 0.60 else "sudden_onset"
    elif risk_score >= 40:
        if r < 0.40:
            return "rising"
        elif r < 0.75:
            return "plateau"
        else:
            return "recovering"
    else:
        if r < 0.65:
            return "stable"
        elif r < 0.85:
            return "recovering"
        else:
            return "gradual_rise"


def main():
    scored = pd.read_csv(SCORED_PATH)
    rng_global = np.random.RandomState(7)

    rows = []
    traj_counts = {}
    for _, user in scored.iterrows():
        uid = user["user_id"]
        today_score = float(user["risk_score"])
        # Stable per-user seed. Python's built-in hash() of a string is randomised
        # per process (PYTHONHASHSEED), which made the history differ on every run.
        user_rng = np.random.RandomState(int(uid[2:]))
        traj = assign_trajectory(today_score, rng_global)
        traj_counts[traj] = traj_counts.get(traj, 0) + 1
        scores = _trajectory(uid, today_score, traj, user_rng)
        for day_idx in range(N_DAYS):
            d = TODAY - timedelta(days=N_DAYS - 1 - day_idx)
            rows.append({
                "user_id": uid,
                "date": d.isoformat(),
                "risk_score": scores[day_idx],
            })

    history = pd.DataFrame(rows)
    history.to_csv(OUTPUT_PATH, index=False)

    print("=" * 60)
    print("Riskweave — Risk History Generated")
    print("=" * 60)
    print(f"Users:     {len(scored)}")
    print(f"Days:      {N_DAYS}")
    print(f"Rows:      {len(history):,}")
    print(f"Date range: {history['date'].min()}  to  {history['date'].max()}")
    print()
    print("Trajectory types assigned:")
    for t, c in sorted(traj_counts.items()):
        print(f"  {t:18s}: {c}")
    print()
    # Verify 7-day rises
    h = history.copy()
    h["date"] = pd.to_datetime(h["date"])
    today_dt = h["date"].max()
    week_ago = today_dt - pd.Timedelta(days=7)
    s_today = h[h["date"] == today_dt].set_index("user_id")["risk_score"]
    s_week = h[h["date"] == week_ago].set_index("user_id")["risk_score"]
    delta = (s_today - s_week).dropna()
    risers = (delta >= 10).sum()
    print(f"Users with 7-day rise >=10 pts: {risers}")
    print(f"Max 7-day rise: {delta.max():.1f} pts")
    print(f"\nSaved to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
