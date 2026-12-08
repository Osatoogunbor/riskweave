"""
Riskweave — Synthetic Outcome Generator
=======================================
Creates the synthetic outcome label hospitalised_30d ("hospitalised within
30 days") from BOTH data sources, so that care-visit and GP/clinical signals
each carry information about the outcome.

In a real setting the outcome would come from a third source, such as linked
hospital admissions data, rather than from either the care provider or the
GP practice. This script plays that role.

Design:
  - A care-visit component and a GP/clinical component are each built as a
    weighted sum of that source's signals, then standardised (z-scored) so
    that neither source dominates because of its scale.
  - Risk index = 0.45 x care component + 0.45 x GP component
                 + 0.10 x standardised age + Gaussian noise (sd 0.5).
  - The top 32% of the risk index are labelled hospitalised (1).
  - The five named showcase cases keep fixed labels.

These relationships are designed by the author. A model trained on this label
demonstrates the pipeline, not real-world predictive value.

Run AFTER generate_care_data.py and generate_gp_data.py.
Output: data/outcomes.csv  (user_id, hospitalised_30d)
"""

import pandas as pd
import numpy as np

CARE_PATH = "data/care_visits.csv"
GP_PATH = "data/gp_signals.csv"
OUTPUT_PATH = "data/outcomes.csv"
POSITIVE_RATE = 0.32
NOISE_SD = 0.5
rng = np.random.RandomState(2024)


def zscore(x):
    return (x - x.mean()) / x.std()


care = pd.read_csv(CARE_PATH)
gp = pd.read_csv(GP_PATH)
df = care.merge(gp, on="user_id", validate="one_to_one")
n = len(df)

# ── Care-visit component (weights as in the original single-source label) ──
care_component = (
    (df["missed_visits_7_days"] / df["expected_visits_7_days"].clip(lower=1)) * 0.22
    + (1 - df["note_sentiment_score"]) * 0.18
    + df["weight_change_flag"] * 0.12
    + df["mood_decline_flag"] * 0.10
    + (1 - df["avg_visit_duration_mins"] / 50) * 0.08
    + (1 - df["days_since_last_incident"] / 400) * 0.10
)

# ── GP / clinical component ────────────────────────────────────────────────
gp_component = (
    (df["days_since_gp_contact"].clip(upper=120) / 120) * 0.20
    + (1 - df["medication_collected_this_month"]) * 0.20
    + (df["active_conditions_count"] / 6) * 0.16
    + df["uti_risk_flag"] * 0.12
    + df["blood_pressure_flag"] * 0.08
    + df["recent_gp_referral"] * 0.04
)

risk_index = (
    0.45 * zscore(care_component)
    + 0.45 * zscore(gp_component)
    + 0.10 * zscore(df["age"])
    + rng.normal(0, NOISE_SD, n)
)

hospitalised = (risk_index > np.percentile(risk_index, 100 * (1 - POSITIVE_RATE))).astype(int).to_numpy().copy()

# ── Fixed labels for the named showcase cases (same as earlier versions) ──
showcase = {
    "SU001": 1,  # Margaret Thompson: multiple care and GP concerns
    "SU002": 1,  # James Wilson: missed visits, poor GP contact
    "SU003": 0,  # Dorothy Clarke: stable across the board
    "SU004": 0,  # Harold Patel: poor GP signals, care visits OK
    "SU005": 0,  # Edith Brown: rising risk, not yet admitted
}
for uid, label in showcase.items():
    hospitalised[df.index[df["user_id"] == uid][0]] = label

out = pd.DataFrame({"user_id": df["user_id"], "hospitalised_30d": hospitalised})
out.to_csv(OUTPUT_PATH, index=False)

print("=" * 60)
print("Riskweave — Synthetic Outcomes Generated")
print("=" * 60)
print(f"Users: {n}")
print(f"Hospitalised within 30 days: {hospitalised.sum()} ({hospitalised.mean()*100:.1f}%)")
print(f"Correlation of risk index with care component: {np.corrcoef(risk_index, care_component)[0, 1]:.2f}")
print(f"Correlation of risk index with GP component:   {np.corrcoef(risk_index, gp_component)[0, 1]:.2f}")
print(f"\nSaved to {OUTPUT_PATH}")
