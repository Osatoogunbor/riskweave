"""
Riskweave — Synthetic Care Visit Data Generator (v3)
====================================================
UPDATED: Scales to 400 service users with realistic UK name pool.
Each user has independent risk signals that do NOT all correlate perfectly.
This produces a spectrum of risk scores, not a binary split.

Based on real UK adult social care statistics:
- ~500,000 people receive domiciliary care in England (DHSC Dec 2025)
- Typical visits: 1-3 per day, 30-60 mins each (NICE QS123)
- Average hourly rate £23.56 (DHSC 2024-25)
- 48% of providers cannot meet demand (Homecare Association 2024)
"""

import pandas as pd
import numpy as np

np.random.seed(42)
N = 400

# ── Name pools: realistic UK elderly care population (multi-ethnic) ──────
_female_first = [
    "Margaret", "Dorothy", "Edith", "Vera", "Jean", "Barbara", "Mary", "Patricia",
    "Doreen", "Gladys", "Irene", "Florence", "Elsie", "Lillian", "Betty", "Mabel",
    "Hilda", "Agnes", "Winnie", "Ethel", "Olive", "Lily", "Nora", "Annie", "Ruby",
    "Ivy", "Muriel", "Beatrice", "Constance", "Winifred", "Ada", "Alice", "Phyllis",
    "Violet", "Edna", "May", "Rose", "Grace", "Audrey", "Joan", "Beryl", "Sylvia",
    "Doris", "Eva", "Parveen", "Surinder", "Gurpreet", "Sunita", "Kavita", "Anita",
    "Indira", "Meena", "Usha", "Savita", "Geeta", "Seema", "Gloria", "Hyacinth",
    "Beverley", "Claudette", "Yvonne", "Paulette", "Enid", "Esther", "Eunice",
    "Priya", "Nirmala", "Vimla", "Pushpa", "Kamla", "Millicent", "Dorcas", "Delroy",
    "Harriet", "Mildred", "Gertrude", "Frances", "Josephine", "Eleanor", "Evelyn",
]
_male_first = [
    "James", "Harold", "Arthur", "Ronald", "Kenneth", "Frank", "Stanley", "Herbert",
    "Norman", "Ernest", "Leslie", "Clifford", "Reginald", "Dennis", "Ray", "Frederick",
    "Cecil", "Percy", "Walter", "Sidney", "Gordon", "Leonard", "Alfred", "Bert", "Wilfred",
    "Albert", "George", "William", "Thomas", "Edward", "Henry", "Charles", "Robert",
    "Eric", "Geoffrey", "Colin", "Graham", "Derek", "Trevor", "Keith", "Roger", "Brian",
    "Rajinder", "Amarjit", "Sanjay", "Vijay", "Anil", "Sunil", "Gurinder", "Mohan",
    "Suresh", "Ramesh", "Devinder", "Surjit", "Balwinder", "Winston", "Errol", "Neville",
    "Carlton", "Desmond", "Leroy", "Victor", "Cyril", "Lionel", "Dudley", "Oswald",
    "Jagdish", "Mahesh", "Dinesh", "Harjinder", "Baldev", "Kulwant", "Paramjit",
    "Bernard", "Reginald", "Douglas", "Maurice", "Lawrence", "Vincent", "Cornelius",
]
_last_names = [
    "Thompson", "Wilson", "Clarke", "Patel", "Brown", "Singh", "Jackson", "Ali",
    "Morris", "Roberts", "Khan", "Taylor", "Ahmed", "Jones", "Green", "Wright",
    "Evans", "Shah", "Hill", "Walker", "Wood", "Hughes", "Price", "Lee", "Parker",
    "Turner", "Cooper", "Mitchell", "Ward", "Phillips", "Campbell", "Brooks", "Kelly",
    "Bennett", "Collins", "Powell", "Richardson", "Cox", "Russell", "Gray", "Holmes",
    "Stevens", "Palmer", "Mason", "Butler", "Hart", "Lloyd", "Foster", "Dixon",
    "Chapman", "Sharma", "Gupta", "Begum", "Hussain", "Mistry", "Williams", "Johnson",
    "Smith", "Davies", "Owen", "Thomas", "Morgan", "Edwards", "Lewis", "Harris",
    "Clark", "Robinson", "White", "Martin", "Hall", "Young", "King", "Scott",
    "Nelson", "Carter", "Kaur", "Akhtar", "Rashid", "Mahmood", "McDonald", "Fraser",
    "Grant", "Stewart", "Murray", "Douglas", "Reid", "Hamilton", "Watson", "Morrison",
    "Black", "Henderson", "Ferguson", "Patterson", "Barnes", "Howard", "Griffin",
    "Okafor", "Mensah", "Asante", "Boateng", "Nwosu", "Adeyemi", "James", "Samuels",
    "Bryant", "Hudson", "Fleming", "Gordon", "Barker", "Bishop", "Nash", "Holt",
]


def _generate_names(n, seed=123):
    """Generate n unique full names. Indices 0-4 are fixed showcase cases."""
    fixed = [
        "Margaret Thompson", "James Wilson", "Dorothy Clarke",
        "Harold Patel", "Edith Brown",
    ]
    rng = np.random.RandomState(seed)
    # ~60% female reflects UK domiciliary care demographics
    all_first = _female_first * 3 + _male_first * 2
    names = list(fixed)
    used = set(fixed)
    while len(names) < n:
        first = rng.choice(all_first)
        last = rng.choice(_last_names)
        name = f"{first} {last}"
        if name not in used:
            names.append(name)
            used.add(name)
    return names[:n]


n = N
names = _generate_names(n)

# ── Age distribution (proportions match original: 16/44/30/10%) ──────────
ages = np.concatenate([
    np.random.randint(72, 78, 64),
    np.random.randint(78, 85, 176),
    np.random.randint(85, 92, 120),
    np.random.randint(92, 98, 40),
])
np.random.shuffle(ages)

# ── Care needs categories ────────────────────────────────────────────────
care_needs = np.random.choice(
    ["personal care", "dementia support", "mobility assistance", "medication management"],
    n, p=[0.40, 0.22, 0.23, 0.15]
)

# ── Visit patterns ───────────────────────────────────────────────────────
expected_visits = np.random.choice([7, 7, 10, 10, 10, 14, 14, 14, 14, 14], n)

# ═══════════════════════════════════════════════════════════════════════════
# Independent risk signals — each varies on its own axis
# ═══════════════════════════════════════════════════════════════════════════

# Missed visits
missed_chance = np.random.random(n)
missed = np.zeros(n, dtype=int)
missed[missed_chance > 0.80] = np.random.randint(3, 6, (missed_chance > 0.80).sum())
missed[(missed_chance > 0.55) & (missed_chance <= 0.80)] = np.random.randint(1, 4, ((missed_chance > 0.55) & (missed_chance <= 0.80)).sum())
missed[(missed_chance > 0.30) & (missed_chance <= 0.55)] = np.random.randint(0, 2, ((missed_chance > 0.30) & (missed_chance <= 0.55)).sum())
missed = np.minimum(missed, expected_visits)
actual_visits = expected_visits - missed

# Visit duration
duration_factor = np.random.random(n)
avg_duration = np.where(
    duration_factor > 0.75, np.random.uniform(15, 24, n),
    np.where(
        duration_factor > 0.40, np.random.uniform(24, 35, n),
        np.random.uniform(32, 50, n)
    )
)

# Note sentiment
sentiment_factor = np.random.random(n)
sentiment = np.where(
    sentiment_factor > 0.78, np.random.uniform(0.12, 0.38, n),
    np.where(
        sentiment_factor > 0.55, np.random.uniform(0.35, 0.58, n),
        np.where(
            sentiment_factor > 0.30, np.random.uniform(0.55, 0.75, n),
            np.random.uniform(0.72, 0.98, n)
        )
    )
)

# Days since incident
incident_factor = np.random.random(n)
days_since_incident = np.where(
    incident_factor > 0.82, np.random.randint(2, 20, n),
    np.where(
        incident_factor > 0.60, np.random.randint(15, 60, n),
        np.where(
            incident_factor > 0.35, np.random.randint(45, 180, n),
            np.random.randint(120, 400, n)
        )
    )
)

# Weight and mood flags
weight_flag = (np.random.random(n) > 0.72).astype(int)
mood_flag = (np.random.random(n) > 0.58).astype(int)

# ── Target: hospitalisation within 30 days ───────────────────────────────
hosp_score = (
    (missed / np.maximum(expected_visits, 1)) * 0.22 +
    (1 - sentiment) * 0.18 +
    weight_flag * 0.12 +
    mood_flag * 0.10 +
    (1 - avg_duration / 50) * 0.08 +
    (1 - days_since_incident / 400) * 0.10 +
    (ages / 100) * 0.08 +
    np.random.uniform(-0.08, 0.08, n)
)

# ~32% hospitalisation rate
hospitalised = (hosp_score > np.percentile(hosp_score, 68)).astype(int)

# ── Overrides for named showcase cases ───────────────────────────────────
# Margaret Thompson (0): high-risk, multiple active concerns
ages[0] = 79
care_needs[0] = "personal care"
expected_visits[0] = 14
missed[0] = 4
actual_visits[0] = 10
avg_duration[0] = 22.5
sentiment[0] = 0.22
days_since_incident[0] = 8
weight_flag[0] = 1
mood_flag[0] = 1
hospitalised[0] = 1

# James Wilson (1): medium-high risk — missed visits but OK mood
missed[1] = 3
sentiment[1] = 0.42
weight_flag[1] = 0
mood_flag[1] = 1
avg_duration[1] = 20.0
days_since_incident[1] = 25
hospitalised[1] = 1

# Dorothy Clarke (2): low risk — stable across the board
missed[2] = 0
sentiment[2] = 0.88
weight_flag[2] = 0
mood_flag[2] = 0
avg_duration[2] = 42.0
days_since_incident[2] = 210
hospitalised[2] = 0

# Harold Patel (3): medium risk — bad GP signals but OK care visits
missed[3] = 1
sentiment[3] = 0.62
weight_flag[3] = 1
mood_flag[3] = 0
avg_duration[3] = 30.0
days_since_incident[3] = 55
hospitalised[3] = 0

# Edith Brown (4): rising risk — mood and weight declining
missed[4] = 1
sentiment[4] = 0.48
weight_flag[4] = 1
mood_flag[4] = 1
avg_duration[4] = 28.0
days_since_incident[4] = 40
hospitalised[4] = 0

# ── Build DataFrame ──────────────────────────────────────────────────────
df = pd.DataFrame({
    "user_id": [f"SU{str(i+1).zfill(3)}" for i in range(n)],
    "name": names,
    "age": ages,
    "care_needs": care_needs,
    "visits_last_7_days": actual_visits.astype(int),
    "expected_visits_7_days": expected_visits.astype(int),
    "missed_visits_7_days": missed.astype(int),
    "avg_visit_duration_mins": np.round(avg_duration, 1),
    "note_sentiment_score": np.round(sentiment, 2),
    "days_since_last_incident": days_since_incident.astype(int),
    "weight_change_flag": weight_flag.astype(int),
    "mood_decline_flag": mood_flag.astype(int),
    "hospitalised_30d": hospitalised.astype(int)
})

df.to_csv("data/care_visits.csv", index=False)

print("=" * 60)
print("Riskweave — Care Visit Data Generated (v3 — 400 users)")
print("=" * 60)
print(f"Total service users: {n}")
print(f"Hospitalised within 30 days: {hospitalised.sum()} ({hospitalised.mean()*100:.0f}%)")
print(f"Average age: {ages.mean():.0f}")
print(f"Average missed visits: {missed.mean():.1f}")
print(f"Average visit duration: {avg_duration.mean():.0f} mins")
print(f"Average sentiment: {sentiment.mean():.2f}")
print()
print("Margaret Thompson (SU001):")
print(f"  Age: {ages[0]}, Missed: {missed[0]}, Sentiment: {sentiment[0]:.2f}")
print(f"  Weight flag: {weight_flag[0]}, Mood flag: {mood_flag[0]}")
print(f"  Hospitalised: YES")
print()
print(f"Hospitalisation distribution:")
print(f"  Hospitalised: {hospitalised.sum()}")
print(f"  Not hospitalised: {(1-hospitalised).sum()}")
