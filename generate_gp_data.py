"""
Riskweave — Synthetic GP/Clinical Signal Data Generator (v3)
============================================================
UPDATED: Scales to 400 service users.
Each GP signal varies independently from care signals.
A person can have good care visits but bad GP contact, or vice versa.
"""

import pandas as pd
import numpy as np

np.random.seed(99)  # Different seed from care data — signals are independent
N = 400
n = N

user_ids = [f"SU{str(i+1).zfill(3)}" for i in range(n)]

# ═══════════════════════════════════════════════════════════════════════════
# Each signal varies independently — NOT driven by one risk_factor
# ═══════════════════════════════════════════════════════════════════════════

# Days since GP contact
gp_chance = np.random.random(n)
days_since_gp = np.where(
    gp_chance > 0.78, np.random.randint(50, 120, n),
    np.where(
        gp_chance > 0.50, np.random.randint(25, 55, n),
        np.where(
            gp_chance > 0.25, np.random.randint(10, 28, n),
            np.random.randint(2, 14, n)
        )
    )
)

# Active conditions
conditions_base = np.random.random(n)
active_conditions = np.where(
    conditions_base > 0.75, np.random.randint(4, 7, n),
    np.where(
        conditions_base > 0.40, np.random.randint(2, 5, n),
        np.random.randint(0, 3, n)
    )
)

# Recent GP referral
referral_chance = np.random.random(n)
recent_referral = (referral_chance > 0.55).astype(int)

# Medication collection
med_chance = np.random.random(n)
medication_collected = np.where(med_chance > 0.72, 0, 1).astype(int)

# Blood pressure flag
bp_chance = np.random.random(n)
bp_flag = (bp_chance > 0.55).astype(int)

# UTI risk
uti_chance = np.random.random(n)
uti_risk = (uti_chance > 0.75).astype(int)

# ── Overrides for named showcase cases ───────────────────────────────────
# Margaret Thompson (0): multiple GP concerns
days_since_gp[0] = 48
active_conditions[0] = 4
recent_referral[0] = 1
medication_collected[0] = 0
bp_flag[0] = 1
uti_risk[0] = 1

# James Wilson (1): bad GP contact, no meds
days_since_gp[1] = 62
medication_collected[1] = 0
active_conditions[1] = 3
bp_flag[1] = 1
uti_risk[1] = 0

# Dorothy Clarke (2): excellent GP contact, stable
days_since_gp[2] = 7
medication_collected[2] = 1
active_conditions[2] = 1
bp_flag[2] = 0
uti_risk[2] = 0

# Harold Patel (3): bad GP signals but OK care visits
days_since_gp[3] = 85
medication_collected[3] = 0
active_conditions[3] = 5
bp_flag[3] = 1
uti_risk[3] = 1

# Edith Brown (4): some GP concerns
days_since_gp[4] = 35
medication_collected[4] = 0
active_conditions[4] = 3
bp_flag[4] = 0
uti_risk[4] = 0

# ── Build DataFrame ──────────────────────────────────────────────────────
df = pd.DataFrame({
    "user_id": user_ids,
    "days_since_gp_contact": days_since_gp.astype(int),
    "active_conditions_count": active_conditions.astype(int),
    "recent_gp_referral": recent_referral.astype(int),
    "medication_collected_this_month": medication_collected.astype(int),
    "blood_pressure_flag": bp_flag.astype(int),
    "uti_risk_flag": uti_risk.astype(int)
})

df.to_csv("data/gp_signals.csv", index=False)

print("=" * 60)
print("Riskweave — GP Signal Data Generated (v3 — 400 users)")
print("=" * 60)
print(f"Total users: {n}")
print(f"Days since GP (mean): {days_since_gp.mean():.0f}")
print(f"Medication non-collection: {(1-medication_collected).mean()*100:.0f}%")
print(f"BP flagged: {bp_flag.sum()} users")
print(f"UTI risk: {uti_risk.sum()} users")
print()
print("Margaret (SU001): GP={}, Conditions={}, Meds={}, BP={}, UTI={}".format(
    days_since_gp[0], active_conditions[0],
    "NO" if not medication_collected[0] else "YES",
    "YES" if bp_flag[0] else "No",
    "YES" if uti_risk[0] else "No"
))
