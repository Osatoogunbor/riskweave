"""
Riskweave — Train Risk Prediction Model (v2)
============================================
IMPROVED: Produces a realistic SPECTRUM of risk scores (not binary 0/100).
Uses blended approach: tree model (40%) + logistic regression (60%).
Also runs a source ablation (care only / GP only / both) on the same split.

Run AFTER generate_care_data.py, generate_gp_data.py and generate_outcomes.py.
"""

import pandas as pd
import numpy as np
import pickle
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import roc_auc_score, classification_report
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

try:
    from xgboost import XGBClassifier
    USE_XGBOOST = True
    print("Using XGBoost (preferred)")
except ImportError:
    from sklearn.ensemble import GradientBoostingClassifier
    USE_XGBOOST = False
    print("XGBoost not found — using sklearn GradientBoosting")

try:
    import shap
    USE_SHAP = True
    print("SHAP loaded")
except ImportError:
    USE_SHAP = False
    print("SHAP not found — using rule-based explanations")

print()

# ── Load and merge ───────────────────────────────────────────────────────
print("=" * 60)
print("STEP 1: Loading and merging data")
print("=" * 60)
care = pd.read_csv("data/care_visits.csv")
gp = pd.read_csv("data/gp_signals.csv")
outcomes = pd.read_csv("data/outcomes.csv")
df = care.merge(gp, on="user_id", validate="one_to_one").merge(outcomes, on="user_id", validate="one_to_one")
print(f"  Merged: {len(df)} users, {df.shape[1]} columns")
print()

# ── Features ─────────────────────────────────────────────────────────────
feature_cols = [
    "age", "missed_visits_7_days", "avg_visit_duration_mins",
    "note_sentiment_score", "days_since_last_incident",
    "weight_change_flag", "mood_decline_flag",
    "days_since_gp_contact", "active_conditions_count",
    "recent_gp_referral", "medication_collected_this_month",
    "blood_pressure_flag", "uti_risk_flag"
]
care_feature_cols = [
    "missed_visits_7_days", "avg_visit_duration_mins",
    "note_sentiment_score", "days_since_last_incident",
    "weight_change_flag", "mood_decline_flag"
]
gp_feature_cols = [
    "days_since_gp_contact", "active_conditions_count",
    "recent_gp_referral", "medication_collected_this_month",
    "blood_pressure_flag", "uti_risk_flag"
]

X = df[feature_cols]
y = df["hospitalised_30d"]

print("=" * 60)
print("STEP 2: Training models")
print("=" * 60)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Tree model
if USE_XGBOOST:
    tree_model = XGBClassifier(n_estimators=100, max_depth=3, learning_rate=0.1,
                               reg_alpha=1.0, reg_lambda=2.0, random_state=42,
                               eval_metric="logloss")
else:
    tree_model = GradientBoostingClassifier(n_estimators=50, max_depth=3,
                                            learning_rate=0.1, random_state=42)
tree_model.fit(X_train, y_train)

# Logistic regression for calibrated probabilities
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_s = scaler.transform(X)
lr_model = LogisticRegression(random_state=42, C=0.5, max_iter=500)
lr_model.fit(X_train_s, y_train)

# Blend: 40% tree + 60% logistic
tree_proba = tree_model.predict_proba(X)[:, 1]
lr_proba = lr_model.predict_proba(X_s)[:, 1]
blended = 0.4 * tree_proba + 0.6 * lr_proba

# Evaluate
tree_test = tree_model.predict_proba(X_test)[:, 1]
lr_test = lr_model.predict_proba(scaler.transform(X_test))[:, 1]
blended_test = 0.4 * tree_test + 0.6 * lr_test
print(f"  Test set: {len(y_test)} users ({int(y_test.sum())} positive)")
print(f"  AUC-ROC: {roc_auc_score(y_test, blended_test):.3f}")
print(classification_report(y_test, (blended_test > 0.5).astype(int), zero_division=0))

# ── Source ablation ─────────────────────────────────────────────────────
# Same blend, same hyperparameters, same stratified split (random_state=42).
# Age is a demographic attribute available to both sources, so it is
# included in every variant.
print("=" * 60)
print("STEP 2b: Source ablation (test AUC-ROC)")
print("=" * 60)


def _blend_auc(X_tr, y_tr, X_te, y_te):
    if USE_XGBOOST:
        t = XGBClassifier(n_estimators=100, max_depth=3, learning_rate=0.1,
                          reg_alpha=1.0, reg_lambda=2.0, random_state=42,
                          eval_metric="logloss")
    else:
        t = GradientBoostingClassifier(n_estimators=50, max_depth=3,
                                       learning_rate=0.1, random_state=42)
    t.fit(X_tr, y_tr)
    sc = StandardScaler().fit(X_tr)
    lr = LogisticRegression(random_state=42, C=0.5, max_iter=500).fit(sc.transform(X_tr), y_tr)
    p = 0.4 * t.predict_proba(X_te)[:, 1] + 0.6 * lr.predict_proba(sc.transform(X_te))[:, 1]
    return roc_auc_score(y_te, p)


ablation = {
    "Care signals only": ["age"] + care_feature_cols,
    "GP signals only": ["age"] + gp_feature_cols,
    "Both combined": feature_cols,
}
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
print(f"  {'Variant':20s} {'Features':>8s} {'Test AUC':>9s}   5-fold CV AUC (mean ± sd)")
for name, cols in ablation.items():
    test_auc = _blend_auc(X_train[cols], y_train, X_test[cols], y_test)
    fold_aucs = [
        _blend_auc(X[cols].iloc[tr], y.iloc[tr], X[cols].iloc[te], y.iloc[te])
        for tr, te in cv.split(X, y)
    ]
    print(f"  {name:20s} {len(cols):8d} {test_auc:9.3f}   {np.mean(fold_aucs):.3f} ± {np.std(fold_aucs):.3f}")
print()

# ── Risk scores ──────────────────────────────────────────────────────────
print("=" * 60)
print("STEP 3: Scoring all users")
print("=" * 60)

df["risk_score"] = np.round(blended * 100, 1)

def risk_level(s):
    if s >= 70: return "URGENT"
    elif s >= 40: return "MONITOR"
    else: return "STABLE"

df["risk_level"] = df["risk_score"].apply(risk_level)

print(f"  URGENT (70+):    {(df['risk_score'] >= 70).sum()}")
print(f"  MONITOR (40-69): {((df['risk_score'] >= 40) & (df['risk_score'] < 70)).sum()}")
print(f"  STABLE (<40):    {(df['risk_score'] < 40).sum()}")
print(f"  Score range: {df['risk_score'].min():.1f} — {df['risk_score'].max():.1f}")
print(f"  Unique scores: {df['risk_score'].nunique()}")
print()

# ── Alert reasons ────────────────────────────────────────────────────────
print("=" * 60)
print("STEP 4: Generating explanations")
print("=" * 60)

feature_labels = {
    "missed_visits_7_days": "missed care visits this week",
    "note_sentiment_score": "concerning language in care notes",
    "medication_collected_this_month": "medication not collected from pharmacy",
    "days_since_gp_contact": "extended period without GP contact",
    "weight_change_flag": "unexplained weight loss observed",
    "mood_decline_flag": "declining mood and engagement",
    "blood_pressure_flag": "blood pressure reading of concern",
    "active_conditions_count": "multiple active health conditions",
    "days_since_last_incident": "recent incident on record",
    "avg_visit_duration_mins": "care visit durations shorter than expected",
    "recent_gp_referral": "recent GP referral (not yet actioned)",
    "age": "advanced age increases baseline risk",
    "uti_risk_flag": "urinary tract infection risk elevated"
}

explanations = []
for i in range(len(X)):
    row = X.iloc[i]
    reasons = []
    if row["missed_visits_7_days"] >= 2:
        reasons.append(f"{int(row['missed_visits_7_days'])} missed care visits this week")
    if row["note_sentiment_score"] < 0.40:
        reasons.append("concerning language in care notes")
    if row["medication_collected_this_month"] == 0:
        reasons.append("medication not collected from pharmacy")
    if row["days_since_gp_contact"] > 30:
        reasons.append(f"no GP contact in {int(row['days_since_gp_contact'])} days")
    if row["weight_change_flag"] == 1:
        reasons.append("unexplained weight loss observed")
    if row["mood_decline_flag"] == 1:
        reasons.append("declining mood and engagement")
    if row["blood_pressure_flag"] == 1:
        reasons.append("blood pressure concern")
    if row["uti_risk_flag"] == 1:
        reasons.append("UTI risk elevated")
    if row["avg_visit_duration_mins"] < 25:
        reasons.append("shorter visit durations noted")
    if row["active_conditions_count"] >= 4:
        reasons.append(f"{int(row['active_conditions_count'])} active health conditions")
    if row["days_since_last_incident"] < 30:
        reasons.append(f"recent incident ({int(row['days_since_last_incident'])} days ago)")
    if not reasons:
        reasons = ["No significant risk factors identified"]
    explanations.append("; ".join(reasons[:4]))

df["alert_reasons"] = explanations
print("  Done")
print()

# ── Signal sub-scores ────────────────────────────────────────────────────
X_care = X.copy()
for col in gp_feature_cols:
    X_care[col] = X_care[col].mean()
care_sub = 0.4 * tree_model.predict_proba(X_care)[:, 1] + 0.6 * lr_model.predict_proba(scaler.transform(X_care))[:, 1]
df["care_signal_score"] = np.round(care_sub * 100, 1)

X_gp = X.copy()
for col in care_feature_cols:
    X_gp[col] = X_gp[col].mean()
gp_sub = 0.4 * tree_model.predict_proba(X_gp)[:, 1] + 0.6 * lr_model.predict_proba(scaler.transform(X_gp))[:, 1]
df["gp_signal_score"] = np.round(gp_sub * 100, 1)

# ── Save ─────────────────────────────────────────────────────────────────
print("=" * 60)
print("STEP 5: Saving")
print("=" * 60)

output_cols = [
    "user_id", "name", "age", "care_needs",
    "visits_last_7_days", "expected_visits_7_days", "missed_visits_7_days",
    "avg_visit_duration_mins", "note_sentiment_score",
    "days_since_last_incident", "weight_change_flag", "mood_decline_flag",
    "days_since_gp_contact", "active_conditions_count", "recent_gp_referral",
    "medication_collected_this_month", "blood_pressure_flag", "uti_risk_flag",
    "hospitalised_30d", "risk_score", "risk_level", "alert_reasons",
    "care_signal_score", "gp_signal_score"
]
df[output_cols].to_csv("data/scored_users.csv", index=False)
pickle.dump(tree_model, open("model/risk_model.pkl", "wb"))
pickle.dump(scaler, open("model/scaler.pkl", "wb"))
pickle.dump(feature_cols, open("model/feature_cols.pkl", "wb"))

if USE_SHAP:
    print("  Building SHAP explainer...")
    explainer = shap.TreeExplainer(tree_model)
    pickle.dump(explainer, open("model/shap_explainer.pkl", "wb"))
    # Quick validation
    sv_sample = explainer.shap_values(X.iloc[:5])
    if isinstance(sv_sample, list):
        sv_sample = sv_sample[1]
    top_feat = feature_cols[int(np.abs(sv_sample).mean(axis=0).argmax())]
    print(f"  Top SHAP feature (mean |val|): {top_feat}")

print("  All files saved")
print()

# ── Results ──────────────────────────────────────────────────────────────
print("=" * 60)
print("TOP 15 BY RISK SCORE")
print("=" * 60)
top = df.nlargest(15, "risk_score")
for _, r in top.iterrows():
    print(f"  {r['name']:25s} Score: {r['risk_score']:5.1f}  Care: {r['care_signal_score']:5.1f}  GP: {r['gp_signal_score']:5.1f}  [{r['risk_level']}]")
    print(f"    {r['alert_reasons']}")

print()
print(f"Score stats: min={df['risk_score'].min():.1f}, median={df['risk_score'].median():.1f}, max={df['risk_score'].max():.1f}, unique={df['risk_score'].nunique()}")
print()
print("Done! Run: streamlit run app.py")