"""
Riskweave — Streamlit decision-support interface
================================================
Research prototype: federated machine learning architecture applied to
UK adult social care risk prediction. All data is synthetic.

Run with: streamlit run app.py
Opens in your browser at http://localhost:8501

Requires the data and model files produced by the pipeline scripts
(see README.md, Quickstart).
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import pickle
import os

# ═══════════════════════════════════════════════════════════════════════════
# PAGE CONFIG
# ═══════════════════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="Riskweave — Research Prototype",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ═══════════════════════════════════════════════════════════════════════════
# CUSTOM STYLING — Riskweave interface theme
# ═══════════════════════════════════════════════════════════════════════════
st.markdown("""
<style>
    /* Hide Streamlit default hamburger menu and footer */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}

    /* Branded top bar */
    .stApp::before {
        content: "Riskweave  —  Research prototype: federated risk prediction for UK adult social care";
        display: block;
        background: linear-gradient(90deg, #085041, #0F6E56);
        color: white;
        padding: 12px 24px;
        font-size: 14px;
        font-weight: 600;
        letter-spacing: 0.5px;
        position: fixed;
        top: 0;
        left: 0;
        right: 0;
        z-index: 999;
    }

    /* Push content below the branded bar */
    .block-container {
        padding-top: 3.5rem !important;
    }

    /* Better metric card styling */
    [data-testid="stMetric"] {
        background: #F5F9F7;
        border: 1px solid #E1F5EE;
        border-radius: 10px;
        padding: 15px 20px;
        box-shadow: 0 1px 3px rgba(0,0,0,0.05);
    }

    [data-testid="stMetricLabel"] {
        font-size: 13px !important;
        color: #4A4A4A !important;
        font-weight: 500 !important;
    }

    [data-testid="stMetricValue"] {
        font-size: 28px !important;
        color: #0F6E56 !important;
        font-weight: 700 !important;
    }

    /* Sidebar styling */
    [data-testid="stSidebar"] {
        background: #F5F9F7;
        border-right: 2px solid #E1F5EE;
    }

    /* Button styling */
    .stButton > button[kind="primary"] {
        background: #0F6E56;
        color: white;
        border: none;
        border-radius: 8px;
        padding: 10px 24px;
        font-weight: 600;
    }

    .stButton > button[kind="primary"]:hover {
        background: #085041;
    }

    /* Table styling */
    .stDataFrame {
        border-radius: 10px;
        overflow: hidden;
    }

    /* Better radio button styling in sidebar */
    [data-testid="stSidebar"] .stRadio > label {
        font-weight: 500;
    }
</style>
""", unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════════════════
# LOAD DATA
# ═══════════════════════════════════════════════════════════════════════════
@st.cache_data
def load_data():
    df = pd.read_csv("data/scored_users.csv")
    # Round risk scores to 1 decimal
    df["risk_score"] = df["risk_score"].round(1)
    df["care_signal_score"] = df["care_signal_score"].round(1)
    df["gp_signal_score"] = df["gp_signal_score"].round(1)

    # Fix alert reasons — regenerate from actual data values
    # (SHAP sometimes gives only one reason, so we supplement with rule-based)
    better_reasons = []
    for _, row in df.iterrows():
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
            reasons.append("blood pressure reading of concern")
        if row["uti_risk_flag"] == 1:
            reasons.append("urinary tract infection risk elevated")
        if row["avg_visit_duration_mins"] < 25:
            reasons.append("care visit durations shorter than expected")
        if row["active_conditions_count"] >= 4:
            reasons.append("multiple active health conditions")
        if row["days_since_last_incident"] < 30:
            reasons.append(f"recent incident ({int(row['days_since_last_incident'])} days ago)")

        if not reasons:
            reasons = ["No significant risk factors identified"]
        better_reasons.append("; ".join(reasons[:4]))

    df["alert_reasons"] = better_reasons
    return df.sort_values("risk_score", ascending=False).reset_index(drop=True)

@st.cache_data
def load_history():
    try:
        h = pd.read_csv("data/risk_history.csv")
        h["date"] = pd.to_datetime(h["date"])
        return h
    except FileNotFoundError:
        return None

@st.cache_resource
def load_shap_explainer():
    try:
        return pickle.load(open("model/shap_explainer.pkl", "rb"))
    except Exception:
        return None

# Feature column order must match train_model.py
_FEATURE_COLS = [
    "age", "missed_visits_7_days", "avg_visit_duration_mins",
    "note_sentiment_score", "days_since_last_incident",
    "weight_change_flag", "mood_decline_flag",
    "days_since_gp_contact", "active_conditions_count",
    "recent_gp_referral", "medication_collected_this_month",
    "blood_pressure_flag", "uti_risk_flag",
]
_FEATURE_LABELS = {
    "age": "Age",
    "missed_visits_7_days": "Missed visits (7 days)",
    "avg_visit_duration_mins": "Avg visit duration (mins)",
    "note_sentiment_score": "Care note sentiment",
    "days_since_last_incident": "Days since last incident",
    "weight_change_flag": "Weight loss flag",
    "mood_decline_flag": "Mood decline flag",
    "days_since_gp_contact": "Days since GP contact",
    "active_conditions_count": "Active conditions",
    "recent_gp_referral": "Recent GP referral",
    "medication_collected_this_month": "Medication collected",
    "blood_pressure_flag": "Blood pressure flag",
    "uti_risk_flag": "UTI risk flag",
}

def _get_openai_api_key():
    """Return the OpenAI API key, or None if it is not configured.

    The key is never stored in code. It is read, in order, from:
      1. the OPENAI_API_KEY environment variable
      2. a local .env file next to app.py (git-ignored)
      3. Streamlit secrets (.streamlit/secrets.toml, git-ignored)
    """
    key = os.environ.get("OPENAI_API_KEY", "").strip()
    if key:
        return key

    env_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")
    if os.path.exists(env_path):
        with open(env_path, encoding="utf-8") as f:
            for line in f:
                name, sep, value = line.strip().partition("=")
                if sep and name.strip() == "OPENAI_API_KEY":
                    value = value.strip().strip('"').strip("'")
                    if value:
                        return value

    try:
        key = st.secrets.get("OPENAI_API_KEY")
    except Exception:  # no secrets.toml present
        key = None
    return key or None


df = load_data()
history = load_history()
shap_explainer = load_shap_explainer()

# ═══════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ═══════════════════════════════════════════════════════════════════════════
st.sidebar.markdown("## Riskweave")
st.sidebar.markdown("**Research prototype**")
st.sidebar.markdown("*Risk prediction for UK adult social care*")
st.sidebar.markdown("---")

page = st.sidebar.radio(
    "Navigate",
    ["Dashboard", "Service User Detail", "Care Plan Assistant", "Architecture", "About Riskweave"],
    index=0
)

st.sidebar.markdown("---")
st.sidebar.markdown("**Data sources in this prototype:**")
st.sidebar.markdown("• Care provider visit logs")
st.sidebar.markdown("• GP / clinical signals")
st.sidebar.markdown("")
st.sidebar.markdown("*All data is synthetic.*")
st.sidebar.markdown("*No real patient data is used.*")

# ═══════════════════════════════════════════════════════════════════════════
# PAGE 1: DASHBOARD
# ═══════════════════════════════════════════════════════════════════════════
if page == "Dashboard":
    st.title("Population Risk Dashboard")
    st.markdown("Risk scores for all synthetic service users, ranked by modelled probability of hospitalisation within 30 days.")
    st.markdown("")

    # ── KPI Cards ─────────────────────────────────────────────────────────
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Total service users", len(df))
    with col2:
        urgent = len(df[df["risk_score"] >= 70])
        st.metric("Urgent (70+)", urgent)
    with col3:
        monitor = len(df[(df["risk_score"] >= 40) & (df["risk_score"] < 70)])
        st.metric("Monitor (40-69)", monitor)
    with col4:
        stable = len(df[df["risk_score"] < 40])
        st.metric("Stable (<40)", stable)

    st.markdown("---")

    tab1, tab2 = st.tabs(["All Service Users", "Deteriorating This Week"])

    # ── Tab 1: Population table ───────────────────────────────────────────
    with tab1:
        col_filter, col_search = st.columns([1, 2])
        with col_filter:
            threshold = st.slider("Show risk score above:", 0, 100, 0, step=5)
        with col_search:
            search = st.text_input("Search by name:", "")

        filtered = df[df["risk_score"] >= threshold]
        if search:
            filtered = filtered[filtered["name"].str.contains(search, case=False, na=False)]

        st.markdown(f"**Showing {len(filtered)} of {len(df)} service users**")

        display_df = filtered[["name", "age", "care_needs", "risk_score", "risk_level", "alert_reasons"]].copy()
        display_df.columns = ["Name", "Age", "Care needs", "Risk score", "Level", "Alert reasons"]

        def highlight_risk(row):
            score = row["Risk score"]
            if score >= 70:
                return ["background-color: #FCEBEB"] * len(row)
            elif score >= 40:
                return ["background-color: #FAEEDA"] * len(row)
            else:
                return ["background-color: #E1F5EE"] * len(row)

        styled = display_df.style.apply(highlight_risk, axis=1)
        st.dataframe(styled, use_container_width=True, height=450)

        st.markdown("---")
        st.markdown("### How scores are calculated")
        st.markdown("""
        Riskweave combines signals from **two data sources** to produce each risk score:

        | Signal source | Organisation | What it measures |
        |---|---|---|
        | Care visit signals | Care provider | Missed visits, visit duration, carer note sentiment, weight/mood changes |
        | GP / clinical signals | GP practice | Days since GP contact, medication collection, blood pressure, UTI risk, conditions count |

        **In this prototype**, a single model is trained centrally on all 13 features. The per-source
        sub-scores are estimated by holding the other source's features at their population mean.
        This simulates a federated design, in which each source would score its own data inside its
        own secure environment and only scores would travel to the aggregation engine. Independent
        local models and federated training are future work.
        """)

    # ── Tab 2: Deteriorating this week ────────────────────────────────────
    with tab2:
        if history is None:
            st.info("Run generate_history.py to enable deterioration tracking.")
        else:
            today_dt = history["date"].max()
            week_ago = today_dt - pd.Timedelta(days=7)
            s_today = history[history["date"] == today_dt].set_index("user_id")["risk_score"]
            s_week  = history[history["date"] == week_ago].set_index("user_id")["risk_score"]
            delta = (s_today - s_week).reset_index()
            delta.columns = ["user_id", "change_7d"]
            df_delta = df.merge(delta, on="user_id", how="left")
            df_delta["change_7d"] = df_delta["change_7d"].fillna(0).round(1)

            week_scores = s_week.reindex(df_delta["user_id"].values).values
            newly_urgent_n = int(((df_delta["risk_score"].values >= 70) & (week_scores < 70)).sum())
            rising_10_n    = int((df_delta["change_7d"] >= 10).sum())

            kc1, kc2, kc3 = st.columns(3)
            with kc1:
                st.metric("Newly URGENT this week", newly_urgent_n,
                          help="Were below 70 last week; crossed threshold since then")
            with kc2:
                st.metric("Rising 10+ pts in 7 days", rising_10_n)
            with kc3:
                max_rise = df_delta["change_7d"].max()
                top_riser = df_delta.loc[df_delta["change_7d"].idxmax(), "name"]
                st.metric("Biggest 7-day rise", f"+{max_rise:.0f} pts",
                          help=f"{top_riser}")

            st.markdown("---")

            rising_df = (
                df_delta[df_delta["change_7d"] > 0]
                .sort_values("change_7d", ascending=False)
                .head(20)
            )

            bar_colors_rise = [
                "#E24B4A" if s >= 70 else "#BA7517" if s >= 40 else "#0F6E56"
                for s in rising_df["risk_score"]
            ]
            fig_rise = go.Figure(go.Bar(
                x=rising_df["change_7d"],
                y=rising_df["name"],
                orientation="h",
                marker_color=bar_colors_rise,
                text=[f"+{v:.0f}" for v in rising_df["change_7d"]],
                textposition="outside",
                hovertemplate="<b>%{y}</b><br>7-day rise: +%{x:.1f} pts<br>Current score: "
                              + rising_df["risk_score"].astype(str).tolist()[0] + "<extra></extra>",
            ))
            fig_rise.update_layout(
                title="Top 20 fastest-deteriorating service users — last 7 days",
                xaxis_title="Risk score increase (points, last 7 days)",
                height=520,
                margin=dict(t=50, l=210, r=80, b=50),
                plot_bgcolor="rgba(0,0,0,0)",
                paper_bgcolor="rgba(0,0,0,0)",
                showlegend=False,
            )
            fig_rise.update_xaxes(showgrid=True, gridcolor="rgba(200,200,200,0.3)")
            fig_rise.update_yaxes(showgrid=False, autorange="reversed")
            st.plotly_chart(fig_rise, use_container_width=True)

            tbl_rise = rising_df[["name", "risk_score", "change_7d", "risk_level", "alert_reasons"]].copy()
            tbl_rise.columns = ["Name", "Current score", "+7d change", "Level", "Alert reasons"]
            tbl_rise["+7d change"] = tbl_rise["+7d change"].apply(lambda x: f"+{x:.1f}")

            def highlight_riser(row):
                score = row["Current score"]
                if score >= 70:
                    return ["background-color: #FCEBEB"] * len(row)
                elif score >= 40:
                    return ["background-color: #FAEEDA"] * len(row)
                else:
                    return ["background-color: #E1F5EE"] * len(row)

            st.dataframe(tbl_rise.style.apply(highlight_riser, axis=1), use_container_width=True)
            st.info(
                "Red rows = currently URGENT.  Orange = MONITOR.  "
                "Focus first on any service user who newly crossed the 70-point threshold this week — "
                "they have just entered crisis territory."
            )

# ═══════════════════════════════════════════════════════════════════════════
# PAGE 2: SERVICE USER DETAIL
# ═══════════════════════════════════════════════════════════════════════════
elif page == "Service User Detail":
    st.title("Service User Profile")

    # ── User selector ─────────────────────────────────────────────────────
    # Default to Margaret Thompson
    default_idx = df[df["name"] == "Margaret Thompson"].index[0] if "Margaret Thompson" in df["name"].values else 0
    selected = st.selectbox(
        "Select service user:",
        df["name"].tolist(),
        index=int(default_idx)
    )
    user = df[df["name"] == selected].iloc[0]

    # ── Header with risk score ────────────────────────────────────────────
    col1, col2, col3 = st.columns([2, 1, 1])
    with col1:
        st.markdown(f"### {user['name']}")
        st.markdown(f"**Age:** {user['age']}  |  **Care needs:** {user['care_needs']}  |  **ID:** {user['user_id']}")
    with col2:
        st.metric("Risk score", f"{user['risk_score']:.0f} / 100")
    with col3:
        if user["risk_score"] >= 70:
            st.error(f"{user['risk_level']} — Welfare call recommended today")
        elif user["risk_score"] >= 40:
            st.warning(f"{user['risk_level']} — Review care plan this week")
        else:
            st.success(f"{user['risk_level']} — No immediate action needed")

    st.markdown("---")

    # ── Alert reasons ─────────────────────────────────────────────────────
    st.markdown("### Why this person is flagged")
    reasons = user["alert_reasons"].split("; ")
    for reason in reasons:
        if reason != "No significant risk factors identified":
            st.markdown(f"- **{reason}**")
        else:
            st.markdown(f"- {reason}")

    st.markdown("---")

    # ── Signal breakdown ──────────────────────────────────────────────────
    st.markdown("### Signal breakdown by source")

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("#### Care provider signals")
        st.markdown(f"**Signal score: {user['care_signal_score']:.0f}**")
        st.markdown("")

        metrics = {
            "Visits this week": f"{int(user['visits_last_7_days'])} of {int(user['expected_visits_7_days'])} expected",
            "Missed visits": f"{int(user['missed_visits_7_days'])}",
            "Avg visit duration": f"{user['avg_visit_duration_mins']:.0f} minutes",
            "Note sentiment": f"{user['note_sentiment_score']:.2f}",
            "Weight concern": "Yes" if user["weight_change_flag"] else "No",
            "Mood decline": "Yes" if user["mood_decline_flag"] else "No",
            "Days since incident": f"{int(user['days_since_last_incident'])}"
        }
        for label, value in metrics.items():
            st.markdown(f"• **{label}:** {value}")

    with col2:
        st.markdown("#### GP / clinical signals")
        st.markdown(f"**Signal score: {user['gp_signal_score']:.0f}**")
        st.markdown("")

        gp_metrics = {
            "Days since GP contact": f"{int(user['days_since_gp_contact'])}",
            "Active conditions": f"{int(user['active_conditions_count'])}",
            "Recent GP referral": "Yes" if user["recent_gp_referral"] else "No",
            "Medication collected": "Yes" if user["medication_collected_this_month"] else "No",
            "Blood pressure flag": "Yes" if user["blood_pressure_flag"] else "No",
            "UTI risk": "Yes" if user["uti_risk_flag"] else "No"
        }
        for label, value in gp_metrics.items():
            st.markdown(f"• **{label}:** {value}")

    st.markdown("---")

    # ── SHAP explainability ───────────────────────────────────────────────
    st.markdown("### Explainability: what is driving this risk score")

    if shap_explainer is not None:
        try:
            user_X = df[df["user_id"] == user["user_id"]][_FEATURE_COLS]
            sv_raw = shap_explainer.shap_values(user_X)
            # Some SHAP versions return a list [class0, class1] for binary classifiers
            sv = sv_raw[1][0] if isinstance(sv_raw, list) else sv_raw[0]

            labels = [_FEATURE_LABELS.get(c, c) for c in _FEATURE_COLS]
            order = np.argsort(np.abs(sv))
            sv_s = sv[order]
            lbl_s = [labels[i] for i in order]
            bar_colors = ["#E24B4A" if v > 0 else "#0F6E56" for v in sv_s]

            fig_shap = go.Figure(go.Bar(
                x=sv_s,
                y=lbl_s,
                orientation="h",
                marker_color=bar_colors,
                hovertemplate="<b>%{y}</b><br>SHAP: %{x:+.4f}<extra></extra>",
            ))
            fig_shap.update_layout(
                xaxis_title="SHAP value  (positive = pushes risk up,  negative = pulls risk down)",
                height=440,
                margin=dict(t=10, l=220, r=60, b=50),
                plot_bgcolor="rgba(0,0,0,0)",
                paper_bgcolor="rgba(0,0,0,0)",
                showlegend=False,
            )
            fig_shap.update_xaxes(
                showgrid=True, gridcolor="rgba(200,200,200,0.3)",
                zeroline=True, zerolinewidth=2, zerolinecolor="#AAAAAA",
            )
            fig_shap.update_yaxes(showgrid=False)
            st.plotly_chart(fig_shap, use_container_width=True)
            st.caption(
                "Red bars = features increasing crisis risk for this person. "
                "Green bars = features reducing it. "
                "Bar length = strength of influence. "
                "Based on SHAP TreeExplainer applied to the XGBoost component of the blended model."
            )
        except Exception as e:
            st.info(f"SHAP visualisation unavailable: {e}")
    else:
        st.info("SHAP explainer not found. Run train_model.py to regenerate it.")

    st.markdown("---")

    # ── 14-day trend chart ────────────────────────────────────────────────
    st.markdown("### 14-day risk score trend")

    # Build trend from stored history (last 14 days)
    if history is not None:
        user_hist = (
            history[history["user_id"] == user["user_id"]]
            .sort_values("date")
            .tail(14)
        )
        trend = user_hist["risk_score"].tolist()
        days_labels = (
            user_hist["date"]
            .dt.strftime("%d %b")
            .str.lstrip("0")
            .tolist()
        )
        days_labels[-1] = "Today"
    else:
        # Fallback: random seed-stable generation (history file not found)
        np.random.seed(abs(hash(selected)) % (2**31))
        current = user["risk_score"]
        start_score = max(15, current - np.random.randint(20, 40))
        trend = list(np.linspace(start_score, current, 14) + np.random.normal(0, 3, 14))
        trend[-1] = current
        trend = [max(0, min(100, t)) for t in trend]
        days_labels = [f"Day {14-i}" for i in range(14)]
        days_labels[-1] = "Today"

    fig = go.Figure()

    # Add threshold zones as background
    fig.add_hrect(y0=70, y1=100, fillcolor="rgba(252, 235, 235, 0.4)", line_width=0)
    fig.add_hrect(y0=40, y1=70, fillcolor="rgba(250, 238, 218, 0.3)", line_width=0)
    fig.add_hrect(y0=0, y1=40, fillcolor="rgba(225, 245, 238, 0.3)", line_width=0)

    # Add threshold lines
    fig.add_hline(y=70, line_dash="dash", line_color="#E24B4A", line_width=1,
                  annotation_text="Urgent threshold (70)", annotation_position="right")
    fig.add_hline(y=40, line_dash="dash", line_color="#BA7517", line_width=1,
                  annotation_text="Monitor threshold (40)", annotation_position="right")

    # Add the score line
    fig.add_trace(go.Scatter(
        x=days_labels,
        y=trend,
        mode="lines+markers",
        line=dict(color="#534AB7", width=3),
        marker=dict(size=8, color="#534AB7"),
        name="Risk score",
        hovertemplate="<b>%{x}</b><br>Risk score: %{y:.0f}<extra></extra>"
    ))

    fig.update_layout(
        xaxis_title="",
        yaxis_title="Risk score",
        yaxis=dict(range=[0, 105]),
        height=380,
        margin=dict(t=20, l=50, r=120, b=50),
        showlegend=False,
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)"
    )
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(showgrid=True, gridcolor="rgba(200,200,200,0.3)")

    st.plotly_chart(fig, use_container_width=True)

    st.info("""
    **How to read this chart:** The purple line shows how this person's combined risk score
    has changed over the past 14 days. A rising score means the person's signals are deteriorating.
    When the score crosses the red dashed line (70), an URGENT alert is generated.
    """)

# ═══════════════════════════════════════════════════════════════════════════
# PAGE 3: AI CARE PLAN
# ═══════════════════════════════════════════════════════════════════════════
elif page == "Care Plan Assistant":
    st.title("Care Plan Assistant")
    st.markdown("Generate a suggested care plan update based on current risk signals. The AI drafts the plan — **a qualified care coordinator reviews and approves it.**")
    st.markdown("---")

    # Select user
    urgent_users = df[df["risk_score"] >= 50]["name"].tolist()
    all_users = df["name"].tolist()
    default_list = urgent_users if urgent_users else all_users

    selected = st.selectbox(
        "Select service user (showing higher-risk users first):",
        default_list,
        index=0
    )
    user = df[df["name"] == selected].iloc[0]

    # Show current status
    col1, col2 = st.columns([1, 1])
    with col1:
        st.markdown(f"**{user['name']}** — Age {user['age']}")
        st.markdown(f"Risk score: **{user['risk_score']:.0f}** ({user['risk_level']})")
    with col2:
        st.markdown(f"**Alert reasons:**")
        st.markdown(f"{user['alert_reasons']}")

    st.markdown("---")

    # Generate button
    if st.button("Generate care plan update", type="primary"):

        # Build the prompt
        prompt = f"""You are a senior adult social care coordinator in England.
You are writing a care plan update for a service user under the UK Care Act 2014.

SERVICE USER DETAILS:
- Name: {user['name']}
- Age: {user['age']}
- Primary care needs: {user['care_needs']}
- Current risk score: {user['risk_score']:.0f} out of 100 (URGENT if above 70)

CARE PROVIDER SIGNALS (from domiciliary care visit data):
- Scheduled visits this week: {int(user['expected_visits_7_days'])}
- Actual visits completed: {int(user['visits_last_7_days'])}
- Missed visits: {int(user['missed_visits_7_days'])}
- Average visit duration: {user['avg_visit_duration_mins']:.0f} minutes
- Care note sentiment score: {user['note_sentiment_score']:.2f} (0=very concerning, 1=positive)
- Weight loss observed: {'Yes' if user['weight_change_flag'] else 'No'}
- Mood decline noted: {'Yes' if user['mood_decline_flag'] else 'No'}
- Days since last incident: {int(user['days_since_last_incident'])}

GP / CLINICAL SIGNALS:
- Days since last GP contact: {int(user['days_since_gp_contact'])}
- Active long-term conditions: {int(user['active_conditions_count'])}
- Recent GP referral: {'Yes' if user['recent_gp_referral'] else 'No'}
- Medication collected this month: {'Yes' if user['medication_collected_this_month'] else 'No'}
- Blood pressure flag: {'Yes' if user['blood_pressure_flag'] else 'No'}
- UTI risk flag: {'Yes' if user['uti_risk_flag'] else 'No'}

ALERT REASONS: {user['alert_reasons']}

Write a care plan update that includes:
1. CURRENT CONCERN SUMMARY (2-3 sentences describing what the data shows)
2. IMMEDIATE ACTIONS (specific steps to take in the next 48 hours)
3. CARE PACKAGE ADJUSTMENTS (changes to the ongoing care plan)
4. REFERRALS AND ESCALATION (any referrals that should be made)

Write in professional but accessible English.
Use language aligned with the Care Act 2014 and CQC inspection standards.
Do not use technical jargon. This will be read by a care coordinator, not a doctor."""

        api_key = _get_openai_api_key()
        if not api_key:
            st.error("""
            **OpenAI API key not found.**

            The care-plan assistant needs an OpenAI API key. The rest of the dashboard works without one.

            **Option 1 (local):** copy `.env.example` to `.env` and set `OPENAI_API_KEY=` to your key,
            or set the `OPENAI_API_KEY` environment variable. Then restart Streamlit.

            **Option 2 (deployment):** add `OPENAI_API_KEY` to `.streamlit/secrets.toml`.

            Never commit `.env` or `secrets.toml`; both are listed in `.gitignore`.
            """)
            st.stop()

        try:
            from openai import OpenAI

            client = OpenAI(api_key=api_key)

            with st.spinner("Generating care plan update..."):
                response = client.chat.completions.create(
                    model="gpt-4o-mini",
                    messages=[{"role": "user", "content": prompt}],
                    max_tokens=800,
                    temperature=0.7
                )
                care_plan = response.choices[0].message.content

            st.markdown("### Suggested care plan update")
            st.markdown("---")
            st.markdown(care_plan)
            st.markdown("---")
            st.warning("""
            **This is an advisory draft generated by a language model.** A qualified care coordinator
            must review, edit, and approve it before any change is made to a care record.
            Riskweave is a research prototype for decision support. It does not make care decisions.
            """)

        except ImportError:
            st.error("""
            **OpenAI package not installed.**
            Install it with: `pip install openai`
            """)
        except Exception as e:
            st.error(f"Error generating care plan: {str(e)}")

    else:
        st.markdown("")
        st.info("""
        **How this works:**
        1. Click the button above to generate a care plan update
        2. The AI reads the current risk signals and alert reasons
        3. It drafts a care plan update aligned with Care Act 2014 standards
        4. A care coordinator reviews, edits, and approves the draft

        *Uses OpenAI GPT-4o-mini. Costs approximately £0.001 per generation.*
        """)

# ═══════════════════════════════════════════════════════════════════════════
# PAGE 4: ABOUT
# ═══════════════════════════════════════════════════════════════════════════
elif page == "About Riskweave":
    st.title("About Riskweave")

    st.markdown("""
    ### What this project is

    Riskweave is a self-initiated research prototype demonstrating federated machine learning
    architecture applied to UK adult social care risk prediction. It is built end-to-end, from
    synthetic data generation and model training through to an explainable decision-support
    interface. Design choices are grounded in NHS statistics, the Care Act 2014, and UK data
    governance constraints.

    It is a technical case study, not a commercial product, and is not intended for use in
    live care settings.

    ---

    ### The problem it explores

    Early signs that a person receiving care at home is deteriorating are often spread across
    several organisations: a care provider sees missed visits and changes in mood, while a GP
    practice sees gaps in contact and uncollected medication. Each organisation holds part of the
    picture, but data protection and governance obligations make it difficult to pool personal
    records in one place.

    This prototype explores whether risk signals can be combined into one explainable,
    individual-level score in a way that is compatible with keeping personal data inside the
    organisation that holds it.

    ---

    ### What is implemented

    - A gradient-boosted classifier (XGBoost) blended with logistic regression, trained on the synthetic data shown
    - SHAP explanations computed from the XGBoost component, plus rule-based plain-English alert reasons
    - Per-source sub-scores (care provider and GP), estimated from the central model
    - 90-day stored risk history used to identify people whose scores are rising fastest
    - An optional language-model care-plan assistant, with every output marked as advisory

    ### What is simulated

    - All service user data is synthetic (fictional names and records)
    - The federated design: in this prototype a single model is trained centrally on all 13 features,
      and each source's sub-score is estimated by holding the other source's features at their mean
    - Independent local scoring modules and federated training (for example, federated averaging)
      are future work

    ---

    ### How a federated deployment would work

    1. A local scoring module runs inside each organisation's secure environment
    2. Each module scores its own data locally, so personal records stay where they are held
    3. Only risk scores are sent to a central aggregation engine
    4. The engine combines the scores into one risk score per service user
    5. A care coordinator sees the combined score and plain-English alert reasons

    ---

    ### Technology

    - **Model:** XGBoost blended with logistic regression; SHAP TreeExplainer for explanations
    - **Data:** 13 synthetic features from 2 sources (care visits and GP signals)
    - **Interface:** Streamlit and Plotly (Python)
    - **Care-plan assistant:** OpenAI GPT-4o-mini with prompts aligned to Care Act 2014 language

    ---

    *Author: **Osato Ogunbor***
    """)

# ═══════════════════════════════════════════════════════════════════════════
# PAGE 5: ARCHITECTURE
# ═══════════════════════════════════════════════════════════════════════════
elif page == "Architecture":
    st.title("Federated Architecture")
    st.markdown(
        "Riskweave is designed around **federated scoring**: in a real deployment, personal data "
        "would stay in the organisation that holds it and only computed risk scores would travel "
        "between systems. The diagram shows that target design."
    )
    st.info(
        "**Prototype note:** in this prototype both sources run in one environment. A single model "
        "is trained centrally on all 13 features, and each source's sub-score is estimated by holding "
        "the other source's features at their mean. This simulates the federated design. Independent "
        "local models and federated training (for example, federated averaging) are future work."
    )
    st.markdown("---")

    # ── Plotly architecture diagram ────────────────────────────────────────
    fig_arch = go.Figure()
    fig_arch.update_layout(
        xaxis=dict(range=[0, 10], showgrid=False, showticklabels=False, zeroline=False),
        yaxis=dict(range=[0, 7.8], showgrid=False, showticklabels=False, zeroline=False),
        height=540,
        plot_bgcolor="rgba(248,250,249,1)",
        paper_bgcolor="rgba(0,0,0,0)",
        margin=dict(t=10, l=10, r=10, b=10),
        showlegend=False,
    )

    # Boxes
    fig_arch.add_shape(type="rect", x0=0.2, y0=3.6, x1=3.1, y1=6.9,
        fillcolor="#EBF4FA", line=dict(color="#2E6DA4", width=2))
    fig_arch.add_shape(type="rect", x0=6.9, y0=3.6, x1=9.8, y1=6.9,
        fillcolor="#EBF4FA", line=dict(color="#2E6DA4", width=2))
    fig_arch.add_shape(type="rect", x0=3.5, y0=3.6, x1=6.5, y1=6.9,
        fillcolor="#E1F5EE", line=dict(color="#0F6E56", width=2.5))
    fig_arch.add_shape(type="rect", x0=3.5, y0=0.4, x1=6.5, y1=2.9,
        fillcolor="#FFF9E6", line=dict(color="#BA7517", width=2))

    # Arrows: Care Provider → aggregation engine
    fig_arch.add_annotation(
        ax=3.1, ay=5.25, x=3.5, y=5.25,
        axref="x", ayref="y", xref="x", yref="y",
        showarrow=True, arrowhead=2, arrowsize=1.5, arrowwidth=3,
        arrowcolor="#0F6E56", text="")
    # Arrows: GP Practice → aggregation engine
    fig_arch.add_annotation(
        ax=6.9, ay=5.25, x=6.5, y=5.25,
        axref="x", ayref="y", xref="x", yref="y",
        showarrow=True, arrowhead=2, arrowsize=1.5, arrowwidth=3,
        arrowcolor="#0F6E56", text="")
    # Arrow: aggregation engine → Care Coordinator
    fig_arch.add_annotation(
        ax=5.0, ay=3.6, x=5.0, y=2.9,
        axref="x", ayref="y", xref="x", yref="y",
        showarrow=True, arrowhead=2, arrowsize=1.5, arrowwidth=3,
        arrowcolor="#BA7517", text="")

    # Arrow labels
    fig_arch.add_annotation(x=3.3, y=5.65,
        text="<b>care score</b>", showarrow=False,
        font=dict(size=9, color="#085041"), align="center")
    fig_arch.add_annotation(x=6.7, y=5.65,
        text="<b>GP score</b>", showarrow=False,
        font=dict(size=9, color="#085041"), align="center")
    fig_arch.add_annotation(x=5.0, y=3.2,
        text="<b>combined score</b><br>+ alert reasons",
        showarrow=False, font=dict(size=9, color="#BA7517"), align="center")

    # Care Provider labels
    fig_arch.add_annotation(x=1.65, y=6.65, text="<b>Care Provider</b>",
        showarrow=False, font=dict(size=13, color="#1A4D7A"))
    for i, txt in enumerate(["Visit logs", "Carer notes", "Weight / mood flags"]):
        fig_arch.add_annotation(x=1.65, y=6.2 - i*0.38, text=txt,
            showarrow=False, font=dict(size=10, color="#555"))
    fig_arch.add_annotation(x=1.65, y=4.70,
        text="<b>Personal data stays here</b>",
        showarrow=False, font=dict(size=10, color="#C62828"))

    # GP Practice labels
    fig_arch.add_annotation(x=8.35, y=6.65, text="<b>GP Practice</b>",
        showarrow=False, font=dict(size=13, color="#1A4D7A"))
    for i, txt in enumerate(["EHR records", "Medication records", "Clinical flags"]):
        fig_arch.add_annotation(x=8.35, y=6.2 - i*0.38, text=txt,
            showarrow=False, font=dict(size=10, color="#555"))
    fig_arch.add_annotation(x=8.35, y=4.70,
        text="<b>Personal data stays here</b>",
        showarrow=False, font=dict(size=10, color="#C62828"))

    # Aggregation engine labels
    fig_arch.add_annotation(x=5.0, y=6.65, text="<b>Aggregation Engine</b>",
        showarrow=False, font=dict(size=13, color="#085041"))
    for i, txt in enumerate([
        "Score aggregation", "XGBoost risk model",
        "SHAP explainability", "Care-plan assistant",
    ]):
        fig_arch.add_annotation(x=5.0, y=6.2 - i*0.38, text=txt,
            showarrow=False, font=dict(size=10, color="#085041"))
    fig_arch.add_annotation(x=5.0, y=4.50,
        text="<b>No PII at any point</b>",
        showarrow=False, font=dict(size=10, color="#C62828"))

    # Care Coordinator labels
    fig_arch.add_annotation(x=5.0, y=2.70, text="<b>Care Coordinator Dashboard</b>",
        showarrow=False, font=dict(size=13, color="#7B5C00"))
    for i, txt in enumerate([
        "Daily risk scores + alert reasons",
        "SHAP feature explanations",
        "Advisory care-plan drafts",
    ]):
        fig_arch.add_annotation(x=5.0, y=2.30 - i*0.38, text=txt,
            showarrow=False, font=dict(size=10, color="#7B5C00"))

    st.plotly_chart(fig_arch, use_container_width=True)

    # ── Principles ────────────────────────────────────────────────────────
    st.markdown("---")
    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("#### How it would work in a federated deployment")
        st.markdown("""
        1. A **local scoring module** runs inside each organisation's secure environment
        2. The module scores its own data **locally**, so records stay where they are held
        3. Only the risk score (a single number) travels to the aggregation engine
        4. The engine combines scores and generates plain-English alert reasons
        5. The care coordinator sees the combined score and alert reasons; source records stay with each organisation
        """)
    with col_b:
        st.markdown("#### Why this architecture is worth exploring")
        st.markdown("""
        - **Governance**: personal data stays subject to each organisation's DSPT and Caldicott obligations
        - **Trust**: care providers and GP practices could share risk signals without sharing records
        - **Reduced data movement**: sharing scores rather than records may simplify, though not remove, information-governance agreements
        - **Resilience**: each organisation's local scoring could continue if the central engine is unreachable
        """)

# ═══════════════════════════════════════════════════════════════════════════
# FOOTER
# ═══════════════════════════════════════════════════════════════════════════
st.sidebar.markdown("---")
st.sidebar.markdown("*Riskweave — research prototype v0.1*")
st.sidebar.markdown("*Osato Ogunbor*")