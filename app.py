"""
app.py
------
Streamlit web app for the NBA Injury Risk model.

Run locally:
    streamlit run app.py

Deploy free:
    Push repo to GitHub → connect to Hugging Face Spaces or Streamlit Cloud.
"""

import warnings
warnings.filterwarnings("ignore")

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")
import joblib
from pathlib import Path

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="NBA Injury Risk",
    page_icon="🏀",
    layout="wide",
)

MODEL_DIR = Path("models")
THRESHOLD = 0.30

RISK_COLORS = {
    "Low":       "#2ecc71",
    "Moderate":  "#f39c12",
    "High":      "#e74c3c",
    "Very High": "#8e44ad",
}


# ── Helpers ────────────────────────────────────────────────────────────────────

@st.cache_resource
def load_model():
    model_files = sorted(MODEL_DIR.glob("best_*.pkl"))
    if not model_files:
        return None, None
    model      = joblib.load(model_files[-1])
    feat_names = joblib.load(MODEL_DIR / "feature_names.pkl")
    return model, feat_names


@st.cache_data(ttl=3600)
def fetch_player_data(player_name: str, n_games: int = 20):
    try:
        from predict import predict_risk
        return predict_risk(player_name, n_games=n_games), None
    except Exception as e:
        return None, str(e)


def risk_gauge(score: float) -> str:
    """Return an emoji gauge for the risk score."""
    if score < 0.15:
        return "🟢 Low"
    elif score < THRESHOLD:
        return "🟡 Moderate"
    elif score < 0.50:
        return "🔴 High"
    else:
        return "🟣 Very High"


# ── App layout ─────────────────────────────────────────────────────────────────

st.title("🏀 NBA Player Injury Risk Model")
st.markdown(
    "Predicts the likelihood of a player missing games in the next 7 days "
    "based on **workload signals, fatigue, and schedule density**."
)
st.divider()

# Sidebar
with st.sidebar:
    st.header("⚙️ Settings")
    player_name = st.text_input(
        "Player Name", value="LeBron James",
        help="Enter the full NBA player name"
    )
    n_games = st.slider("Recent games to analyse", 5, 30, 10)
    threshold = st.slider(
        "Risk threshold", 0.10, 0.60, THRESHOLD, 0.05,
        help="Probability above which a game is flagged as 'High Risk'"
    )
    run_btn = st.button("🔍 Analyse Player", type="primary", use_container_width=True)

    st.divider()
    st.markdown("**About the model**")
    st.caption(
        "Features: rolling minutes (3/7/14/30d), ACWR, "
        "back-to-back games, rest days, cumulative load, "
        "minute trends.\n\n"
        "Model: tuned tree ensemble + Cox PH survival model."
    )

# Main area
model, feat_names = load_model()
if model is None:
    st.error("No trained model found. Run `python train.py` first.")
    st.stop()

if run_btn or player_name:
    with st.spinner(f"Fetching data for **{player_name}** …"):
        results, error = fetch_player_data(player_name, n_games=n_games)

    if error:
        st.error(f"Could not load player data: {error}")
    elif results is not None and not results.empty:
        latest = results.iloc[0]
        risk   = float(latest["injury_risk_score"])

        # ── Top metrics ─────────────────────────────────────────────────────
        st.subheader(f"📊 {player_name} — Risk Dashboard")

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Injury Risk Score",  f"{risk:.1%}", help="Probability of injury in next 7 days")
        col2.metric("Risk Level",         risk_gauge(risk))
        col3.metric("ACWR",               f"{float(latest.get('acwr', 0)):.2f}",
                    help="Acute:Chronic Workload Ratio — >1.5 is danger zone")
        col4.metric("Rest Days",          f"{int(latest.get('rest_days', 0))} days")

        if risk >= 0.50:
            st.error("⚠️ VERY HIGH risk — medical review or load management strongly recommended.")
        elif risk >= threshold:
            st.warning("⚠️ HIGH risk — monitor minutes and back-to-back scheduling.")
        elif risk >= 0.15:
            st.info("ℹ️ Moderate risk — normal monitoring advised.")
        else:
            st.success("✅ Low risk — player appears healthy and fresh.")

        st.divider()

        # ── Recent game table ────────────────────────────────────────────────
        col_a, col_b = st.columns([3, 2])

        with col_a:
            st.subheader("Recent Game Risk Scores")
            display = results.copy()
            display["injury_risk_score"] = display["injury_risk_score"].map(lambda x: f"{x:.1%}")

            def _color_risk(val):
                colors = {"Low": "#d4edda", "Moderate": "#fff3cd",
                          "High": "#f8d7da", "Very High": "#e2d9f3"}
                return f"background-color: {colors.get(str(val), 'white')}"

            styled = display.style.applymap(_color_risk, subset=["risk_level"])
            st.dataframe(styled, use_container_width=True, hide_index=True)

        with col_b:
            st.subheader("Risk Score Trend")
            fig, ax = plt.subplots(figsize=(6, 3.5))
            plot_df = results.sort_values("GAME_DATE")
            ax.plot(range(len(plot_df)), plot_df["injury_risk_score"],
                    "o-", color="steelblue", linewidth=2, markersize=6)
            ax.axhline(threshold, color="red", linestyle="--",
                       linewidth=1.5, label=f"Threshold ({threshold:.0%})")
            ax.fill_between(range(len(plot_df)),
                            plot_df["injury_risk_score"], threshold,
                            where=plot_df["injury_risk_score"] >= threshold,
                            alpha=0.2, color="red")
            ax.set_ylim(0, 1)
            ax.set_ylabel("Injury Risk")
            ax.set_xlabel("Game (oldest → newest)")
            ax.legend(fontsize=8)
            ax.set_title("Rolling Risk Score")
            plt.tight_layout()
            st.pyplot(fig)
            plt.close()

        st.divider()

        # ── ACWR explanation ─────────────────────────────────────────────────
        st.subheader("📖 Acute:Chronic Workload Ratio (ACWR) Explained")
        acwr_val = float(latest.get("acwr", 1.0))

        col_x, col_y = st.columns([2, 3])
        with col_x:
            st.markdown(f"""
| Zone | ACWR Range | Risk Level |
|------|-----------|------------|
| 🟢 Sweet spot | 0.8 – 1.3 | Low |
| 🟡 Caution   | 1.3 – 1.5 | Moderate |
| 🔴 Danger    | > 1.5     | High |

**{player_name}'s current ACWR: `{acwr_val:.2f}`**
""")
        with col_y:
            fig2, ax2 = plt.subplots(figsize=(6, 1.8))
            cmap  = plt.cm.RdYlGn_r
            scale = np.linspace(0, 2.5, 200)
            ax2.imshow([scale], aspect="auto", cmap=cmap,
                       extent=[0, 2.5, 0, 1])
            ax2.axvline(acwr_val, color="black", linewidth=3, label=f"Current: {acwr_val:.2f}")
            ax2.axvline(1.5,      color="red",   linewidth=2, linestyle="--", label="Danger: 1.5")
            ax2.set_yticks([])
            ax2.set_xlabel("ACWR")
            ax2.set_title(f"{player_name} — ACWR = {acwr_val:.2f}")
            ax2.legend(fontsize=8)
            plt.tight_layout()
            st.pyplot(fig2)
            plt.close()

st.divider()
st.caption(
    "Data source: NBA Stats API · Model: XGBoost / Gradient Boosting · "
    "Explainability: SHAP · Survival: lifelines Cox PH"
)
