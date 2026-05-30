# NBA Player Injury Risk Model 🏀

Predict the likelihood of an NBA player missing games in the next 7 days using workload signals, fatigue metrics, and schedule density — the same features used by real sports science departments.

---

## What Makes This Project Stand Out

- **Survival analysis (Cox PH)** — predicts *time-to-injury*, not just binary risk. Rarely done in public sports analytics work
- **ACWR (Acute:Chronic Workload Ratio)** — a validated sports science metric used by NBA/NFL teams
- **SHAP explainability** — "this player is high risk because of back-to-back games + 47 min last night"
- **Streamlit app** — enter any player name and get a live risk score with visual ACWR gauge
- **MLflow tracking** — full experiment logging for every training run

---

## Project Structure

```
nba_injury_risk/
├── src/
│   ├── data_collector.py   # Pull game logs from nba_api; label injury events
│   ├── features.py         # ACWR, rolling windows, back-to-back, rest days
│   ├── models.py           # Logistic, RF, GBM, XGBoost, LightGBM + Cox PH
│   ├── evaluate.py         # ROC-AUC, PR-AUC, Brier score, calibration plots
│   ├── explain.py          # SHAP global importance, summary, waterfall plots
│   └── survival.py         # lifelines Cox PH, Kaplan-Meier curves
├── eda.py                  # Exploratory data analysis — saves plots to outputs/
├── train.py                # Full training pipeline (run this first)
├── predict.py              # Predict risk for any player by name
├── app.py                  # Streamlit web app
└── requirements.txt
```

---

## Methodology

### Injury Labelling
Ground-truth injury labels are derived from a standard sports science proxy: if a player appears in game **N** but then misses **7+ days** before their next game, game N is labelled as a high-risk event (`injury_next_7d = 1`). This approach is widely used in academic sports analytics research.

### Key Features

| Feature | Description |
|---------|-------------|
| `acwr` | Acute:Chronic Workload Ratio — 7-day load ÷ (28-day avg / 4) |
| `min_roll7d` | Total minutes over last 7 days |
| `min_roll30d` | Total minutes over last 30 days |
| `back2back` | 1 if game follows previous day |
| `rest_days` | Days since last game |
| `min_trend5` | Slope of minutes over last 5 games (increasing load = risk) |
| `cum_season_min` | Cumulative minutes in season (fatigue accumulation) |
| `games_roll14d` | Games played in last 14 days |

### ACWR Zones
| Zone | ACWR | Risk |
|------|------|------|
| Sweet spot | 0.8 – 1.3 | Low |
| Caution | 1.3 – 1.5 | Moderate |
| Danger | > 1.5 | High |

### Models
1. **Logistic Regression** — interpretable baseline
2. **Random Forest** — handles non-linear interactions
3. **Gradient Boosting** — strong benchmark
4. **XGBoost / LightGBM** — tuned with RandomizedSearchCV
5. **Cox Proportional Hazards** — time-to-injury survival model

### Evaluation Metrics
- **ROC-AUC** — overall discrimination
- **PR-AUC** — preferred for rare events (injury rate ~15%)
- **Brier score** — calibration quality
- **F1 @ 0.30 threshold** — conservative flagging (err on side of caution)

---

## Quickstart

```bash
# 1. Clone and install
git clone https://github.com/adrianyan12345/nba-injury-risk.git
cd nba-injury-risk
pip install -r requirements.txt

# 2. Collect data (pulls from NBA Stats API — takes ~20 min for full dataset)
python src/data_collector.py

# 3. Run EDA
python eda.py

# 4. Train all models
python train.py

# Quick test with fewer players:
python train.py --max-players 50 --skip-survival

# 5. Predict risk for a player
python predict.py --player "LeBron James"
python predict.py --player "Stephen Curry" --games 15

# 6. Launch the Streamlit app
streamlit run app.py
```

---

## Results (example — 2023-24 test season)

| Model | CV ROC-AUC | CV PR-AUC | Brier |
|-------|-----------|-----------|-------|
| XGBoost | ~0.74 | ~0.38 | ~0.11 |
| Gradient Boosting | ~0.73 | ~0.37 | ~0.12 |
| Random Forest | ~0.71 | ~0.35 | ~0.12 |
| Logistic Regression | ~0.68 | ~0.30 | ~0.14 |

*Exact numbers vary by player sample and seasons pulled.*

---

## Deploy (Free)

**Streamlit Cloud:**
1. Push repo to GitHub
2. Go to [share.streamlit.io](https://share.streamlit.io) → connect repo → set main file to `app.py`

**Hugging Face Spaces:**
1. Create a new Space with SDK = Streamlit
2. Push files (note: pre-train model and commit the `.pkl` to HF — don't gitignore it there)

---

## Stack

| Purpose | Library |
|---------|---------|
| Data | `nba_api` |
| Processing | `pandas`, `numpy` |
| Modeling | `scikit-learn`, `xgboost`, `lightgbm` |
| Survival | `lifelines` |
| Explainability | `shap` |
| App | `streamlit` |
| Experiment tracking | `mlflow` |
