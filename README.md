# Telco Customer Churn — Prediction & Retention Targeting

Predicting which customers will churn, and turning that into a retention decision a
business can act on. Built with scikit-learn on the IBM Telco Customer Churn dataset.

**[Portfolio write-up →](https://sanakasripathirao.github.io/#work)** · the same finding,
with the business framing and the numbers.

**Result: 0.839 ROC-AUC on held-out data, catching 243 of 372 churners.** The finding that
matters is not the score — it is that **contract type is a 15x churn lever** (42.6%
month-to-month vs 2.8% two-year), which turns a model into a targeting decision.

![ROC curve](output/roc_curve.png)

**Stack:** Python, scikit-learn, Pandas, Matplotlib, FastAPI, JavaScript, HTML/CSS, Docker, pytest. 7,043 customers, 19 features.

**Live app:** `python -m uvicorn app:app --reload` → http://127.0.0.1:8000

## Full-stack app (AI ChurnGuard)

The model is served through a small full-stack app in the repo root:

- `app.py` — FastAPI API: `GET /api/model` returns the measured holdout metrics and
  global drivers; `POST /api/predict` validates a customer with Pydantic, runs the
  trained pipeline and returns a churn probability, risk band, priority and retention
  action.
- `static/` — dependency-free HTML/CSS/JavaScript dashboard with form validation,
  high/low-risk presets, a probability bar, threshold marker and the recommended
  retention move. No build step.
- `output/model.joblib` — the fitted preprocessing + Random Forest pipeline and the
  validation-selected threshold (`0.59`), written by `src/churn_model.py`.
- `tests/test_app.py` — 8 FastAPI tests (health, model card, static page, high/low
  risk scoring, invalid contract, out-of-range tenure and extra-field rejection).
- `Dockerfile` — retrains the artifact inside the image so the pickled pipeline matches
  the installed scikit-learn version, then serves with Uvicorn.

Risk bands: **High** = score ≥ 0.59; **Elevated** = 0.30 ≤ score < 0.59; **Low** = score < 0.30.
The retention action is templated from the risk band and the customer's contract type /
tenure, and the dashboard labels global permutation drivers as associations, not reasons
for an individual score.

```bash
pip install -r requirements.txt
python src/churn_model.py                  # metrics + charts + output/model.joblib
python -m uvicorn app:app --reload         # dashboard + API at http://127.0.0.1:8000
python -m pytest -q                        # 8 API tests
docker build -t ai-churnguard . && docker run -p 8000:8000 ai-churnguard
```

## Problem

A subscription business can discount everyone to reduce churn, but that destroys
margin. The useful question is narrower: **which customers are actually going to
leave, and how many can we catch before they do?**

## Dataset

| | |
|---|---|
| Rows | 7,043 customers |
| Features | 19 |
| Churn rate | 26.45% (imbalanced) |
| Source | IBM Telco Customer Churn |

## Cleaning

- `TotalCharges` arrives as text with 11 blank values. Those blanks are customers
  with `tenure = 0`, so they are filled with `0`, not the column mean and not dropped.
- 22 exact duplicate rows removed → 7,021 rows.
- `customerID` dropped: no signal, and it gives a tree model a way to memorise rows.

## Approach

1. **Stratified split** 80/20, plus **stratified 5-fold CV** on the training set only,
   because the target is imbalanced.
2. **Preprocessing inside a `Pipeline`** — the `StandardScaler` and `OneHotEncoder` are
   fitted on training folds only. Fitting them on the full dataset leaks test
   information and inflates the reported score.
3. **Two candidates compared by CV ROC-AUC**: logistic regression (interpretable
   baseline) and random forest (non-linear).
4. **Class imbalance** handled with `class_weight="balanced"`, not resampling, so
   predicted probabilities stay calibrated.
5. **Threshold tuned on training folds only**, then the holdout set is touched exactly
   once. Tuning the threshold on the test set is the most common way people quietly
   overfit a number they report.

## Results (holdout, n = 1,405)

| Metric | Value |
|---|---|
| ROC-AUC | **0.839** |
| Accuracy | 0.794 |
| Precision (churn) | 0.601 |
| Recall (churn) | **0.653** |
| F1 (churn) | 0.626 |
| Decision threshold | 0.59 |

Cross-validated ROC-AUC: logistic regression 0.846, random forest 0.847.

**Recall was prioritised over precision deliberately.** Missing a churner costs roughly
12 months of their monthly charge (~$895); a wasted retention offer costs about one
month of discount (~$75). At that ratio a false negative is ~12x more expensive than a
false positive, so the model should lean toward catching people.

## What drives churn

| Driver | Permutation importance (Δ ROC-AUC) |
|---|---|
| Contract type | 0.064 |
| Tenure | 0.024 |
| Internet service type | 0.018 |
| Total charges | 0.016 |
| Online security | 0.003 |

Churn rate by contract type:

| Contract | Customers | Churn rate |
|---|---|---|
| Month-to-month | 3,853 | **42.6%** |
| One year | 1,473 | 11.3% |
| Two year | 1,695 | 2.8% |

**The actionable finding:** contract type dominates every other feature. A
month-to-month customer is 15x more likely to leave than a two-year customer. Retention
budget is better spent converting month-to-month customers onto annual contracts than
on blanket discounts — and the model identifies which of those customers are worth the
offer.

## Honest limitations

- The dataset is a single snapshot with no time dimension, so this cannot model
  seasonality or the effect of a retention campaign after it runs.
- The cost assumptions ($895 vs $75) are stated openly and are the first thing to
  replace with real finance numbers.
- Permutation importance on correlated features (tenure and TotalCharges move together)
  splits credit between them; it shows association, not causation.
- No production deployment. This is a modelled decision aid, not a live scoring service.

## Files

```
data/Telco-Customer-Churn.csv
src/churn_model.py            # full pipeline, cleaning -> CV -> holdout -> charts -> model.joblib
app.py                        # FastAPI API: /api/model, /api/predict, /api/health
static/                       # HTML + CSS + vanilla JavaScript dashboard
tests/test_app.py             # 8 API tests
Dockerfile                    # container image for the full-stack app
render.yaml                   # Render blueprint
output/model.joblib           # fitted pipeline + threshold for serving
output/metrics.json           # every number above, machine-readable
output/roc_curve.png
output/confusion_matrix.png
output/feature_importance.png
output/feature_importance.csv
```

## Run

```bash
pip install pandas numpy scikit-learn matplotlib
python src/churn_model.py
```
