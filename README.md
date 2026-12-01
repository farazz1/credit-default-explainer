# Credit Card Default: Explainable ML App

A web app that predicts the probability a credit card customer misses next month's payment, and explains the prediction with **LIME** and **SHAP**.

- **Live app:** https://credit-default-explainer.streamlit.app/
- **Dataset:** [UCI Default of Credit Card Clients](https://archive.ics.uci.edu/dataset/350) (id 350, Taiwan, 2005)

## What the app shows
Prediction and class probabilities, LIME and SHAP charts (both on the probability scale), a SHAP waterfall, a grouped view, LIME diagnostics (R², black-box vs surrogate prediction), SHAP diagnostics (baseline, reconstructed output, absolute error), top-3 and directional agreement, a what-if slider, input validation, and a plain-language summary with limitations. The app only **loads saved artifacts**; nothing is retrained when you click Predict.

## Data and model
- 30,000 rows, 23 features; 29,965 after removing 35 duplicates. Education (0, 5, 6 to 4) and marriage (0 to 3) undocumented codes merged.
- Stratified 80/20 split (`random_state=42`): 23,972 train / 5,993 test. Default rate is 22.1% in both.
- All tuning used 5-fold stratified CV on the training set only. The test set was used once for the final evaluation.

| Model | CV AUC | Test AUC | Test F1 |
|---|---|---|---|
| Logistic regression (baseline) | 0.724 | 0.716 | 0.372 |
| Random Forest | 0.784 | 0.774 | 0.461 |
| LightGBM | 0.787 | 0.777 | 0.468 |
| **XGBoost (deployed)** | **0.787** | **0.778** | 0.460 |

XGBoost test set: accuracy 0.818, precision 0.669, recall 0.351 (cutoff 0.5). Best params: `subsample=0.85, reg_lambda=10, n_estimators=700, min_child_weight=1, max_depth=6, learning_rate=0.01, colsample_bytree=0.6`. LightGBM was essentially tied, so XGBoost stayed as the deployed model.

## Explanation evaluation (random test observations, seed 7)
LIME was tuned on **training rows** (kernel width 1.0 selected over the default 3.6).

| Metric | Default LIME (50) | Final LIME, kw=1 (50) | Final LIME, kw=1 (first 30) |
|---|---|---|---|
| LIME R², mean / median | 0.181 / 0.152 | 0.342 / 0.250 | 0.321 / 0.232 |
| |LIME - model| prediction gap, mean | 0.067 | 0.016 | 0.014 |
| SHAP reconstruction error | ~0 | ~0 | ~0 |
| Top-3 agreement, mean | 0.567 | 0.573 | 0.578 |
| Directional agreement (shared features) | 0.971 | 1.000 | 1.000 |

- Grouped (feature-family) agreement: same top group in 88% of cases; top-2 group overlap 0.74.
- Case studies and seed stability: see `results/case_studies_kw1.png` and `results/seed_stability_kw1.csv`.

## Repository contents
| Path | Purpose |
|---|---|
| `app.py` | Streamlit app |
| `xgb_model.joblib`, `shap_explainer.joblib`, `lime_explainer.pkl`, `background.csv`, `train.csv`, `meta.json` | Saved artifacts loaded by the app |
| `requirements.txt` | Pinned dependencies |
| `*.ipynb` | Notebook with the full workflow |
| `results/` | Experiment records (search results, evaluations, sensitivity studies, figures, `test.csv`) |

## Reproduce
1. Open the notebook in Google Colab (Python 3.13) and run the cells in order. Data is downloaded automatically with `ucimlrepo` (id 350).
2. The notebook saves the artifacts above; place them next to `app.py`.
3. Run locally: `pip install -r requirements.txt` then `streamlit run app.py`.
4. Deploy: Streamlit Community Cloud, main file `app.py`, Python 3.13.

Pinned versions (see `requirements.txt`): numpy 2.4.6, pandas 2.2.3, scikit-learn 1.6.1, xgboost 3.4.1, shap 0.54.1, lime 0.2.0.1, joblib 1.6.0, matplotlib 3.10.0, cloudpickle 3.1.2.

## Limitations
Explanations describe model behavior, not causes. LIME fidelity varies by customer and its lower-ranked features are less stable across seeds. The six bill and six payment columns are highly correlated (mean |r| about 0.89 among the bill columns), so single-feature rankings differ between methods. The model catches about 35% of defaulters at the 0.5 cutoff. The data is from one country and period. Sex and marital status are inputs, which raises fairness concerns. Not for real lending decisions.

## AI tools
Claude (Anthropic) was used for coding help and discussion of results. The author reviewed and ran all experiments.
