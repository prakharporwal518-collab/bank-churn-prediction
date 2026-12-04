# CLAUDE.md — context for Claude Code

Bank customer churn prediction project (Unified Mentor brief). Python 3.10+, scikit-learn, XGBoost, SHAP, Streamlit.

## Layout
- `src/features.py` — single source of truth for cleaning, feature engineering (`add_features`) and the sklearn pipeline (`make_pipeline`). Feature engineering is a `FunctionTransformer` step *inside* the pipeline.
- `src/eda.py` — EDA figures → `reports/figures/01-05_*.png`, stats → `models/eda_summary.json`
- `src/train.py` — trains 5 models, picks best by CV ROC-AUC, tunes F1 threshold on out-of-fold predictions, saves `models/churn_model.joblib` (dict: pipeline, threshold, model_name, feature_names) and `models/metrics.json`, figures `06-12_*.png`
- `app.py` — Streamlit dashboard (6 pages). Imports from `src/` via `sys.path`; the pickled pipeline references the `features` module, so `src/` must be on the path before `joblib.load`.
- `notebooks/churn_analysis.ipynb` — narrative analysis (imports `../src`).
- `reports/` — research paper + executive summary (Markdown source + PDF).

## Commands
```bash
pip install -r requirements.txt
python src/eda.py
python src/train.py          # ~40 s
streamlit run app.py
```

## Rules
- Never evaluate or choose thresholds on the test set; use CV / out-of-fold predictions.
- If you change features or models, re-run `src/train.py`, then update README results table and reports so numbers match `models/metrics.json`.
- Keep `RAW_FEATURES` in `features.py` in sync with the app's input form and batch-scoring columns.
- Risk bands: Low < 0.30, Medium 0.30–0.60, High ≥ 0.60 (defined in `app.py` and `train.py`).
