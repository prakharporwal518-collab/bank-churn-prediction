"""Forecast, uncertainty and scenario analysis for the selected churn model.

Run:  python src/uncertainty.py   (after src/train.py)
Outputs: models/uncertainty.json, reports/figures/13_calibration.png, 14_scenarios.png
"""
import json, sys, warnings
from pathlib import Path
import joblib, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.calibration import calibration_curve
from sklearn.metrics import brier_score_loss, roc_auc_score, precision_score, recall_score, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
sys.path.append(str(Path(__file__).resolve().parent))
from features import FIG_DIR, MODEL_DIR, load_data, make_pipeline, prepare_xy  # noqa: E402
from train import models  # noqa: E402
warnings.filterwarnings("ignore"); SEED = 42; BLUE, RED = "#2563eb", "#dc2626"

bundle = joblib.load(MODEL_DIR / "churn_model.joblib"); pipe, thr = bundle["pipeline"], bundle["threshold"]
X, y = prepare_xy(load_data())
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
p_te = pipe.predict_proba(X_te)[:, 1]

# 1. Cross-validation stability (fold-to-fold spread)
cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
fold_auc = []
for tr, va in cv.split(X_tr, y_tr):
    m = make_pipeline(models()[bundle["model_name"]]).fit(X_tr.iloc[tr], y_tr.iloc[tr])
    fold_auc.append(roc_auc_score(y_tr.iloc[va], m.predict_proba(X_tr.iloc[va])[:, 1]))

# 2. Bootstrap 95% CIs on the test set
rng = np.random.default_rng(SEED); B = 1000; boot = {k: [] for k in ["roc_auc", "precision", "recall", "f1"]}
yv = y_te.values
for _ in range(B):
    i = rng.integers(0, len(yv), len(yv)); yy, pp = yv[i], p_te[i]; pr = (pp >= thr).astype(int)
    boot["roc_auc"].append(roc_auc_score(yy, pp)); boot["precision"].append(precision_score(yy, pr))
    boot["recall"].append(recall_score(yy, pr)); boot["f1"].append(f1_score(yy, pr))
ci = {k: [round(float(np.percentile(v, 2.5)), 3), round(float(np.percentile(v, 97.5)), 3)] for k, v in boot.items()}

# 3. Calibration
brier = brier_score_loss(y_te, p_te); brier_base = brier_score_loss(y_te, np.full_like(p_te, y_tr.mean()))
frac, mean_pred = calibration_curve(y_te, p_te, n_bins=10, strategy="quantile")
fig, ax = plt.subplots(figsize=(5.5, 5))
ax.plot([0, 1], [0, 1], "k--", lw=.8, label="Perfect calibration")
ax.plot(mean_pred, frac, "o-", color=BLUE, label=f"{bundle['model_name']} (Brier {brier:.3f})")
ax.set_xlabel("Mean predicted churn probability"); ax.set_ylabel("Observed churn rate")
ax.set_title("Calibration (test set, 10 quantile bins)"); ax.legend()
fig.tight_layout(); fig.savefig(FIG_DIR / "13_calibration.png", dpi=150); plt.close(fig)

# 4. Portfolio churn forecast from out-of-fold probabilities (every customer scored by a model that never saw them)
p_oof = cross_val_predict(make_pipeline(models()[bundle["model_name"]]), X, y, cv=cv, method="predict_proba")[:, 1]
exp_churn = p_oof.sum(); sd = np.sqrt((p_oof * (1 - p_oof)).sum())
seg = pd.DataFrame({"geo": X["Geography"], "p": p_oof, "y": y}).groupby("geo").agg(customers=("p", "size"),
        forecast=("p", "sum"), actual=("y", "sum"))
test_forecast = {"expected": round(float(p_te.sum()), 1), "actual": int(y_te.sum()),
                 "interval_95": [round(float(p_te.sum() - 1.96 * np.sqrt((p_te*(1-p_te)).sum())), 1),
                                 round(float(p_te.sum() + 1.96 * np.sqrt((p_te*(1-p_te)).sum())), 1)]}

# 5. Portfolio-level what-if scenarios (final model applied to all 10,000 customers)
base = pipe.predict_proba(X)[:, 1]
def scen(mod):
    Z = X.copy(); mod(Z); return pipe.predict_proba(Z)[:, 1]
def activate(Z): Z["IsActiveMember"] = 1.0
def second(Z): Z.loc[Z["NumOfProducts"] == 1, "NumOfProducts"] = 2.0
def both(Z): activate(Z); second(Z)
def ger(Z): Z.loc[Z["Geography"] == "Germany", "IsActiveMember"] = 1.0
def cap(Z): Z.loc[Z["NumOfProducts"] >= 3, "NumOfProducts"] = 2.0
scenarios = {"Baseline": base, "Re-activate all inactive members": scen(activate),
             "Re-activate inactive German customers": scen(ger),
             "Move 1-product customers to 2 products": scen(second),
             "Move 3-4 product customers to 2 products": scen(cap),
             "Re-activate + 2nd product (combined)": scen(both)}
sc = {k: {"expected_churners": round(float(v.sum()), 0), "high_risk": int((v >= .6).sum())} for k, v in scenarios.items()}
b0 = sc["Baseline"]["expected_churners"]
for k in sc: sc[k]["reduction_pct"] = round((b0 - sc[k]["expected_churners"]) / b0 * 100, 1)

fig, ax = plt.subplots(figsize=(9, 4.2))
names = list(sc)[::-1]; vals = [sc[n]["expected_churners"] for n in names]
bars = ax.barh(names, vals, color=[RED if n == "Baseline" else BLUE for n in names])
for b_, n in zip(bars, names):
    r = sc[n]["reduction_pct"]
    ax.text(b_.get_width() + 15, b_.get_y() + b_.get_height()/2, f"{b_.get_width():,.0f}" + ("" if n == "Baseline" else f"  (-{r}%)"), va="center", fontsize=9)
ax.set_xlabel("Expected churners (sum of predicted probabilities)"); ax.set_xlim(0, max(vals) * 1.25)
ax.set_title("Portfolio scenario analysis - 10,000 customers")
fig.tight_layout(); fig.savefig(FIG_DIR / "14_scenarios.png", dpi=150); plt.close(fig)

out = {"cv_fold_auc": [round(a, 4) for a in fold_auc], "cv_auc_mean": round(float(np.mean(fold_auc)), 4),
       "cv_auc_std": round(float(np.std(fold_auc)), 4), "bootstrap_ci_95": ci,
       "brier": round(brier, 4), "brier_baseline": round(brier_base, 4),
       "calibration_bins": [[round(float(a), 3), round(float(b), 3)] for a, b in zip(mean_pred, frac)],
       "portfolio_forecast": {"expected": round(float(exp_churn), 0), "interval_95": [round(float(exp_churn - 1.96*sd), 0), round(float(exp_churn + 1.96*sd), 0)], "actual": int(y.sum())},
       "forecast_by_geography": {g: {k: round(float(v), 0) for k, v in r.items()} for g, r in seg.iterrows()},
       "test_forecast": test_forecast, "scenarios": sc}
(MODEL_DIR / "uncertainty.json").write_text(json.dumps(out, indent=2)); print(json.dumps(out, indent=2))
