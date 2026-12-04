"""Train, compare and explain churn models.

Steps (matching the project brief):
  1. Preprocess  - drop IDs, impute, one-hot encode, scale
  2. Engineer    - balance/salary, product density, engagement x products, age x tenure
  3. Split       - stratified 80/20 train/test + 5-fold stratified CV on train
  4. Model       - Logistic Regression, Decision Tree, Random Forest, Gradient Boosting, XGBoost
  5. Evaluate    - Accuracy, Precision, Recall, F1, ROC-AUC
  6. Explain     - feature importance, SHAP, partial dependence

Run:  python src/train.py
Outputs: models/churn_model.joblib, models/metrics.json, reports/figures/*.png
"""
import json
import sys
import warnings
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import PartialDependenceDisplay
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

sys.path.append(str(Path(__file__).resolve().parent))
from features import (FIG_DIR, MODEL_DIR, load_data, make_pipeline,  # noqa: E402
                      prepare_xy, pretty_name)

warnings.filterwarnings("ignore")
SEED = 42
BLUE, RED = "#2563eb", "#dc2626"


def models():
    # Boosting models are left unweighted so their outputs stay true probabilities;
    # class imbalance is handled by tuning the decision threshold instead.
    return {
        "Logistic Regression": LogisticRegression(max_iter=2000, class_weight="balanced"),
        "Decision Tree": DecisionTreeClassifier(max_depth=6, min_samples_leaf=20,
                                                class_weight="balanced", random_state=SEED),
        "Random Forest": RandomForestClassifier(n_estimators=400, max_depth=10, min_samples_leaf=5,
                                                class_weight="balanced_subsample", n_jobs=-1,
                                                random_state=SEED),
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=300, learning_rate=0.05,
                                                        max_depth=3, subsample=0.8, random_state=SEED),
        "XGBoost": XGBClassifier(n_estimators=400, learning_rate=0.03, max_depth=4, subsample=0.8,
                                 colsample_bytree=0.8, min_child_weight=3,
                                 eval_metric="logloss",
                                 random_state=SEED, n_jobs=-1),
    }


def scores(y, proba, thr):
    pred = (proba >= thr).astype(int)
    return {
        "accuracy": accuracy_score(y, pred), "precision": precision_score(y, pred),
        "recall": recall_score(y, pred), "f1": f1_score(y, pred), "roc_auc": roc_auc_score(y, proba),
    }


def best_f1_threshold(y, proba):
    p, r, t = precision_recall_curve(y, proba)
    f1 = 2 * p * r / (p + r + 1e-9)
    return float(t[np.argmax(f1[:-1])])


def main():
    MODEL_DIR.mkdir(exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    X, y = prepare_xy(load_data())
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
    print(f"Train {X_tr.shape}, test {X_te.shape}, churn train {y_tr.mean():.3f} / test {y_te.mean():.3f}")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    results, fitted, test_proba = {}, {}, {}
    for name, est in models().items():
        pipe = make_pipeline(est)
        # Out-of-fold probabilities on train -> CV AUC + decision threshold (no test leakage)
        oof = cross_val_predict(pipe, X_tr, y_tr, cv=cv, method="predict_proba")[:, 1]
        thr = best_f1_threshold(y_tr, oof)
        pipe.fit(X_tr, y_tr)
        proba = pipe.predict_proba(X_te)[:, 1]
        res = {"cv_roc_auc": roc_auc_score(y_tr, oof), "threshold": thr,
               "test_at_0.5": scores(y_te, proba, 0.5), "test": scores(y_te, proba, thr)}
        results[name], fitted[name], test_proba[name] = res, pipe, proba
        t = res["test"]
        print(f"{name:20s} CV-AUC {res['cv_roc_auc']:.4f} | thr {thr:.2f} | acc {t['accuracy']:.3f} "
              f"prec {t['precision']:.3f} rec {t['recall']:.3f} f1 {t['f1']:.3f} auc {t['roc_auc']:.4f}")

    # Pick the final model by cross-validated ROC-AUC (chosen on train only)
    best = max(results, key=lambda n: results[n]["cv_roc_auc"])
    print(f"\nBest model by CV ROC-AUC: {best}")
    pipe, thr = fitted[best], results[best]["threshold"]

    # ---------- comparison figures ----------
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    for name, proba in test_proba.items():
        fpr, tpr, _ = roc_curve(y_te, proba)
        ax.plot(fpr, tpr, lw=2 if name == best else 1.2,
                label=f"{name} (AUC {results[name]['test']['roc_auc']:.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=.8)
    ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
    ax.set_title("ROC curves (test set)"); ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout(); fig.savefig(FIG_DIR / "06_roc_curves.png", dpi=150); plt.close(fig)

    table = pd.DataFrame({n: r["test"] for n, r in results.items()}).T
    fig, ax = plt.subplots(figsize=(10, 4.5))
    table[["accuracy", "precision", "recall", "f1", "roc_auc"]].plot(kind="bar", ax=ax, rot=0, width=.8)
    ax.set_ylim(0, 1); ax.set_title("Model comparison (test set, tuned thresholds)")
    ax.legend(ncol=5, fontsize=8, loc="upper center", bbox_to_anchor=(.5, -.1))
    fig.tight_layout(); fig.savefig(FIG_DIR / "07_model_comparison.png", dpi=150); plt.close(fig)

    cm = confusion_matrix(y_te, (test_proba[best] >= thr).astype(int))
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    ax.imshow(cm, cmap="Blues")
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, f"{v:,}", ha="center", va="center", fontsize=13,
                color="white" if v > cm.max() / 2 else "black")
    ax.set_xticks([0, 1], ["Retained", "Churned"]); ax.set_yticks([0, 1], ["Retained", "Churned"])
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    ax.set_title(f"{best} - confusion matrix\n(threshold {thr:.2f})")
    fig.tight_layout(); fig.savefig(FIG_DIR / "08_confusion_matrix.png", dpi=150); plt.close(fig)

    # ---------- explainability ----------
    prep, model = pipe.named_steps["prep"], pipe.named_steps["model"]
    feat_names = list(prep.get_feature_names_out())
    Xt_te = pd.DataFrame(pipe[:-1].transform(X_te), columns=feat_names)

    imp = pd.Series(model.feature_importances_, index=feat_names).sort_values()
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.barh([pretty_name(i) for i in imp.index], imp.values, color=BLUE)
    ax.set_title(f"Feature importance - {best}")
    fig.tight_layout(); fig.savefig(FIG_DIR / "09_feature_importance.png", dpi=150); plt.close(fig)

    explainer = shap.TreeExplainer(model)
    sv = explainer.shap_values(Xt_te)
    if isinstance(sv, list):
        sv = sv[1]
    shap_df = Xt_te.rename(columns=pretty_name)
    plt.figure()
    shap.summary_plot(sv, shap_df, show=False, max_display=15)
    plt.title("SHAP summary (test set)"); plt.tight_layout()
    plt.savefig(FIG_DIR / "10_shap_summary.png", dpi=150, bbox_inches="tight"); plt.close("all")
    mean_abs = pd.Series(np.abs(sv).mean(0), index=feat_names).sort_values(ascending=False)

    pdp_feats = ["Age", "NumOfProducts", "Balance", "IsActiveMember"]
    fig, ax = plt.subplots(1, 4, figsize=(16, 3.8))
    PartialDependenceDisplay.from_estimator(pipe, X_te, pdp_feats, ax=ax, grid_resolution=30)
    fig.suptitle(f"Partial dependence - {best} (predicted churn probability)")
    fig.tight_layout(); fig.savefig(FIG_DIR / "11_partial_dependence.png", dpi=150); plt.close(fig)

    # ---------- risk bands, measured on unseen test customers ----------
    bands = pd.cut(test_proba[best], [0, .3, .6, 1.0001], labels=["Low", "Medium", "High"], include_lowest=True)
    band_table = pd.DataFrame({"band": bands, "y": y_te.values}).groupby("band", observed=True)["y"].agg(["size", "mean"])

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(test_proba[best][y_te == 0], bins=40, alpha=.6, color=BLUE, label="Retained")
    ax.hist(test_proba[best][y_te == 1], bins=40, alpha=.6, color=RED, label="Churned")
    ax.axvline(thr, color="k", ls="--", label=f"Threshold {thr:.2f}")
    ax.set_xlabel("Predicted churn probability"); ax.set_ylabel("Customers")
    ax.set_title("Churn probability distribution (test set)"); ax.legend()
    fig.tight_layout(); fig.savefig(FIG_DIR / "12_probability_distribution.png", dpi=150); plt.close(fig)

    # Top-decile lift: how concentrated churners are in the riskiest 10%
    order = np.argsort(-test_proba[best])
    top10 = y_te.values[order[: len(order) // 10]].mean()

    joblib.dump({"pipeline": pipe, "threshold": thr, "model_name": best,
                 "feature_names": feat_names}, MODEL_DIR / "churn_model.joblib", compress=3)
    metrics = {
        "best_model": best, "threshold": thr, "results": results,
        "confusion_matrix": cm.tolist(),
        "top_features_shap": {pretty_name(k): round(float(v), 4) for k, v in mean_abs.head(10).items()},
        "risk_bands": {str(k): {"customers": int(r["size"]), "actual_churn_rate": round(r["mean"] * 100, 1)}
                       for k, r in band_table.iterrows()},
        "top_decile_churn_rate": round(float(top10) * 100, 1),
        "test_size": int(len(y_te)),
    }
    (MODEL_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps({k: metrics[k] for k in ["top_features_shap", "risk_bands", "top_decile_churn_rate",
                                              "confusion_matrix"]}, indent=2))


if __name__ == "__main__":
    main()
