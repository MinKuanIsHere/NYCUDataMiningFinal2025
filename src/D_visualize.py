"""
Generate visualizations for Strategy D:
1. Feature importance (from LightGBM, CatBoost, XGBoost)
2. K-fold validation results (AUC per fold)
3. Model prediction distributions
4. OOF predictions vs true labels
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier, early_stopping, log_evaluation
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import MinMaxScaler
import xgboost as xgb

sns.set_style("whitegrid")
plt.rcParams["figure.dpi"] = 150
plt.rcParams["savefig.dpi"] = 300

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
DOCS_DIR = Path(__file__).resolve().parents[1] / "docs"
SUB_DIR = Path(__file__).resolve().parents[1] / "submissions"


def split_concepts(s: str):
    if pd.isna(s) or not s:
        return []
    return [c.strip() for c in s.split("&&") if c.strip()]


def build_features(train: pd.DataFrame, test: pd.DataFrame, n_splits: int, seed: int):
    train = train.copy()
    test = test.copy()

    train["concept_list"] = train["concepts_of_the_problem"].map(split_concepts)
    test["concept_list"] = test["concepts_of_the_problem"].map(split_concepts)

    # KFold target encoding for question_id
    from sklearn.model_selection import StratifiedKFold as SKF

    train["question_te"] = 0.0
    kf = SKF(n_splits=n_splits, shuffle=True, random_state=seed)
    global_mean = train["response"].mean()

    for tr_idx, val_idx in kf.split(train, train["response"]):
        tr_fold = train.iloc[tr_idx]
        val_fold = train.iloc[val_idx]
        means = tr_fold.groupby("question_id")["response"].mean()
        train.loc[val_idx, "question_te"] = val_fold["question_id"].map(means).fillna(global_mean)

    # For test set, use full training mean
    qid_mean = train.groupby("question_id")["response"].mean().to_dict()
    test["question_te"] = test["question_id"].map(qid_mean).fillna(global_mean)

    # Concept TE
    concept_mean_map = train.explode("concept_list").groupby("concept_list")["response"].mean().to_dict()

    def compute_concept_te(concept_list, concept_map, default):
        values = [concept_map.get(cid, default) for cid in concept_list]
        return np.mean(values) if values else default

    train["concept_te"] = train["concept_list"].apply(lambda x: compute_concept_te(x, concept_mean_map, global_mean))
    test["concept_te"] = test["concept_list"].apply(lambda x: compute_concept_te(x, concept_mean_map, global_mean))

    # Category TE
    cat_mean = train.groupby("category")["response"].mean().to_dict()
    train["category_te"] = train["category"].map(cat_mean).fillna(global_mean)
    test["category_te"] = test["category"].map(cat_mean).fillna(global_mean)

    # Student accuracy
    user_acc_map = train.groupby("student_id")["response"].mean().to_dict()
    train["student_acc"] = train["student_id"].map(user_acc_map).fillna(global_mean)
    test["student_acc"] = test["student_id"].map(user_acc_map).fillna(global_mean)

    # Frequency features
    train["student_count"] = train.groupby("student_id")["response"].transform("count")
    train["question_count"] = train.groupby("question_id")["response"].transform("count")
    train["concept_count"] = train["concept_list"].apply(len)

    test["student_count"] = test["student_id"].map(train.groupby("student_id")["response"].count()).fillna(0)
    test["question_count"] = test["question_id"].map(train.groupby("question_id")["response"].count()).fillna(0)
    test["concept_count"] = test["concept_list"].apply(len)

    features = [
        "question_te",
        "concept_te",
        "category_te",
        "student_acc",
        "student_count",
        "question_count",
        "concept_count",
    ]

    X = train[features].copy()
    y = train["response"].astype(int).copy()
    X_test = test[features].copy()

    scaler = MinMaxScaler()
    X = pd.DataFrame(scaler.fit_transform(X), columns=features)
    X_test = pd.DataFrame(scaler.transform(X_test), columns=features)

    return X, y, X_test, features


def train_and_visualize(X, y, X_test, feature_names, n_splits: int, seed: int):
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)

    oof_lgb = np.zeros(len(X))
    oof_cat = np.zeros(len(X))
    oof_xgb = np.zeros(len(X))

    test_lgb = np.zeros(len(X_test))
    test_cat = np.zeros(len(X_test))
    test_xgb = np.zeros(len(X_test))

    # Store fold results and models
    fold_results = []
    lgb_models = []
    cat_models = []
    xgb_models = []

    for fold, (tr_idx, val_idx) in enumerate(skf.split(X, y), start=1):
        X_tr, y_tr = X.iloc[tr_idx], y.iloc[tr_idx]
        X_val, y_val = X.iloc[val_idx], y.iloc[val_idx]

        # LightGBM
        lgb_model = LGBMClassifier(
            objective="binary",
            metric="auc",
            learning_rate=0.02,
            num_leaves=128,
            max_depth=-1,
            subsample=0.9,
            colsample_bytree=0.9,
            reg_alpha=1.0,
            reg_lambda=1.0,
            n_estimators=2000,
            random_state=seed + fold,
            verbosity=-1,
        )
        lgb_model.fit(
            X_tr,
            y_tr,
            eval_set=[(X_val, y_val)],
            callbacks=[early_stopping(100), log_evaluation(0)],
        )
        oof_lgb[val_idx] = lgb_model.predict_proba(X_val)[:, 1]
        test_lgb += lgb_model.predict_proba(X_test)[:, 1] / n_splits
        lgb_models.append(lgb_model)
        fold_auc_lgb = roc_auc_score(y_val, oof_lgb[val_idx])

        # CatBoost
        cat_model = CatBoostClassifier(
            iterations=2000,
            learning_rate=0.02,
            depth=8,
            eval_metric="AUC",
            loss_function="Logloss",
            random_seed=seed + fold,
            od_type="Iter",
            od_wait=100,
            task_type="CPU",
            verbose=False,
        )
        cat_model.fit(X_tr, y_tr, eval_set=(X_val, y_val), use_best_model=True, verbose=False)
        oof_cat[val_idx] = cat_model.predict_proba(X_val)[:, 1]
        test_cat += cat_model.predict_proba(X_test)[:, 1] / n_splits
        cat_models.append(cat_model)
        fold_auc_cat = roc_auc_score(y_val, oof_cat[val_idx])

        # XGBoost
        xgb_model = xgb.XGBClassifier(
            objective="binary:logistic",
            eval_metric="auc",
            learning_rate=0.02,
            max_depth=7,
            subsample=0.9,
            colsample_bytree=0.9,
            reg_alpha=1.0,
            reg_lambda=1.0,
            n_estimators=2000,
            random_state=seed + fold,
            use_label_encoder=False,
            verbosity=0,
            tree_method="hist",
            early_stopping_rounds=100,
        )
        xgb_model.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], verbose=False)
        oof_xgb[val_idx] = xgb_model.predict_proba(X_val)[:, 1]
        test_xgb += xgb_model.predict_proba(X_test)[:, 1] / n_splits
        xgb_models.append(xgb_model)
        fold_auc_xgb = roc_auc_score(y_val, oof_xgb[val_idx])

        fold_results.append({
            "fold": fold,
            "lgb": fold_auc_lgb,
            "cat": fold_auc_cat,
            "xgb": fold_auc_xgb,
        })

    # Stacking
    oof_stack = np.vstack([oof_lgb, oof_cat, oof_xgb]).T
    test_stack = np.vstack([test_lgb, test_cat, test_xgb]).T

    meta_model = LogisticRegression(max_iter=1000, random_state=seed)
    meta_model.fit(oof_stack, y)
    oof_meta = meta_model.predict_proba(oof_stack)[:, 1]

    # Calculate overall OOF AUCs
    oof_aucs = {
        "LightGBM": roc_auc_score(y, oof_lgb),
        "CatBoost": roc_auc_score(y, oof_cat),
        "XGBoost": roc_auc_score(y, oof_xgb),
        "Stacking": roc_auc_score(y, oof_meta),
    }

    # ===== Visualization 1: Feature Importance =====
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # Average feature importance across folds
    lgb_importance = np.mean([m.feature_importances_ for m in lgb_models], axis=0)
    cat_importance = np.mean([m.get_feature_importance() for m in cat_models], axis=0)
    xgb_importance = np.mean([m.feature_importances_ for m in xgb_models], axis=0)

    for idx, (model_name, importance) in enumerate([
        ("LightGBM", lgb_importance),
        ("CatBoost", cat_importance),
        ("XGBoost", xgb_importance),
    ]):
        ax = axes[idx]
        df_imp = pd.DataFrame({"feature": feature_names, "importance": importance}).sort_values("importance", ascending=True)
        ax.barh(df_imp["feature"], df_imp["importance"], color=sns.color_palette("viridis", len(df_imp)))
        ax.set_xlabel("Importance", fontsize=11)
        ax.set_title(f"{model_name} Feature Importance", fontsize=12, fontweight="bold")
        ax.grid(axis="x", alpha=0.3)

    plt.tight_layout()
    plt.savefig(DOCS_DIR / "fig_D_feature_importance.png", bbox_inches="tight")
    plt.close()

    # ===== Visualization 2: K-fold Validation Results =====
    fig, ax = plt.subplots(figsize=(10, 6))

    df_folds = pd.DataFrame(fold_results)
    x = np.arange(1, n_splits + 1)
    width = 0.25

    ax.bar(x - width, df_folds["lgb"], width, label="LightGBM", alpha=0.8, color="#1f77b4")
    ax.bar(x, df_folds["cat"], width, label="CatBoost", alpha=0.8, color="#ff7f0e")
    ax.bar(x + width, df_folds["xgb"], width, label="XGBoost", alpha=0.8, color="#2ca02c")

    # Add mean lines
    for model, color, offset in [("lgb", "#1f77b4", -width), ("cat", "#ff7f0e", 0), ("xgb", "#2ca02c", width)]:
        mean_val = df_folds[model].mean()
        ax.axhline(mean_val, color=color, linestyle="--", alpha=0.7, linewidth=2)
        ax.text(n_splits + 0.3, mean_val, f"Mean: {mean_val:.4f}", va="center", color=color, fontweight="bold")

    ax.set_xlabel("Fold", fontsize=12)
    ax.set_ylabel("AUC", fontsize=12)
    ax.set_title("Strategy D: K-fold Validation Results (5-fold)", fontsize=14, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([f"Fold {i}" for i in x])
    ax.legend(loc="lower right", fontsize=11)
    ax.grid(axis="y", alpha=0.3)
    ax.set_ylim([0.6, 0.75])

    plt.tight_layout()
    plt.savefig(DOCS_DIR / "fig_D_kfold_results.png", bbox_inches="tight")
    plt.close()

    # ===== Visualization 3: Model Prediction Distributions =====
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    models_data = [
        ("LightGBM", oof_lgb, oof_aucs["LightGBM"]),
        ("CatBoost", oof_cat, oof_aucs["CatBoost"]),
        ("XGBoost", oof_xgb, oof_aucs["XGBoost"]),
        ("Stacking", oof_meta, oof_aucs["Stacking"]),
    ]

    for idx, (model_name, preds, auc_val) in enumerate(models_data):
        ax = axes[idx // 2, idx % 2]

        # Separate predictions by true label
        preds_correct = preds[y == 1]
        preds_incorrect = preds[y == 0]

        ax.hist(preds_incorrect, bins=30, alpha=0.6, label="Incorrect (y=0)", color="#d62728", density=True)
        ax.hist(preds_correct, bins=30, alpha=0.6, label="Correct (y=1)", color="#2ca02c", density=True)

        ax.set_xlabel("Predicted Probability", fontsize=11)
        ax.set_ylabel("Density", fontsize=11)
        ax.set_title(f"{model_name} (AUC: {auc_val:.4f})", fontsize=12, fontweight="bold")
        ax.legend(fontsize=10)
        ax.grid(alpha=0.3)
        ax.set_xlim([0, 1])

    plt.tight_layout()
    plt.savefig(DOCS_DIR / "fig_D_prediction_distributions.png", bbox_inches="tight")
    plt.close()

    # ===== Visualization 4: OOF Predictions vs True Labels (Stacking) =====
    fig, ax = plt.subplots(figsize=(10, 8))

    # Create bins for predicted probabilities
    bins = np.linspace(0, 1, 21)
    bin_centers = (bins[:-1] + bins[1:]) / 2

    correct_preds = oof_meta[y == 1]
    incorrect_preds = oof_meta[y == 0]

    hist_correct, _ = np.histogram(correct_preds, bins=bins, density=True)
    hist_incorrect, _ = np.histogram(incorrect_preds, bins=bins, density=True)

    ax.plot(bin_centers, hist_correct, marker="o", label="Correct (y=1)", linewidth=2, markersize=6, color="#2ca02c")
    ax.plot(bin_centers, hist_incorrect, marker="s", label="Incorrect (y=0)", linewidth=2, markersize=6, color="#d62728")

    ax.set_xlabel("Predicted Probability", fontsize=12)
    ax.set_ylabel("Density", fontsize=12)
    ax.set_title(f"Strategy D Stacking: Prediction Distribution by True Label\n(OOF AUC: {oof_aucs['Stacking']:.4f})", fontsize=13, fontweight="bold")
    ax.legend(fontsize=11)
    ax.grid(alpha=0.3)
    ax.set_xlim([0, 1])

    plt.tight_layout()
    plt.savefig(DOCS_DIR / "fig_D_oof_distribution.png", bbox_inches="tight")
    plt.close()

    print(f"[D Visualize] Generated 4 visualizations in {DOCS_DIR}/")
    print(f"  - fig_D_feature_importance.png")
    print(f"  - fig_D_kfold_results.png")
    print(f"  - fig_D_prediction_distributions.png")
    print(f"  - fig_D_oof_distribution.png")
    print(f"\n[OOF AUCs] {oof_aucs}")

    return oof_aucs, fold_results


def main():
    parser = argparse.ArgumentParser(description="Generate visualizations for Strategy D.")
    parser.add_argument("--n_splits", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    DOCS_DIR.mkdir(parents=True, exist_ok=True)

    train = pd.read_csv(DATA_DIR / "train.csv")
    test = pd.read_csv(DATA_DIR / "test.csv")

    X, y, X_test, feature_names = build_features(train, test, args.n_splits, args.seed)

    oof_aucs, fold_results = train_and_visualize(X, y, X_test, feature_names, args.n_splits, args.seed)


if __name__ == "__main__":
    main()

