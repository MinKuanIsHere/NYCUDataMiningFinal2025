import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import MinMaxScaler

import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostClassifier


DATA_DIR = Path(__file__).resolve().parents[1] / "data"
SUB_DIR = Path(__file__).resolve().parents[1] / "submissions"


def split_concept_list(series: pd.Series) -> pd.Series:
    return (
        series.fillna("")
        .astype(str)
        .apply(lambda s: [c.strip() for c in s.split("&&") if c.strip()])
    )


def kfold_target_encoding(df: pd.DataFrame, col: str, target: str, n_splits: int, seed: int):
    df_encoded = pd.Series(index=df.index, dtype=float)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    global_mean = df[target].mean()

    for train_idx, val_idx in skf.split(df, df[target]):
        fold_train = df.iloc[train_idx]
        fold_val = df.iloc[val_idx]
        means = fold_train.groupby(col)[target].mean()
        df_encoded.iloc[val_idx] = fold_val[col].map(means)

    df_encoded.fillna(global_mean, inplace=True)
    return df_encoded


def build_features(train: pd.DataFrame, test: pd.DataFrame, n_splits: int, seed: int):
    train = train.copy()
    test = test.copy()

    train["concept_list"] = split_concept_list(train["concepts_of_the_problem"])
    test["concept_list"] = split_concept_list(test["concepts_of_the_problem"])

    # Global mean
    global_mean = train["response"].mean()

    # Question target encoding (KFold)
    train["question_te"] = kfold_target_encoding(train, "question_id", "response", n_splits, seed)
    question_mean_map = train.groupby("question_id")["response"].mean().to_dict()
    test["question_te"] = test["question_id"].map(question_mean_map).fillna(global_mean)

    # Category mean
    category_mean_map = train.groupby("category")["response"].mean().to_dict()
    train["category_te"] = train["category"].map(category_mean_map).fillna(global_mean)
    test["category_te"] = test["category"].map(category_mean_map).fillna(global_mean)

    # Concept mean (explode concept list)
    concept_mean_map = (
        train.explode("concept_list")
        .groupby("concept_list")["response"]
        .mean()
        .to_dict()
    )

    def concept_te(concepts):
        if not concepts:
            return global_mean
        vals = [concept_mean_map.get(c, global_mean) for c in concepts]
        return float(np.mean(vals))

    train["concept_te"] = train["concept_list"].apply(concept_te)
    test["concept_te"] = test["concept_list"].apply(concept_te)

    # Student accuracy
    student_mean_map = train.groupby("student_id")["response"].mean().to_dict()
    train["student_acc"] = train["student_id"].map(student_mean_map).fillna(global_mean)
    test["student_acc"] = test["student_id"].map(student_mean_map).fillna(global_mean)

    # Counts
    train["student_count"] = train.groupby("student_id")["response"].transform("count")
    train["question_count"] = train.groupby("question_id")["response"].transform("count")
    train["concept_count"] = train["concept_list"].apply(len)

    student_count_map = train.groupby("student_id")["response"].count().to_dict()
    question_count_map = train.groupby("question_id")["response"].count().to_dict()

    test["student_count"] = test["student_id"].map(student_count_map).fillna(0)
    test["question_count"] = test["question_id"].map(question_count_map).fillna(0)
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


def train_and_predict(X, y, X_test, n_splits: int, seed: int, verbose: bool):
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)

    oof_lgb = np.zeros(len(X))
    oof_cat = np.zeros(len(X))
    oof_xgb = np.zeros(len(X))

    test_lgb = np.zeros(len(X_test))
    test_cat = np.zeros(len(X_test))
    test_xgb = np.zeros(len(X_test))

    for fold, (tr_idx, val_idx) in enumerate(skf.split(X, y), start=1):
        X_tr, y_tr = X.iloc[tr_idx], y.iloc[tr_idx]
        X_val, y_val = X.iloc[val_idx], y.iloc[val_idx]

        if verbose:
            print(f"\n[Fold {fold}]")

        lgb_model = lgb.LGBMClassifier(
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
            callbacks=[lgb.early_stopping(100), lgb.log_evaluation(200)],
        )
        oof_lgb[val_idx] = lgb_model.predict_proba(X_val)[:, 1]
        test_lgb += lgb_model.predict_proba(X_test)[:, 1] / n_splits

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

    if verbose:
        print(f"\n[OOF] LightGBM AUC: {roc_auc_score(y, oof_lgb):.5f}")
        print(f"[OOF] CatBoost  AUC: {roc_auc_score(y, oof_cat):.5f}")
        print(f"[OOF] XGBoost   AUC: {roc_auc_score(y, oof_xgb):.5f}")

    oof_stack = np.vstack([oof_lgb, oof_cat, oof_xgb]).T
    test_stack = np.vstack([test_lgb, test_cat, test_xgb]).T

    meta_model = LogisticRegression(max_iter=1000, random_state=seed)
    meta_model.fit(oof_stack, y)
    oof_meta = meta_model.predict_proba(oof_stack)[:, 1]
    test_meta = meta_model.predict_proba(test_stack)[:, 1]

    if verbose:
        print(f"[OOF] Stacking AUC: {roc_auc_score(y, oof_meta):.5f}")

    return test_meta


def main(n_splits: int, seed: int, verbose: bool):
    SUB_DIR.mkdir(parents=True, exist_ok=True)

    train = pd.read_csv(DATA_DIR / "train.csv")
    test = pd.read_csv(DATA_DIR / "test.csv")

    X, y, X_test, feature_names = build_features(train, test, n_splits, seed)

    if verbose:
        print(f"[D] Features: {feature_names}")
        print(f"[D] Train shape: {X.shape}, Test shape: {X_test.shape}")

    preds = train_and_predict(X, y, X_test, n_splits, seed, verbose)

    submission = pd.DataFrame({
        "interaction_id": test["interaction_id"],
        "response": preds,
    })
    out_path = SUB_DIR / "submission_D_stacking.csv"
    submission.to_csv(out_path, index=False)
    print(f"[D] Saved stacking submission to {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Strategy D: Gradient boosting stacking ensemble.")
    parser.add_argument("--n_splits", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    main(n_splits=args.n_splits, seed=args.seed, verbose=args.verbose)


