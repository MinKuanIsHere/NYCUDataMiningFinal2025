import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.decomposition import PCA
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


def assign_question_folds(train: pd.DataFrame, n_splits: int, seed: int) -> pd.Series:
    stats = (
        train.groupby("question_id")["response"]
        .agg(["mean", "count"])
        .reset_index()
    )
    # discretize mean accuracy for stratification
    strat_target = np.clip((stats["mean"] * 10).astype(int), 0, 9)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)

    fold_map = {}
    for fold, (_, val_idx) in enumerate(skf.split(stats["question_id"], strat_target)):
        q_ids = stats.iloc[val_idx]["question_id"].tolist()
        for q in q_ids:
            fold_map[q] = fold
    return train["question_id"].map(fold_map).astype(int)


def build_features(train: pd.DataFrame, test: pd.DataFrame, n_splits: int, seed: int):
    train = train.copy()
    test = test.copy()

    train["concept_list"] = split_concept_list(train["concepts_of_the_problem"])
    test["concept_list"] = split_concept_list(test["concepts_of_the_problem"])

    global_mean = train["response"].mean()

    # Question target encoding (KFold)
    question_te = np.zeros(len(train))
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for train_idx, val_idx in skf.split(train, train["response"]):
        fold_means = train.iloc[train_idx].groupby("question_id")["response"].mean()
        question_te[val_idx] = train.iloc[val_idx]["question_id"].map(fold_means)
    train["question_te"] = pd.Series(question_te).fillna(global_mean)
    question_mean_map = train.groupby("question_id")["response"].mean().to_dict()
    test["question_te"] = test["question_id"].map(question_mean_map).fillna(global_mean)

    # Category mean
    category_mean_map = train.groupby("category")["response"].mean().to_dict()
    train["category_te"] = train["category"].map(category_mean_map).fillna(global_mean)
    test["category_te"] = test["category"].map(category_mean_map).fillna(global_mean)

    # Concept mean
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

    # Student stats
    student_mean_map = train.groupby("student_id")["response"].mean().to_dict()
    train["student_acc"] = train["student_id"].map(student_mean_map).fillna(global_mean)
    test["student_acc"] = test["student_id"].map(student_mean_map).fillna(global_mean)

    student_count_map = train.groupby("student_id")["response"].count().to_dict()
    question_count_map = train.groupby("question_id")["response"].count().to_dict()

    train["student_count"] = train["student_id"].map(student_count_map)
    train["question_count"] = train["question_id"].map(question_count_map)
    train["concept_count"] = train["concept_list"].apply(len)

    test["student_count"] = test["student_id"].map(student_count_map).fillna(0)
    test["question_count"] = test["question_id"].map(question_count_map).fillna(0)
    test["concept_count"] = test["concept_list"].apply(len)

    # Text embeddings (mpnet) + PCA
    model = SentenceTransformer("sentence-transformers/all-mpnet-base-v2")
    question_texts = (
        pd.concat(
            [
                train[["question_id", "Problem"]],
                test[["question_id", "Problem"]],
            ],
            axis=0,
        )
        .drop_duplicates("question_id")
        .reset_index(drop=True)
    )
    embeddings = model.encode(
        question_texts["Problem"].tolist(),
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    pca = PCA(n_components=min(32, embeddings.shape[1]), random_state=seed)
    emb_reduced = pca.fit_transform(embeddings)
    emb_cols = [f"q_emb_{i}" for i in range(emb_reduced.shape[1])]
    emb_df = pd.DataFrame(emb_reduced, columns=emb_cols)
    emb_df["question_id"] = question_texts["question_id"]

    train = train.merge(emb_df, on="question_id", how="left")
    test = test.merge(emb_df, on="question_id", how="left")

    # Interaction features
    train["interaction_student_concept"] = train["student_acc"] * train["concept_te"]
    train["interaction_student_category"] = train["student_acc"] * train["category_te"]
    train["interaction_question_concept"] = train["question_te"] * train["concept_te"]
    train["interaction_question_category"] = train["question_te"] * train["category_te"]
    train["concept_density"] = train["concept_count"] / (train["question_count"] + 1)

    test["interaction_student_concept"] = test["student_acc"] * test["concept_te"]
    test["interaction_student_category"] = test["student_acc"] * test["category_te"]
    test["interaction_question_concept"] = test["question_te"] * test["concept_te"]
    test["interaction_question_category"] = test["question_te"] * test["category_te"]
    test["concept_density"] = test["concept_count"] / (test["question_count"] + 1)

    base_features = [
        "question_te",
        "concept_te",
        "category_te",
        "student_acc",
        "student_count",
        "question_count",
        "concept_count",
        "interaction_student_concept",
        "interaction_student_category",
        "interaction_question_concept",
        "interaction_question_category",
        "concept_density",
    ]
    feature_cols = base_features + emb_cols

    X = train[feature_cols].copy()
    y = train["response"].astype(int).copy()
    X_test = test[feature_cols].copy()

    scaler = MinMaxScaler()
    X = pd.DataFrame(scaler.fit_transform(X), columns=feature_cols)
    X_test = pd.DataFrame(scaler.transform(X_test), columns=feature_cols)

    folds = assign_question_folds(train, n_splits, seed).to_numpy()

    return X, y, X_test, feature_cols, folds


def train_and_predict(
    X: pd.DataFrame,
    y: pd.Series,
    X_test: pd.DataFrame,
    folds: np.ndarray,
    n_splits: int,
    seed: int,
    verbose: bool,
):
    oof_lgb = np.zeros(len(X))
    oof_cat = np.zeros(len(X))
    oof_xgb = np.zeros(len(X))

    test_lgb = np.zeros(len(X_test))
    test_cat = np.zeros(len(X_test))
    test_xgb = np.zeros(len(X_test))

    for fold in range(n_splits):
        val_idx = np.where(folds == fold)[0]
        train_idx = np.where(folds != fold)[0]
        if len(val_idx) == 0:
            continue

        X_tr, y_tr = X.iloc[train_idx], y.iloc[train_idx]
        X_val, y_val = X.iloc[val_idx], y.iloc[val_idx]

        if verbose:
            print(f"\n[E] Fold {fold + 1} | train {len(train_idx)} rows | val {len(val_idx)} rows")

        lgb_model = lgb.LGBMClassifier(
            objective="binary",
            metric="auc",
            learning_rate=0.015,
            num_leaves=256,
            max_depth=-1,
            min_child_samples=25,
            subsample=0.8,
            colsample_bytree=0.85,
            reg_alpha=1.0,
            reg_lambda=2.0,
            bagging_freq=1,
            n_estimators=4000,
            random_state=seed + fold,
            verbosity=-1,
        )
        lgb_model.fit(
            X_tr,
            y_tr,
            eval_set=[(X_val, y_val)],
            callbacks=[lgb.early_stopping(150), lgb.log_evaluation(300)],
        )
        oof_lgb[val_idx] = lgb_model.predict_proba(X_val)[:, 1]
        test_lgb += lgb_model.predict_proba(X_test)[:, 1] / n_splits

        cat_model = CatBoostClassifier(
            iterations=2500,
            learning_rate=0.02,
            depth=10,
            l2_leaf_reg=5.0,
            eval_metric="AUC",
            loss_function="Logloss",
            bootstrap_type="Bernoulli",
            subsample=0.8,
            random_seed=seed + fold,
            od_type="Iter",
            od_wait=150,
            task_type="CPU",
            verbose=False,
        )
        cat_model.fit(
            X_tr,
            y_tr,
            eval_set=(X_val, y_val),
            use_best_model=True,
            verbose=False,
        )
        oof_cat[val_idx] = cat_model.predict_proba(X_val)[:, 1]
        test_cat += cat_model.predict_proba(X_test)[:, 1] / n_splits

        xgb_model = xgb.XGBClassifier(
            objective="binary:logistic",
            eval_metric="auc",
            learning_rate=0.015,
            max_depth=8,
            min_child_weight=3,
            gamma=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=1.0,
            reg_lambda=2.0,
            n_estimators=3500,
            random_state=seed + fold,
            use_label_encoder=False,
            verbosity=0,
            tree_method="hist",
            early_stopping_rounds=200,
        )
        xgb_model.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], verbose=False)
        oof_xgb[val_idx] = xgb_model.predict_proba(X_val)[:, 1]
        test_xgb += xgb_model.predict_proba(X_test)[:, 1] / n_splits

    if verbose:
        print(f"\n[E] OOF LightGBM AUC: {roc_auc_score(y, oof_lgb):.5f}")
        print(f"[E] OOF CatBoost  AUC: {roc_auc_score(y, oof_cat):.5f}")
        print(f"[E] OOF XGBoost   AUC: {roc_auc_score(y, oof_xgb):.5f}")

    oof_stack = np.vstack([oof_lgb, oof_cat, oof_xgb]).T
    test_stack = np.vstack([test_lgb, test_cat, test_xgb]).T

    meta_model = LogisticRegression(max_iter=2000, random_state=seed)
    meta_model.fit(oof_stack, y)
    oof_meta = meta_model.predict_proba(oof_stack)[:, 1]
    test_meta = meta_model.predict_proba(test_stack)[:, 1]

    if verbose:
        print(f"[E] OOF Stacking AUC: {roc_auc_score(y, oof_meta):.5f}")

    return test_meta


def main(n_splits: int, seed: int, verbose: bool):
    SUB_DIR.mkdir(parents=True, exist_ok=True)

    train = pd.read_csv(DATA_DIR / "train.csv")
    test = pd.read_csv(DATA_DIR / "test.csv")

    X, y, X_test, feature_cols, folds = build_features(train, test, n_splits, seed)

    if verbose:
        print(f"[E] Features ({len(feature_cols)}): {feature_cols[:10]}{'...' if len(feature_cols) > 10 else ''}")
        unique_folds, counts = np.unique(folds, return_counts=True)
        print(f"[E] Question-level folds distribution: {dict(zip(unique_folds, counts))}")

    preds = train_and_predict(X, y, X_test, folds, n_splits, seed, verbose)

    submission = pd.DataFrame(
        {"interaction_id": test["interaction_id"], "response": preds}
    )
    out_path = SUB_DIR / "submission_E_stacking.csv"
    submission.to_csv(out_path, index=False)
    print(f"[E] Saved stacking submission to {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Strategy E: question-level CV + enriched features.")
    parser.add_argument("--n_splits", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    main(n_splits=args.n_splits, seed=args.seed, verbose=args.verbose)


