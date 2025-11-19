import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from A_baseline import build_priors as build_priors_a
from A_validate import generate_predictions as generate_preds_a
from B_rolling import (
    build_features_test,
    build_online_features_train,
    build_priors as build_priors_b,
    seed_student_states_from_train,
)
from C_semantic_knn import build_embeddings, build_priors as build_priors_c
from C_validate import build_student_histories, generate_predictions as generate_preds_c
from validation_utils import time_split_per_student


DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def evaluate_strategies(
    ratio: float,
    m_smooth: int,
    k_personal: int,
    k_global: int,
    c_model: str,
    verbose: bool = True,
):
    data = pd.read_csv(DATA_DIR / "train.csv").sort_values(["student_id", "interaction_id"])
    split = time_split_per_student(data, ratio=ratio)
    if split.val.empty:
        raise ValueError("Validation split empty. Adjust ratio.")

    y_val = split.val["response"].astype(float).values

    # Strategy A
    mu_a, item_acc_a, cat_acc_a, concept_acc_a = build_priors_a(split.train, m=m_smooth)
    pred_a = np.array(generate_preds_a(split.val, mu_a, item_acc_a, cat_acc_a, concept_acc_a))
    auc_a = roc_auc_score(y_val, pred_a)
    if verbose:
        print(f"[A] AUROC: {auc_a:.4f}")

    # Strategy B
    mu_b, item_acc_b, cat_acc_b, concept_acc_b = build_priors_b(split.train, m=m_smooth)
    X_train_b, y_train_b = build_online_features_train(split.train, item_acc_b, cat_acc_b, concept_acc_b, mu_b)
    scaler_b = StandardScaler()
    X_train_b_scaled = scaler_b.fit_transform(X_train_b)
    clf_b = LogisticRegression(max_iter=1000, C=1.0, solver="lbfgs")
    clf_b.fit(X_train_b_scaled, y_train_b)

    seed_states = seed_student_states_from_train(split.train)
    X_val_b = build_features_test(split.val, item_acc_b, cat_acc_b, concept_acc_b, mu_b, seed_states)
    pred_b = clf_b.predict_proba(scaler_b.transform(X_val_b))[:, 1]
    auc_b = roc_auc_score(y_val, pred_b)
    if verbose:
        print(f"[B] AUROC: {auc_b:.4f}")

    # Strategy C
    mu_c, item_acc_c, cat_acc_c, concept_acc_c = build_priors_c(split.train, m=m_smooth)
    enc = SentenceTransformer(c_model)
    q_train = split.train[["question_id", "Problem"]].drop_duplicates("question_id").reset_index(drop=True)
    q_train_vecs = build_embeddings(enc, q_train["Problem"])
    qid2idx = {qid: idx for idx, qid in enumerate(q_train["question_id"].tolist())}
    stu_histories = build_student_histories(split.train, qid2idx, q_train_vecs)
    pred_c = np.array(
        generate_preds_c(
            split.val,
            mu_c,
            item_acc_c,
            cat_acc_c,
            concept_acc_c,
            q_train,
            q_train_vecs,
            stu_histories,
            enc,
            k_personal,
            k_global,
        )
    )
    auc_c = roc_auc_score(y_val, pred_c)
    if verbose:
        print(f"[C] AUROC: {auc_c:.4f}")

    preds = np.vstack([pred_a, pred_b, pred_c]).T
    return split, y_val, preds, (auc_a, auc_b, auc_c)


def search_weighted_ensemble(preds: np.ndarray, y_true: np.ndarray, step: float = 0.1):
    best_auc = -np.inf
    best_weights = None
    for w_a in np.arange(0.0, 1.0 + 1e-9, step):
        for w_b in np.arange(0.0, 1.0 - w_a + 1e-9, step):
            w_c = 1.0 - w_a - w_b
            if w_c < -1e-9:
                continue
            weights = np.array([w_a, w_b, w_c])
            combined = preds @ weights
            auc = roc_auc_score(y_true, combined)
            if auc > best_auc:
                best_auc = auc
                best_weights = weights
    return best_auc, best_weights


def logistic_stack(preds: np.ndarray, y_true: np.ndarray):
    scaler = StandardScaler()
    inputs = scaler.fit_transform(preds)
    clf = LogisticRegression(max_iter=1000)
    clf.fit(inputs, y_true)
    stacked = clf.predict_proba(inputs)[:, 1]
    auc = roc_auc_score(y_true, stacked)
    return auc, clf, scaler


def main():
    parser = argparse.ArgumentParser(description="Ensemble validation across strategies A/B/C.")
    parser.add_argument("--ratio", type=float, default=0.7, help="Train fraction per student.")
    parser.add_argument("--smooth", type=int, default=20, help="m-estimate smoothing for priors.")
    parser.add_argument("--k_personal", type=int, default=5, help="C-strategy personal k.")
    parser.add_argument("--k_global", type=int, default=100, help="C-strategy global k.")
    parser.add_argument("--weight_step", type=float, default=0.1, help="Grid step for weight search.")
    parser.add_argument("--c_model", type=str, default="sentence-transformers/all-MiniLM-L6-v2", help="Embedding model for strategy C.")
    parser.add_argument("--save", type=Path, default=None, help="Optional path to save validation predictions CSV.")
    args = parser.parse_args()

    split, y_val, preds, aucs = evaluate_strategies(
        ratio=args.ratio,
        m_smooth=args.smooth,
        k_personal=args.k_personal,
        k_global=args.k_global,
        c_model=args.c_model,
    )
    print(f"[Summary] Individual AUROCs A/B/C: {aucs[0]:.4f} / {aucs[1]:.4f} / {aucs[2]:.4f}")

    best_auc, weights = search_weighted_ensemble(preds, y_val, step=args.weight_step)
    if weights is not None:
        print(f"[Ensemble] Best weighted AUROC {best_auc:.4f} with weights A/B/C = {weights}")

    stack_auc, stack_clf, stack_scaler = logistic_stack(preds, y_val)
    print(f"[Ensemble] Logistic stacking AUROC: {stack_auc:.4f}")

    if args.save:
        args.save.parent.mkdir(parents=True, exist_ok=True)
        df_out = split.val[["interaction_id", "student_id", "question_id", "response"]].copy()
        df_out["pred_A"] = preds[:, 0]
        df_out["pred_B"] = preds[:, 1]
        df_out["pred_C"] = preds[:, 2]
        df_out.to_csv(args.save, index=False)
        print(f"[Info] Saved validation predictions to {args.save}")


if __name__ == "__main__":
    main()


