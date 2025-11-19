import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.metrics import roc_auc_score
from sklearn.metrics.pairwise import cosine_similarity

from C_semantic_knn import (
    build_embeddings,
    build_priors,
    fuse_probs,
    split_concepts,
)
from validation_utils import time_split_per_student


DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def build_student_histories(train_df: pd.DataFrame, qid2idx, q_vecs):
    histories = {}
    for sid, df_s in train_df.groupby("student_id"):
        df_s = df_s.sort_values("interaction_id")
        vecs, ys = [], []
        for _, r in df_s.iterrows():
            idx = qid2idx.get(r["question_id"])
            if idx is not None:
                vecs.append(q_vecs[idx])
                ys.append(float(r["response"]))
        if vecs:
            histories[sid] = {"vecs": np.vstack(vecs), "ys": np.array(ys, dtype=float)}
        else:
            histories[sid] = {"vecs": np.zeros((0, q_vecs.shape[1])), "ys": np.zeros((0,), dtype=float)}
    return histories


def generate_predictions(
    val_df: pd.DataFrame,
    mu: float,
    item_acc,
    cat_acc,
    concept_acc,
    q_train,
    q_train_vecs,
    stu_histories,
    enc: SentenceTransformer,
    k_personal: int,
    k_global: int,
):
    q_val = val_df[["question_id", "Problem", "category", "concepts_of_the_problem", "student_id"]].copy()
    q_val["concepts_list"] = q_val["concepts_of_the_problem"].map(split_concepts)
    val_vecs = build_embeddings(enc, q_val["Problem"])

    preds = []
    for i, r in q_val.reset_index(drop=True).iterrows():
        sid = r["student_id"]
        v = val_vecs[i]
        cat = r["category"]
        cons = r["concepts_list"]

        p_item = item_acc.get(r["question_id"])
        p_cat = cat_acc.get(cat)
        p_con = None
        if cons:
            con_vals = [concept_acc[c] for c in cons if c in concept_acc]
            if con_vals:
                p_con = float(np.mean(con_vals))
        base_vals = [x for x in [p_item, p_cat, p_con] if x is not None]
        p_base = float(np.mean(base_vals)) if base_vals else None

        # Personal
        personal_hist = stu_histories.get(sid, {"vecs": np.zeros((0, val_vecs.shape[1])), "ys": np.zeros((0,))})
        p_personal = None
        if personal_hist["vecs"].shape[0] > 0:
            sims = cosine_similarity([v], personal_hist["vecs"])[0]
            if sims.size > 0:
                top = np.argsort(-sims)[:k_personal]
                w = sims[top].clip(min=1e-6)
                p_personal = float(np.average(personal_hist["ys"][top], weights=w))

        # Global
        sims_g = cosine_similarity([v], q_train_vecs)[0]
        top_g = np.argsort(-sims_g)[:k_global]
        w_g = sims_g[top_g].clip(min=1e-6)
        item_scores = [item_acc.get(q_train.iloc[j]["question_id"], mu) for j in top_g]
        p_global = float(np.average(item_scores, weights=w_g))

        preds.append(fuse_probs(mu, p_personal=p_personal, p_global_sem=p_global, p_base=p_base, w=(0.4, 0.4, 0.2)))

    return preds


def run_validation(
    split_ratio: float = 0.7,
    m_smooth: int = 20,
    k_personal: int = 5,
    k_global: int = 100,
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
):
    data = pd.read_csv(DATA_DIR / "train.csv").sort_values(["student_id", "interaction_id"])
    split = time_split_per_student(data, ratio=split_ratio)

    if split.val.empty:
        raise ValueError("Validation split is empty. Adjust the split ratio.")

    mu, item_acc, cat_acc, concept_acc = build_priors(split.train, m=m_smooth)

    enc = SentenceTransformer(model_name)
    q_train = split.train[["question_id", "Problem"]].drop_duplicates("question_id").reset_index(drop=True)
    q_train_vecs = build_embeddings(enc, q_train["Problem"])
    qid2idx = {qid: idx for idx, qid in enumerate(q_train["question_id"].tolist())}

    stu_histories = build_student_histories(split.train, qid2idx, q_train_vecs)

    preds = generate_predictions(
        split.val,
        mu,
        item_acc,
        cat_acc,
        concept_acc,
        q_train,
        q_train_vecs,
        stu_histories,
        enc,
        k_personal,
        k_global,
    )

    y_val = split.val["response"].astype(float).values
    score = roc_auc_score(y_val, preds)
    print(f"[Validation C] AUROC (ratio={split_ratio:.2f}, m={m_smooth}, model={model_name}): {score:.4f}")
    print(f"Train rows: {len(split.train)}, Val rows: {len(split.val)}")


def main():
    parser = argparse.ArgumentParser(description="Time-split validation for Strategy C (semantic kNN).")
    parser.add_argument("--ratio", type=float, default=0.7, help="Fraction of each student's interactions for training.")
    parser.add_argument("--smooth", type=int, default=20, help="m-estimate smoothing strength for priors.")
    parser.add_argument("--k_personal", type=int, default=5, help="Top-k personal neighbors.")
    parser.add_argument("--k_global", type=int, default=100, help="Top-k global neighbors.")
    parser.add_argument("--model", type=str, default="sentence-transformers/all-MiniLM-L6-v2", help="Embedding model name.")
    args = parser.parse_args()

    run_validation(
        split_ratio=args.ratio,
        m_smooth=args.smooth,
        k_personal=args.k_personal,
        k_global=args.k_global,
        model_name=args.model,
    )


if __name__ == "__main__":
    main()


