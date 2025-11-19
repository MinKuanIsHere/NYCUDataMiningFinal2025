import argparse
import pandas as pd
import numpy as np
from pathlib import Path
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity


# Strategy C: Semantic kNN (Personal + Global) fused with baseline priors
# - Encodes question text into sentence embeddings
# - Personal path: kNN over a student's training history (responses as labels)
# - Global path: kNN over all training questions, weighting item difficulty priors
# - Fuse personal/global with baseline priors; no test-time feedback

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
SUB_DIR = Path(__file__).resolve().parents[1] / "submissions"


def split_concepts(s: str):
    if pd.isna(s) or not s:
        return []
    return [c.strip() for c in s.split("&&") if c.strip()]


def build_priors(train: pd.DataFrame, m: int = 20):
    mu = float(train["response"].mean())
    g_q = train.groupby("question_id")["response"].agg(["sum", "count"])
    item_acc = ((g_q["sum"] + m * mu) / (g_q["count"] + m)).to_dict()
    g_c = train.groupby("category")["response"].agg(["sum", "count"])
    cat_acc = ((g_c["sum"] + m * mu) / (g_c["count"] + m)).to_dict()

    dfk = train[["response"]].copy()
    dfk["concepts"] = train["concepts_of_the_problem"].map(split_concepts)
    dfk = dfk.explode("concepts")
    dfk = dfk[~dfk["concepts"].isna() & (dfk["concepts"] != "")]
    if len(dfk):
        g_k = dfk.groupby("concepts")["response"].agg(["sum", "count"])
        concept_acc = ((g_k["sum"] + m * mu) / (g_k["count"] + m)).to_dict()
    else:
        concept_acc = {}
    return mu, item_acc, cat_acc, concept_acc


def fuse_probs(mu, p_personal=None, p_global_sem=None, p_base=None, w=(0.4, 0.4, 0.2)) -> float:
    vals, ws = [], []
    if p_personal is not None:
        vals.append(p_personal); ws.append(w[0])
    if p_global_sem is not None:
        vals.append(p_global_sem); ws.append(w[1])
    if p_base is not None:
        vals.append(p_base); ws.append(w[2])
    if not ws:
        return float(mu)
    return float(np.average(vals, weights=ws))


def build_embeddings(model: SentenceTransformer, texts: pd.Series) -> np.ndarray:
    vecs = model.encode(texts.tolist(), normalize_embeddings=True)
    return np.asarray(vecs)


def main(
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    tag: str | None = None,
    m_smooth: int = 20,
    k_personal: int = 5,
    k_global: int = 100,
):
    SUB_DIR.mkdir(parents=True, exist_ok=True)
    out_file = SUB_DIR / (
        "submission_C.csv" if tag in (None, "") else f"submission_C_{tag}.csv"
    )

    # 1) Load data and build priors (train-only)
    train = pd.read_csv(DATA_DIR / "train.csv").sort_values(["student_id", "interaction_id"])
    test = pd.read_csv(DATA_DIR / "test.csv").sort_values(["student_id", "interaction_id"])
    mu, item_acc, cat_acc, concept_acc = build_priors(train, m=m_smooth)

    # 2) Sentence embeddings
    print(f"[C] Loading embedding model: {model_name}")
    enc = SentenceTransformer(model_name)

    # 3) Prepare unique training questions and embeddings
    q_train = train[["question_id", "Problem"]].drop_duplicates("question_id").reset_index(drop=True)
    q_train_vec = build_embeddings(enc, q_train["Problem"])
    qid2idx = {qid: i for i, qid in enumerate(q_train["question_id"].tolist())}

    # 4) Build per-student training history (vectors + true responses)
    stu_hist = {}
    for sid, df_s in train.groupby("student_id"):
        df_s = df_s.sort_values("interaction_id")
        vecs, ys = [], []
        for _, r in df_s.iterrows():
            qid = r["question_id"]
            idx = qid2idx.get(qid, None)
            if idx is not None:
                vecs.append(q_train_vec[idx])
                ys.append(float(r["response"]))
        if len(vecs) > 0:
            stu_hist[sid] = {"vecs": np.vstack(vecs), "ys": np.array(ys, dtype=float)}
        else:
            stu_hist[sid] = {"vecs": np.zeros((0, q_train_vec.shape[1])), "ys": np.zeros((0,), dtype=float)}

    # 5) Embed test questions
    q_test = test[["question_id", "Problem", "category", "concepts_of_the_problem", "student_id"]].copy()
    q_test["concepts_list"] = q_test["concepts_of_the_problem"].map(split_concepts)
    test_vec = build_embeddings(enc, q_test["Problem"])

    # 6) Predict per test row (no feedback)
    preds = []
    for i, r in q_test.reset_index(drop=True).iterrows():
        sid = r["student_id"]
        v = test_vec[i]
        cat = r["category"]
        cons = r["concepts_list"]

        # Baseline prior (A)
        p_item = item_acc.get(r["question_id"], None)
        p_cat = cat_acc.get(cat, None)
        p_con = None
        if cons:
            con_vals = [concept_acc[c] for c in cons if c in concept_acc]
            if con_vals:
                p_con = float(np.mean(con_vals))
        p_base = None
        if (p_item is not None) or (p_cat is not None) or (p_con is not None):
            base_vals = [x for x in [p_item, p_cat, p_con] if x is not None]
            p_base = float(np.mean(base_vals)) if base_vals else None

        # Personal kNN over student's training history
        p_personal = None
        H = stu_hist.get(sid, {"vecs": np.zeros((0, test_vec.shape[1])), "ys": np.zeros((0,))})
        if H["vecs"].shape[0] > 0:
            sims = cosine_similarity([v], H["vecs"])[0]
            if sims.size > 0:
                top = np.argsort(-sims)[:k_personal]
                w = sims[top].clip(min=1e-6)
                p_personal = float(np.average(H["ys"][top], weights=w))

        # Global kNN over all training questions with item priors
        sims_g = cosine_similarity([v], q_train_vec)[0]
        top_g = np.argsort(-sims_g)[:k_global]
        w_g = sims_g[top_g].clip(min=1e-6)
        item_scores = [item_acc.get(q_train.iloc[j]["question_id"], mu) for j in top_g]
        p_global_sem = float(np.average(item_scores, weights=w_g))

        p = fuse_probs(mu, p_personal=p_personal, p_global_sem=p_global_sem, p_base=p_base, w=(0.4, 0.4, 0.2))
        preds.append(p)

    sub = pd.DataFrame({"interaction_id": test["interaction_id"], "response": preds})
    sub.to_csv(out_file, index=False)
    print(f"[C] Saved submission to {out_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Strategy C semantic kNN predictions.")
    parser.add_argument("--model", type=str, default="sentence-transformers/all-MiniLM-L6-v2")
    parser.add_argument("--tag", type=str, default=None, help="Suffix for output filename (submission_C_<tag>.csv)")
    parser.add_argument("--smooth", type=int, default=20, help="m-estimate smoothing strength")
    parser.add_argument("--k_personal", type=int, default=5, help="Top-k neighbors in personal history")
    parser.add_argument("--k_global", type=int, default=100, help="Top-k neighbors in global history")
    args = parser.parse_args()

    tag = args.tag
    main(
        model_name=args.model,
        tag=tag,
        m_smooth=args.smooth,
        k_personal=args.k_personal,
        k_global=args.k_global,
    )



