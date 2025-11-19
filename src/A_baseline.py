import pandas as pd
import numpy as np
from pathlib import Path


# Strategy A: Global Priors (Item / Category / Concept) with backoff
# - Computes smoothed correctness rates from training data as difficulty priors
# - Predicts test probabilities by combining available priors with fallback to global mean
# - No test-time feedback; strictly uses training-only statistics

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
OUT_PATH = Path(__file__).resolve().parents[1] / "submissions" / "submission_A.csv"


def split_concepts(s: str):
    if pd.isna(s) or not s:
        return []
    return [c.strip() for c in s.split("&&") if c.strip()]


def m_estimate(sum_series: pd.Series, count_series: pd.Series, m: int, mu: float) -> pd.Series:
    return (sum_series + m * mu) / (count_series + m)


def build_priors(train: pd.DataFrame, m: int = 20):
    mu = float(train["response"].mean())

    # Item prior
    g_q = train.groupby("question_id")["response"].agg(["sum", "count"])
    item_acc = m_estimate(g_q["sum"], g_q["count"], m, mu).to_dict()

    # Category prior
    g_c = train.groupby("category")["response"].agg(["sum", "count"])
    cat_acc = m_estimate(g_c["sum"], g_c["count"], m, mu).to_dict()

    # Concept prior (explode multi-label field)
    dfk = train[["response"]].copy()
    dfk["concepts"] = train["concepts_of_the_problem"].map(split_concepts)
    dfk = dfk.explode("concepts")
    dfk = dfk[~dfk["concepts"].isna() & (dfk["concepts"] != "")]
    if len(dfk):
        g_k = dfk.groupby("concepts")["response"].agg(["sum", "count"])
        concept_acc = m_estimate(g_k["sum"], g_k["count"], m, mu).to_dict()
    else:
        concept_acc = {}

    return mu, item_acc, cat_acc, concept_acc


def combine_probs(mu: float, p_item=None, p_cat=None, p_concepts=None,
                  w_item=0.5, w_cat=0.3, w_con=0.2) -> float:
    vals, ws = [], []
    if p_item is not None:
        vals.append(p_item)
        ws.append(w_item)
    if p_cat is not None:
        vals.append(p_cat)
        ws.append(w_cat)
    if p_concepts is not None:
        vals.append(p_concepts)
        ws.append(w_con)
    if not ws:
        return float(mu)
    return float(np.average(vals, weights=ws))


def main():
    # Create output directory
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    train = pd.read_csv(DATA_DIR / "train.csv")
    test = pd.read_csv(DATA_DIR / "test.csv")

    mu, item_acc, cat_acc, concept_acc = build_priors(train, m=20)

    preds = []
    for _, r in test.iterrows():
        qid = r["question_id"]
        cat = r["category"]
        concepts = split_concepts(r.get("concepts_of_the_problem", ""))

        p_item = item_acc.get(qid, None)
        p_cat = cat_acc.get(cat, None)
        p_con = None
        if concepts:
            con_vals = [concept_acc[c] for c in concepts if c in concept_acc]
            if con_vals:
                p_con = float(np.mean(con_vals))

        p = combine_probs(mu, p_item, p_cat, p_con)
        preds.append(p)

    sub = pd.DataFrame({"interaction_id": test["interaction_id"], "response": preds})
    sub.to_csv(OUT_PATH, index=False)
    print(f"[A] Saved submission to {OUT_PATH}")


if __name__ == "__main__":
    main()


