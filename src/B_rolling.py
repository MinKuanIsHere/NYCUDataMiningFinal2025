import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


# Strategy B: Online rolling features per student + lightweight classifier
# - Builds time-aware features (cumulative accuracy, recent windows, EWMA) strictly using past info
# - Trains a small classifier on training sequences
# - At test time, uses only training aggregates as initial student states (no feedback from test)

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
OUT_PATH = Path(__file__).resolve().parents[1] / "submissions" / "submission_B.csv"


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


def concept_prior_avg(concepts, concept_acc, default=None):
    vals = [concept_acc[c] for c in concepts if c in concept_acc]
    return float(np.mean(vals)) if vals else default


def build_online_features_train(train: pd.DataFrame, item_acc, cat_acc, concept_acc, mu):
    rows = []
    train = train.sort_values(["student_id", "interaction_id"])
    λ = 0.3
    last_by_stu = {}
    for _, r in train.iterrows():
        sid = r["student_id"]
        qid = r["question_id"]
        cat = r["category"]
        cons = split_concepts(r.get("concepts_of_the_problem", ""))

        if sid not in last_by_stu:
            last_by_stu[sid] = {"n": 0, "c": 0, "ewma": 0.5, "recent": []}

        st = last_by_stu[sid]
        stu_count = st["n"]
        stu_acc = (st["c"] + 1) / (st["n"] + 2) if st["n"] > 0 else 0.5
        ewma = st["ewma"]
        recent3 = np.mean(st["recent"][-3:]) if st["recent"] else 0.5
        recent5 = np.mean(st["recent"][-5:]) if st["recent"] else 0.5

        f = {
            "item_acc": item_acc.get(qid, mu),
            "cat_acc": cat_acc.get(cat, mu),
            "con_acc": concept_prior_avg(cons, concept_acc, mu),
            "stu_count": stu_count,
            "stu_acc": stu_acc,
            "ewma": ewma,
            "recent3": recent3,
            "recent5": recent5,
        }
        rows.append((f, r["response"]))

        # Update with true label (train only)
        y = r["response"]
        st["n"] += 1
        st["c"] += int(y)
        st["ewma"] = (1 - λ) * st["ewma"] + λ * y
        st["recent"].append(float(y))

    X = pd.DataFrame([r[0] for r in rows])
    y = np.array([r[1] for r in rows], dtype=float)
    return X, y


def seed_student_states_from_train(train: pd.DataFrame):
    g = train.groupby("student_id")["response"].agg(["sum", "count"])
    info = {}
    for sid, row in g.iterrows():
        n = int(row["count"])
        c = int(row["sum"])
        ewma = 0.5 if n == 0 else c / max(1, n)
        info[sid] = {"n": n, "c": c, "ewma": ewma, "recent": []}
    return info


def build_features_test(test: pd.DataFrame, item_acc, cat_acc, concept_acc, mu, seed_states):
    rows = []
    test = test.sort_values(["student_id", "interaction_id"])
    for _, r in test.iterrows():
        sid = r["student_id"]
        qid = r["question_id"]
        cat = r["category"]
        cons = split_concepts(r.get("concepts_of_the_problem", ""))

        st = seed_states.get(sid, {"n": 0, "c": 0, "ewma": 0.5, "recent": []})
        stu_count = st["n"]
        stu_acc = (st["c"] + 1) / (st["n"] + 2) if st["n"] > 0 else 0.5
        ewma = st["ewma"]
        recent3 = np.mean(st["recent"][-3:]) if st["recent"] else 0.5
        recent5 = np.mean(st["recent"][-5:]) if st["recent"] else 0.5

        f = {
            "item_acc": item_acc.get(qid, mu),
            "cat_acc": cat_acc.get(cat, mu),
            "con_acc": concept_prior_avg(cons, concept_acc, mu),
            "stu_count": stu_count,
            "stu_acc": stu_acc,
            "ewma": ewma,
            "recent3": recent3,
            "recent5": recent5,
        }
        rows.append(f)
        # No state update on test to avoid leakage
    X = pd.DataFrame(rows)
    return X


def main():
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    train = pd.read_csv(DATA_DIR / "train.csv").sort_values(["student_id", "interaction_id"])
    test = pd.read_csv(DATA_DIR / "test.csv").sort_values(["student_id", "interaction_id"])

    mu, item_acc, cat_acc, concept_acc = build_priors(train, m=20)

    X_tr, y_tr = build_online_features_train(train, item_acc, cat_acc, concept_acc, mu)
    scaler = StandardScaler()
    X_tr_scaled = scaler.fit_transform(X_tr)
    clf = LogisticRegression(max_iter=1000, C=1.0, solver="lbfgs")
    clf.fit(X_tr_scaled, y_tr)

    seed_states = seed_student_states_from_train(train)
    X_te = build_features_test(test, item_acc, cat_acc, concept_acc, mu, seed_states)
    X_te_scaled = scaler.transform(X_te)
    preds = clf.predict_proba(X_te_scaled)[:, 1]

    sub = pd.DataFrame({"interaction_id": test["interaction_id"], "response": preds})
    sub.to_csv(OUT_PATH, index=False)
    print(f"[B] Saved submission to {OUT_PATH}")


if __name__ == "__main__":
    main()


