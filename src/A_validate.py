import argparse
from pathlib import Path

import pandas as pd
from sklearn.metrics import roc_auc_score

from A_baseline import build_priors, combine_probs, split_concepts
from validation_utils import time_split_per_student


DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def generate_predictions(
    df: pd.DataFrame,
    mu: float,
    item_acc,
    cat_acc,
    concept_acc,
):
    preds = []
    for _, r in df.iterrows():
        qid = r["question_id"]
        cat = r["category"]
        concepts = split_concepts(r.get("concepts_of_the_problem", ""))

        p_item = item_acc.get(qid)
        p_cat = cat_acc.get(cat)
        p_con = None
        if concepts:
            con_vals = [concept_acc[c] for c in concepts if c in concept_acc]
            if con_vals:
                p_con = float(sum(con_vals) / len(con_vals))

        preds.append(combine_probs(mu, p_item, p_cat, p_con))
    return preds


def run_validation(split_ratio: float = 0.7, m_smooth: int = 20):
    data = pd.read_csv(DATA_DIR / "train.csv").sort_values(["student_id", "interaction_id"])
    split = time_split_per_student(data, ratio=split_ratio)

    if split.val.empty:
        raise ValueError("Validation split is empty. Adjust the split ratio.")

    mu, item_acc, cat_acc, concept_acc = build_priors(split.train, m=m_smooth)
    preds = generate_predictions(split.val, mu, item_acc, cat_acc, concept_acc)

    y_val = split.val["response"].astype(float).values
    score = roc_auc_score(y_val, preds)
    print(f"[Validation A] AUROC (ratio={split_ratio:.2f}, m={m_smooth}): {score:.4f}")
    print(f"Train rows: {len(split.train)}, Val rows: {len(split.val)}")


def main():
    parser = argparse.ArgumentParser(description="Time-split validation for Strategy A (global priors).")
    parser.add_argument("--ratio", type=float, default=0.7, help="Fraction of each student's interactions for training.")
    parser.add_argument("--smooth", type=int, default=20, help="m-estimate smoothing strength.")
    args = parser.parse_args()

    run_validation(split_ratio=args.ratio, m_smooth=args.smooth)


if __name__ == "__main__":
    main()


