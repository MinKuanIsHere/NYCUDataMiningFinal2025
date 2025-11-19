import argparse
from pathlib import Path

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from B_rolling import (
    build_features_test,
    build_online_features_train,
    build_priors,
    seed_student_states_from_train,
)
from validation_utils import time_split_per_student


DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def run_validation(split_ratio: float = 0.7, m_smooth: int = 20):
    data = pd.read_csv(DATA_DIR / "train.csv").sort_values(["student_id", "interaction_id"])
    split = time_split_per_student(data, split_ratio)

    if split.val.empty:
        raise ValueError("Validation split is empty. Adjust the split ratio.")

    mu, item_acc, cat_acc, concept_acc = build_priors(split.train, m=m_smooth)

    X_train, y_train = build_online_features_train(split.train, item_acc, cat_acc, concept_acc, mu)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)

    clf = LogisticRegression(max_iter=1000, C=1.0, solver="lbfgs")
    clf.fit(X_train_scaled, y_train)

    seed_states = seed_student_states_from_train(split.train)
    X_val = build_features_test(split.val, item_acc, cat_acc, concept_acc, mu, seed_states)
    y_val = split.val["response"].values.astype(float)
    X_val_scaled = scaler.transform(X_val)
    preds = clf.predict_proba(X_val_scaled)[:, 1]

    score = roc_auc_score(y_val, preds)
    print(f"[Validation] AUROC (ratio={split_ratio:.2f}, m={m_smooth}): {score:.4f}")
    print(f"Train rows: {len(split.train)}, Val rows: {len(split.val)}")


def main():
    parser = argparse.ArgumentParser(description="Time-split validation for Strategy B (rolling features).")
    parser.add_argument("--ratio", type=float, default=0.7, help="Fraction of each student's interactions for training.")
    parser.add_argument("--smooth", type=int, default=20, help="m-estimate smoothing strength.")
    args = parser.parse_args()

    run_validation(split_ratio=args.ratio, m_smooth=args.smooth)


if __name__ == "__main__":
    main()


