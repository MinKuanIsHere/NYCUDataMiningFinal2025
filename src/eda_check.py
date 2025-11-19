import pandas as pd
from pathlib import Path


# Quick EDA checks for Phase 1:
# - Column presence and differences between train/test
# - Missing values summary
# - Per-student chronological order by interaction_id
# - Basic distributions (counts)

DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def main():
    train = pd.read_csv(DATA_DIR / "train.csv")
    test = pd.read_csv(DATA_DIR / "test.csv")

    print("Columns - train:", list(train.columns))
    print("Columns - test :", list(test.columns))
    print()

    missing_train = train.isna().sum().sort_values(ascending=False)
    missing_test = test.isna().sum().sort_values(ascending=False)
    print("Missing values (train):")
    print(missing_train[missing_train > 0])
    print()
    print("Missing values (test):")
    print(missing_test[missing_test > 0])
    print()

    # Chronological check per student
    ok = True
    for sid, df in train.groupby("student_id"):
        if not df["interaction_id"].is_monotonic_increasing:
            ok = False
            print(f"[WARN] Non-monotonic interaction_id for student_id={sid}")
            break
    print("Chronological order in train by student_id:",
          "OK" if ok else "NOT strictly increasing")

    print()
    print("Train size:", len(train), " Test size:", len(test))
    print("Unique students (train):", train["student_id"].nunique())
    print("Unique questions (train):", train["question_id"].nunique())
    print("Categories (train):", sorted(train["category"].dropna().unique().tolist()))


if __name__ == "__main__":
    main()


