import argparse
import pandas as pd
from pathlib import Path

from A_baseline import main as run_a
from B_rolling import main as run_b
from C_semantic_knn import main as run_c


"""
Create final Kaggle submission by running A/B/C pipelines and ensembling.
Default weights derived from validation search: A=0.0, B=0.1, C=0.9.
Supports custom weights, C-model variants, and output suffixes.
"""


DATA_DIR = Path(__file__).resolve().parents[1] / "data"
SUB_DIR = Path(__file__).resolve().parents[1] / "submissions"


def main(
    weights=(0.0, 0.1, 0.9),
    suffix: str | None = None,
    c_file: Path | None = None,
    c_model: str | None = None,
    c_tag: str | None = None,
    skip_a: bool = False,
    skip_b: bool = False,
    skip_c: bool = False,
):
    w_a, w_b, w_c = weights
    assert abs(w_a + w_b + w_c - 1.0) < 1e-8, "Weights must sum to 1."

    SUB_DIR.mkdir(parents=True, exist_ok=True)

    if not skip_a:
        run_a()
    if not skip_b:
        run_b()
    if not skip_c:
        run_kwargs = {}
        if c_model is not None:
            run_kwargs["model_name"] = c_model
        if c_tag is not None:
            run_kwargs["tag"] = c_tag
        run_c(**run_kwargs)

    sub_a = pd.read_csv(SUB_DIR / "submission_A.csv")
    sub_b = pd.read_csv(SUB_DIR / "submission_B.csv")

    if c_file is None:
        c_filename = "submission_C.csv" if c_tag in (None, "") else f"submission_C_{c_tag}.csv"
        c_file = SUB_DIR / c_filename
    else:
        c_file = Path(c_file)

    if not c_file.exists():
        raise FileNotFoundError(f"C submission file not found: {c_file}")

    sub_c = pd.read_csv(c_file)

    merged = sub_a.merge(sub_b, on="interaction_id", suffixes=("_A", "_B"))
    merged = merged.merge(sub_c, on="interaction_id")
    merged = merged.rename(columns={"response": "response_C"})

    merged["response"] = (
        w_a * merged["response_A"] + w_b * merged["response_B"] + w_c * merged["response_C"]
    )
    final = merged[["interaction_id", "response"]].copy()

    out_name = "submission_final.csv" if suffix in (None, "") else f"submission_final_{suffix}.csv"
    out_path = SUB_DIR / out_name
    final.to_csv(out_path, index=False)
    print(f"[Final] Saved ensemble submission to {out_path} (weights={weights}, C_file={c_file})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate final ensemble submission.")
    parser.add_argument("--weights", nargs=3, type=float, default=(0.0, 0.1, 0.9), help="Weights for A B C.")
    parser.add_argument("--suffix", type=str, default=None, help="Suffix for output filename.")
    parser.add_argument("--c_file", type=Path, default=None, help="Path to C submission CSV.")
    parser.add_argument("--c_model", type=str, default=None, help="Embedding model for rerunning C.")
    parser.add_argument("--c_tag", type=str, default=None, help="Tag for rerun C output file.")
    parser.add_argument("--skip_a_run", action="store_true", help="Skip rerunning strategy A.")
    parser.add_argument("--skip_b_run", action="store_true", help="Skip rerunning strategy B.")
    parser.add_argument("--skip_c_run", action="store_true", help="Skip rerunning strategy C.")
    args = parser.parse_args()

    main(
        weights=tuple(args.weights),
        suffix=args.suffix,
        c_file=args.c_file,
        c_model=args.c_model,
        c_tag=args.c_tag,
        skip_a=args.skip_a_run,
        skip_b=args.skip_b_run,
        skip_c=args.skip_c_run,
    )



