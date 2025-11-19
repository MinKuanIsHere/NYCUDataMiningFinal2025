from dataclasses import dataclass
from typing import Tuple

import numpy as np
import pandas as pd


@dataclass
class TrainValSplit:
    train: pd.DataFrame
    val: pd.DataFrame


def time_split_per_student(df: pd.DataFrame, ratio: float = 0.7) -> TrainValSplit:
    """
    Split each student's interactions chronologically into train/val segments.
    Ensures at least one interaction per split when possible.
    """
    train_parts = []
    val_parts = []
    for _, grp in df.groupby("student_id"):
        grp = grp.sort_values("interaction_id")
        n = len(grp)
        if n <= 1:
            train_parts.append(grp)
            continue
        split_idx = max(1, int(np.floor(n * ratio)))
        if split_idx >= n:
            split_idx = n - 1
        train_parts.append(grp.iloc[:split_idx])
        val_parts.append(grp.iloc[split_idx:])

    train_df = (
        pd.concat(train_parts).sort_values(["student_id", "interaction_id"]).reset_index(drop=True)
        if train_parts
        else pd.DataFrame(columns=df.columns)
    )
    val_df = (
        pd.concat(val_parts).sort_values(["student_id", "interaction_id"]).reset_index(drop=True)
        if val_parts
        else pd.DataFrame(columns=df.columns)
    )
    return TrainValSplit(train=train_df, val=val_df)


