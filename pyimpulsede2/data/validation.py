from __future__ import annotations

import numpy as np
import pandas as pd


def validate_count_matrix(counts: pd.DataFrame | np.ndarray) -> np.ndarray:
    """Validate and convert count matrix to numpy array (genes x samples)."""
    if isinstance(counts, pd.DataFrame):
        mat = counts.values
    else:
        mat = np.asarray(counts)

    if mat.ndim != 2:
        raise ValueError(f"Count matrix must be 2D, got {mat.ndim}D")

    if not np.issubdtype(mat.dtype, np.number):
        raise ValueError("Count matrix must contain numeric values")

    if np.any(mat < 0):
        raise ValueError("Count matrix must contain non-negative values")

    if np.any(np.isnan(mat)):
        raise ValueError("Count matrix must not contain NaN values")

    return mat.astype(np.float64)


def validate_annotation(
    df: pd.DataFrame,
    n_samples: int,
    case_control: bool,
) -> pd.DataFrame:
    """Validate annotation DataFrame."""
    required_cols = ["Sample", "Time"]
    if case_control:
        required_cols.append("Condition")

    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Annotation missing required columns: {missing}")

    if len(df) != n_samples:
        raise ValueError(
            f"Annotation has {len(df)} rows but count matrix has {n_samples} samples"
        )

    if not np.issubdtype(df["Time"].dtype, np.number):
        raise ValueError("'Time' column must be numeric")

    if case_control:
        valid_conditions = {"case", "control"}
        actual = set(df["Condition"].unique())
        if not actual.issubset(valid_conditions):
            raise ValueError(
                f"'Condition' must be 'case' or 'control', got: {actual - valid_conditions}"
            )
        if "case" not in actual:
            raise ValueError("Annotation must contain at least one 'case' sample")
        if "control" not in actual:
            raise ValueError("Annotation must contain at least one 'control' sample")

    return df.copy()


def validate_confounders(
    annotation: pd.DataFrame,
    confounders: list[str] | None,
) -> None:
    """Validate that confounder columns exist in annotation."""
    if confounders is None:
        return
    missing = [c for c in confounders if c not in annotation.columns]
    if missing:
        raise ValueError(f"Confounder columns not found in annotation: {missing}")
