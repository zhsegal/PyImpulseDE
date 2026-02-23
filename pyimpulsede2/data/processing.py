from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class SampleMetadata:
    """Processed sample metadata for model fitting."""

    unique_timepoints: np.ndarray  # (T,) sorted unique time values
    sample_to_time_idx: np.ndarray  # (S,) index into unique_timepoints per sample
    condition_mask_case: np.ndarray | None  # (S,) bool, True for case samples
    condition_mask_control: np.ndarray | None  # (S,) bool, True for control samples
    batch_indices: list[list[list[int]]] | None  # [confounder][level] -> sample indices
    n_batch_params: int  # total number of batch correction parameters


def filter_genes(
    counts: np.ndarray,
    min_nonzero_samples: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """Filter out all-zero genes.

    Returns:
        filtered_counts: Count matrix with zero-genes removed.
        keep_mask: Boolean mask of kept genes (for mapping results back).
    """
    gene_sums = counts.sum(axis=1)
    nonzero_per_gene = (counts > 0).sum(axis=1)
    keep_mask = (gene_sums > 0) & (nonzero_per_gene >= min_nonzero_samples)
    return counts[keep_mask], keep_mask


def build_sample_metadata(
    annotation: pd.DataFrame,
    case_control: bool,
    confounders: list[str] | None = None,
) -> SampleMetadata:
    """Build structured sample metadata from annotation DataFrame."""
    times = annotation["Time"].values.astype(np.float64)
    unique_timepoints = np.sort(np.unique(times))

    # Map each sample to its timepoint index
    time_to_idx = {t: i for i, t in enumerate(unique_timepoints)}
    sample_to_time_idx = np.array([time_to_idx[t] for t in times], dtype=np.int32)

    # Condition masks
    condition_mask_case = None
    condition_mask_control = None
    if case_control:
        conditions = annotation["Condition"].values
        condition_mask_case = conditions == "case"
        condition_mask_control = conditions == "control"

    # Batch indices for confounders
    batch_indices = None
    n_batch_params = 0
    if confounders:
        batch_indices = []
        for conf in confounders:
            levels = sorted(annotation[conf].unique())
            level_indices = []
            for level in levels:
                idx = np.where(annotation[conf].values == level)[0].tolist()
                level_indices.append(idx)
            batch_indices.append(level_indices)
            n_batch_params += len(levels) - 1  # first level is reference

    return SampleMetadata(
        unique_timepoints=unique_timepoints,
        sample_to_time_idx=sample_to_time_idx,
        condition_mask_case=condition_mask_case,
        condition_mask_control=condition_mask_control,
        batch_indices=batch_indices,
        n_batch_params=n_batch_params,
    )
