from __future__ import annotations

import warnings

import numpy as np
import pandas as pd


def estimate_dispersions(
    counts: np.ndarray,
    annotation: pd.DataFrame,
    case_control: bool,
    confounders: list[str] | None = None,
) -> np.ndarray:
    """Estimate gene-wise dispersions using pydeseq2.

    Args:
        counts: (G, S) count matrix.
        annotation: Sample annotation with Time, Condition columns.
        case_control: Whether this is a case-control analysis.
        confounders: Optional list of confounder column names.

    Returns:
        (G,) array of NB size parameters (1/alpha where alpha is DESeq2 dispersion).
    """
    from pydeseq2.dds import DeseqDataSet

    # pydeseq2 expects samples x genes
    counts_t = counts.T.astype(int)

    # Build metadata
    metadata = pd.DataFrame(index=annotation["Sample"].values)
    # Time as categorical for design matrix
    metadata["TimeCateg"] = annotation["Time"].values.astype(str)

    if case_control:
        metadata["Condition"] = annotation["Condition"].values

    if confounders:
        for conf in confounders:
            metadata[conf] = annotation[conf].values

    # Build design formula
    if case_control:
        design_factors = ["Condition", "TimeCateg"]
    else:
        design_factors = ["TimeCateg"]

    if confounders:
        design_factors = confounders + design_factors

    # Create gene names and sample names for the DataFrame
    gene_names = [f"gene_{i}" for i in range(counts.shape[0])]
    counts_df = pd.DataFrame(
        counts_t,
        index=metadata.index,
        columns=gene_names,
    )

    dds = DeseqDataSet(
        counts=counts_df,
        metadata=metadata,
        design_factors=design_factors,
    )

    dds.fit_size_factors()
    dds.fit_genewise_dispersions()
    dds.fit_dispersion_trend()
    dds.fit_dispersion_prior()
    dds.fit_MAP_dispersions()

    # Extract dispersions (DESeq2 alpha).
    # pydeseq2 >=0.5 stores them in .var; older versions used .varm.
    if "dispersions" in dds.var.columns:
        dispersions_alpha = dds.var["dispersions"].values
    elif hasattr(dds, "varm") and "dispersions" in dds.varm:
        warnings.warn(
            "Reading dispersions from .varm — upgrade pydeseq2 to >=0.5.",
            DeprecationWarning,
            stacklevel=2,
        )
        dispersions_alpha = dds.varm["dispersions"]
    else:
        raise RuntimeError(
            "pydeseq2 did not produce dispersions. "
            "Ensure fit_MAP_dispersions() completed successfully."
        )

    # Convert to NB size parameter: size = 1/alpha
    # Guard against zero/negative dispersions
    dispersions_alpha = np.maximum(dispersions_alpha, 1e-10)
    nb_size = 1.0 / dispersions_alpha

    return nb_size
