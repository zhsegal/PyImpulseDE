from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    import anndata


def from_anndata(
    adata: anndata.AnnData,
    time_key: str = "Time",
    condition_key: str = "Condition",
    confounder_keys: list[str] | None = None,
    layer: str | None = None,
) -> tuple[np.ndarray, pd.DataFrame, list[str]]:
    """Extract count matrix and annotation from AnnData.

    Args:
        adata: AnnData object with counts in .X or a layer.
        time_key: Column in .obs for time values.
        condition_key: Column in .obs for condition (case/control).
        confounder_keys: Optional columns in .obs for confounders.
        layer: Optional layer name for counts. If None, uses .X.

    Returns:
        counts: (G, S) count matrix (genes x samples).
        annotation: DataFrame with Sample, Time, Condition columns.
        gene_names: List of gene names.
    """
    import scipy.sparse as sp

    # Extract counts (samples x genes in AnnData)
    if layer is not None:
        X = adata.layers[layer]
    else:
        X = adata.X

    if sp.issparse(X):
        X = X.toarray()

    counts = np.asarray(X).T  # transpose to genes x samples

    # Build annotation
    ann_data = {"Sample": adata.obs_names.tolist()}
    ann_data["Time"] = adata.obs[time_key].astype(float).values

    if condition_key in adata.obs.columns:
        ann_data["Condition"] = adata.obs[condition_key].values

    if confounder_keys:
        for key in confounder_keys:
            ann_data[key] = adata.obs[key].values

    annotation = pd.DataFrame(ann_data)
    gene_names = adata.var_names.tolist()

    return counts, annotation, gene_names


def to_anndata(
    result,  # ImpulseDE2Result
    adata: anndata.AnnData | None = None,
) -> anndata.AnnData:
    """Attach ImpulseDE2 results to AnnData object.

    Args:
        result: ImpulseDE2Result object.
        adata: Optional existing AnnData to attach results to.

    Returns:
        AnnData with results in .var columns.
    """
    import anndata

    if adata is None:
        adata = anndata.AnnData(
            obs=pd.DataFrame(index=result.sample_names),
            var=result.df_results.set_index("gene"),
        )
    else:
        for col in result.df_results.columns:
            if col != "gene":
                adata.var[f"impulse_de2_{col}"] = (
                    result.df_results.set_index("gene").reindex(adata.var_names)[col].values
                )

    return adata
