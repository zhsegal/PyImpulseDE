"""Main entry point for ImpulseDE2 analysis."""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from pyimpulsede2.config import ImpulseDE2Config
from pyimpulsede2.result import ImpulseDE2Result

if TYPE_CHECKING:
    import anndata


def _case_kwargs(fit_kwargs: dict) -> dict:
    """Return fit_kwargs without the keys that are overridden for case/control subsets."""
    skip = {"size_factors", "unique_timepoints", "sample_to_time"}
    return {k: v for k, v in fit_kwargs.items() if k not in skip}


def run_impulse_de2(
    counts: pd.DataFrame | np.ndarray | anndata.AnnData,
    annotation: pd.DataFrame | None = None,
    config: ImpulseDE2Config | None = None,
    *,
    time_key: str = "Time",
    condition_key: str = "Condition",
    confounder_keys: list[str] | None = None,
    layer: str | None = None,
) -> ImpulseDE2Result:
    """Run ImpulseDE2 differential expression analysis.

    Args:
        counts: Gene expression count data. Can be:
            - pd.DataFrame (genes x samples)
            - np.ndarray (genes x samples)
            - AnnData object (samples x genes, will be transposed)
        annotation: Sample annotation with columns Sample, Time,
            and optionally Condition (for case-control). Required unless
            counts is AnnData.
        config: Analysis configuration. If None, uses defaults.
        time_key: Column name for time in AnnData.obs.
        condition_key: Column name for condition in AnnData.obs.
        confounder_keys: Column names for confounders in AnnData.obs.
        layer: AnnData layer name for counts (None = .X).

    Returns:
        ImpulseDE2Result with analysis results.
    """
    import jax
    import jax.numpy as jnp

    from pyimpulsede2.utils.device import setup_jax
    from pyimpulsede2.data.validation import (
        validate_count_matrix,
        validate_annotation,
        validate_confounders,
    )
    from pyimpulsede2.data.processing import filter_genes, build_sample_metadata
    from pyimpulsede2.data.normalization import compute_size_factors
    from pyimpulsede2.dispersion.estimation import estimate_dispersions
    from pyimpulsede2.models.batch import build_batch_design_matrix
    from pyimpulsede2.optim.fitting import fit_impulse, fit_sigmoid, fit_constant
    from pyimpulsede2.testing.lrt import likelihood_ratio_test
    from pyimpulsede2.testing.fdr import benjamini_hochberg
    from pyimpulsede2.testing.transient import classify_transient_genes

    # Setup
    setup_jax()
    if config is None:
        config = ImpulseDE2Config()

    _log = print if config.verbose else lambda *a, **kw: None

    # --- Step 1: Parse inputs ---
    gene_names: list[str]
    sample_names: list[str]

    try:
        import anndata as ad

        if isinstance(counts, ad.AnnData):
            from pyimpulsede2.data.anndata_adapter import from_anndata

            count_mat, annotation, gene_names = from_anndata(
                counts,
                time_key=time_key,
                condition_key=condition_key,
                confounder_keys=confounder_keys,
                layer=layer,
            )
            sample_names = annotation["Sample"].tolist()
            config.confounders = confounder_keys
        else:
            raise TypeError
    except (ImportError, TypeError):
        if isinstance(counts, pd.DataFrame):
            gene_names = counts.index.tolist()
            sample_names = counts.columns.tolist()
            count_mat = counts.values.astype(np.float64)
        else:
            count_mat = np.asarray(counts, dtype=np.float64)
            gene_names = [f"gene_{i}" for i in range(count_mat.shape[0])]
            if annotation is not None:
                sample_names = annotation["Sample"].tolist()
            else:
                sample_names = [f"sample_{i}" for i in range(count_mat.shape[1])]

    if annotation is None:
        raise ValueError("annotation is required when counts is not AnnData")

    # --- Step 2: Validate ---
    _log("Validating input data...")
    count_mat = validate_count_matrix(count_mat)
    annotation = validate_annotation(annotation, count_mat.shape[1], config.case_control)
    validate_confounders(annotation, config.confounders)

    # --- Step 3: Process data ---
    _log("Processing data...")
    count_mat_filtered, gene_mask = filter_genes(count_mat)
    gene_names_filtered = [g for g, keep in zip(gene_names, gene_mask) if keep]
    n_genes = count_mat_filtered.shape[0]
    _log(f"  {n_genes} genes after filtering ({count_mat.shape[0] - n_genes} removed)")

    metadata = build_sample_metadata(
        annotation, config.case_control, config.confounders
    )

    # --- Step 4: Size factors ---
    if config.size_factors_external is not None:
        _log("Using external size factors.")
        size_factors = config.size_factors_external
    else:
        _log("Computing size factors...")
        size_factors = compute_size_factors(count_mat_filtered)

    # --- Step 5: Dispersions ---
    if config.dispersions_external is not None:
        _log("Using external dispersions.")
        dispersions = config.dispersions_external
        if gene_mask is not None:
            dispersions = dispersions[gene_mask]
    else:
        _log("Estimating dispersions via pydeseq2...")
        dispersions = estimate_dispersions(
            count_mat_filtered, annotation, config.case_control, config.confounders
        )

    # --- Step 6: Move to JAX ---
    _log("Preparing JAX arrays...")
    counts_jax = jnp.array(count_mat_filtered, dtype=jnp.float64)
    dispersions_jax = jnp.array(dispersions, dtype=jnp.float64)
    size_factors_jax = jnp.array(size_factors, dtype=jnp.float64)
    timepoints_jax = jnp.array(metadata.unique_timepoints, dtype=jnp.float64)
    sample_to_time_jax = jnp.array(metadata.sample_to_time_idx, dtype=jnp.int32)

    # Batch design matrix
    batch_design_jax = None
    if metadata.batch_indices is not None:
        batch_design_jax = build_batch_design_matrix(
            metadata.batch_indices, count_mat_filtered.shape[1]
        )

    # --- Step 7: Fit models ---
    fit_kwargs = dict(
        size_factors=size_factors_jax,
        unique_timepoints=timepoints_jax,
        sample_to_time=sample_to_time_jax,
        batch_design=batch_design_jax,
        n_batch_params=metadata.n_batch_params,
        max_iter=config.max_iter,
        tol=config.tol,
    )

    impulse_params_dict = {}
    constant_params_dict = {}

    if config.case_control:
        # --- Case-control: fit case, control, and combined separately ---
        case_mask = metadata.condition_mask_case
        control_mask = metadata.condition_mask_control

        counts_case = counts_jax[:, case_mask]
        counts_control = counts_jax[:, control_mask]
        sf_case = size_factors_jax[case_mask]
        sf_control = size_factors_jax[control_mask]
        stt_case = sample_to_time_jax[case_mask]
        stt_control = sample_to_time_jax[control_mask]

        # Rebuild sample_to_time indices for subsets
        # (need to remap to contiguous timepoint indices for each subset)
        case_times = metadata.unique_timepoints
        control_times = metadata.unique_timepoints

        _log("Fitting impulse model to case samples...")
        imp_case_params, imp_case_ll, imp_case_err = fit_impulse(
            counts_case, dispersions_jax, sf_case, timepoints_jax, stt_case,
            **_case_kwargs(fit_kwargs),
        )
        impulse_params_dict["case"] = np.array(imp_case_params)

        _log("Fitting impulse model to control samples...")
        imp_ctrl_params, imp_ctrl_ll, imp_ctrl_err = fit_impulse(
            counts_control, dispersions_jax, sf_control, timepoints_jax, stt_control,
            **_case_kwargs(fit_kwargs),
        )
        impulse_params_dict["control"] = np.array(imp_ctrl_params)

        _log("Fitting impulse model to combined samples...")
        imp_comb_params, imp_comb_ll, imp_comb_err = fit_impulse(
            counts_jax, dispersions_jax, **fit_kwargs,
        )

        # Full model: separate fits; Reduced: combined fit
        ll_full = np.array(imp_case_ll) + np.array(imp_ctrl_ll)
        ll_reduced = np.array(imp_comb_ll)
        df_diff = 6  # 12 - 6

        _log("Fitting constant model...")
        const_params, const_ll, const_err = fit_constant(
            counts_jax, dispersions_jax, **fit_kwargs,
        )
        constant_params_dict["combined"] = np.array(const_params)

    else:
        # --- Case-only: impulse vs constant ---
        _log("Fitting impulse model...")
        imp_params, imp_ll, imp_err = fit_impulse(
            counts_jax, dispersions_jax, **fit_kwargs,
        )
        impulse_params_dict["case"] = np.array(imp_params)

        _log("Fitting constant model...")
        const_params, const_ll, const_err = fit_constant(
            counts_jax, dispersions_jax, **fit_kwargs,
        )
        constant_params_dict["case"] = np.array(const_params)

        ll_full = np.array(imp_ll)
        ll_reduced = np.array(const_ll)
        df_diff = 5  # 6 - 1

    # --- Step 8: Optional sigmoid for transient identification ---
    sigmoid_params = None
    transient_results = None
    if config.identify_transients:
        _log("Fitting sigmoid model for transient identification...")
        if config.case_control:
            sig_params, sig_ll, sig_err = fit_sigmoid(
                counts_case, dispersions_jax, sf_case, timepoints_jax, stt_case,
                **_case_kwargs(fit_kwargs),
            )
        else:
            sig_params, sig_ll, sig_err = fit_sigmoid(
                counts_jax, dispersions_jax, **fit_kwargs,
            )
        sigmoid_params = np.array(sig_params)
        sig_ll_np = np.array(sig_ll)

        # NOTE: in case-control mode, ll_impulse here is case-only while ll_constant
        # is from the combined dataset. This slightly inflates the sigmoid-vs-constant
        # deviance but matches the original R ImpulseDE2 behavior.
        ll_impulse_transient = np.array(imp_case_ll) if config.case_control else ll_full
        transient_results = classify_transient_genes(
            ll_impulse=ll_impulse_transient,
            ll_sigmoid=sig_ll_np,
            ll_constant=np.array(const_ll),
            q_threshold=config.q_threshold,
        )

    # --- Step 9: Statistical testing ---
    _log("Computing p-values...")
    p_values = likelihood_ratio_test(ll_full, ll_reduced, df_diff)
    padj = benjamini_hochberg(p_values)

    # --- Step 10: Assemble results ---
    _log("Assembling results...")
    counts_normalized = count_mat_filtered / size_factors[np.newaxis, :]
    sample_timepoints_np = metadata.unique_timepoints[metadata.sample_to_time_idx]
    results_dict = {
        "gene": gene_names_filtered,
        "loglik_full": ll_full,
        "loglik_reduced": ll_reduced,
        "deviance": 2.0 * (ll_full - ll_reduced),
        "p": p_values,
        "padj": padj,
    }

    if transient_results is not None:
        results_dict.update({
            "impulse_vs_sigmoid_p": transient_results["impulse_vs_sigmoid_p"],
            "impulse_vs_sigmoid_padj": transient_results["impulse_vs_sigmoid_padj"],
            "sigmoid_vs_constant_p": transient_results["sigmoid_vs_constant_p"],
            "sigmoid_vs_constant_padj": transient_results["sigmoid_vs_constant_padj"],
            "is_transient": transient_results["is_transient"],
            "is_monotonous": transient_results["is_monotonous"],
        })

    df_results = pd.DataFrame(results_dict)

    result = ImpulseDE2Result(
        df_results=df_results,
        impulse_params=impulse_params_dict,
        constant_params=constant_params_dict,
        sigmoid_params=sigmoid_params,
        size_factors=np.array(size_factors),
        dispersions=np.array(dispersions),
        gene_names=gene_names_filtered,
        sample_names=sample_names,
        gene_mask=gene_mask,
        counts_normalized=counts_normalized,
        sample_timepoints=sample_timepoints_np,
        condition_mask=metadata.condition_mask_case,
    )

    n_sig = (padj <= config.q_threshold).sum()
    _log(f"Done. {n_sig} significant genes at q={config.q_threshold}")

    return result
