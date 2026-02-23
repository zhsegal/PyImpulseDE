# Instructions for Claude Code: Single-Cell Trajectory & Impulse Dynamics Pipeline

## Overview
You are tasked with building and executing a multi-modal analysis pipeline to evaluate gene expression along continuous 1D cellular trajectories using three distinct metrics: Model Loadings, Spearman Correlation, and Impulse Dynamics. You will also integrate a partially observed clinical/condition feature using density testing and case-control impulse modeling.

## 1. Environment & Workspace Setup
* **Directory:** Create a new folder inside the existing `pyimpulsede` package directory (e.g., `pyimpulsede/trajectory_analysis/`) and execute all code from there.
* **Dependencies:** * You MUST use the local `dev` branch of `scvi-tools` that was recently downloaded. Ensure your Python path (`sys.path`) prioritizes this local version.
    * You MUST import and use the `pyimpulsede` API from the main project folder.

## 2. Execution Sequence (The 3 Stages)
You must execute the pipeline described in Phases 3-6 sequentially on the following three datasets. Do not proceed to the next dataset until the pipeline runs successfully on the current one.

* **Stage 1: Simulated Data Validation**
    * Generate a simulated AnnData object with a known continuous trajectory (e.g., a branching or linear lineage) and discrete condition labels (e.g., Condition A vs. Condition B, with some missing labels).
    * Validate that the pipeline successfully recovers the ground-truth dynamics.
* **Stage 2: Bulk/Time-Course Check**
    * Load the dataset located at: `/Users/zvise/Desktop/Projects/PyImpulseDE/notebooks/GSE84874_counts.txt`.
    * Parse the metadata (infer timepoints and conditions from column names if necessary), convert to AnnData, and run the pipeline.
* **Stage 3: Single-Cell Application**
    * Load the dataset located at: `/Users/zvise/Desktop/Projects/PyImpulseDE/notebooks/monocytes_post_mrvi_adata.h5ad`.
    * Run the full pipeline, utilizing existing latent spaces or computing new ones as defined below.

## 3. Phase 1: Semantic Generative Modeling
For each dataset (where applicable, especially Stage 1 and Stage 3):
1.  **Initialize:** Instantiate the custom `SemanticLDVAE` (or `SemanticSCVI`) model using the vanilla configuration (Mean Squared Error loss for the semantic prior, no Sinkhorn/Contrastive).
2.  **Train:** Train the model on the AnnData.
3.  **Extract Data:** * Extract the latent representations: `Z = model.get_latent_representation()`. Store this in `adata.obsm['X_semantic_z']`.
    * Extract the denoised reconstructed continuous means (the median of the gamma distribution): `gamma_means = model.get_normalized_expression()`. Store this in a dedicated layer, e.g., `adata.layers['denoised_gamma']`.
    * Extract the learned gene loadings from the linear decoder: `W = model.get_effective_loadings()`.

## 4. Phase 2: Trajectory Inference (1D Axes)
Establish the 1D trajectories to evaluate. For each dataset, compute:
1.  **PCA:** Run standard PCA `sc.tl.pca(adata)` and extract the first principal component (PC1).
2.  **Pseudotime:** Compute a diffusion pseudotime. Run `sc.pp.neighbors`, `sc.tl.diffmap`, and `sc.tl.dpt(adata)`. Store the resulting pseudotime vector.
*You now have multiple 1D axes to evaluate: A specific latent factor from `X_semantic_z` (if applicable), PC1, and Pseudotime.*

## 5. Phase 3: The 3-Metric Gene Evaluation
For a selected 1D axis $c$ (e.g., Pseudotime or Latent Factor 1), perform the following for the genes:
* **Metric A (Structural Loading):** Retrieve the gene's loading value from `W` corresponding to the chosen latent factor (skip if evaluating PCA/Pseudotime).
* **Metric B (Empirical Correlation):** Calculate the Spearman rank correlation between the 1D axis $c$ and the gene's expression (use `denoised_gamma` if available, otherwise normalized counts).
* **Metric C (Impulse Dynamics):** * Sort the cells/samples by the 1D axis $c$ (treating it as continuous time).
    * Use the `pyimpulsede` API. Pass the continuous expression values and the sorted $c$ vector as the timepoints.
    * Extract the fitted impulse parameters (transient vs. permanent transition).

## 6. Phase 4: Clinical/Condition Integration (Partial Labels)
Target the condition/response column (for Stage 3, this is the `Category` column). Assume missing/NaN values exist.
1.  **Filter:** Create a strict subset of the AnnData containing ONLY cells with a known condition value.
2.  **Trajectory Density Test (Cell-Level):** * Plot the KDE distribution of the 1D axis $c$ for the different conditions (e.g., Responders vs. Non-Responders).
    * Perform a Kolmogorov-Smirnov (KS) test to evaluate if the trajectory distribution significantly differs between the groups.
3.  **Case-Control Impulse Modeling (Gene-Level):**
    * Use the `pyimpulsede` API in "case-control" mode on the annotated subset.
    * Condition = the label column. Time = 1D axis $c$. Expression = `denoised_gamma` (or normalized counts).
    * Fit the condition-specific impulse curves against the combined null curve to identify genes whose dynamics diverge based on the condition.

## 7. Visualization & Output Directives
* Do NOT generate massive heatmaps for the dynamic trajectories.
* Use 2D line plots: Plot the 1D trajectory $c$ on the x-axis and expression on the y-axis. Overlay the raw data scatter with the smooth, fitted Impulse curves from `pyimpulsede` (e.g., blue curve for Condition A, red curve for Condition B).
* Compile the results of Metrics A, B, and C into a single pandas DataFrame per dataset for easy sorting and comparison.