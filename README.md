# PyImpulseDE2

GPU-accelerated differential expression analysis for time-series RNA-seq data, reimplementing [ImpulseDE2](https://github.com/YosefLab/ImpulseDE2) in JAX.

ImpulseDE2 fits a double-sigmoid "impulse" model to each gene's expression over time, then uses a likelihood ratio test to identify genes whose expression changes significantly. This implementation runs the per-gene L-BFGS optimization via `jax.vmap`, enabling fast batched fitting on CPU or GPU.

## Model

The impulse function is a product of two sigmoids:

```
f(t) = (1/h1) * [h0 + (h1 - h0) * σ(β(t - t1))] * [h2 + (h1 - h2) * σ(-β(t - t2))]
```

where `h0`, `h1`, `h2` are amplitudes at start, peak/trough, and end; `t1`, `t2` are transition times; and `β` is the slope. This captures transient pulses (up then down, or down then up) as well as monotonic shifts.

Counts are modeled as Negative Binomial with mean `μ` and size `r = 1/α` (DESeq2 parameterization). The LRT statistic is `2 * (LL_impulse - LL_constant)`, asymptotically χ²(5).

## Install

```bash
pip install pyimpulsede2          # CPU
pip install "pyimpulsede2[gpu]"   # NVIDIA GPU (CUDA 12)
```

Requires Python ≥ 3.10, JAX ≥ 0.4.20, and pydeseq2 ≥ 0.4.

## Quick Start

```python
import pandas as pd
from pyimpulsede2 import run_impulse_de2, ImpulseDE2Config

# counts: genes x samples DataFrame (integer counts)
# annotation: DataFrame with columns Sample, Time
result = run_impulse_de2(counts, annotation)

# Significant genes at 5% FDR
sig = result.significant(q=0.05)
print(sig[["gene", "p", "padj"]].head())

# Plot a gene's fitted trajectory
result.plot_gene("MYC")
```

### AnnData

```python
import anndata as ad
adata = ad.read_h5ad("data.h5ad")  # obs must have 'Time' column
result = run_impulse_de2(adata, time_key="Time")
```

### Case-Control

Compare temporal dynamics between two conditions (e.g., treated vs control):

```python
config = ImpulseDE2Config(case_control=True)
result = run_impulse_de2(counts, annotation, config=config)
# annotation must have a Condition column with exactly two levels
```

The LRT tests whether fitting separate impulse models per condition improves over a single combined fit (χ²(6)).

### Transient vs Monotonic Classification

```python
config = ImpulseDE2Config(identify_transients=True, q_threshold=0.05)
result = run_impulse_de2(counts, annotation, config=config)
sig = result.significant(q=0.05)
transient = sig[sig["is_transient"]]
monotonic = sig[sig["is_monotonous"]]
```

Transient genes show a pulse (impulse significantly better than sigmoid); monotonic genes shift to a new steady state (sigmoid not significantly better than impulse).

## Plotting

```python
from pyimpulsede2.plotting import plot_gene_trajectory, plot_de_heatmap

# Single gene with data points and fitted curve
plot_gene_trajectory(result, gene="MYC")

# Heatmap of significant genes sorted by peak time
plot_de_heatmap(result, q=0.05)
```

## Configuration

```python
from pyimpulsede2 import ImpulseDE2Config

config = ImpulseDE2Config(
    case_control=False,          # set True for two-condition design
    identify_transients=False,   # fit sigmoid model and classify genes
    q_threshold=0.05,            # FDR threshold for significance calls
    max_iter=1000,               # L-BFGS maximum iterations
    tol=1e-8,                    # L-BFGS convergence tolerance
    dispersions_external=None,   # (G,) array of NB size params, bypasses pydeseq2
    size_factors_external=None,  # (S,) array, bypasses DESeq2-style normalization
    verbose=True,
)
```

## Architecture

```
pyimpulsede2/
  api.py          run_impulse_de2 entry point
  config.py       ImpulseDE2Config dataclass
  result.py       ImpulseDE2Result with .significant(), .plot_gene(), etc.
  models/
    impulse.py    eval_impulse, init_impulse_peak, init_impulse_valley
    sigmoid.py    eval_sigmoid, init_sigmoid_up, init_sigmoid_down
    constant.py   eval_constant, init_constant
    batch.py      build_batch_design_matrix, apply_batch_correction
  optim/
    fitting.py    fit_model (vmap'd L-BFGS), fit_impulse, fit_sigmoid, fit_constant
    likelihood.py nb_log_likelihood
  data/
    processing.py   filter_genes, build_sample_metadata
    normalization.py compute_size_factors (DESeq2 median-ratio)
    validation.py   input validation
    anndata_adapter.py from_anndata
  dispersion/
    estimation.py  estimate_dispersions via pydeseq2
  testing/
    lrt.py         likelihood_ratio_test (chi-squared asymptotic)
    fdr.py         benjamini_hochberg
    transient.py   classify_transient_genes
  plotting/
    genes.py       plot_gene_trajectory
    heatmap.py     plot_de_heatmap
  utils/
    numerics.py    MIN_VAL, MAX_VAL, LOG_CLAMP_MIN/MAX, stable_exp, stable_log
    device.py      setup_jax (enables float64, logs device)
```

## NB Parameterization

pydeseq2 estimates `α` (the dispersion, inverse of size). This package converts to `r = 1/α` (the NB size parameter) before fitting. If you supply `dispersions_external`, pass NB size values `r`, not DESeq2 `α`.

## License

MIT
