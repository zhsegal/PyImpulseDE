# PyImpulseDE2

JAX GPU reimplementation of R's ImpulseDE2 for time-series RNA-seq differential expression analysis.

## Architecture

- **Framework**: JAX (not PyTorch) — `vmap` gives correct independent per-gene Hessians
- **Style**: Functional — pure JAX functions, no classes for models
- **Precision**: float64 everywhere (`jax_enable_x64 = True`)
- **Optimizer**: `jaxopt.LBFGS` (quasi-Newton, not gradient descent)
- **Numerical safety**: Always use `stable_exp`/`stable_log` from `utils/numerics.py`, never raw `jnp.exp`/`jnp.log`. Constants: `MIN_VAL=1e-10`, `MAX_VAL=1e10`, `LOG_CLAMP_MIN=-23.0`, `LOG_CLAMP_MAX=23.0`

## Project Structure

```
pyimpulsede2/
  api.py, config.py, result.py
  models/    impulse.py, sigmoid.py, constant.py, batch.py
  optim/     fitting.py (vmap'd L-BFGS), likelihood.py
  data/      processing.py, validation.py, normalization.py, anndata_adapter.py
  dispersion/estimation.py
  testing/   lrt.py, fdr.py, transient.py
  plotting/  genes.py, heatmap.py
  utils/     numerics.py, device.py
notebooks/   experiment.ipynb
```

## Model: ImpulseDE2

**Impulse function** (double-sigmoid pulse):
```
f(t) = (1/h1) * [h0 + (h1-h0)*sig(beta*(t-t1))] * [h2 + (h1-h2)*sig(-beta*(t-t2))]
```

**6 parameters** (optimization space): `[beta, log(h0), log(h1), log(h2), t1, t2]`

**Pipeline**: validate inputs -> filter zero genes -> compute size factors -> estimate dispersions (pydeseq2) -> fit impulse (vmap'd L-BFGS with dual peak/valley init) -> fit constant -> likelihood ratio test (df=5) -> Benjamini-Hochberg FDR

**Usage**:
```python
from pyimpulsede2 import run_impulse_de2, ImpulseDE2Config
result = run_impulse_de2(counts, annotation)  # counts: genes x samples DataFrame
sig = result.significant(q=0.05)
result.plot_gene("MYC")
```

**Key behavior**: At t << t1, f(t) approaches h0 (because sig1->0, sig2->1).

## Key Math Notes

- **NB parameterization**: mean (mu) and size (r = 1/alpha). Log-likelihood uses gammaln.
- **LRT degrees of freedom**: df=5 (case-only: impulse vs constant), df=6 (case-control: separate vs combined impulse fits)
- **Impulse at t << t1**: sig1->0, sig2->1, so f = (1/h1) * h0 * h1 = h0
- **deviance clamp**: `np.maximum(deviance, 0.0)` in `testing/lrt.py` is intentional — guards against floating point negatives

## Development

**Environment**:
```bash
conda activate pyimpulse  # Python 3.11
```

**Smoke test**:
```bash
/Users/zvise/miniconda3/envs/pyimpulse/bin/python -c "from pyimpulsede2 import run_impulse_de2, ImpulseDE2Config; print('OK')"
```

**Best practices**:
- Always float64 — never downcast to float32
- Use `stable_exp`/`stable_log` — never raw `jnp.exp`/`jnp.log` on model outputs
- Models are pure functions: `eval_X(params, timepoints) -> values` — no classes
- New models follow the pattern: `eval_X`, `init_X_variant1`, `init_X_variant2` in `models/`
- Fitting wrappers go in `optim/fitting.py`: `fit_X` calls `fit_model` with model_fn and init_fns
- Batch correction is multiplicative via design matrix (first level = reference, not included)
- When testing with <20 genes, provide `dispersions_external` — pydeseq2 estimation can fail on tiny datasets

**Common modifications**:
- Add a new model: create `models/new_model.py` with `eval_X`/`init_X`, add `fit_X` in `optim/fitting.py`
- Add new statistical test: edit `testing/`
- Add new plot: edit `plotting/`, export from `plotting/__init__.py`
