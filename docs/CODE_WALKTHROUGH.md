# Code walkthrough

A guided tour of the code: what each part does, the Python ideas it uses, and the questions
a reviewer is likely to ask. Read it alongside the source.

## 1. The flow of one run

```
CSV/Excel ─► validate.py ─► index.py (scoring.py) ─► spatial.py ─► stats.py ─► plots.py ─► report.md
                  ▲                ▲
            config/method.toml (loaded by config.py)
```

`pipeline.run()` calls these in order. `cli.py` only parses arguments and calls `run()`.

## 2. Module by module

### `config.py` — the method as data
- Reads TOML with the standard library (`tomllib`, Python 3.11+).
- `Indicator` and `Method` are **frozen dataclasses**: immutable records with type hints.
- Validation lives in `__post_init__`, so an invalid method can never exist as an object
  (lower ≥ upper, unknown function name, weights that don't add up).
- `Method.weights` is a **property** that normalises weights on the fly.
- `with_weights()` returns a *new* Method instead of mutating, which is why PCA weights
  can't accidentally leak into the next run.

*Why put thresholds in TOML, not code?* Thresholds are science decisions, code is plumbing.
A soil scientist can change critical limits without touching Python, and the method file is
a record of exactly what was used.

### `scoring.py` — vectorised maths
- Every function works on a whole column at once with NumPy (`np.clip`, `np.minimum`),
  no Python loops. 10 rows or 100,000 rows run the same code.
- `less_is_better` is just `1 - more_is_better(...)`: reuse instead of duplicating logic.
- The optimum function is a trapezoid: the minimum of a rising and a falling ramp.
- NaN in, NaN out: a missing lab value never silently becomes a score of 0.

### `index.py` — SQI, DI, classes, PCA
- `compute_index` multiplies the score table by a weight Series (`.mul(w, axis=1)`),
  pandas aligns them by column name.
- **Missing values**: weights are renormalised over the indicators present in each row,
  and `n_indicators` is stored so thin rows can be filtered out later.
- `classify` uses `pd.cut` to bin DI into an **ordered categorical**. Edge case handled:
  with `right=False`, a DI of exactly 1.0 falls outside the last bin, so it is put back in.
- `pca_weights` does PCA by hand with `np.linalg.svd` on standardised scores. Eigenvalues
  are `s² / (n − 1)`; components with eigenvalue ≥ 1 are kept (Kaiser rule).

### `validate.py` — trust the data before the maths
- Hard errors (missing columns, duplicate IDs, bad coordinates, text in number columns)
  stop the run. Soft problems (out-of-range values, missing cells, texture not summing to
  100) are listed in the report.
- Returns a `ValidationReport` dataclass with an `ok` property and `to_markdown()`.

### `spatial.py` — geopandas and spatial statistics
- `to_geodataframe` builds points from lon/lat in EPSG:4326; `project` reprojects with
  `estimate_utm_crs()` so distances are in metres (degrees are not equal distances).
- **Moran's I**: pairwise distance matrix by NumPy broadcasting
  (`xy[:, None, :] - xy[None, :, :]`), inverse-distance weights inside a distance band,
  row-standardised. Significance by permutation: shuffle values 999 times and see how
  often a random arrangement is as clustered as the real one.
- **IDW**: each grid cell is a weighted mean of its *k* nearest samples
  (`np.argpartition` finds them without a full sort).
- `clip_to_boundary` uses a spatial join (`gpd.sjoin`, predicate `within`).

### `stats.py`
- `groupby(...).agg(...)` with named aggregations for the land-use table.
- Kruskal–Wallis from SciPy, chosen because DI need not be normally distributed.
- `loss_contribution`: lost quality per indicator is `weight × (1 − score)`; these add up
  to DI, so averaging them gives each indicator's share of total degradation.

### `plots.py`
- Matplotlib with the `Agg` backend so it runs on servers and in CI with no screen.

### `cli.py`
- `argparse` with sub-commands (`synth`, `run`); `main()` returns an exit code, which makes
  it testable (`tests/test_spatial_and_pipeline.py` calls `main([...])` directly).

## 3. Tests (`pytest`)
- Scoring functions checked at their endpoints and midpoints.
- Best possible soil scores DI = 0, worst scores DI = 1.
- Moran's I finds clustering in a half-low/half-high grid and doesn't find it in noise.
- The CLI runs end to end in a temporary folder (`tmp_path`) with both weighting modes.
- GitHub Actions runs lint + tests on Python 3.11–3.13 on every push.

## 4. Questions you should be able to answer

1. *Why is DI = 1 − SQI?* Degradation is treated as loss of soil quality relative to the
   critical limits.
2. *What happens if one site has no CEC?* It is scored on the other indicators with
   renormalised weights; `n_indicators` shows 9 instead of 10.
3. *Why project before Moran's I?* A degree of longitude is not a fixed distance; metres are.
4. *How do you know clustering isn't chance?* Permutation test, pseudo p-value
   `(extreme + 1) / (permutations + 1)`.
5. *Why PCA weights as an option and not the default?* PCA weights reflect variance in this
   dataset, not agronomic importance; expert weights are more defensible, PCA is a check.
6. *How would this scale to the Adamawa/Borno/Taraba/Yobe datasets?* Same code: concatenate
   the tables, add a `state` column and run with `--group state`.

## 5. Make it yours

Before putting this on a CV, change and commit these yourself so the history shows your work:

- [ ] Replace the thresholds in `config/method.toml` with the critical limits from your thesis
      and cite their sources in comments.
- [ ] Add an electrical conductivity (or exchangeable Na) indicator: one TOML block plus a
      column in `synthetic.py`.
- [ ] Add a `--top-n` option to the CLI that prints the n most degraded sites.
- [ ] Add a test for your new indicator.
- [ ] Run it on a Niger State boundary file (`--boundary`) and add the map to the README.
