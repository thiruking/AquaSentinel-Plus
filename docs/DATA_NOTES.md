# Data notes

What data this project actually has, where it came from, and what it cannot prove.

## 1. What ships in the repository

Only **synthetic** data, generated at import time by `backend/data_generator.py`. There is no
committed CSV and no downloaded dataset. `data/raw/` is git-ignored and empty by default.

Generation, exactly as implemented:

| item | value |
|---|---|
| rows | `n_per_species` = 1800, three species, 5400 total |
| RNG | `numpy.random.default_rng(seed)`, `SEED = 42`, created **inside** the function |
| per parameter | with p=0.8 draw `Normal(center, 0.28 * range_width)`; else push beyond a bound by `Uniform(0.3, 1.8) * range_width`, side chosen at random |
| floor | values floored at 0 |
| label | Pollution Index band of the generated row |
| label noise | `label_noise` of all rows relabelled to one of the other two classes (training passes 0.06) |
| kept column | `pollution_index` stays in the DataFrame but is **never** an ML feature |

Because the RNG is local and not module-global, the dataset depends only on the seed, not on call
order. `tests/test_data_generator.py` asserts this.

## 2. Known circularity

The label is a deterministic function of the features:

```
features --(species ranges, weights)--> Pollution Index --> band --> label
```

So a classifier that reaches high accuracy has mostly **relearned the scoring rule plus noise**.
That is a useful smoke test of the pipeline and a fair baseline for the paper, but it is **not**
evidence of real-pond accuracy. Never present it as such.

### The label-noise ceiling

With 6% of labels randomised, at most 94% of any class's labels are still correct. That bound is
generous, because flipping also **creates** labels: rows from the common classes land on Critical.
`backend/evaluate.py` therefore measures the exact per-class bound from the noise-free class counts
of the same seed:

```
max_recall(c) = clean_count(c) * (1 - label_noise) / observed_count(c)
```

For a rare class this collapses fast. The generated report states, per class, both
`per_class_max_recall_pct` and `spurious_label_share_pct` (the share of that label the flipping
invented). Read the current values in `backend/results/summary.md` - do not quote stale ones.

Consequence: on this synthetic dataset a **perfect** classifier still cannot reach a high Critical
recall, and measured recall lands well below even that cap. That is why the project reports
per-class recall honestly instead of quoting accuracy alone, and why any "70% Critical recall" claim
for this data is false. Fixing it needs a real dataset plus a resampling study — a probability
threshold sweep was tried and only traded recall for precision with no macro-F1 gain, and
oversampling Critical to 10/20/33% did not help either.

## 3. Real-data path (written, not yet exercised on a real file)

`backend/data_loader.py`:

```python
load_dataset(source="synthetic")                       # default
load_dataset(source="real", path="data/raw/x.csv")     # CSV -> cleaned DataFrame
```

Cleaning steps, all recorded in `df.attrs["cleaning_log"]`:

1. read the CSV, map columns via `species_config.REAL_COLUMN_MAPPING` (case-insensitive aliases),
2. raise `ValueError` naming any missing parameter rather than guessing a column,
3. validate or default the `species` column (`REAL_DEFAULT_SPECIES`),
4. drop exact duplicates,
5. drop rows missing more than half the seven parameters,
6. median-impute the remaining gaps,
7. clip pH to 0-14 and negatives to 0,
8. derive `pollution_index` and `label` when the CSV has none.

**Unit assumptions:** values must already be in the units in `species_config.PARAMETERS`
(mg/L, NTU, C, ppt). Nothing rescales units, because a wrong guess there silently corrupts every
downstream number.

## 4. Candidate external datasets (not integrated)

Named in the project notes:

- *Aquaculture Water Quality Dataset* — Mendeley `y78ty2g293`
- Kaggle `apgopi/pondsdata`

Neither is downloaded, bundled, or referenced by code. Before adding one:

1. read the licence and record it here,
2. check the parameter units against section 3,
3. confirm the species (shrimp/tilapia/carp) or map them,
4. never copy its accuracy numbers into the paper without re-running `evaluate.py`.

## 5. Reproducing the numbers

```bash
cd backend

# class distribution and label-noise bound
python -c "from data_generator import generate_dataset; d=generate_dataset(); print(d.label.value_counts()); print(d.pollution_index.describe())"

# full report: results/metrics.json, results/summary.md, 300-dpi figures
python evaluate.py

# single seed, no figures (fast)
python evaluate.py --seeds 42 --no-figures
```

## 6. What is stored at runtime

`backend/main.py` keeps ponds, history and alerts **in memory**. A restart reseeds 12 demo
readings per pond. No database, no files written, no personal data collected. The single demo user
is hard-coded with a salted PBKDF2 hash; replace it before any real deployment.
