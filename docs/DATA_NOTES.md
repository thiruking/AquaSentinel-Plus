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

## 3. Real-data path (exercised on two public datasets, section 4)

`backend/data_loader.py`:

```python
load_dataset(source="synthetic")                       # default
load_dataset(source="real", path="data/raw/x.csv")     # CSV -> cleaned DataFrame
load_dataset(source="real", path="data/raw/x.csv",
             parameters=("ph", "do", "ammonia", "temperature"))
```

Cleaning steps, all recorded in `df.attrs["cleaning_log"]`:

1. read the CSV, map columns via `species_config.REAL_COLUMN_MAPPING` (case-insensitive
   aliases, and a normalising fallback so `AMMONIA(mg/l)`, `DO(mg/L)` and ``pH``` match),
2. raise `ValueError` naming any missing parameter rather than guessing a column,
3. validate or default the `species` column (`REAL_DEFAULT_SPECIES`),
4. drop exact duplicates,
5. drop rows missing more than half of the *scored* parameters,
6. median-impute the remaining gaps,
7. clip pH to 0-14 and negatives to 0,
8. derive `pollution_index` and `label` when the CSV has none.

`parameters=` exists because a public file rarely carries all seven. It names the columns
the source genuinely has; the Pollution Index then renormalises its weights over that subset
(`species_config.parameter_weights`) so the score keeps its 0-100 meaning. A parameter you
*list* but the file does not contain still raises — the loader never invents a column, because
a median-imputed whole column would be treated as measured data downstream.

**Unit assumptions:** values must already be in the units in `species_config.PARAMETERS`
(mg/L, NTU, C, ppt). Nothing rescales units, because a wrong guess there silently corrupts every
downstream number. This is why the Mendeley Secchi depth in cm is *excluded* rather than
mapped to `turbidity` (section 4.3).

## 4. External datasets: what was downloaded, and what it turned out to be

Two public datasets named in the project notes were downloaded on 2026-12-13 and inspected.
Both live in `backend/data/raw/`, which is **git-ignored and never committed**.

### 4.1 Integrity and licence

| dataset | file | SHA-256 | verified against | licence |
|---|---|---|---|---|
| Mendeley `y78ty2g293` v2 | `WQD.xlsx`, 925,902 B | `5f50c56347c6314e1ac9bd3ce27e7edabd9a005eecd02713ad059cb388ece261` | the publisher's own `sha256_hash` field — **match** | **CC BY 4.0** |
| Kaggle `apgopi/pondsdata` | `pondsdata.zip`, 7.3 MB, 5 CSVs | `5e7202c4094bc0305224c5fe9de2cf885edaeb1a8915aef3563ef2c80a37edff` | nothing — Kaggle publishes no checksum, so this hash is only a local record | **Unknown**. Do not redistribute; do not commit. |

`WQD.xlsx` is converted once to `WQD.csv` by `backend/experiments/xlsx_to_csv.py` (stdlib
only), so the study needs no XLSX reader and `openpyxl` is still not a dependency.

### 4.2 Kaggle `apgopi/pondsdata`: the label is a dissolved-oxygen threshold rule

Measured on `Aquaponds Dataset.csv` (50,000 rows). The published `label_3class` splits
**only** on dissolved oxygen:

| label | DO range (mg/L) | rows |
|---|---|---|
| 0 | 0.0000 - 7.2285 | 16,666 |
| 1 | 7.2314 - 12.8256 | 16,666 |
| 2 | 12.8262 - 25.4976 | 16,668 |

Those ranges are disjoint, so thresholding DO at the two midpoints reproduces the published
label for **100.00%** of readings. Cutting DO at its own terciles gives the same 100.00% on
the unfiltered column (cut points 7.2315 / 12.8263). Every other parameter overlaps across
all three classes; the study's threshold diagnostic scores them at 36-42% (see
`backend/results/real/summary.md`, "Single-parameter label diagnostic"). The three classes
are balanced to 16,666 / 16,666 / 16,668 because the label *is* the split point.

Consequences, all of which must be stated wherever this data is mentioned:

- The label is **not a water-quality assessment**. It says which third of the oxygen
  column a reading falls in.
- Any classifier reaches ~100% accuracy on it, which is a **dataset leak, not a result**.
  `train_and_evaluate` flags it (`flagged_suspicious`, accuracy >= 99.5%) and the study
  reports the flag instead of hiding it.
- Both extremes are physically impossible for a pond: DO runs to 25.5 mg/L (saturation at
  27 C is about 8 mg/L) and temperature to 45.5 C, with 12 rows at exactly 0 C.
- Six of the seven parameters exist (pH, DO, ammonia, nitrate, turbidity, temperature).
  **Salinity is in none of the five files.** It is never imputed.
- The ponds hold murrel, catla and a multispecies mix. The closest profile in
  `SPECIES_PROFILES` is `carp`, which is what the study uses; catla is not *C. carpio*.

### 4.3 Mendeley `y78ty2g293`: threshold-derived, not measured

- 4,300 rows, 14 features, classes 0/1/2 with 1,400 / 1,400 / 1,500 rows.
- The authors state the rows are *"prepared based on the threshold values of each input
  feature"* for acceptable / desirable / stress ranges. It is a threshold-derived dataset,
  not field telemetry, so it cannot supply field accuracy either.
- Only four parameters are unit-compatible with this project: `pH`, `DO (mg/L)`,
  `Ammonia (mg/L)`, `Temp (C)`. `Turbidity` is a **Secchi depth in cm**, not NTU, so it is
  excluded rather than converted. There is **no salinity**, and the nitrate-family column
  is **nitrite**, which is a different ion.
- Temperature is Celsius (median 25.0 °C), but 100 of 4,300 rows exceed 45 °C and 70 fall
  below 10 °C. Those are filtered as impossible and the drop is counted in the log.

### 4.4 What this means for the project

Neither dataset can support a real-pond accuracy claim. What they *can* support is
section 5's study: the pipeline runs unchanged on external feature distributions, the
Kaggle label is demonstrably a single-parameter split, and the Isolation Forest works on
unlabelled readings. Quote the study, not the datasets' own papers.

## 5. External-data study (`backend/experiments/real_data_study.py`)

Four experiments, all written to `backend/results/real/metrics.json` and
`backend/results/real/summary.md`. Nothing is stored in `models/`; the study passes
`save_artifacts=False` so a research run can never overwrite the model the API serves.

| id | data | label | what it can show |
|---|---|---|---|
| A | Kaggle, 6 parameters | *our* Pollution Index band | the pipeline runs unchanged on external feature distributions — **still circular**, not field accuracy |
| B | Kaggle, 6 parameters | the dataset's own `label_3class` | an independent label; here it exposes that the label is a DO tercile (§4.2) |
| C | Mendeley, 4 parameters | the authors' `Water Quality` | does a threshold-derived label from a different source behave like ours |
| D | Kaggle time series, 6 parameters | none — Isolation Forest | the one unsupervised use, which needs no label at all |

Protocol is the project's own: stratified 5-fold CV macro-F1 on the training split only,
hold-out test evaluated once, scaler refit inside each fold. Each supervised experiment
takes a stratified subsample (`--max-rows`, default 12,000) so the RBF-SVM stays inside a
sane runtime; the subsample size is recorded in the JSON.

```bash
cd backend

# one-off: XLSX -> CSV with the stdlib (no openpyxl dependency)
python experiments/xlsx_to_csv.py data/raw/WQD.xlsx data/raw/WQD.csv

# all four experiments
python experiments/real_data_study.py

# fast pass / individual experiments
python experiments/real_data_study.py --max-rows 2000 --cv-folds 3
python experiments/real_data_study.py --skip A C
```

Missing sources make the script print the paths and exit 1 — it never fabricates a file.

### 5.1 The same external file through the standard report tool

`evaluate.py` gained `--source real` / `--parameters`, so an external CSV can be run through
exactly the same report path as the synthetic baseline (multi-seed aggregation, per-class
table, confusion matrix, honesty section):

```bash
cd backend
python evaluate.py --source real --path data/raw/WQD.csv \
    --parameters ph,do,ammonia,temperature \
    --seeds 42,43,44 --no-figures --output results/real_eval
```

Output is committed at `backend/results/real_eval/`. Measured:

- 4,300 rows, train 3,440 / test 860; classes Critical 360 (8.37%), Moderate 1,272 (29.58%),
  Safe 2,668 (62.05%).
- Cross-validation macro-F1 mean over three seeds: XGBoost **96.11 ± 0.69**, SVM 94.60 ± 0.18,
  KNN 92.64 ± 0.56, Random Forest 92.46 ± 1.21, Decision Tree 87.33 ± 2.07.
- Selected at seed 42: **XGBoost**, Critical recall **90.28%** (65 of 72 correct).

That Critical recall is worth reading carefully. On the synthetic set the same class sits near
12% because 6% of labels are flipped at random — over half the "Critical" rows are not Critical.
Here no noise was injected, so the label is an exact function of the features and the ceiling is
near 100%. **The difference measures the noise, not the model.** Neither number says anything
about a real pond.

The report says this in its own "What these numbers do not prove" section, and its
"Label-noise ceiling" section prints "Not applicable to this run" instead of borrowing the
synthetic 6% figure, which would describe data the models never saw.

### 5.2 Getting these numbers into the paper and the report

`scripts/add_paper_section.py` inserts the audit as a new subsection into the Word deliverables.
It does not add a Word dependency: a `.docx` is a zip of XML parts, so the section (heading, five
paragraphs, one table) is built as WordprocessingML and spliced into `word/document.xml` before an
existing marker heading.

```bash
python scripts/add_paper_section.py --target paper --dry-run      # print, write nothing
python scripts/add_paper_section.py --target paper \
    --docx AquaSentinel_Plus_IEEE_Conference_Paper_Review2.docx \
    --out  AquaSentinel_Plus_IEEE_Conference_Paper_Review2_with_external_data.docx
python scripts/add_paper_section.py --target report \
    --docx AquaSentinel_Plus_Miniproject_Review2_Report.docx \
    --out  AquaSentinel_Plus_Miniproject_Review2_Report_with_external_data.docx
```

Every number in the inserted text is read from `results/real/metrics.json`,
`results/real_eval/metrics.json` and `results/metrics.json`; a missing key raises with the full
path instead of printing a default. That is what makes the rule "no metric that the code did not
produce" mechanically true for the documents rather than a promise. The original `.docx` is never
overwritten (`--out` must differ), the splice is refused if the subsection is already present, and
the result is re-parsed before it is written.

After opening the output, refresh the table of contents (Ctrl+A, F9) — a subsection was added and
the field still holds the old page numbers.

## 6. Reproducing the numbers

```bash
cd backend

# class distribution and label-noise bound
python -c "from data_generator import generate_dataset; d=generate_dataset(); print(d.label.value_counts()); print(d.pollution_index.describe())"

# full report: results/metrics.json, results/summary.md, 300-dpi figures
python evaluate.py

# single seed, no figures (fast)
python evaluate.py --seeds 42 --no-figures
```

## 7. Collecting pond data, and the two helper scripts

The audit in section 4 leaves exactly one path to a field claim: measure a pond. Two scripts
support that, and neither adds a dependency.

### 7.1 `scripts/check_pond_data.py` -- pre-flight check for a hand-filled CSV

`load_real_dataset` fails late and only reports one problem at a time. A student who has just
spent two weeks measuring a pond wants to know *before* training whether the file is usable.

```bash
cd backend
python ../scripts/check_pond_data.py data/raw/my_pond.csv
python ../scripts/check_pond_data.py data/raw/my_pond.csv --json   # machine-readable
```

It reads the **raw** CSV first, before the loader's cleaning, and reports:

- row count, date span, and the column mapping it resolved (so `pH\``, `DO(mg/L)` and
  `Ammonia (mg L-1 )` are visibly accounted for);
- per pond: readings, mean Pollution Index, band counts, and how many drift warnings fire;
- problems: template rows left in, unreadable timestamps, unknown species, a parameter column
  that is simply absent;
- values outside **physical** limits (pH 20, DO 50, ammonia -1). Those are checked on the raw
  data on purpose: `load_real_dataset` clips pH to 0-14 and negatives to 0, which would otherwise
  hide a unit error behind a valid-looking row.

The drift check is only run when the file supplies all seven parameters, because `analyze_trend`
evaluates all seven; a subset file gets a warning saying so rather than a padded history.

Exit codes: `0` usable, `1` fix the listed rows, `2` unreadable. `docs/POND_DATA_COLLECTION.md` is
the collection procedure itself, and `backend/data/templates/pond_readings_template.csv` is the
template. `backend/data/raw/` stays git-ignored, so field data never lands in the repository.

### 7.2 `scripts/fetch_water_data.py` -- an OGD table, when a key exists

```bash
cd backend
python ../scripts/fetch_water_data.py --probe            # is a key configured?
python ../scripts/fetch_water_data.py \
    --dataset-url https://www.data.gov.in/resource/... \
    --out data/raw/gov_surface_water.csv --max-rows 5000
```

Requires a free `data.gov.in` key in `DATA_GOV_IN_API_KEY`. The probe never echoes the key, only
its length. Without a key the script exits 2 with the registration steps and writes nothing.

What it can honestly be used for: government surface-water resources carry station readings,
usually no salinity, and never an aquaculture label. So the products are an unlabelled series for
the anomaly detector (the approach of experiment D) or extra feature distribution for
`evaluate.py --source real` -- not a pond result and not a field-accuracy claim. The script
reports which of the seven parameters the table actually supplies, refuses to impute the rest,
and exits 1 without writing a file if nothing maps. That last case is not hypothetical: many OGD
resources are administrative tables with no water chemistry at all.

## 8. What is stored at runtime

`backend/main.py` keeps ponds, history and alerts **in memory**. A restart reseeds 12 demo
readings per pond. No database, no files written, no personal data collected. The single demo user
is hard-coded with a salted PBKDF2 hash; replace it before any real deployment.
