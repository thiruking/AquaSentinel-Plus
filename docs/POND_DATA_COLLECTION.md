# Collecting real pond readings

The project ships a synthetic benchmark and, since the external-data audit
(`docs/DATA_NOTES.md` section 4), a measured statement that the two public
datasets available are not field measurements either. That leaves exactly one
way to make a field claim: measure a pond.

This page is the whole procedure. Two weeks of work, one CSV, no code changes.

---

## 1. What you get out of it

| deliverable | what it lets you say |
|---|---|
| 28+ readings per pond over 14 days | "the system was exercised on measured pond water, not simulated water" |
| a drift series | whether the trend module fires on real gradual change, not only on the seeded demo story |
| an anomaly baseline | whether the Isolation Forest flags real excursions or noise |
| band distribution | how often this pond is Safe / Moderate / Critical under our rule |

What it does **not** give you: a statistically meaningful accuracy figure. Twenty-eight
readings cannot support one. Say "case study", not "validation" -- the report already
uses that word correctly elsewhere and a reviewer will check.

---

## 2. Where and how often

- **One pond, one species.** Mixed stock makes the species profile meaningless.
  Pick carp or tilapia if the pond is freshwater; shrimp if brackish.
- **Twice a day, 12 hours apart: at first light and at dusk.**
  Dissolved oxygen bottoms out just before dawn, so a single midday sample
  systematically misses the worst reading of the day. This is the one cadence
  decision that changes the result.
- **Fourteen days minimum.** Seven days gives 14 readings; the drift check needs
  at least 3 and the API passes it 6, so 14 days is the shortest series where the
  slope means anything.
- **Same spot, same depth (about 20 cm below the surface) every time.**
  A different bank each day turns real variation into sampling noise.

Target: **2 ponds x 2 readings x 14 days = 56 rows.** One pond is acceptable; zero
is what the project has now.

---

## 3. What to measure, and with what

The seven parameters and the units the code expects:

| parameter | unit | cheap field method | note |
|---|---|---|---|
| pH | pH units | pH test strips or pocket pen | a pen is worth it; strips read +/-0.5 |
| do | mg/L | **dissolved-oxygen meter** | strips cannot do this; borrow or buy |
| ammonia | mg/L | ammonia test kit (colour card) | read in daylight, not torchlight |
| nitrate | mg/L | nitrate test kit | distinguish nitrate from nitrite on the box |
| turbidity | NTU | turbidity tube / Secchi | **if you use a Secchi disc, record cm and convert, or leave the column blank** |
| temperature | C | thermometer in the same sample | record water, not air |
| salinity | ppt | refractometer | **blank if the pond is freshwater and you have no meter -- do not write 0** |

Practical notes:

- One **DO meter** is the only expensive item and the only one that cannot be faked.
  A college lab usually has one; ask the department before buying.
- Everything else can come from a single freshwater test kit plus a thermometer and
  a refractometer.
- **Never estimate a value you did not measure.** A blank column is handled: the
  loader drops it, scores the rest with renormalised weights, and says so. An invented
  number silently becomes evidence.

---

## 4. The file

Template: `backend/data/templates/pond_readings_template.csv`

```
timestamp,pond_id,species,ph,do,ammonia,nitrate,turbidity,temperature,salinity,note
2026-12-14T06:30:00,pond_1,carp,7.8,6.2,0.03,9.0,33.0,28.5,1.2,
```

| column | rule |
|---|---|
| `timestamp` | ISO 8601, `YYYY-MM-DDTHH:MM:SS`. Sortable, so the drift check works. |
| `pond_id` | free text, one value per pond (`pond_1`) |
| `species` | exactly `shrimp`, `tilapia` or `carp` |
| the seven parameters | numbers only, in the units above |
| `note` | optional; "meter borrowed", "rained", "sample muddy" |

Save as `backend/data/raw/my_pond.csv`. That folder is git-ignored, so field data
never lands in the repository by accident.

Delete the two `example row` lines the template carries -- the checker refuses a
file that still contains them, on purpose.

---

## 5. Check it before training

From `backend/`:

```bash
python ../scripts/check_pond_data.py data/raw/my_pond.csv
```

It reports the row count and date span, per-pond readings and band counts, whether
the drift check fires, and every problem it found: template rows, unreadable
timestamps, unknown species, values outside physical limits (a pH of 20 or an
ammonia of -1 is a unit error, not a sick pond), and ponds too thin for the slope.

Exit codes: `0` usable, `1` fix the listed rows first, `2` unreadable.

Re-run it after every edit. It reads the raw file, so it catches what the loader
would otherwise silently clamp.

---

## 6. Train and test on it

```bash
python evaluate.py --source real --path data/raw/my_pond.csv \
    --parameters ph,do,ammonia,nitrate,turbidity,temperature,salinity \
    --output results/my_pond
```

Use `--parameters` with exactly the columns you actually filled. Leave a parameter
out rather than inventing it.

Read `results/my_pond/summary.md`. Two things to look at beyond accuracy:

1. **The class distribution.** If every reading is Safe, the classifier has nothing
   to separate and the run proves very little. A pond that never leaves the safe
   band is a healthy pond, not a useful test set -- note that plainly.
2. **The per-class table.** With a handful of Critical readings, per-class recall
   is noise. Quote the confusion matrix counts, not the percentages.

To keep the dashboard on the synthetic model, do not pass `--models`; a report run
writes to a temporary directory by default.

---

## 7. Feeding it to the API

`POST /api/predict` takes one reading at a time, and the species comes from the
pond, not the request body. Either:

- add the readings through the dashboard sliders, or
- replay them with a loop against `/api/predict`, one reading every few seconds.

Then `GET /api/report/csv/{pond_id}` exports what the server stored, which is the
artifact to attach to the report.

---

## 8. What to write in the paper

Two sentences, and only after the run:

> A fourteen-day collection of 28 readings from a freshwater carp pond was
> recorded at dawn and dusk for all seven parameters and processed end-to-end. The
> system classified N readings as Safe, N as Moderate and N as Critical; the drift
> module raised a warning on <parameter> from day N.

Add the CSV as an appendix or supplementary file. Do not report an accuracy figure
from it, and do not describe it as validation of the classifier -- describe it as a
field exercise of the pipeline.

---

## 9. Checklist

```
[ ] pond chosen, one species identified
[ ] DO meter secured (the only real cost)
[ ] test kit covers ammonia and nitrate
[ ] refractometer for salinity, or salinity left blank
[ ] template copied to backend/data/raw/my_pond.csv
[ ] 14 days, 2 readings/day, same spot, same depth
[ ] check_pond_data.py passes with exit 0
[ ] evaluate.py --source real run, results/ read
[ ] CSV attached to the report, not committed to git
```
