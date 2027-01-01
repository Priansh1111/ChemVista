# ChemVista

Molecular property prediction from SMILES strings, evaluated honestly.

Given a molecule written as a SMILES string, ChemVista predicts three properties
that decide whether a compound is worth making:

| Endpoint | Question | Data | Rows |
|---|---|---|---|
| **Solubility** | Will it dissolve in water? | ESOL (Delaney) | 1,128 |
| **Toxicity** | Is it likely to be toxic? | Tox21, `NR-AR` assay | 7,265 labeled |
| **Bioactivity** | Does it inhibit HIV replication? | MoleculeNet HIV | 41,127 |

All three are public MoleculeNet benchmarks of real laboratory measurements.

## The point of this project

Drug discovery is mostly elimination. Chemists start with thousands of candidates
and must decide which handful justify the cost of synthesis and assay. A model
that ranks candidates well saves real money — but only if its reported
performance is real.

That last clause is what most of this codebase is about.

## Results

Five-fold cross-validation, RandomForest on Morgan fingerprints + 9 descriptors.
**The scaffold column is the honest one.** Reproduce with `chemvista-train`, read
with `chemvista-report`.

| Endpoint | Metric | Scaffold split | Random split | Rule baseline |
|---|---|---|---|---|
| Solubility (n=1,128) | RMSE ↓ | **0.791** | 0.679 | 2.386 |
| Toxicity (n=7,258) | ROC-AUC ↑ | **0.762** | 0.798 | 0.480 |
| Bioactivity (n=41,120) | ROC-AUC ↑ | **0.826** | 0.853 | 0.500 |

Screening performance under the scaffold split — the numbers that decide whether
this is worth running:

| Endpoint | Enrichment @ top 1% | Hits in top 100 | Avg precision | Calibration error |
|---|---|---|---|---|
| Toxicity | **22.0×** | 94 / 100 | 0.503 | 0.063 |
| Bioactivity | **20.6×** | 86 / 100 | 0.416 | 0.045 |

Of 41,127 HIV molecules, 1,443 are active (3.5%). Testing 100 at random would
surface about 3 or 4 hits; testing the model's top 100 surfaces **86**.

### The leak was real, and its size tracks scaffold redundancy

| Dataset | Molecules | Distinct scaffolds | Top-10 scaffolds hold | Random-split optimism |
|---|---|---|---|---|
| ESOL | 1,128 | 371 | 39% | 0.112 RMSE |
| Tox21 `NR-AR` | 7,265 | 2,777 | 26% | 0.036 AUC |
| HIV | 41,127 | 20,302 | 8% | 0.027 AUC |

ESOL's 1,128 molecules contain only 371 distinct scaffolds; one scaffold alone
covers 254 of them. The more an endpoint's chemistry is concentrated in a few
analog families, the more a random split flatters the model — exactly the
ordering above.

### Two findings worth naming

**Using all the data beat the harder split.** Bioactivity previously scored
ROC-AUC 0.708 on a random split of 8,000 subsampled rows. On all 41,127 rows under
a scaffold split it scores **0.826**, and F1 at the default cutoff went from 0.026
to 0.422. The subsample had been discarding most of the 1,443 actives. The honest
number on the full dataset is better than the flattering number on the subsample.

**The structural-alert baseline is worse than useless.** The nitro/epoxide/azide
alert score reaches ROC-AUC 0.480 on Tox21 `NR-AR` — below chance, and 0.6×
enrichment, meaning its top-ranked 1% contains *fewer* toxic compounds than a
random draw. Three hand-picked SMARTS patterns do not predict nuclear receptor
activity, and it is better to have measured that than to have assumed it.

## Evaluation: scaffold splits, not random splits

Molecular datasets contain **analog series** — families of near-identical
molecules differing by one substituent. A random train/test split drops close
cousins of every test molecule into training, so the model scores well by
recognising near-copies rather than by learning chemistry. It is the machine
learning equivalent of sitting an exam you already have the answer key to.

ChemVista groups molecules by [Bemis–Murcko scaffold](https://doi.org/10.1021/jm9602928)
and keeps each scaffold wholly on one side of every split, so test molecules are
genuinely unfamiliar shapes. Every endpoint is evaluated **both ways**, and the
gap between them is reported as `random_split_optimism` — the amount the easier
split flatters the model.

See [`splits.py`](src/chemvista/splits.py). The no-leak invariant is enforced by
tests in [`test_splits.py`](tests/test_splits.py).

## Metrics: built for rare events

Only 3.5% of the HIV molecules are active. A model that answers "inactive" to
everything scores **96.5% accuracy** and is worth nothing. Accuracy on this data
mostly measures prevalence, which we already know.

So the headline metrics here are the ones a chemist would actually ask for:

- **Enrichment factor** — if the model ranks the library and I test the top 1%,
  how many more hits do I get than picking at random? `EF = 10` means the
  screening budget goes ten times further.
- **Precision@k** and **hits in top k** — the raw count that survives a
  conversation with someone holding the budget.
- **Average precision** — ranking quality across the whole list.
- **Calibration error** — when the model says 30%, does it happen 30% of the time?
- **F1 at a tuned threshold**, alongside F1 at 0.5. At 3.5% prevalence a model can
  rank superbly and never cross 0.5, scoring F1 ≈ 0 while being genuinely useful.

Accuracy is still reported, last, as a footnote. See [`metrics.py`](src/chemvista/metrics.py).

## Applicability domain

A predictor that answers every query with equal confidence is dangerous: trained
on 1,128 small organics, it will still emit a crisp number for a peptide it has
no business judging.

Each model carries a Tanimoto nearest-neighbour check against its own training
set, and reports `in_domain` / `borderline` / `out_of_domain`. The cutoffs are
calibrated from the training set's own nearest-neighbour distribution rather than
picked by hand — a query is out of domain when it sits further from the training
data than 99% of training molecules sit from each other. See [`domain.py`](src/chemvista/domain.py).

## The visual interface

```powershell
.venv\Scripts\streamlit run src\chemvista\app.py
```

Three panels:

**Single molecule.** The structure drawn, the three predictions as stat tiles, and
each one's applicability-domain verdict. Below that, **which fragments drove the
prediction** — atoms shaded red where they raise it and blue where they lower it,
scored by switching off each atom's fingerprint bits and re-predicting. On aspirin
under the solubility model, the aromatic carbons come out blue and the carboxyl
oxygens red, which is the chemistry you would expect. Then a **chemical-space map**:
the training set projected with UMAP, your molecule placed among its nearest
neighbours, and a table of what those neighbours actually measured in a lab. That
table is often more convincing than the prediction.

**Batch screening.** Upload a CSV with a `smiles` column or paste a list, rank by
any endpoint in either direction, and download the ranked result. Molecules
outside the model's domain are counted in a warning above the table rather than
quietly scored.

**Model report.** The scaffold-vs-random comparison and the screening metrics,
read from `reports/metrics.json`.

Attribution is a local sensitivity measure, not an exact decomposition: Morgan
bits are shared between atoms, so the per-atom scores do not sum to the
prediction. Read it as a pointer for a chemist's eye.

## Install

Requires Python ≥ 3.10.

```powershell
python -m venv .venv
.venv\Scripts\pip install -e ".[dev,viz]"
```

Omit `viz` for the library and CLI alone, without the Streamlit interface.

## Use

Train all three models. Benchmark CSVs download automatically on first run into
`data/raw/`; featurization is cached in `data/cache/`, so reruns are fast.

```powershell
.venv\Scripts\chemvista-train
```

Useful flags:

| Flag | Effect |
|---|---|
| `--scaffold-only` | Skip the random-split comparison (roughly halves runtime) |
| `--hiv-max-rows 4000` | Subsample HIV for a quick smoke test |
| `--cv 10` | Change fold count |
| `--tox21-task SR-MMP` | Train a different Tox21 assay |
| `--no-cache` | Bypass the feature cache |

Predict:

```powershell
.venv\Scripts\chemvista-predict --smiles "CC(=O)Oc1ccccc1C(=O)O" "Cn1c(=O)c2c(ncn2C)n(C)c1=O"
```

Each row returns the three predictions, a domain flag per endpoint, the
rule-based baselines, and Lipinski/QED drug-likeness.

Build the chemical-space maps the app uses (once, after training):

```powershell
.venv\Scripts\python -m chemvista.embedding
```

Pass `--pca` to skip UMAP, or `--max-points 3000` for a faster build. Maps are
subsampled by default: 41k points render as an undifferentiated blob and the
structure is already visible at a few thousand.

## Tests

```powershell
.venv\Scripts\python -m pytest
```

43 tests. The ones that matter most assert that no Bemis–Murcko scaffold appears
on both sides of any split, and that a model which answers "inactive" to
everything is visibly useless by the reported metrics.

## Layout

```
src/chemvista/
  data_io.py    Download and load the three benchmarks
  features.py   Morgan fingerprints + 9 physicochemical descriptors
  cache.py      On-disk feature cache, keyed by content hash
  splits.py     Bemis-Murcko scaffold grouping and splitters
  metrics.py    Enrichment, precision@k, calibration, tuned F1
  eval.py       Cross-validation under both split schemes
  domain.py     Applicability domain (nearest-neighbour Tanimoto)
  models.py     RandomForest estimators + the saved model bundle
  baselines.py  Lipinski, Veber, QED, structural alerts, ESOL proxy
  train.py      Orchestration; writes reports/metrics.json
  predict.py    Batch prediction API
  report.py     Human-readable rendering of metrics.json
  attribution.py  Per-atom contribution by fingerprint-bit ablation
  rendering.py    Molecule SVGs, plain and attribution-shaded
  embedding.py    UMAP chemical-space maps + neighbour lookup
  app.py          Streamlit interface
  cli.py        chemvista-train / chemvista-predict / chemvista-report
```

Results are written to `reports/metrics.json` (tracked) as well as
`artifacts/metrics.json` (gitignored), so score changes show up in diffs.

## What the baselines are for

Every endpoint is scored against a rule-based baseline — an ESOL-style linear
descriptor estimate for solubility, structural alerts for toxicity, the
prevalence for bioactivity. A model that cannot beat a handful of rules from 1997
is not worth its dependencies, and stating the comparison keeps that question
open rather than assuming the answer.

## Known limitations

- **One Tox21 assay of twelve.** 11 more assays are labeled and unused; a
  multi-task model is the obvious next step.
- **Fingerprints only.** No graph neural network or ChemBERTa comparison yet.
- **HIV activity is a proxy.** It stands in for "bioactivity" generally, which it
  is not. Treat the endpoint name as shorthand.
- **Attribution is approximate.** Shared fingerprint bits mean per-atom scores do
  not sum to the prediction. Exact credit assignment would need Shapley values.
- **The map cannot show novelty by position.** A query is placed among its nearest
  neighbours, so it never lands outside the cloud however strange it is. The
  neighbour similarities carry that information instead.

## Licence and data

Code is unlicensed so far. The datasets are public MoleculeNet benchmarks
redistributed from the DeepChem S3 buckets; see
[moleculenet.org](https://moleculenet.org/) for their terms and citations.
