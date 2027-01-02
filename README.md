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

### The Tox21 panel: all twelve assays

77,946 labels across 7,831 molecules, each assay scaffold-split and
cross-validated on its own. Mean scaffold ROC-AUC **0.819**.

| Assay | What it measures | n | Active | Scaffold | Random | EF @1% | of max |
|---|---|---|---|---|---|---|---|
| `SR-MMP` | Mitochondrial toxicity | 5,804 | 15.8% | **0.893** | 0.914 | 5.9× | 0.93 |
| `NR-AhR` | Aryl hydrocarbon receptor | 6,542 | 11.7% | **0.875** | 0.905 | 7.5× | 0.88 |
| `NR-AR-LBD` | Androgen receptor (LBD) | 6,751 | 3.5% | **0.854** | 0.878 | 25.1× | 0.88 |
| `SR-p53` | p53 damage response | 6,767 | 6.3% | **0.836** | 0.878 | 10.4× | 0.65 |
| `NR-PPAR-gamma` | PPAR-gamma | 6,443 | 2.9% | **0.834** | 0.849 | 16.8× | 0.48 |
| `SR-ATAD5` | DNA damage | 7,065 | 3.7% | **0.830** | 0.875 | 13.2× | 0.49 |
| `NR-Aromatase` | Aromatase | 5,815 | 5.2% | **0.826** | 0.857 | 13.7× | 0.71 |
| `NR-ER-LBD` | Oestrogen receptor (LBD) | 6,948 | 5.0% | **0.817** | 0.839 | 18.5× | 0.93 |
| `SR-ARE` | Oxidative stress | 5,825 | 16.2% | **0.795** | 0.842 | 5.2× | 0.85 |
| `SR-HSE` | Heat-shock response | 6,460 | 5.8% | **0.777** | 0.804 | 12.3× | 0.71 |
| `NR-AR` | Androgen receptor | 7,258 | 4.2% | **0.762** | 0.798 | 22.0× | 0.93 |
| `NR-ER` | Oestrogen receptor | 6,186 | 12.8% | **0.733** | 0.746 | 7.4× | 0.95 |

The leak is there in every one of them: the random split flatters ROC-AUC by
0.029 on average, worst 0.047 on `SR-ARE`.

**The assay this project had been reporting is the second-worst of the twelve.**
`NR-AR` scores 0.762 against a panel mean of 0.819, and `SR-MMP` reaches 0.893.
"Toxicity: 0.762" was not a summary of Tox21 — it was one of its harder assays,
quoted as though it stood for the rest.

**Raw enrichment ranks assays by their hit rate, not by model quality.** A top 1%
slice cannot hold more hits than it holds molecules, so `SR-ARE` at 16.2% active
can never exceed 6.2× while `NR-AR-LBD` at 3.5% can reach 28.6×. The `of max`
column divides by that ceiling, and it inverts several readings: `NR-ER` has the
**worst** ROC-AUC of the twelve and the **best** top-slice performance (0.95 of
what was achievable) — it finds the obvious actives and muddles everything after.
`NR-PPAR-gamma` is the mirror image: a respectable 0.834 AUC and a raw 16.8× that
is less than half its ceiling.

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

## The Tox21 panel: twelve assays, sparse labels

Tox21 is not one toxicity label. It is twelve separate assays — seven asking
whether a compound interferes with a hormone receptor, five asking whether it
trips a cellular damage pathway — and a compound can be clean in eleven of them.
Reporting a single "toxicity" number from `NR-AR` alone, as this project did at
first, throws away 90% of the labels and says something much narrower than it
sounds.

### Why the blanks are the whole problem

The label matrix is 7,831 molecules × 12 assays = 93,972 cells, of which **77,946
carry a result and 16,026 are blank**. A blank means the compound was never run in
that assay. It does not mean the compound came back clean.

Every sklearn multi-output estimator, RandomForest included, needs a complete
matrix. The two ways to get one both cost more than they buy:

| Approach | What it costs |
|---|---|
| Fill blanks with 0 | Fabricates 16,026 negative results and drags every assay toward "inactive" |
| Keep only complete rows | Discards 4,752 of 7,831 molecules — only 3,079 were run in all twelve |
| **Masked per-assay training** | **Uses all 77,946 real labels, invents none** |

So each assay gets its own model, trained only on the molecules that assay
actually measured. This is the correct handling of the data, and it is worth
being plain that the name oversells it: it is a panel of twelve single-task
models, not a multi-task network. A RandomForest has no shared hidden
representation to exploit, so there is no transfer between assays to be had here
— the gain is in using every label rather than a twelfth of them.

What genuinely is shared: one featurization (the library is featurized **once**
and the matrix sliced twelve ways — keying the feature cache on the exact SMILES
list means the naive loop would do ~72,000 RDKit passes instead of 7,831), one
scaffold-split protocol, one applicability-domain reference set, and the
cross-assay structure below.

### Each assay gets its own threshold

The assays' hit rates differ by almost six-fold, from `NR-PPAR-gamma` at 2.9% to
`SR-ARE` at 16.2%. A shared 0.5 cutoff would be wrong nearly everywhere, and
RandomForest probabilities are not calibrated to begin with. Each model therefore
carries the threshold that maximised F1 **on its scaffold-split out-of-fold
predictions** — never on the final fit, which would put the leak straight back
in. The flag count in the app is read against those twelve thresholds.

### The panel picks the right receptor, but that is a wiring check

Run the obvious reference compounds through it:

| Compound | Highest-scoring assays |
|---|---|
| Testosterone | `NR-AR-LBD` 99%, `NR-AR` 99% — the androgen receptor |
| Estradiol | `NR-ER-LBD` 99%, `NR-ER` 99% — the oestrogen receptor |
| Bisphenol A | `NR-ER` 95%, `NR-ER-LBD` 95%, and *not* the androgen assays |
| Ethanol | nothing flagged; highest is 12% |

Each steroid's top assays are the receptor it is the natural ligand for, and
bisphenol A — the textbook xeno-oestrogen — picks out oestrogen without picking
out androgen. A single `NR-AR` model could not make that distinction at all.

**This is not evidence of generalisation, and it would be easy to present it as
though it were.** Bisphenol A and caffeine are in the Tox21 training set outright.
Testosterone and estradiol are not present as written, but both have Tanimoto
1.000 to a training molecule — the SMILES above carry no stereochemistry, and
Morgan fingerprints collapse stereoisomers anyway. So the panel is being asked
about chemistry it has already seen. What this demonstrates is that the pipeline
wires the right molecule to the right assay; the scaffold-split table above is
where the generalisation claim lives.

### The assays agree in a way that makes chemical sense

Agreement is measured as the phi coefficient between each pair, **on the molecules
run in both assays only**. Scoring a pair over the union, with blanks read as
negatives, would mostly measure which assays happened to be run together.

| Pair | Phi | Molecules in both |
|---|---|---|
| `NR-AR` + `NR-AR-LBD` | 0.567 | 6,687 |
| `NR-ER` + `NR-ER-LBD` | 0.541 | 5,988 |
| `SR-ARE` + `SR-MMP` | 0.438 | 4,460 |
| `SR-HSE` + `SR-p53` | 0.379 | 5,719 |
| `NR-AR` + `SR-HSE` | −0.021 | 5,932 |

The two strongest pairs are **the same receptor measured two ways** — androgen and
oestrogen each appear as a whole-receptor assay and a ligand-binding-domain
assay. The panel agreeing with itself there is a sanity check that it passed.
Below those, the stress-response assays cluster together, which is what general
cytotoxicity looks like: several damage sensors tripping at once. Across the two
families agreement falls to roughly zero — hormone-receptor activity and
cellular damage are close to independent.

That pattern is the argument for reading the panel as a profile rather than as
twelve verdicts, and it is structure in the data that the single-assay model had
no way to show.

## The visual interface

```powershell
.venv\Scripts\streamlit run src\chemvista\app.py
```

Four panels:

**Single molecule.** The structure drawn, three stat tiles, and each one's
applicability-domain verdict. The middle tile is the whole Tox21 panel —
"5 of 12 flagged, highest: Androgen receptor (LBD) 99%" — rather than the single
`NR-AR` probability that used to sit there. `NR-AR` is the second-weakest of the
twelve assays, so as a headline it was the least representative number on the
page. Below that, **which fragments drove the
prediction** — atoms shaded red where they raise it and blue where they lower it,
scored by switching off each atom's fingerprint bits and re-predicting. On aspirin
under the solubility model, the aromatic carbons come out blue and the carboxyl
oxygens red, which is the chemistry you would expect. Then a **chemical-space map**:
the training set projected with UMAP, your molecule placed among its nearest
neighbours, and a table of what those neighbours actually measured in a lab. That
table is often more convincing than the prediction.

**Toxicity panel.** The twelve-assay profile for one molecule: every assay's
probability as a bar, with a tick marking that assay's own flag threshold, so
"flagged" is something you can see rather than something the app asserts. Colour
carries the receptor family, not the magnitude — the bar length already does
that. Underneath, the full table with a plain-language gloss of what each assay
measures, and the cross-assay agreement heatmap.

**Batch screening.** Upload a CSV with a `smiles` column or paste a list, rank by
any endpoint in either direction, and download the ranked result. Molecules
outside the model's domain are counted in a warning above the table rather than
quietly scored.

**Model report.** The scaffold-vs-random comparison and the screening metrics,
read from `reports/metrics.json`, plus a dumbbell chart of all twelve assays
under both splits — the gap between the two dots is that assay's leak.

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
| `--panel` | Also train all 12 Tox21 assays as a panel |
| `--panel-only` | Train just the panel, merging into the metrics on disk |
| `--panel-assays NR-AR SR-MMP` | Restrict the panel to named assays |
| `--no-cache` | Bypass the feature cache |

`--panel-only` exists because the panel is the part most likely to be revisited,
and re-running it should not mean re-running the 41k-molecule HIV evaluation that
has not changed:

```powershell
.venv\Scripts\chemvista-train --panel-only
```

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

100 tests. The ones that matter most assert that no Bemis–Murcko scaffold appears
on both sides of any split, that a model which answers "inactive" to everything is
visibly useless by the reported metrics, that Tox21's blank labels are never
filled in, and that slicing one shared feature matrix gives the same numbers as
featurizing each assay's subset separately.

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
  panel.py      The 12-assay Tox21 panel, assay metadata, cross-assay phi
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

- **The panel is twelve models, not one shared representation.** Masked per-assay
  training is the honest way to handle Tox21's sparse labels with a
  RandomForest, but it gains nothing from assay correlation. A multi-task neural
  network could share a hidden representation across the twelve heads and use
  that structure; this cannot.
- **One applicability domain for all twelve assays.** The reference set is the
  whole Tox21 library, not each assay's own subset, which is marginally generous
  for the sparsest assays.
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
