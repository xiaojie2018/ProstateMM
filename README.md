# ProstateMM

This repository contains the aggregate results, analysis code and fitted models for a study of Gleason grade groups and recorded biochemical recurrence (BCR) after radical prostatectomy. The TCGA validation partitions were used in prior model comparisons.

## Study results

[Table 1 · Patient splits](data/table1.csv) · [Table 2 · Grade accuracy by class](data/table2.csv) · [Table 3 · TCGA recurrence](data/table3.csv) · [Table 4 · External cohorts](data/table4.csv) · [Table A1 · Model settings](data/tableA1.csv) · [Table S1 · Gene signatures](data/tableS1.csv)

[Figure 1 · Study design](data/figures/fig-framework.pdf) · [Figures 2 and 3 · Network architecture](data/figures/fig-network.pdf) · [Figure 4 · Grading](data/figures/fig-grading.pdf) · [Figure 5 · ROC and confusion matrix](data/figures/fig-recurrence.pdf)

### Gleason grading

The four classes are GG1, GG2, GG3 and the combined GG4/5 group. The models used 316 patients for training and 79 for evaluation. QWK denotes quadratic weighted kappa.

| Input | QWK | Correct assignments |
|---|---:|---:|
| Histology | 0.6788 | 45/79 |
| Histology, age and pT | 0.7198 | 48/79 |
| Histology, age, pT and pN | 0.7206 | 48/79 |

The [grading parameters](models/grade) include three histology checkpoints and two clinical extensions. The histology predictions are averaged before the extensions combine them with a clinical posterior, accounting for the class prior. The last row corresponds to the class results in Table 2. [Grade confusion matrices](data/grade_counts.csv)

### Recorded recurrence in TCGA

The endpoint was the YES or NO entry in the primary clinical record. The training partition comprised 269 patients, including 33 recorded events. The 68 validation patients included 8 with and 60 without a recorded event.

| Table 3 | Model input | Fitted parameters | AUROC | Brier |
|---|---|---|---:|---:|
| A | Expression of the 20 AR and NE genes | [A](models/bcr/A.json) | 0.6271 | 0.1012 |
| B | Histology | [B](models/bcr/B.json) and [projection](models/bcr/B_transform.npz) | 0.8083 | 0.0965 |
| C | Clinical | [C](models/bcr/C.json) | 0.8396 | 0.0944 |
| D | Clinical and 20 AR and NE genes | [D](models/bcr/D.json) | 0.8604 | 0.0917 |
| E | Histology and clinical | [E](models/bcr/E.json) | 0.8729 | 0.0899 |
| F | Histology, clinical and two continuous AR and NE scores | [2026](models/bcr/F_2026.pt), [2027](models/bcr/F_2027.pt), [2028](models/bcr/F_2028.pt) | 0.9042 | 0.0977 |

For model F, Figure B4 uses the mean of the three unadjusted predictions. Table 3 applies a [development offset](models/bcr/F_offset.json) and clips the resulting probabilities to [0, 1]. This changes the Brier score from 0.2245 to 0.0977 while preserving the order of all 68 predictions.

[Figure 5A](data/figure5_roc.csv) contains the six ROC curves. [Figure 5B](data/figure5_top20.json) describes a review of the 20 highest scores for model F. Seven patients in that group had a recorded event and 13 did not. Of the other 48 patients, one had a recorded event. The operating rule was based on rank.

### External evaluation of model D

A single logistic regression fitted in TCGA uses clinical variables and the expression values of 10 AR genes and 10 NE genes. Table 4 and the model D results in Figures 5A, B4 and B5 use the same frozen weights. The two external cohorts only evaluate this clinical and gene expression model.

| Cohort | Events / evaluated | AP | AUROC (95% CI) | Brier |
|---|---:|---:|---:|---:|
| Stockholm · GSE70769 | 45/93 | 0.7825 | 0.7440 (0.6380–0.8412) | 0.3843 |
| Cambridge · GSE70768 | 19/112 | 0.4651 | 0.7119 (0.5671–0.8421) | 0.1392 |

Gene ranks are calculated within each platform cohort. One Stockholm profile has an unknown BCR status and contributes to the expression ranks only. The metrics and patient ranks in Figure B5 use the patients with known outcomes. The model was fitted without external outcomes.

## Verify the public results

Use a clean Python 3.10 environment and run the following commands from the repository root.

```sh
python -m pip install -r requirements.txt
python -B src/check_results.py
```

The [verification script](src/check_results.py) checks QWK, the class results in Table 2, the six TCGA AUROC and average precision estimates, and the counts in Figure 5B using the published matrices and ROC coordinates.

## Reproduce analyses with authorised inputs

The public repository provides the code, fitted parameters, figures and aggregate tables. Patient-level records, tissue images, feature arrays, individual predictions, archive manifests and decryption keys are held separately under controlled access. Recomputing patient-level results, fitting models and regenerating case illustrations requires the corresponding authorised inputs. Keep the data and key outside the checkout.

Study sources include [TCGA-PRAD](https://portal.gdc.cancer.gov/projects/TCGA-PRAD), [GSE70769](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE70769) and [GSE70768](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE70768).

### Tabular models, predictions and intervals

If the three encrypted study archives are supplied, place their authorised manifest at `data/manifest.json` locally. Use GnuPG 2.2 or later and set `KEY` to the path of the separately held key. The restoration command checks the archive and member digests. Choose a new destination. If the inputs are already restored, start with the analysis command.

```sh
python -B src/restore.py ../paper-parts "$KEY" ../paper-inputs
python -B src/analysis.py ../paper-inputs --refit
python -B src/check_results.py --inputs ../paper-inputs --ci
```

[Analysis and inference](src/analysis.py) refits the two grading extensions and the tabular models A–E using stored inputs, including the histology projection. [Regression fitting](src/regression.py) implements the clinical and molecular models. The controlled checks reconstruct the AR and NE scores, ROC curves and intervals in Tables 3 and 4 with 50,000 patient resamples stratified by event status.

The [Figure B5 script](src/figure_b5.py) requires the authorised case table and both external cohort arrays. It verifies the four probabilities and ranks using model D before exporting a vector PDF, editable SVG and 600 dpi PNG.

```sh
python -m pip install matplotlib==3.10.3
python -B src/figure_b5.py ../paper-inputs ../paper-figures
```

### Spatial models

[Spatial training and inference](src/spatial.py) use frozen DINOv2 features and tile coordinates for 441 slides. To restore all inputs together, also place the authorised tile manifest at `data/tiles.json` and provide the 33 tile archives alongside the three study archives. Allow at least 35 GB of free space. Run the first command below instead of the smaller restoration above.

```sh
python -B src/restore.py ../paper-parts "$KEY" ../paper-inputs --tiles
python -B src/spatial.py grade ../paper-inputs
python -B src/spatial.py bcr ../paper-inputs
```

For a training run add `--seed 2026`, `--seed 2027` or `--seed 2028` with `--fit` and a new output path. The original training used GPU bfloat16 autocasting. Hardware and software differences can affect numerical replay.

Investigators with authorised institutional HDF5 archives can use the [slide importer](src/import_slides.py) with the controlled index at `data/histology_sources.json` to prepare tile arrays. Run `python -B src/import_slides.py ../authorised-archives ../paper-inputs` after restoring the study data without tiles. The importer checks the archive and each member before extracting the numeric arrays.
