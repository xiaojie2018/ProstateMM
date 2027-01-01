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

The [grading parameters](models/grade) include three histology checkpoints and two clinical extensions. For each extension, multiply each member’s grade probabilities by the clinical posterior, divide by the training class prior, and normalise across grades. Average the three resulting distributions last. The last row corresponds to the class results in Table 2. [Grade confusion matrices](data/grade_counts.csv)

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

## Reproduction guide

Use a fresh Python 3.10 environment on a 64-bit machine. All commands below run at the repository root. Each output directory must be new and outside the checkout. Set your shell's Python executable to the virtual environment and leave assertions enabled.

```sh
git clone https://github.com/xiaojie2018/ProstateMM.git
cd ProstateMM
python3.10 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -B -m unittest discover -s tests -v
python -B reproduce.py public --out ../paper-public
```

| Available inputs | What the command establishes | Boundaries |
|---|---|---|
| Public clone only | Release digests, synthetic forward passes through the six networks, all three grading QWKs, class metrics, six TCGA ROC areas and APs, top-20 counts, Brier and BSS arithmetic from squared-error sums, development offset, figures 1–5 | No private patients. The error sums check arithmetic, not individual scores. Rank-block intervals are independent sensitivity estimates. |
| Public GEO and clinical workbook | Apply the released D model to both external cohorts and regenerate Table 4 with 50,000 stratified draws | Source downloads and local storage required. No TCGA patient records needed. |
| Three controlled base archives | Refit tabular predictors and projections, reconstruct continuous molecular scores, compare saved spatial predictions and re-estimate all reported confidence limits | Spatial member outputs are cached in this tier. |
| Base plus 33 controlled tile archives | Rerun frozen spatial models on all evaluation slides or retrain on the fit patients | Requires authorised inputs and adequate disk/GPU resources. |
| Additional linked source files | Rebuild from TCGA XML, STAR, slides and approved field coordinates | Exact original selection, case views and identifiers remain controlled. |

### Public external evaluation

```sh
python -B reproduce.py external --inputs ../geo-cache --download --out ../paper-external
```

This command retrieves the four files in the [source register](data/geo_sources.json) and verifies their SHA-256 digests. Without `--download`, supply the local files in the listed paths below the cache directory. The two NPZ files in your output contain individual-level research data. Keep them private. Use `--weights ../refit` to check an independently refitted D. A revised upstream file requires review before use.

### Controlled execution

Read the [data and access instructions](docs/INPUTS.md) before running these commands. An authorised researcher receives archive manifests and key material separately. No private GitHub access is needed to run the public checks.

```sh
python -B reproduce.py verify-archives --inputs ../parts --manifests ../manifests --key ../private.key
python -B reproduce.py restore --inputs ../parts --manifests ../manifests --key ../private.key --out ../base
python -B reproduce.py controlled --inputs ../base --out ../paper-checked
python -B reproduce.py refit --inputs ../base --out ../refit
```

Use the following full restoration in place of the base restoration if tile archives are available. Allow at least 35 GB for encrypted and decoded archives together, plus storage for outputs. The verification command accepts the same `--tiles` switch.

```sh
python -B reproduce.py restore --inputs ../parts --manifests ../manifests --key ../private.key --tiles --out ../full
python -B reproduce.py blocks --inputs ../full
python -B reproduce.py infer --inputs ../full --device cuda --verify --out ../paper-inference
python -B reproduce.py train --task all --inputs ../full --device cuda --out ../new-weights
python -B reproduce.py infer --inputs ../full --device cuda --weights ../new-weights --spatial-weights ../new-weights --out ../new-evaluation
```

The first inference uses published weights. The second uses your fitted projections, regressions and spatial networks. The published offset stays fixed in both. Omit `--verify` for fresh data without archived predictions. CPU is the default. For a single run use `train --task grade --seed 2026` or `train --task bcr --seed 2026` with input, output and device arguments. A full spatial set requires all three seeds per task. GPU bfloat16, library versions, summation order, sampling order and device kernels can change a fresh fit. No retraining command overwrites the released weights.

[Data dictionary and preparation](docs/INPUTS.md) · [Implementation details and interpretation](docs/METHODS.md) · [Table and figure commands](docs/OUTPUTS.md) · [Release checksums](SHA256SUMS)

The public release contains aggregate study results and model parameters. Individual records, original slide and specimen links, extracted patient features, private figures, identifiers, manifests and decryption keys are held separately. This research code is intended for retrospective reproduction.
