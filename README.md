# ProstateMM

Reproducibility materials for histology-based Gleason grading and prediction of recorded biochemical recurrence (BCR) after radical prostatectomy. This repository follows the December 20 manuscript. The TCGA evaluation partitions were used in previous model comparisons.

| Analysis | Fitting | Evaluation | Result |
|---|---:|---:|---|
| Four grade groups, histology | 316 | 79 | QWK 0.6788 |
| Histology with age and pathological T stage | 316 | 79 | QWK 0.7198 |
| Histology with age and pathological T and N stages | 316 | 79 | QWK 0.7206 |
| Three modalities, TCGA | 269 | 68 (8 events) | AUROC 0.9042 |
| Clinical and 20 genes, Stockholm | 269 TCGA | 93 (45 events) | AUROC 0.7440 |
| Clinical and 20 genes, Cambridge | 269 TCGA | 112 (19 events) | AUROC 0.7119 |

## Paper data

[Table 1](data/table1.csv) · [Table 2](data/table2.csv) · [Table 3](data/table3.csv) · [Table 4](data/table4.csv) · [Table A1](data/tableA1.csv) · [Table S1](data/tableS1.csv)

[Grade matrices](data/grade_counts.csv) · [ROC coordinates](data/figure5_roc.csv) · [Top 20 matrix](data/figure5_top20.json) · [Main figures](data/figures)

## Models

The three histology checkpoints are averaged for grading. The two clinical extensions combine the histology probabilities with a fitted clinical posterior, correcting for the class prior. The pN extension is the one used in Table 2.

| Table 3 | Input | Parameters | AUROC |
|---|---|---|---:|
| A | 20 AR/NE gene expression values | [A](models/bcr/A.json) | 0.6271 |
| B | Histology | [B](models/bcr/B.json) and [projection](models/bcr/B_transform.npz) | 0.8083 |
| C | Clinical | [C](models/bcr/C.json) | 0.8396 |
| D | Clinical and 20 AR/NE genes | [D](models/bcr/D.json) | 0.8604 |
| E | Histology and clinical | [E](models/bcr/E.json) | 0.8729 |
| F | Histology, clinical and two continuous AR/NE scores | [Three F checkpoints](models/bcr) | 0.9042 |

[Model D](models/bcr/D.json) is a single clinical and 20-gene logistic regression fitted in 269 TCGA patients. Table 4 and Figures 5A, B4 and B5 use the same frozen D weights. Patients with no recorded BCR status are excluded from binary metrics. Stockholm has one such record among its 94 profiles. There is no external histology evaluation in these two cohorts.

For F the raw mean probability is used in Figure B4. Table 3 applies the [development offset](models/bcr/F_offset.json), bounded to [0, 1]. Brier scores are 0.2245 before and 0.0977 after the adjustment. The order of the 68 scores is unchanged. Figure 5B shows a fixed review budget of 20. Its counts are not operating characteristics at 0.5.

## Access

The public files contain aggregate measurements, parameter estimates and figures without patient images. Individual records, tissue images and patient-linked inputs require controlled access. No credentials or decryption key are part of the public checkout. Raw slides and upstream pretrained encoders are not redistributed.

Study sources include [TCGA-PRAD](https://portal.gdc.cancer.gov/projects/TCGA-PRAD), [GSE70769](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE70769) and [GSE70768](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE70768). This release is for research use.

## Reproduce the reported analyses

Use Python 3.10 in a clean environment. Run these commands at the repository root. The public check uses the published matrices and ROC coordinates to recompute the QWK values, Table 2, the six AUROCs, average precision and the top-20 counts.

```sh
python -m pip install -r requirements.txt
python -B src/check_results.py
```

The [study data release](https://github.com/xiaojie2018/ProstateMM/releases/tag/paper-data-v2) contains three encrypted archives. The [manifest](data/manifest.json) lists the sizes and SHA-256 digests of the archives and their contents. Access to individual data requires separate authorisation from the investigators and compliance with the source data terms. Keep the key and all restored data outside this repository.

| Archive | Contents |
|---|---|
| paper-inputs | Patient splits, outcome masks, clinical variables, 20-gene inputs, regional histology descriptors, per-member reference predictions, selected case indices and the two external cohorts |
| paper-expression | TCGA log-transformed TPM and the 19,939-gene background for the two enrichment scores in 337 patients |
| paper-cases | Figures B1–B5 and S1 and three tables of case measurements. The pages of the histology PDF correspond to B1, B3 and B2 in that order. |

For authorised analysis, set `KEY` to the path of the separately held key file. The following commands use the GitHub CLI and GnuPG. Use a new download folder and a new restoration directory to avoid mixing releases.

```sh
gh release download paper-data-v2 -R xiaojie2018/ProstateMM -p '*.gpg' -D ../paper-parts
python -B src/restore.py ../paper-parts "$KEY" ../paper-inputs
python -B src/analysis.py ../paper-inputs --refit
python -B src/check_results.py --inputs ../paper-inputs --ci
```

The analysis refits the two grade extensions and the regression models for A–E using the stored model inputs. It uses the archived histology projection and spatial network predictions. The scoring check reconstructs both enrichment scores, all six ROC traces and the intervals reported in Tables 3 and 4 with 50,000 patient resamples stratified by recorded outcome. The external preprocessing in D computes gene ranks within each platform cohort, including the unlabelled Stockholm profile. External outcomes are excluded from fitting.

In `patients.json`, the 316 fitting patients precede the 79 evaluation patients. Grades 0–3 encode GG1, GG2, GG3 and GG4/5. A BCR value of −1 marks a missing label. For binary outcomes the linked input matrix uses 269 fitting and 68 evaluation records. Use the supplied row maps in `analysis.py` when comparing predictions across files.

### Regenerate Figure B5

[The plotting script](src/figure_b5.py) uses the complete Stockholm and Cambridge arrays to calculate model D probabilities before selecting the four illustrated patients. Run it on the version 2 study data. The optional plotting dependency is Matplotlib 3.10.3.

```sh
python -m pip install matplotlib==3.10.3
python -B src/figure_b5.py ../paper-inputs ../paper-figures
```

The output directory contains vector PDF, editable SVG and 600 dpi PNG files. The encrypted case archive includes the manuscript PDF panel and `cases/B5.csv`. The script checks the model digest, frozen scores, cohort-specific row indices, outcomes and ranks. A lower rank number indicates a higher predicted probability. Only labelled patients enter the ranking (93 in Stockholm and 112 in Cambridge). Event and follow-up months come from the original case records. The stage shown in the main column is the input used for Table 4. An asterisk identifies discordance with the GEO stage. The four illustrative cases do not provide a separate performance estimate.

### Spatial networks

[Spatial training and inference](src/spatial.py) starts with frozen DINOv2 features. For each slide the input is a numeric file `tiles/Sxxxx.npz` with a tile-by-768 feature matrix named `features` and a tile-by-2 location matrix named `coords`. The 441 slides contain 5,310,252 tiles. These arrays are required to run the spatial networks directly. The regional summaries in the study data release suffice for the tabular checks above.

The [encrypted tile release](https://github.com/xiaojie2018/ProstateMM/releases/tag/paper-tiles-v1) contains all 441 slide arrays in 33 parts. The [tile manifest](data/tiles.json) gives the size, digest and tile count for each restored file. Use the same key as the study data. To restore all inputs in one step, first download the three study archives as above, then run the following with at least 35 GB of free space. Choose a new destination if the study data are already restored.

```sh
gh release download paper-tiles-v1 -R xiaojie2018/ProstateMM -p '*.gpg' -D ../paper-parts
python -B src/restore.py ../paper-parts "$KEY" ../paper-inputs --tiles
```

For investigators with institutional archive access, [the slide index](data/histology_sources.json) identifies the 33 source archives by size and digest. Run `python -B src/import_slides.py ../authorised-archives ../paper-inputs` to read just the two numeric arrays per slide. The importer checks the archive and each member before converting the data to the aliases in the patient split. The original HDF5 filenames and embedded metadata remain in controlled storage.

```sh
python -B src/spatial.py grade ../paper-inputs
python -B src/spatial.py bcr ../paper-inputs
```

To train individual members use `--seed 2026`, `--seed 2027` or `--seed 2028` with `--fit` and a new output path. For example, `python -B src/spatial.py grade ../paper-inputs --seed 2026 --fit ../grade_2026.pt`. Training used GPU computation with bfloat16 autocasting. Software and hardware can affect numerical reproducibility. The replay checks member probabilities to an absolute tolerance of 0.0001 and checks the final histology classes or the set of 20 highest recurrence scores.
