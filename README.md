# ProstateMM

Reproducibility materials for histology-based Gleason grading and prediction of recorded biochemical recurrence (BCR) after radical prostatectomy. This repository follows the December 19 manuscript. The TCGA evaluation partitions were used in previous model comparisons.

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

D is the single TCGA-fitted logistic model used for both external cohorts in Table 4 and for D in Figure 5A and Figure B4. Patients with no recorded BCR status are excluded from binary metrics. Stockholm has one such record among its 94 profiles. There is no external histology evaluation in these two cohorts.

For F the raw mean probability is used in Figure B4. Table 3 applies the [development offset](models/bcr/F_offset.json), bounded to [0, 1]. Brier scores are 0.2245 before and 0.0977 after the adjustment. The order of the 68 scores is unchanged. Figure 5B shows a fixed review budget of 20. Its counts are not operating characteristics at 0.5.

## Access

The public files contain aggregate measurements, parameter estimates and figures without patient images. Individual records, tissue images and patient-linked inputs require controlled access. No credentials or decryption key are part of the public checkout. Raw slides and upstream pretrained encoders are not redistributed.

Study sources include [TCGA-PRAD](https://portal.gdc.cancer.gov/projects/TCGA-PRAD), [GSE70769](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE70769) and [GSE70768](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE70768). This release is for research use.
