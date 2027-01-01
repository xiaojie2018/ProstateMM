# Data access, selection and joins

## Access tiers

The public clone is self-contained for aggregate checks and synthetic model tests. External evaluation downloads research source files from GEO and the Ross-Adams supplementary workbook. Follow each provider's conditions. Patient-level TCGA study packages and case images are excluded from Git, CI, and releases.

For a reproduction request, contact the corresponding author through the contact address on the paper. State the institution, intended use, exact paper version, needed tier (base, tiles, raw linkage, or case views) and applicable approvals. The custodian must check source terms, institutional permissions and data handling arrangements. Approval and release of original identifiers are not automatic. Do not post identifiers, paths, keys or data in an issue. Use a private transfer channel and a separate channel for keys. A request to a source repository may still be necessary.

An authorised base package has three encrypted archives, a local `manifest.json` and a separately supplied key. Full spatial replay adds 33 encrypted archives and `tiles.json`. Use GnuPG 2.2 or newer. The launcher accepts the manifests directory outside the checkout. Every archive and member is checked for type, path, size and digest. With tight disk space use `verify-archives` to validate a stream without retaining decoded files. Restoration needs a new directory. The legacy HDF5 importer is an alternative for separately approved institutional archives. Its local source manifest is also private.

## Selection and ordering

* The historical [TCGA-PRAD](https://portal.gdc.cancer.gov/projects/TCGA-PRAD) registry had 499 records. The 104 lacking an eligible retained slide feature bag were outside this analysis. The 395 selected patients have 441 slides and 5,310,252 retained tiles. Original QC decisions and specimen linkage are required to reconstruct the same sample. A new GDC query alone cannot identify that exact selection.
* The primary clinical XML field biochemical_recurrence contributes YES or NO to BCR. The 58 with neither are retained for grading. For the same patient all slides stay together. Grade fit/evaluation comprises 316/79 people, 341/100 slides and 3,900,283/1,409,969 tiles. BCR comprises 269/68 patients in the respective partitions. The evaluation includes 8 YES and 60 NO. NO describes the primary record only.
* A locked split takes precedence. Without one, the historical integer programme in [tcga.py](../src/tcga.py) targets 20% evaluation, constraining grade, raw outcome, outcome quality, stage, age and follow-up bands, PSA missingness and joint grade/outcome strata. It uses the original patient keys and seed 20261110. Replacing those keys, changing clinical fields or changing solver behaviour can change membership. [The aggregate checksum](../data/cohort.json) covers sample totals, slide totals and marginal label counts only. It cannot certify identities or exact membership. Authorised comparisons should additionally check signed-off archive manifests and patient ordering.
* Input order within each split must match the authorised order. Training patients precede evaluation patients. Sort neither slide rows nor scores independently. The local manifest links the approved patient key to clinical and biospecimen XML, the chosen tumour RNA sample, and an ordered list of slides. The prepared directory uses opaque slide keys. Preserve the private manifest to recover the linkage.

## Base dictionary

| Local artefact | Join and units |
|---|---|
| patients.json | Ordered 395 records. age in years, gg zero-based GG1, GG2, GG3, GG4/5, pT, pN, bcr in −1/0/1, arne continuous pair, split and ordered slides. Missing BCR has no outcome loss. |
| clinical.npz | C is 337 × 21. Y is the binary outcome. patient indexes the 395 rows. train_times is 269 × 3 with duration in days, usable flag and event indicator. |
| background.json, expression.npz | Sorted gene symbols and log2_tpm for the 337 BCR rows, 19,939 columns. |
| rna20.npz, reference.npz | x is 337 × 20 in Table S1 order. sorted_train contains the sorted 269 fitting values per gene. psa is the sorted eligible training reference. |
| histology_blocks.npz | patient indexes the 395 rows for each slide. count and mass are 441 × 16. dino is 441 × 16 × 2 × 768. Slide rows need not follow the patient list. |
| tiles/*.npz, tile_seeds.npz | Each slide stores features with 768 columns and two level-0 pixel coordinates per tile. The private seeds array indexes three initialisations, 54 epochs and 316 fit patients. |
| grading_eval.npz | Three member outputs in 79-patient order and three final four-class distributions. |
| bcr_eval.npz | Three member rows use clinical evaluation order. Apply permutation to that order for stored A–F and y. Apply d_order to that result for D's historical bootstrap. F is raw here. |
| Cambridge.npz, Stockholm.npz | Site expression, clinical design codes, label and probability. Missing label is −1. |
| illustrations.json, cases/ | Approved case indices, three case CSVs and four display PDFs. B5 indexes complete site arrays. No case records are published here. |

## Raw TCGA route

Create a private JSON list in the custodian's approved order. The following fictitious row describes the schema. Use absolute local paths. Omit split for every record to solve the allocation, or supply it for every record. The optional coords file is an ordered NumPy array of already accepted level-0 (x, y) top-left corners. Omit it to segment again.

```json
[{"patient_id":"DEMO","split":"fit","clinical_xml":"/study/main.xml","cqcf_xml":["/study/cqcf.xml"],"rna":"/study/tumour.tsv","slides":[{"svs":"/study/a.svs","mpp_x":0.25,"mpp_y":0.25,"coords":"/study/coords.npy"}]}]
```

```sh
python -m pip install -r requirements-wsi.txt
git clone https://github.com/mahmoodlab/CLAM.git ../clam
git -C ../clam checkout 53e2409d4a8189c682c173382964a85f114f923c
export PYTHONPATH="$PWD/../clam:$PYTHONPATH"
python -B reproduce.py prepare --inputs ../approved.json --out ../prepared
python -B reproduce.py encode --inputs ../prepared --device cuda
python -B reproduce.py infer --inputs ../prepared --device cuda --out ../fresh
```

CLAM is needed only for new segmentation. For existing authenticated tiles use `blocks` instead of `encode`. Installation also needs OpenSlide native support and any platform-specific CLAM prerequisites. The optional WSI requirements describe a replay environment. The original slides, accepted positions, clinical source records, medical decisions and full platform stack cannot be recovered from network weights.

The adapter checks the patient barcode on each XML and the Gleason sum. Eligible patterns are 3–5. It takes grade, age and pathological T/N from the primary form. The historical CQCF preoperative PSA must be positive with a dated measurement strictly preceding a recognised radical procurement. Same-day and unknown dates are ineligible. The residual tumour field distinguishes R1/R2, R0 and unknown. Only a unique positive BCR date within follow-up contributes event time. An eligible NO without discordant event evidence contributes the last positive contact day. Other times are masked without rewriting the binary outcome.

The RNA field can be a single STAR gene-quantification path or several byte-identical copies. Resolve nonidentical specimens under the source protocol before processing. The loader validates ENSG rows, sums unstranded TPM for duplicated gene names before log2(1 + TPM), retains coding genes and the two signatures, and maps PPAP2A to PLPP1 via Table S1. Use the historical GENCODE v36 annotation. The 20-gene design and the two enrichment scores share this background. The Python implementation uses within-sample average ranks converted to integers, stable decreasing order and exponent 0.25. The optional [R script](../src/ssgsea.R) accepts a genes-by-patients tab-delimited matrix in the same order with a first column of symbols and a header, under R 4.3.3 and GSVA 1.50.0. It exports unnormalised ssGSEA. Do not pass zero-based high/low quadrants as model inputs.

## Public external route

The [pinned source register](../data/geo_sources.json) includes GSE70768 and GSE70769 matrices, GPL10558 probe annotations from the MINiML archive, and the [cohort supplement](https://pmc.ncbi.nlm.nih.gov/articles/PMC4588396/). Keep robotic radical prostatectomy tumour profiles. Match each donor once to the TUMOUR/RP supplement, verify grade, margins and BCR, and use supplementary age and stage. In the active worksheet the one-based fields include key 1, specimen 4–5, age 13, stage 21, patterns 23–24, margin 27 and BCR 41. Missing age uses the fitted mean. PSA is unavailable for this transfer and its two columns are zero. Probe values collapse by symbol using the median.

Cambridge retained 112 of 199 profiles after excluding 74 benign and 13 resistant samples. Stockholm has 94 eligible profiles, including one with an unknown outcome. Keep all 94 for expression ranks and only 93 for metrics. The 19 Cambridge events and 45 Stockholm events enter evaluation only. External scores depend on the site expression distribution. Study design enriched the Stockholm cohort for recurrence.
