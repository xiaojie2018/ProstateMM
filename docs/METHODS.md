# What the released models actually compute

This file records implementation details needed to interpret the study. Statements below refer to the released code and results. They do not change the manuscript or imply independent prospective validation.

## Grading

DINOv2 ViT-B/14 is a frozen encoder. The grade network projects 768 features per tile to 128, pools tiles within a slide's 4 × 4 grid by learned attention, adds cell positions, and encodes slide tokens with one four-head transformer block. Attention then pools slides per patient. The training objective is weighted four-class cross entropy. The 8,192-tile cap applies during training. Evaluation uses all retained tiles. The grade target, clinical fields, RNA and BCR are excluded from the histology forward pass. The historical mini-batch constructor balances BCR statuses including missing during grading training.

For the clinical extensions, standardise age on the 316 fit patients. Use one-hot pT with an unknown category and optionally pN with its own unknown category. Fit separate multinomial logistic regressions with C = 1, L-BFGS, tolerance 1e−9 and at most 2,000 iterations. If g is one member's four probabilities, c is the clinical posterior and π the training class distribution, compute r = (g × c / π) / sum(g × c / π) per member. Average r across three members. Combining an already averaged g can change grade assignments. The pT configuration yields QWK 0.7198 and the pT plus pN configuration 0.7206. Both assign 48/79 correctly. The latter supplies Table 2 and Figure 4B. These are postoperative comparisons.

## Clinical, molecular and tissue designs for recurrence

* A uses the 20 log-expression features, standardised on 269 and clipped to ±4. B uses eight projected histology features. C uses 21 clinical columns. D fits a single structured logistic regression using 21 clinical columns and 20 gene values. E inserts eight histology features between the first 17 and last four clinical columns. F uses a separate spatial network and the 15-column clinical and two-score molecular branches. A, C and D do not require a WSI at prediction time.
* The first 15 columns encode standardised age, four recorded grades, pT (T2a, T2b, T2c, T3a, T3b, T4, unknown) and pN (N0, N1, unknown). C, D and E add PSA rank, PSA availability, zero-based group divided by three, a pT3-or-higher flag, and positive and missing margin flags. Eligible PSA counts are 126 in training and 38 in evaluation. The rank is (number below + number at or below) / number eligible in training − 1, zero for missing. Tile coordinates belong to the spatial input.
* B and E use the fixed numeric [regional probe](../models/bcr/tissue_probe.npz). It contains only a scaler and four-way linear softmax parameters. The tissue weight is one minus class-zero probability. Compute the mean embedding, weighted mean and unweighted count and weight sum per cell. Use count-weighted and tissue-weighted means across slides plus the weighted dispersion of regional means. On the BCR training patients, standardise each block, fit four principal components per block, standardise the eight outputs and clip to ±4. The probe and DINOv2 are upstream frozen models. The release trains the paper predictors from these features.
* D transforms each gene by a normal quantile. Fitting uses (average rank − 0.5)/269. Internal scoring uses the midpoint of the left and right training empirical cumulative counts divided by 269, clipped to [0.5/269, 1 − 0.5/269]. External arrays use within-site average ranks before filtering outcomes. RNA coefficients incorporate training variability shrinkage. Clinical coefficient penalties encourage ordered grade and stage effects. See [fit_D](../src/regression.py) for the full constrained objective. Earlier site comparisons informed model design. External BCR labels were excluded from coefficient fitting. These evaluations are exploratory.
* A–E use SciPy L-BFGS-B. Binary loss is fitted on all 269. A piecewise exponential auxiliary objective with relative weight 0.35 uses the 228 with usable diagnosis-relative timing, including 25 events. Its cut points are 1 and 3 years. Timing therefore affects the fit. Reported scores predict recorded BCR, without a fixed time horizon. F uses PyTorch weighted binary cross entropy and within-batch softplus ranking with weight 0.1. These comparisons vary the input encoding, aggregation and objective together. They cannot isolate the causal contribution of one modality.
* F consumes two continuous within-patient ssGSEA scores standardised on the fit patients. It uses the same spatial architecture as grading with its own learned parameters. Concatenate 128 histology, 32 clinical and 16 molecular features, then use the 64-unit hidden layer and binary head. Its training cap is 4,096 tiles. Spatial training uses AdamW, learning rate 0.0001, weight decay 0.001, gradient norm cap 1, dropout 0.25 and seeds 2026–2028. Grading trains 54 epochs and F trains 12.

## F probability scales and the development correction

[The development summary](../data/development_summary.json) records the source digest, fit and calibration sizes, observed events and mean probability. The three 179-patient models predict a separate 90-person subset within the 269 fit patients. The offset is 11/90 − 0.4929748486518488 = −0.3707526264296266. This is the least-squares intercept with slope one before clipping. The published correction transfers that constant to the three-member mean from the full 269-patient fit. Neither the offset nor its fitted mean is estimated on the 68.

| Quantity | Raw three-member mean, Figure B4 | After clipping the shifted probability to [0,1], Table 3 |
|---|---:|---:|
| Brier | 0.2245 | 0.0977 |
| Brier skill score | −1.1631 | 0.0584 |
| AUROC | 0.9042 | 0.9042 |
| AP | 0.6835 | 0.6835 |

The order of all 68 is preserved in this application. Clipping can create ties in other samples. Compare single-patient squared errors on the same scale as the reported Brier score. Figure B4 does not show those adjusted values. Figure 5B selects the highest 20 by rank. Its 7/1/13/47 counts do not describe a 0.5 decision threshold.

```sh
python -B reproduce.py calibration --out ../offset
python -B reproduce.py calibration --development ../dev-archive.npz --out ../offset-checked
python -B reproduce.py development --inputs ../prepared --device cuda --out ../new-development
```

The first command uses aggregate sufficient statistics. The second checks an optional authorised archive with labels y and either raw (90) or members (3 × 90). The last command retrains three development models with packed attention on the historical allocation. It requires tiles and the private development_indices.npy produced by prepare or supplied by the custodian. This array is absent from the standard base package. The shared split allocates by raw event status, then grade with largest remainders and a deterministic patient-key ordering. The new result is saved separately, including its deviation from the historical constant. Reconstructing the original split requires the original keys or authorised membership.

## Evaluation

The two TCGA evaluation partitions were examined repeatedly. The BCR partition has only eight events. AUROC awards half credit to tied pairs. Average precision sums precision times the increase in recall at each distinct score. Brier is the mean squared probability error. Skill is one minus Brier divided by p(1−p), where p is the recorded event fraction in that evaluation cohort. A higher event fraction changes the reference. Stratified bootstrap draws preserve each cohort's counts and use fixed predictions. Percentile intervals condition on the fitted model. Historical order and RNG seeds matter for exact reproduction: 20261205 for A–C, E and F, 20261418 for internal D, 20261218 for Stockholm and 20261318 for Cambridge. BSS bounds for all six are available in the repository's Table 3.
