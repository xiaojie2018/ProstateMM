# Table and figure inventory

Run the [quick start](../README.md) first. Figure numbering follows the paper. Replots use the supplied values and may differ in typography. No individual case outputs are tracked.

| Item | Command in reproduce.py | Input and result |
|---|---|---|
| Table 1 | controlled or infer | Counts by patient and endpoint from the actual patient index. The public route exports the reference CSV. |
| Table 2 and Figure 4 | public, controlled or infer | Public uses the three class matrices. Other routes classify the 79 people. Figure 4 shows histology and histology with age, pT and pN, row percentages. |
| Table 3 | public, controlled or infer | Public reconstructs ranking estimates from ROC steps and mean probability errors from their sums. Controlled recomputes probabilities for regressions, uses saved spatial outputs and checks exact bootstrap intervals. Infer starts with tile features. |
| Table 4 | external or controlled | Recompute site-level model D predictions. External starts from the source files, controlled starts from site arrays and also checks a refit. |
| Tables A1 and S1 | public | Configuration and gene-list source tables exported unchanged. They are fixed inputs. |
| Figures 1–3 | public or controlled | Extract the original study diagram and two architecture pages. These static diagrams are not learned outputs. |
| Figure 5 | public, controlled or infer | Draw all ROC paths and the rank-20 matrix. Exact reference intervals appear in the legend only for matching curves. A new inference run also writes its own table of intervals. |
| Figures B1–B3 | cases or controlled | Verify both sets of class probabilities and extract each approved histology plate. With --views, reconstruct the overview, annotated fields and grading probabilities from original images. |
| Figure B4 | cases or controlled | Check case indices and recalculate ranks from all 68 predictions. Draw D, E and the raw F probabilities. |
| Figure B5 | cases or controlled | Apply D to both sites, check weights, case ranks, dates and site coding, then redraw PDF, SVG and PNG. Dates come from the approved case table. |
| Figure S1 | cases or controlled | Export the approved plate. With --views, recompute both attention maps from the original tiles and frozen weights. |

## Reconstruct case illustrations

```sh
python -B reproduce.py cases --inputs ../base --out ../plates
python -B reproduce.py cases --inputs ../full --views ../views.json --out ../new-plates
```

The second route also needs OpenSlide and custodian-approved views with the original WSI paths. A private JSON object maps each of the three aliases G04, G06 and G03 to an object with fields `slide` (matching the anonymous tile key), `svs` (absolute local path), optional `mpp_x`, and `fields` (a list of [x,y,width] square windows in level-0 pixels). The figure order for B1–B3 is G04, G06, G03. S1 uses G04, G03, G06. The camera fields and original slides are additional inputs. They cannot be inferred from a PDF alone.

For S1 the unnormalised score is the learned query dot product with each projected tile divided by the square root of its width. Take the softmax within each cell of the 4 × 4 grid and average over checkpoints. Display 100 × (n × attention − 1) percent relative to equal pooling, clipped visually at ±8%. This is a local pooling weight, without a tumour boundary or patient-risk interpretation.

## Validation scope

The offline tests run the six actual spatial state dictionaries on synthetic inputs. They test ensemble order, raw XML evidence conflicts, strict PSA timing, STAR collapse, ssGSEA shape, probe aggregation, packed attention, development splitting, cohort ranks and checksums. They contain no research patient examples. The independent rank-block bootstrap in `independent_intervals.csv` can differ slightly from the stored patient bootstrap and cannot estimate cross-model paired differences. The public squared-error sums do not contain enough information to reconstruct probability intervals.

For public integrity, SHA256SUMS covers source code, dependencies, documentation, tests, numeric parameters and public data. It verifies the local release files against this commit. For a separate checkout run the same public check and keep the Git commit ID with each run. GPU retraining, upstream WSI processing, R replay and the recovery of original case views should be validated locally under the appropriate permissions.
