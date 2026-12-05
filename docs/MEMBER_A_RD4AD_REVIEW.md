# Member A RD4AD post-training review

**Evidence reviewed 1 December 2026.** Frozen source `67fb7f6ca2dec0365b63a7454ffb57b3138b6875`. D-33, D-59, D-60, D-61 and D-62 govern this review. The 36 assigned profiles comprise five MVTec RD4AD and 31 RAW-FABRID RD4AD profiles. This review covers the Member A queue and the available comparison evidence. [Decisions](DECISIONS.md) · [Distributed procedure](DISTRIBUTED_TRAINING.md) · [Evaluation definitions](EVALUATION.md)

## Verification and methodology

All 36 canonical result and bundle pairs passed the frozen `verify_result` and `verify_bundle` checks. All 36 original file manifests passed for the private and frozen copies, including result, weight, config, metrics, calibration, provenance, status, fit/eval logs and split CSV (360 entries per copy). The staged result also matched. All 36 passed the frozen CPU loader and a single deterministic synthetic 256 × 256 tile check with a finite, correctly shaped heatmap. That check establishes loadability on this machine. The intended CPU laptop acceptance remains a separate project task. The audit preserved original bytes and reviewed stored evidence without rerunning fits or scientific evaluations. [Verification index](evidence/member-a/verification-index.csv)

RD4AD uses a frozen FP32 Wide ResNet-50-2 teacher with TF32 disabled during its CUDA forward, FP16 student autocast with GradScaler and FP32 cosine loss. Fits use the fixed iteration budget and save the last student state. Normal parent images are split before tiling. Model fitting and validation see normal samples, and the operating threshold is set from normal validation heatmap maxima. RAW-FABRID here uses crops and masks from the high-resolution representation. Patches from the separately published patch benchmark use different labels at some coordinates. [Architecture](ARCHITECTURE.md) · [Dataset protocol](DATASETS.md#2-raw-fabrid-v1)

## MVTec benchmark

The previously approved D-33 means for image AUROC / pixel AUROC / AUPRO@0.3 are **99.179447% / 97.235377% / 90.884770%** for PatchCore and **99.385920% / 97.865943% / 94.355136%** for RD4AD. The promoted gate and both original pins matched their approved digests. The corrected totals are 28/133 normal test images flagged by PatchCore and 8/133 by RD4AD, with all eight RD4AD false alarms on wood (8/19). All five RD4AD calibrations used 23–28 validation images and carried low-confidence flags. Peak allocated RD4AD VRAM was 3.2000575 GiB, below the 11 GB project limit. [Approved gate and promotion](MVTEC_GATE_REVIEW.md) · [Member A measurements](evidence/member-a/mvtec-rd4ad.csv)

## RAW-FABRID headline results

Ranking and recall are percentages. FA is false alarms per 1,000 normal test tiles. Counts use the original reported rates and matching manifest denominators. The seven-roll means are unweighted over profiles. The pooled rates divide summed counts by summed tile denominators. Cross-profile AUROC and AUPRO are reported as macro means because scores and histograms differ by fitted model.

| Headline | Tile AUROC | Tile AP | Pixel AUROC | Pixel AP | AUPRO | Recall | TP / defective | FP / normal | FA | Cal. tiles |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Unified seed 0  | 89.24 | 74.82 | 95.17 | 40.31 | 85.84 | 43.26 | 308/712 | 9/4944 | 1.82 | 2324 |
| Per-roll Rollo1A | 85.33 | 62.23 | 94.85 | 28.91 | 85.94 | 42.11 | 24/57 | 6/531 | 11.30 | 280 (low) |
| Per-roll Rollo2A | 88.10 | 71.84 | 92.80 | 32.73 | 73.22 | 38.58 | 49/127 | 3/629 | 4.77 | 224 (low) |
| Per-roll Rollo3A | 82.66 | 69.49 | 90.54 | 23.87 | 65.91 | 31.82 | 14/44 | 1/152 | 6.58 | 140 (low) |
| Per-roll Rollo4A | 88.47 | 75.00 | 94.71 | 39.46 | 85.87 | 45.36 | 127/280 | 3/1904 | 1.58 | 392 (low) |
| Per-roll Rollo5A | 93.89 | 85.81 | 96.75 | 44.55 | 90.77 | 70.18 | 40/57 | 8/363 | 22.04 | 196 (low) |
| Per-roll Rollo6A | 89.77 | 76.94 | 96.17 | 44.25 | 95.41 | 56.60 | 30/53 | 0/731 | 0.00 | 392 (low) |
| Per-roll Rollo7A | 91.48 | 59.95 | 98.55 | 54.49 | 94.90 | 2.13 | 2/94 | 2/634 | 3.15 | 700 |
| **Per-roll macro (n = 7)** | 88.53 | 71.60 | 94.91 | 38.32 | 84.57 | 40.97 | — | — | 7.06 | — |
| Per-roll pooled |  |  |  |  |  | 40.17 | 286/712 | 23/4944 | 4.65 | — |
| Held-out Rollo1A | 81.23 | 59.14 | 81.41 | 19.92 | 62.56 | 73.68 | 42/57 | 145/531 | 273.07 | 2044 |
| Held-out Rollo2A | 84.48 | 65.78 | 90.12 | 27.82 | 71.53 | 27.56 | 35/127 | 2/629 | 3.18 | 2100 |
| Held-out Rollo3A | 87.35 | 77.06 | 90.29 | 27.52 | 63.45 | 25.00 | 11/44 | 0/152 | 0.00 | 2184 |
| Held-out Rollo4A | 84.65 | 69.98 | 93.09 | 35.87 | 83.02 | 38.57 | 108/280 | 2/1904 | 1.05 | 1932 |
| Held-out Rollo5A | 95.06 | 88.22 | 97.28 | 45.35 | 93.51 | 56.14 | 32/57 | 0/363 | 0.00 | 2128 |
| Held-out Rollo6A | 89.01 | 71.32 | 91.36 | 37.23 | 89.87 | 100.00 | 53/53 | 668/731 | 913.82 | 1932 |
| Held-out Rollo7A | 80.26 | 61.36 | 94.95 | 47.26 | 73.71 | 0.00 | 0/94 | 0/634 | 0.00 | 1624 |
| **Held-out macro (n = 7)** | 86.01 | 70.41 | 91.21 | 34.42 | 76.81 | 45.85 | — | — | 170.16 | — |
| Held-out pooled |  |  |  |  |  | 39.47 | 281/712 | 817/4944 | 165.25 | — |

[All 31 profiles](evidence/member-a/raw-fabrid-rd4ad.csv) · [Regime summaries](evidence/member-a/regime-summary.csv) · [Unified roll breakdown and counts](evidence/member-a/unified-per-roll.csv)

## Calibration and operating behavior

Unified RD4AD seed 0 identified 308 of 712 defective tiles and flagged 9 of 4,944 normal tiles (1.82 per 1,000). Its tile precision was 97.16% on this test pool, Dice 24.63% and IoU 14.05%. The low false-alarm rate came with 43.26% recall and falls below the approved 5–20 band. Recall across rolls ranged from 20.45% on Rollo3A to 74.47% on Rollo7A. Only Rollo7A was within the band at 6/634 (9.46 per 1,000). Rollo4A had 3/1,904 and the other five rolls had zero. The unified calibration had 2,324 validation tiles and no low-confidence flag.

Across all 31 profiles, 8 were in band, 18 below and 5 above. In the per-roll headline, Rollo1A and Rollo3A were in band and Rollo5A exceeded the band (8/363, 22.04). Six per-roll calibrations used 140–392 normal tiles and were flagged low confidence. Rollo7A used 700 and had tile AUROC 91.48%, pixel AUROC 98.55%, and recall of just 2/94 (2.13%) at its calibrated threshold of 0.5390. All held-out calibrations had 1,624–2,184 normal tiles and no low-confidence flags. Rollo1A flagged 145/531 normal tiles (273.07 per 1,000), Rollo6A flagged 668/731 (913.82) alongside 53/53 detected defects, and Rollo7A produced zero detections among 94 defects at a threshold of 1.5435. All held-out profiles fell outside the target band.

The saved calibration JSONs retain the validation minimum, median, p99, maximum and exact conformal order-statistic threshold. The confidence flag checks the validation tile count against 500. The frozen configs disabled prediction dumps. Raw per-tile test scores, masks, their distribution around the threshold, and defect geometries were unavailable in the exports. The different normal-test exceedance rates and the fixed test pools support poor threshold transfer to some rolls. A distribution shift in scores or calibration sensitivity is consistent with the evidence. The saved aggregates leave the specific cause unresolved. No thresholds were changed. [Operating-point figure](evidence/member-a/calibration.svg)

## Grading on seven rolls

All seven ground-truth grades were Reject in every headline regime. Agreement was 7/7 for both unified and per-roll and 6/7 for held-out. Many correct grade labels conceal large differences in counts and points. For example, unified seed 0 counted 154 rather than 44 components on Rollo7A and assigned 155 rather than 63 raw points. Held-out Rollo6A counted 2,088 vs. 35 on the same test roll. Held-out Rollo7A assigned grade A with no detected components. These are measured component counts from the masks, distinct from the number of positive tiles.

| Roll | GT defects / points | Unified defects / points · grade · error | Per-roll defects / points · grade · error | Held-out defects / points · grade · error |
| --- | --- | --- | --- | --- |
| Rollo1A | 23 / 36 | 18 / 18 · Reject · 625 | 29 / 30 · Reject · 208 | 315 / 315 · Reject · 9,686 |
| Rollo2A | 48 / 83 | 28 / 28 · Reject · 1,485 | 70 / 70 · Reject · 351 | 31 / 31 · Reject · 1,404 |
| Rollo3A | 17 / 28 | 11 / 11 · Reject · 1,771 | 16 / 16 · Reject · 1,250 | 10 / 10 · Reject · 1,875 |
| Rollo4A | 153 / 205 | 124 / 124 · Reject · 757 | 142 / 143 · Reject · 579 | 114 / 114 · Reject · 851 |
| Rollo5A | 38 / 46 | 41 / 41 · Reject · 243 | 55 / 55 · Reject · 437 | 37 / 37 · Reject · 437 |
| Rollo6A | 35 / 44 | 32 / 33 · Reject · 286 | 33 / 34 · Reject · 260 | 2088 / 2091 · Reject · 53,298 |
| Rollo7A | 44 / 63 | 154 / 155 · Reject · 2,580 | 4 / 4 · Reject · 1,654 | 0 / 0 · A · 1,767 |

Mean absolute normalized points error (points per 100 yd²) was 1,106.68 unified, 677.25 per-roll and 9,902.51 held-out. Mean absolute defect-count error was 25.14, 14.14 and 350.43 respectively. Table errors use points per 100 yd². The table covers all seven rolls for each headline. The full grading CSV includes raw and normalized points, frame counts, grade pairs, signed count errors and absolute raw and normalized points errors for every profile and the verified PatchCore unified comparison.

The dataset scale is 4.0 px/mm. The frozen grading pipeline uses 5 × 5 closing, a 16 px area floor, connected components and a minimum-area rectangle length. The project assigns 1–4 points at the 75, 150 and 230 mm bands, then uses A/B/C cut-offs of 20/40/60 points per 100 yd². It scores holes by length under the available labels. Only the frozen test parents contribute to the inspected area. The all-Reject ground truth and limited tested area constrain discrimination between grades. Exact per-defect dimensions or thresholded mask examples would require inference from the saved models on the pinned images, with no retraining needed. [Grading figure](evidence/member-a/grading.svg) · [Complete grading table](evidence/member-a/roll-grading.csv) · [Grading specification](ARCHITECTURE.md#9-inspection-and-grading)

## Cross-roll generalization

The original Part 1 verdict was **SAME**. Rollo2A showed the strongest variation and still looked broadly similar. The held-out protocol trains and calibrates on the other six rolls. Paired test tile identities, masks and operating definitions match the per-roll headlines. Mean tile AUROC fell 2.52 percentage points, pixel AUROC fell 3.70 points and AUPRO fell 7.77 points. Macro recall rose 4.88 points, while pooled recall fell from 40.17% to 39.47% and pooled false alarms increased from 4.65 to 165.25 per 1,000, concentrated on Rollo1A and Rollo6A. Pixel AUROC and AUPRO improved on Rollo5A, so the degradation is heterogeneous. The fit pool and budget also change (5k to 20k attempts). This comparison measures the prescribed transfer regime across visually similar rolls. Claims about unseen fabric types depend on the pinned ZJU held-out profiles. [Paired comparisons](evidence/member-a/paired-comparisons.csv) · [Part 1 and ZJU review](RAW_FABRID_ZJU_MINI_REVIEW.md)

## Ablations and reproducibility

**Training budget.** The 1k variants match the baseline tile rows and parent splits. The resolved changes are the iteration budget, proportionate validation/logging cadence and output tag/config identifier. Compared with 5k, mean tile AUROC rose 0.90 points and tile AP 4.33, while pixel AUROC fell 0.61 and AUPRO 0.39. Macro recall moved from 40.97% to 42.24%, Dice from 26.26% to 28.05%, and pooled false alarms from 4.65 to 6.07 per 1,000. Rollo2A rose to 25.44 per 1,000 and Rollo7A recall fell to 1/94. Grade agreement moved from 7/7 to 6/7 and normalized points MAE from 677.25 to 719.18. Fit time fell from 5,807.21 to 1,183.50 seconds across the seven pairs (4.91×, 79.62% less). Fit-plus-evaluation fell 4.38×. Peak allocated VRAM was the same and fit peak RAM remained near 2.16 GiB. Rollo7A baseline fit was slower than the others, so the pooled speedup includes runtime variation.

**Overlap.** The only scientific config difference is 32 px minimum overlap. Parent/split membership matched for all seven. Training manifest tiles increased 11,872 → 16,960, calibration tiles 2,324 → 3,320, and test tiles 5,656 → 8,080 (normal 4,944 → 7,053; defective 712 → 1,027). All seven weight files had the same SHA-256 as their corresponding baseline. The frozen trainer samples deterministic random crops from each parent and its full extent, so a denser grid changes the manifest counts and the validation/test tiling while yielding the same saved training weights here. Macro tile and pixel AUROC improved 1.63 and 0.59 points, AUPRO 0.78, recall 2.65, and Dice 2.32. Pooled false alarms increased to 8.79 per 1,000, with 35.02 on Rollo5A. Grading agreement decreased to 6/7 and points MAE increased to 705.25. Mean fit-plus-eval was 831.35 s vs. 857.28 s, with near-identical memory. The changed grids and observation units limit comparisons of tile-level quantities. Boundary-specific scores or masks were not saved, so the effect on seam artifacts is undetermined.

**Unified seeds.** The resolved variants differ in fit seed and output identity. The split seed is 0, and all manifest rows match across the three. All three grade every roll Reject, while normalized points MAE spans 895.01–1,106.68. Seed 1 had the highest recall (358/712) and the only in-band rate (53/4,944), alongside the lowest tile AUROC and AP. Seed 0 remains the official headline. Standard deviations below are sample SD, with denominator 2.

| Measure | Seed 0 | Seed 1 | Seed 2 | Mean | Sample SD | Min | Max | Spread |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Tile AUROC (%) | 89.24 | 84.67 | 89.79 | 87.90 | 2.81 | 84.67 | 89.79 | 5.12 |
| Tile AP (%) | 74.82 | 68.19 | 76.15 | 73.05 | 4.26 | 68.19 | 76.15 | 7.95 |
| Pixel AUROC (%) | 95.17 | 92.86 | 95.03 | 94.36 | 1.30 | 92.86 | 95.17 | 2.31 |
| AUPRO@0.3 (%) | 85.84 | 80.58 | 86.37 | 84.26 | 3.20 | 80.58 | 86.37 | 5.79 |
| Tile recall (%) | 43.26 | 50.28 | 43.54 | 45.69 | 3.98 | 43.26 | 50.28 | 7.02 |
| False alarms per 1,000 | 1.82 | 10.72 | 2.02 | 4.85 | 5.08 | 1.82 | 10.72 | 8.90 |
| Calibration threshold | 0.19735 | 0.19459 | 0.21894 | 0.20363 | 0.01333 | 0.19459 | 0.21894 | 0.02435 |
| Fit seconds | 3184.10 | 3189.61 | 3196.63 | 3190.11 | 6.28 | 3184.10 | 3196.63 | 12.53 |
| Points MAE | 1106.68 | 895.01 | 980.29 | 993.99 | 106.50 | 895.01 | 1106.68 | 211.67 |

[All paired differences](evidence/member-a/paired-comparisons.csv) · [Seed statistics, including minima, maxima and spreads](evidence/member-a/three-seed-summary.csv)

## Numerical behavior and computation

The frozen loop counts each attempted batch toward the fixed budget. The GradScaler scale-drop counter indicates a skipped Adam update when gradients are non-finite. The fit CLI logged the counter but omitted it from bundle `metrics.json`. All 277,000 RAW-FABRID attempted iterations are supported by the final log entries and loss traces. Three updates were skipped (two on held-out Rollo7A, one on unified seed 1). Thus 276,997 successful optimizer updates are inferred from the code and logs. Including MVTec, there were 302,000 configured and attempted iterations and 301,997 inferred successful updates. All recorded train and validation losses were finite, each final loss was below its first logged value, and the passed attempts show no early stop, OOM or CUDA failure. The logs do not include the per-step scaler sequence or every individual loss. The skips are documented D-60 scaler behavior within the fixed iteration budget. The approved criteria do not set a zero-skip limit.

The current environment confirmed Python 3.12.3, PyTorch 2.11.0+cu128, torchvision 0.26.0+cu128, CUDA 12.8, driver 621.40, RTX 5060 Ti (16,311 MiB, capability 12.0 / sm_120), Ryzen 7 7700 and a 15 GiB WSL memory view. Recorded fit hardware agrees. Peak allocated VRAM was **3.2000575 GiB** across both datasets and RAW-FABRID peak fit RAM was **2.1634 GiB** (MVTec 2.1675 GiB). The allocation figure comes from PyTorch `max_memory_allocated`; the device monitoring logs measure a different quantity.

| Timing boundary | Seconds | Definition |
|---|---:|---|
| RAW-FABRID fit stage | 44,785.81 | Sum of fit durations including saves and validation calibration |
| RAW-FABRID fit plus evaluation | 45,975.49 | Runner provenance around both subprocesses |
| RAW-FABRID per-profile wrapper | 46,162.90 | Sum of logged per-profile intervals |
| RAW-FABRID full wrapper | 46,169.00 | 12 h 49 m 29 s, including about 6.10 s of startup and rounding outside per-profile intervals |
| MVTec successful execution | 4,085.08 | 1 h 8 m 5 s, carpet 826.29 s + grid 817.19 s + final detached wrapper 2,441.60 s |
| Combined Member A | 50,254.08 | About 13 h 57 m 34 s, excluding the earlier interrupted leather attempt, inter-session idle time, dataset setup and checkpoint promotion |

RAW-FABRID ended with exit 0 at 21:22:51 UTC on 29 November (02:22:51 PKT on 30 November). Per-profile fit ranged from 167.65 to 3,546.89 seconds. Summed wrapper time exceeds fit-plus-eval by about 187.41 seconds, which covers orchestration, result validation, publication and verification/export together. Fit/eval minus fit is a combined residual including evaluation and subprocess/setup time. Independent evaluation and export timings were unavailable. Effective successful updates per fit-stage second were 6.28 unified seed 0, 6.03 per-roll, 6.19 held-out, 5.91 at 1k, 6.25 for overlap and 6.26 on MVTec. The CSV also reports throughput from the training loop's separately measured step intervals. [Per-profile timings](evidence/member-a/raw-fabrid-rd4ad.csv) · [Throughput by regime](evidence/member-a/regime-summary.csv)

## PatchCore comparison

The received unified ZIP matched SHA-256 `ee410190a82fd4ff2bd00096ad49c2fb9d520b7bb0bf9e9e7c938c39c1b1b8de`. CRC, all 15 manifest entries, the canonical duplicate, the frozen result and bundle verifier, and the promoted gate/pin bytes passed. The PatchCore and unified RD4AD seed 0 manifests match tile by tile. PatchCore tile AUROC / AP, pixel AUROC / AP and AUPRO were 89.45% / 73.89%, 93.74% / 31.47%, and 87.43%. It detected 216/712 defective tiles (30.34%) and flagged 3/4,944 normal tiles (0.61 per 1,000). Recall was 15.75–56.14% across rolls. Both unified calibrations used 2,324 validation tiles without a low-confidence flag. Both missed the accepted false-alarm band. PatchCore's 115.89 s coreset meets the under-600 s requirement. Its grade agreement was 7/7, normalized points MAE 1,063.82, and defect-count MAE 18.14. RD4AD detected 92 more positive tiles and flagged six more normal tiles on the same pool.

The remaining 14 PatchCore headline results and model bundles were absent from available local intake and development Git. Zain reports 0% Rollo7A per-roll recall (tile AUROC about 92.9%, 700 calibration tiles) and 100% held-out Rollo7A normal flags (tile AUROC about 88.6%). The other six per-roll calibrations reportedly flagged low confidence. The reported seven-roll PatchCore means were 90.77% tile AUROC, 94.38% pixel AUROC, 86.70% AUPRO, 40.77% recall and 11.90 false alarms per 1,000. The fourteen-pair archive and compact per-profile evidence are pending for independent checks. [Unified comparison](evidence/member-a/unified-method-comparison.csv) · [Member B progress record](PROGRESS_LOG.md#2026-11-30-raw-fabrid-patchcore-study-profiles-complete)

## Archive, publication and integration

The private archive retains the original Member A exports and their manifests, the existing runtime logs and checkpoint evidence, and the received unified PatchCore ZIP. The lightweight index maps all 36 results to canonical bundles and weight hashes. A private inventory includes exact durable paths, attempt IDs and files. Local copies share a WSL backing volume, so verified bytes alone do not establish protection against loss of that volume. [Archive and restoration](handoffs/HUZAIMA_TRAINING_HANDOFF.md#post-training-evidence-and-restoration)

The frozen ledger validated 33 jobs and 185 paths, of which 171 are active and 14 AITEX are inactive by D-61. Frozen `--check-integration` exited 1 at the missing local `mini.json` prerequisite. Code inspection and the verified metrics establish that both unified RAW-FABRID headlines would also be flagged outside 5–20 per 1,000 when the prerequisite is present. The scientific results stand as measured. The team will need to disposition that failed criterion in its final integration review. `summarize.py --check` exited 1 for pending PatchCore RAW-FABRID and ZJU result paths on the results branch, plus the expected inactive AITEX cells. The repository summarizer generated tables and plots for the 41 present results without changes to its coverage logic. [RAW-FABRID checkpoint contribution](RAW_FABRID_ZJU_MINI_REVIEW.md)

Reproduce figures from this directory with `python docs/evidence/member-a/plot.py` run from repository root. CSVs store fraction metrics on 0–1 scales, per-1,000 rates as rates, times in seconds where the field names specify seconds, and `NA` for unavailable or undefined scalar values. Stored fields ending in `_gb` follow the code's 2³⁰-byte unit. Figure and table generation used Codex assistance. The underlying trained artifacts and scientific records retain their original provenance.
