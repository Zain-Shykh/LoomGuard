# Member B (Zain): material for the final report

For Hamza, who is assembling the report. This file lists what Zain did and the results that belong to Zain's part, with the sources to cite. It is not the report. Huzaima's contribution is in [REPORT_MEMBER_A.md](REPORT_MEMBER_A.md), and the disposition of all results is in [SCIENTIFIC_DISPOSITION.md](SCIENTIFIC_DISPOSITION.md).

**Source of every number below.** `results/derived/loomguard-study-v1/` (`historical-original.jsonl` and `corrected-rd4ad.jsonl`), selecting the profiles whose `execution_owner` is `B`. Values are percentages, except FA: false alarms per 1,000 normal test tiles. Mean rows are equal-weight means over the listed units. The checks are described in that folder's README.

## 1. What Zain did

- **Repository and code.** Owner of the repository; led the initial implementation (data adapters, tiler, PatchCore, calibration, inspection and grading, the `Inspector`, evaluation scripts, tests) following [ARCHITECTURE.md](ARCHITECTURE.md). Wrote the phase specs and the decision log.
- **Experiments run on Kaggle (Tesla T4), 93 profiles from frozen source `67fb7f6c`:**
  - 5 MVTec AD PatchCore profiles (the gate);
  - 15 RAW-FABRID PatchCore study profiles (unified, 7 per-roll, 7 held-out) and 35 RAW-FABRID PatchCore ablation profiles;
  - 5 ZJU-mini PatchCore and 5 ZJU-mini RD4AD profiles;
  - 14 full-ZJU per-pattern PatchCore and 14 full-ZJU per-pattern RD4AD profiles.
- **Handed to Huzaima (D-63):** 11 full-ZJU PatchCore profiles and 20 ZJU-mini ablations, because the Kaggle quota ran out. Their results are in the derived data under Huzaima's execution.
- **Application.** Streamlit app: inspect an image, play a roll, results tables, upload validation, unknown-fabric warning. Tested with real models (section 5).
- **Team process.** Handoff package for Huzaima, D-63 to D-67 recorded, calibration analysis ([CALIBRATION_ANALYSIS.md](CALIBRATION_ANALYSIS.md)), demo preparation.

## 2. PatchCore

A pretrained WideResNet-50-2 backbone, frozen, gives features for each 256 x 256 tile at native resolution. A coreset of normal training features forms the memory bank. A tile's anomaly map is the distance to the nearest bank feature, and the tile score is the map's maximum. One threshold per model comes from normal validation tiles at a 1% false-alarm target. Training uses defect-free images only. Details: [ARCHITECTURE.md](ARCHITECTURE.md). The baseline coreset is 10%; the app uses 1%.

## 3. Results

### 3.1 MVTec AD textures, PatchCore (sanity check)

| MVTec fabric | AUPRO@0.3 | Pixel AUROC | Tile AUROC | Tile AP | Tile recall | FA |
|---|---:|---:|---:|---:|---:|---:|
| carpet | 94.65 | 99.02 | 98.80 | 99.65 | 98.88 | 392.86 |
| grid | 89.50 | 97.90 | 98.33 | 99.47 | 85.96 | 47.62 |
| leather | 96.93 | 99.27 | 100.00 | 100.00 | 100.00 | 218.75 |
| tile | 86.15 | 96.10 | 100.00 | 100.00 | 98.81 | 0.00 |
| wood | 87.21 | 93.89 | 98.77 | 99.64 | 100.00 | 473.68 |
| **mean** | 90.88 | 97.24 | 99.18 | 99.75 | 96.73 | 226.58 |

Mean image AUROC, pixel AUROC and AUPRO were 99.18, 97.24 and 90.88, which met the agreed criteria ([MVTEC_GATE_REVIEW.md](MVTEC_GATE_REVIEW.md)). FA is high on these small sets because each threshold rests on 21 to 28 validation tiles (all five calibrations were low confidence).

### 3.2 RAW-FABRID, PatchCore, three regimes

| Regime | AUPRO@0.3 | Pixel AUROC | Tile AUROC | Tile AP | Tile recall | FA |
|---|---:|---:|---:|---:|---:|---:|
| Unified (all rolls) | 87.43 | 93.74 | 89.45 | 73.89 | 30.34 | 0.61 |
| **Per-roll, mean of 7** | 86.70 | 94.38 | 90.77 | 76.64 | 40.77 | 11.90 |
| **Held-out roll, mean of 7** | 81.85 | 91.85 | 88.74 | 72.34 | 40.49 | 143.38 |

- Unified: one model for all rolls. Per-roll: one model per roll. Held-out: trained on the other six rolls, tested on the unseen roll.
- Unseen rolls cost about 5 points of AUPRO and 2 points of tile AUROC compared with per-roll models, with higher FA (143.38 on average).
- Recall is low in every regime. The unified model flags 0.61 normal tiles per 1,000 but finds 30.34% of defective tiles.

Per-roll models:

| Roll (per-roll model) | AUPRO@0.3 | Pixel AUROC | Tile AUROC | Tile AP | Tile recall | FA |
|---|---:|---:|---:|---:|---:|---:|
| Rollo1A | 78.29 | 94.10 | 91.18 | 67.92 | 35.09 | 5.65 |
| Rollo2A | 83.17 | 91.01 | 87.52 | 70.77 | 48.82 | 31.80 |
| Rollo3A | 76.65 | 90.99 | 89.68 | 75.04 | 22.73 | 0.00 |
| Rollo4A | 89.18 | 94.42 | 88.60 | 74.26 | 46.43 | 7.35 |
| Rollo5A | 92.25 | 96.50 | 94.61 | 83.47 | 71.93 | 33.06 |
| Rollo6A | 92.76 | 95.67 | 90.94 | 77.14 | 60.38 | 5.47 |
| Rollo7A | 94.62 | 97.97 | 92.89 | 87.87 | 0.00 | 0.00 |
| **mean** | 86.70 | 94.38 | 90.77 | 76.64 | 40.77 | 11.90 |

Held-out rolls:

| Held-out roll | AUPRO@0.3 | Pixel AUROC | Tile AUROC | Tile AP | Tile recall | FA |
|---|---:|---:|---:|---:|---:|---:|
| Rollo1A_held_out | 75.43 | 92.59 | 89.51 | 65.11 | 26.32 | 0.00 |
| Rollo2A_held_out | 82.97 | 90.62 | 86.79 | 69.74 | 15.75 | 1.59 |
| Rollo3A_held_out | 70.20 | 90.41 | 85.32 | 68.78 | 6.82 | 0.00 |
| Rollo4A_held_out | 85.68 | 92.57 | 85.56 | 69.44 | 31.07 | 2.10 |
| Rollo5A_held_out | 91.55 | 96.48 | 94.36 | 83.63 | 54.39 | 0.00 |
| Rollo6A_held_out | 90.52 | 93.32 | 91.02 | 77.59 | 49.06 | 0.00 |
| Rollo7A_held_out | 76.61 | 86.93 | 88.65 | 72.06 | 100.00 | 1000.00 |
| **mean** | 81.85 | 91.85 | 88.74 | 72.34 | 40.49 | 143.38 |

The held-out model for Rollo7A flags every normal test tile (FA 1000.00) while finding every defective tile; none of the seven held-out FA values is in the 5 to 20 band.

### 3.3 RAW-FABRID, PatchCore ablations (per-roll models, mean of 7 rolls)

| Setting | AUPRO@0.3 | Pixel AUROC | Tile AUROC | Tile AP | Tile recall | FA |
|---|---:|---:|---:|---:|---:|---:|
| 1% coreset (`cr1`) | 86.78 | 94.41 | 90.91 | 77.16 | 41.96 | 13.69 |
| 10% coreset (baseline) | 86.70 | 94.38 | 90.77 | 76.64 | 40.77 | 11.90 |
| 25% coreset (`cr25`) | 86.34 | 93.82 | 90.96 | 76.91 | 41.41 | 12.00 |
| 50 training images (`n50`) | 87.23 | 94.06 | 89.76 | 74.24 | 40.79 | 15.66 |
| 200 training images (`n200`) | 86.93 | 94.26 | 90.57 | 75.90 | 40.26 | 11.41 |
| 32 px tile overlap (`ov32`) | 90.19 | 96.29 | 89.86 | 76.29 | 45.72 | 17.59 |

- Coreset ratio from 1% to 25% changes every ranking metric by less than 1 point, so the 1% bank used in the app loses almost nothing here.
- The 32 px overlap raises AUPRO by 3.49 points and recall by 4.95 points, with more false alarms (17.59 against 11.90). Its test tiles differ from the baseline's, so this is not a like-for-like comparison.
- 50 against 200 training images changes AUROC by under 1 point.
- Ablations are descriptive. No setting was changed after seeing test results.

### 3.4 ZJU-Leaper, PatchCore, one model per pattern (14 full-ZJU plus 5 mini)

| ZJU pattern | AUPRO@0.3 | Pixel AUROC | Tile AUROC | Tile AP | Tile recall | FA |
|---|---:|---:|---:|---:|---:|---:|
| pattern1 (mini) | 88.14 | 97.87 | 97.35 | 91.26 | 86.37 | 25.79 |
| pattern2 | 90.22 | 98.52 | 98.39 | 95.66 | 93.67 | 24.33 |
| pattern3 | 94.14 | 99.31 | 99.10 | 96.42 | 96.58 | 42.90 |
| pattern4 (mini) | 85.18 | 96.43 | 97.55 | 92.91 | 88.74 | 27.81 |
| pattern5 | 87.24 | 97.67 | 96.90 | 89.86 | 90.23 | 29.49 |
| pattern6 | 89.75 | 98.03 | 97.02 | 90.31 | 82.17 | 11.62 |
| pattern7 | 79.41 | 91.86 | 97.00 | 86.73 | 87.63 | 30.80 |
| pattern8 (mini) | 79.69 | 96.45 | 94.02 | 85.76 | 74.67 | 10.96 |
| pattern9 | 86.69 | 97.21 | 96.42 | 90.07 | 83.32 | 21.21 |
| pattern10 | 85.52 | 96.99 | 96.62 | 75.71 | 86.87 | 48.33 |
| pattern11 | 78.69 | 94.63 | 95.46 | 84.39 | 78.30 | 37.89 |
| pattern12 | 79.70 | 95.48 | 95.29 | 75.33 | 80.55 | 36.87 |
| pattern13 (mini) | 74.42 | 91.48 | 92.95 | 83.61 | 73.80 | 24.27 |
| pattern14 | 75.88 | 93.78 | 93.35 | 79.90 | 56.16 | 10.01 |
| pattern15 | 72.28 | 91.93 | 91.58 | 76.51 | 64.58 | 19.79 |
| pattern16 (mini) | 77.40 | 92.63 | 87.71 | 48.09 | 2.63 | 5.31 |
| pattern17 | 74.73 | 87.75 | 83.65 | 42.76 | 4.64 | 7.47 |
| pattern18 | 55.30 | 77.73 | 70.99 | 23.17 | 0.67 | 4.66 |
| pattern19 | 70.17 | 86.63 | 79.23 | 34.39 | 6.53 | 10.71 |
| **mean of 19** | 80.24 | 93.81 | 92.66 | 75.94 | 65.16 | 22.64 |

- Tile recall at the calibrated threshold is below 7% for patterns 16, 17, 18 and 19 although their AUROC is 71 to 88. Ranking is much better than the operating point.
- "(mini)" marks the five patterns of the ZJU-mini protocol; the others are from the full-ZJU runs.

### 3.5 ZJU-Leaper, RD4AD, Zain's 19 profiles: original and corrected calibration

RD4AD was implemented and mostly run by Huzaima; these are the 19 per-pattern models Zain ran. After the float16 saving problem was found, Huzaima recalibrated every RD4AD model from its saved weights (D-66, [SCIENTIFIC_DISPOSITION.md](SCIENTIFIC_DISPOSITION.md)). Ranking metrics did not change. Recall and FA below are at the original / corrected threshold.

| ZJU pattern | Tile AUROC | Recall, original / corrected | FA, original / corrected | Mask change (frames changed) | Saved tensors |
|---|---:|---:|---:|---:|---|
| pattern1 (mini) | 97.92 | 90.09 / 90.09 | 40.60 / 40.12 | 25% | **non-finite** |
| pattern2 | 97.96 | 91.24 / 91.24 | 17.50 / 17.50 | 9% | finite |
| pattern3 | 98.87 | 96.58 / 96.58 | 36.44 / 36.44 | 20% | finite |
| pattern4 (mini) | 95.91 | 75.63 / 75.63 | 9.70 / 9.27 | 24% | finite |
| pattern5 | 95.87 | 73.11 / 73.11 | 19.76 / 19.76 | 0% | finite |
| pattern6 | 94.72 | 69.46 / 69.46 | 8.55 / 8.55 | 16% | finite |
| pattern7 | 91.33 | 56.28 / 52.06 | 21.48 / 14.41 | 21% | **non-finite** |
| pattern8 (mini) | 89.35 | 0.36 / 0.36 | 5.55 / 5.55 | 2% | finite |
| pattern9 | 94.63 | 75.40 / 75.40 | 20.05 / 20.05 | 19% | finite |
| pattern10 | 74.49 | 0.22 / 0.22 | 8.17 / 8.17 | 1% | finite |
| pattern11 | 81.84 | 0.00 / 0.00 | 7.94 / 7.94 | 2% | finite |
| pattern12 | 88.41 | 0.69 / 0.69 | 8.23 / 8.23 | 2% | finite |
| pattern13 (mini) | 91.92 | 69.02 / 69.02 | 23.44 / 23.44 | 18% | finite |
| pattern14 | 81.49 | 1.71 / 1.71 | 10.86 / 10.86 | 1% | finite |
| pattern15 | 85.63 | 35.55 / 35.55 | 6.91 / 6.72 | 9% | finite |
| pattern16 (mini) | 82.03 | 3.74 / 3.74 | 5.72 / 5.72 | 0% | finite |
| pattern17 | 75.95 | 0.00 / 0.00 | 9.40 / 9.52 | 0% | finite |
| pattern18 | 70.76 | 0.67 / 0.67 | 1.79 / 1.79 | 0% | finite |
| pattern19 | 77.36 | 2.53 / 2.53 | 6.34 / 6.34 | 1% | **non-finite** |

- Tile decisions changed in 5 of the 19 profiles. In all 19, the cleaned mask changed in at least one frame; the "Mask change" column is the share of frames affected, rounded (0% to 25%).
- Three of Zain's bundles contain non-finite saved values: ZJU-mini pattern1 and full-ZJU pattern7 and pattern19. They keep a warning in the derived data.
- Recall is below 4% on patterns 8, 10, 11, 12, 14, 16, 17, 18 and 19 for RD4AD as well.

## 4. Calibration (research question Q5)

- The 5 to 20 FA criterion on RAW-FABRID was **not met**. For PatchCore: unified 0.61 (below); per-roll baseline: 3 of 7 rolls in band, 2 below (Rollo3A, Rollo7A), 2 above (Rollo2A, Rollo5A); held-out: none in band.
- Two causes: few validation tiles (six of seven per-roll calibrations rest on 140 to 392 tiles, which can alone move the false-alarm rate across the band), and validation and test tiles that do not behave as draws from one distribution. The second is an interpretation: per-tile test scores were not exported.
- Thresholds were left unchanged. Full analysis: [CALIBRATION_ANALYSIS.md](CALIBRATION_ANALYSIS.md).

## 5. Application and demo

- Built as a thin interface over the same `Inspector` used by evaluation. Pages: Inspect image, Roll stream, Results. Upload checks: type, size, pixel limits, safe decoding. Single images are labelled "assumed scale" and single-frame grades as extrapolations.
- Tests: the app test file (28 tests) and the full suite (189 passed, 5 skipped, 1 deselected on 2026-12-05). A fresh clone and new environment installed it and ran it on a CPU with no dataset.
- Smoke test with the real PatchCore 1% models, thresholds unchanged:
  - Roll 1, five defective test frames: four detected, one missed.
  - Rolls 2, 3, 5 and 6, one defective frame each: detected. Rolls 4 and 7: missed, although the labelled defects are large.
  - Random noise and a checkerboard raise the "unknown fabric" warning; clean frames of another roll usually do not.
- Speed on a laptop with an i3-1215U CPU: about 22 to 45 s for a 1792 x 1024 image. The 10 s target was not met and was dropped (D-64). Peak memory 888 MB for one model.
- Deployment was dropped for now (D-67); the demo runs locally. A CPU-loading fix for RD4AD bundles was merged for it.
- These checks show that the app works. They are not an accuracy measurement.

## 6. Limitations and caveats owned by Zain's part

- Pixel scale (4 px/mm) is the RAW-FABRID dataset's; for uploaded images and ZJU-Leaper it is assumed. Holes are scored by length; there is no hole rule.
- Several calibrations rest on few validation tiles, and low recall at the calibrated threshold is common (sections 3.2 and 3.4).
- The 20 ZJU-mini ablations Huzaima ran against baselines run on Kaggle mix hardware and setting effects (D-63).
- The 28 full-ZJU per-pattern runs finished before the supplemental D-61 confirmation of 2026-12-04; the team agreed to keep them with that chronology documented (D-63, D-66).
- Zain's Kaggle runs used a Tesla T4; Huzaima's used an RTX 5060 Ti. Times and speeds are not comparable across the two.
- ZJU-Leaper and MVTec AD are non-commercial. No MVTec or ZJU images are in the repository or the app, and ZJU models are not published.

## 7. Open points for the report

- Hamza: independent check of the demo package on the final laptop; datasets, splits and citations sections.
- Confirm the submission format and deadline, and the figures to include. No figures are prepared here; the tables above can be plotted from the same data.
- Cite the datasets as their authors request ([DATASETS.md](DATASETS.md)).
