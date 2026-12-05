# LoomGuard report: Member B sections (draft)

Draft by Member B, 2026-12-05, for merging into the team report. Not reviewed. Percentages unless stated. FA means false alarms per 1,000 normal test tiles.

**Evidence levels.** "In Git": a file under `results/`. "Checked": downloaded export that passed its manifest and the frozen verifiers, not yet in Git. "Log": read from a Kaggle log, output not verified. Phase 8 requires every reported number to trace to a file in `results/`, so "Checked" and "Log" numbers must be integrated before the report is final.

## 1. PatchCore

A WideResNet-50-2 backbone, pretrained and frozen, gives features for 256 x 256 tiles at native resolution. A coreset of normal features forms the memory bank. A tile's anomaly map is the distance to the nearest bank feature. One threshold per model comes from normal validation tiles at a 1% false-alarm target. See [ARCHITECTURE.md](ARCHITECTURE.md).

## 2. MVTec AD sanity check (in Git)

Means over carpet, grid, leather, tile and wood.

| Method | Image AUROC | Pixel AUROC | AUPRO@0.3 |
|---|---:|---:|---:|
| PatchCore | 99.18 | 97.24 | 90.88 |
| Reverse Distillation (Member A) | 99.39 | 97.87 | 94.36 |

Both met the agreed criteria ([gate review](MVTEC_GATE_REVIEW.md)).

## 3. RAW-FABRID ablations, PatchCore (Log)

Means of the seven per-roll results. `cr` is the coreset ratio in percent, `n` the number of training images, `ov32` a 32 px tile overlap.

| Setting | AUPRO@0.3 | Pixel AUROC | Tile AUROC | Tile AP | Tile recall | FA |
|---|---:|---:|---:|---:|---:|---:|
| cr1 | 86.78 | 94.41 | 90.91 | 77.16 | 41.96 | 13.69 |
| cr10 (baseline) | 86.70 | 94.38 | 90.77 | 76.64 | 40.77 | 11.90 |
| cr25 | 86.34 | 93.83 | 90.96 | 76.91 | 41.41 | 12.00 |
| n50 | 87.23 | 94.06 | 89.76 | 74.24 | 40.79 | 15.66 |
| n200 | 86.93 | 94.26 | 90.57 | 75.90 | 40.26 | 11.41 |
| ov32 | 90.19 | 96.29 | 89.86 | 76.30 | 45.72 | 17.59 |

- Coreset ratio from 1% to 25% changes every ranking metric by less than 1 point. The 1% bank is enough here, and the app uses it.
- The 32 px overlap raised AUPRO by 3.5 points and recall by 5 points, with more false alarms (17.59 against 11.90). Its test tiles differ from the baseline's, so tile metrics are not a like-for-like comparison.
- These are descriptive. No setting was changed after seeing test results.

Unified PatchCore (Checked): AUPRO@0.3 87.43, pixel AUROC 93.74, tile AUROC 89.45, tile AP 73.89, tile recall 30.3, FA 0.61.

## 4. ZJU-mini (Checked)

| Pattern | PatchCore AUPRO / tile AUROC / recall / FA | RD4AD AUPRO / tile AUROC / recall / FA |
|---|---|---|
| 1 | 88.14 / 97.35 / 86.37 / 25.79 | 93.39 / 97.92 / 90.09 / 40.60 |
| 4 | 85.18 / 97.55 / 88.74 / 27.81 | 89.27 / 95.91 / 75.63 / 9.70 |
| 8 | 79.69 / 94.02 / 74.67 / 10.96 | 81.72 / 89.35 / 0.36 / 5.55 |
| 13 | 74.42 / 92.95 / 73.80 / 24.27 | 75.58 / 91.92 / 69.02 / 23.44 |
| 16 | 77.40 / 87.71 / 2.63 / 5.31 | 73.63 / 82.03 / 3.74 / 5.72 |

The RD4AD pattern 1 bundle has an infinite BatchNorm variance (see the limits below), so its row may change.

## 5. Full ZJU-Leaper per pattern (Log)

The tables for 14 PatchCore and 14 RD4AD patterns run by Member B are in the [progress log](PROGRESS_LOG.md) (2026-12-01) and the [handoff](handoffs/ZAIN_TO_HUZAIMA_REMAINING_ZJU.md). They are not repeated here until the outputs are verified. Tile recall is very low for PatchCore patterns 17, 18 and 19 although ranking metrics are much higher.

## 6. Calibration

The 5 to 20 FA criterion on RAW-FABRID was not met. See [CALIBRATION_ANALYSIS.md](CALIBRATION_ANALYSIS.md).

## 7. Application

A Streamlit front end with three pages: inspect one image, play a roll, show result tables. All tiling, scoring and grading goes through the same `Inspector` used by evaluation.

Smoke test with the PatchCore 1% models, unchanged thresholds, on a laptop CPU:

- Roll 1, five defective test frames: four detected, one missed (`0000005`).
- Rolls 2 to 7, one defective test frame each: detected on 2, 3, 5 and 6; missed on 4 and 7.
- Random noise and a checkerboard raise "unknown fabric". Frames of another roll usually do not.
- About 22 to 45 s per 1792 x 1024 image on an i3-1215U. The 10 s target was not met and was dropped (D-64).
- Peak memory 888 MB with one model.

These few frames show that the app works. They do not measure accuracy.

## 8. Limits

- The pixel scale for uploaded images is assumed. Holes are scored by length, with no hole rule.
- All RAW-FABRID ground-truth roll grades are "Reject", so grade agreement says little.
- Several calibrations rest on fewer than 500 validation tiles.
- RD4AD bundles are saved in float16. Some contain infinite BatchNorm variances, and calibration used the float32 model. Unresolved.
- Ablations that Member A ran on an RTX 5060 Ti, against baselines run on a Kaggle T4, mix hardware and setting effects (D-63).
- The 28 first full-ZJU per-pattern runs finished before the D-63 supplemental confirmation.
- MVTec AD is non-commercial; no MVTec images are in the repository or the app. ZJU-Leaper is used for academic work with citation.
