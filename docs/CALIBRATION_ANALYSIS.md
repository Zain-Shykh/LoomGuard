# RAW-FABRID calibration: why the false-alarm band was missed

> Final disposition: both historical unified runs missed the 5–20 band. The separately corrected RD4AD headline remains at 1.82 false alarms per 1,000. See the [final report](REPORT_MEMBER_A.md#q5-calibration-and-operating-points) and [D-68](SCIENTIFIC_DISPOSITION.md) for the completed comparison. The earlier draft follows.

Draft by Member B, 2026-12-05. Not yet reviewed by the team. The Phase 4 criterion (5 to 20 false alarms per 1,000 normal test tiles, for both methods) is **not met**. `IMPLEMENTATION_PLAN.md` asks for the cause to be analysed and written up in that case. No threshold or setting was changed.

## Measured

**RD4AD** (Member A's review, PR #2, not merged): of 31 profiles, 8 are in band, 18 below and 5 above. Unified seed 0: 1.82. These numbers may change because of the FP16 problem described below.

**PatchCore**: unified 0.61 (progress log, 2026-11-30). Per-roll `patchcore_cr1`, the bundles the app uses, from version 7 of the Kaggle notebook:

| Roll | Validation tiles | False alarms / normal test tiles | Per 1,000 | Tile recall |
|---|---:|---:|---:|---:|
| 1 | 280 | 3 / 531 | 5.6 | 36.8% |
| 2 | 224 | 24 / 629 | 38.2 | 56.7% |
| 3 | 140 | 0 / 152 | 0.0 | 18.2% |
| 4 | 392 | 10 / 1904 | 5.3 | 46.1% |
| 5 | 196 | 15 / 363 | 41.3 | 73.7% |
| 6 | 392 | 4 / 731 | 5.5 | 62.3% |
| 7 | 700 | 0 / 634 | 0.0 | 0.0% |

Three rolls are in band, two below and two above. The PatchCore 10 percent (headline) per-roll and held-out values were not checked for this draft.

## Cause 1: few validation tiles

`tau` is the `ceil((n + 1) * 0.99)`-th smallest validation score. If validation and test tiles were independent draws from one distribution, the true false-alarm rate of that `tau` would still vary from fit to fit, following Beta(n + 1 - k, k):

| Validation tiles n | Expected per 1,000 | 95% interval | Chance of landing in 5 to 20 |
|---:|---:|---|---:|
| 140 | 7.1 | 0.2 to 26.1 | 44% |
| 196 | 5.1 | 0.1 to 18.6 | 35% |
| 280 | 7.1 | 0.9 to 19.7 | 57% |
| 392 | 7.6 | 1.6 to 18.3 | 67% |
| 700 | 10.0 | 4.0 to 18.6 | 92% |
| 2324 | 9.9 | 6.3 to 14.3 | 100% |

So with six of the seven per-roll calibrations under 500 tiles, several misses are expected from sample size alone. At n = 140, `tau` is simply the largest validation score. The measured rate also has its own sampling noise on a small test pool.

## Cause 2: validation and test scores differ

Sample size does not explain everything:

- Unified calibration has 2,324 validation tiles, yet gives 0.61 (PatchCore) and 1.82 (RD4AD) per 1,000, far below its interval.
- Roll 2 (38.2) and roll 5 (41.3) are above the upper end of their intervals.
- Roll 7 has 700 tiles and no false alarms, with 0% recall: its `tau` (2.96) is far above both normal and defective test tiles.
- Held-out profiles reach 273 (roll 1) and 914 (roll 6) per 1,000 with RD4AD, where the calibration rolls do not include the tested roll.

Normal test tiles and normal validation tiles therefore do not behave as draws from one distribution. Likely reasons are that tiles from one frame are correlated, so the effective sample is smaller than the tile count, and that frames or rolls differ in appearance. This is an interpretation: per-tile test scores were not exported, so it has not been tested.

## Consequences for the report and the app

- Report ranking metrics (tile AUROC, AUPRO) separately from behaviour at `tau`. Roll 7 ranks well and detects nothing at `tau`.
- Do not claim a 1% false-alarm rate. State the measured rates.
- The app already warns when a bundle has fewer than 500 validation tiles. The roll 7 bundle shows no warning although its recall was 0%.

## FP16 problem affecting RD4AD

`RD4AD.save` stores the student in float16. A BatchNorm running variance above 65,504 becomes infinite. `scripts/fit.py` calibrates with the float32 model in memory, while evaluation and the app load the saved file, so for an affected bundle `tau` and the scored model differ. Member A reports 24 affected bundles; Member B confirmed one (ZJU-mini pattern 1, `decoder.d3.0.short.1.running_var`). Whether RAW-FABRID RD4AD bundles are affected has not been checked here. The team has not decided how to handle it.
