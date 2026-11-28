# MVTec combined gate review

**28 November 2026.** All ten MVTec result and bundle pairs are verified. Both methods meet all D-33 mean thresholds, and RD4AD meets the D-59 peak allocation limit. The combined checkpoint awaits recorded team sign-off on the paired results and calibration findings. The gate-only and full-study approval files are both pending. [Accepted decisions](DECISIONS.md) | [Checkpoint procedure](DISTRIBUTED_TRAINING.md#checkpoint-1-run-both-mvtec-benchmarks)

## Benchmark results

Metrics are percentages. Runtime columns are wall-clock seconds. Fit includes calibration as measured by the fit script. The evaluation column is the outer fit/evaluate duration minus the measured fit time, so it includes process startup, input setup and write overhead. The saved logs contain evaluation metrics and lack a separate evaluation wall-clock timer. VRAM is peak allocated GPU memory reported by the fit. PatchCore has no optimizer updates.

| Texture | Method | Image AUROC | Pixel AUROC | AUPRO@0.3 | Fit s | Eval + overhead s | Peak VRAM GB | Skipped updates | Calibration |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| Carpet | PatchCore | 98.796148 | 99.023445 | 94.647472 | 41.10 | 34.23 | 0.798 | N/A | Low (28) |
| Grid | PatchCore | 98.329156 | 97.898366 | 89.497680 | 42.23 | 31.75 | 0.810 | N/A | Low (26) |
| Leather | PatchCore | 100.000000 | 99.271358 | 96.928466 | 31.71 | 33.41 | 0.798 | N/A | Low (25) |
| Tile | PatchCore | 100.000000 | 96.097959 | 86.145068 | 30.72 | 35.71 | 0.816 | N/A | Low (23) |
| Wood | PatchCore | 98.771930 | 93.885758 | 87.205166 | 33.57 | 27.98 | 0.810 | N/A | Low (25) |
| Carpet | RD4AD | 98.595506 | 99.002566 | 95.750436 | 805.55 | 17.38 | 3.200 | 0 | Low (28) |
| Grid | RD4AD | 100.000000 | 99.291755 | 97.578906 | 802.61 | 11.39 | 3.200 | 0 | Low (26) |
| Leather | RD4AD | 100.000000 | 99.457272 | 98.443116 | 798.93 | 16.93 | 3.200 | 0 | Low (25) |
| Tile | RD4AD | 99.386724 | 95.904527 | 88.145873 | 790.79 | 14.32 | 3.200 | 0 | Low (23) |
| Wood | RD4AD | 98.947368 | 95.673593 | 91.857347 | 795.02 | 12.82 | 3.200 | 0 | Low (25) |

The frozen runner averages the stored values across all five textures using image AUROC for D-33. We applied the thresholds to the original values before display rounding. Individual textures can fall below the mean criterion. The smallest margin is PatchCore AUPRO at 0.184770428830 percentage points. [Canonical results](../results/mvtec/per_fabric/) | [Runner](../scripts/distributed_study.py)

| Method | Metric | Achieved % | Minimum % | Margin, percentage points |
|---|---|---:|---:|---:|
| PatchCore | Image AUROC | 99.179446744201 | 97.9 | +1.279446744201 |
| PatchCore | Pixel AUROC | 97.235377399807 | 96.6 | +0.635377399807 |
| PatchCore | AUPRO@0.3 | 90.884770428830 | 90.7 | +0.184770428830 |
| RD4AD | Image AUROC | 99.385919685151 | 98.5 | +0.885919685151 |
| RD4AD | Pixel AUROC | 97.865942690466 | 96.7 | +1.165942690466 |
| RD4AD | AUPRO@0.3 | 94.355135886646 | 92.0 | +2.355135886646 |

RD4AD peak was 3.2000575065612793 GB on every profile, 7.799942493438721 GB below the strict 11 GB limit. RD4AD used the local RTX 5060 Ti and PatchCore used the Kaggle Tesla T4. RD4AD peak fit RAM was 2.154 to 2.168 GB and PatchCore 2.376 to 2.642 GB. RD4AD covered 25,000 configured iterations. The detached restart verified the earlier carpet and grid outputs and completed leather, tile and wood in 2,441.6 seconds overall with exit status 0.

## Calibration and numerical stability

The pinned attempt manifests confirm 28, 26, 25, 23 and 25 normal validation images for carpet, grid, leather, tile and wood. Every image contributes one resized tile. Validation parents were disjoint from both train and test. The calibration code flags any fewer than 500 tiles. At the fixed 1% target and these sample sizes, the quantile rule selects the largest normal validation score for each profile in both methods. [Split protocol](EVALUATION.md#42-per-dataset) | [Calibration code](../loomguard/eval/calibrate.py)

The flags are expected under the MVTec protocol. They require consideration in the paired review and are outside the runner's numerical gate thresholds. The three headline metrics use score rankings and sweeps over the test scores and heatmaps. The saved operating threshold controls binary flags and masks and can affect defect counts and downstream roll grades. MVTec has no roll-grade evidence. RD4AD wood registered 421.05 false alarms per 1,000 normal test images (16 of 38), while the other four RD4AD profiles registered zero. This limits confidence in the operating point even though the ranking metrics clear the gate. The frozen calibration and thresholds were preserved. [Evaluation code](../scripts/evaluate.py) | [Evaluation protocol](EVALUATION.md)

Every accepted RD4AD profile used batch 16, split seed 0, fit seed 0, the approved FP16 student with GradScaler and scoped FP32 teacher, and all 5,000 iterations. Logs recorded zero skipped FP16 updates. Each curve has 50 logged points, finite recorded values and a final row at iteration 5,000.

| RD4AD texture | Final train loss | Final validation loss | Training iterations/s |
|---|---:|---:|---:|
| Carpet | 0.064497 | 0.172976 | 6.423971 |
| Grid | 0.054280 | 0.076551 | 6.434095 |
| Leather | 0.056190 | 0.145231 | 6.474960 |
| Tile | 0.081524 | 0.263177 | 6.526752 |
| Wood | 0.066818 | 0.183260 | 6.503732 |

Leather's earlier `attempt-_u85q7dh` retains its pinned manifest and `KeyboardInterrupt` fit log. It produced no evaluation or result. The independently completed `attempt-ibb_zioj` supplied the single leather row used in the review.

## Artifact verification and sign-off

- Frozen source `67fb7f6ca2dec0365b63a7454ffb57b3138b6875` was clean for training code and configuration. Each result matched the original source, exact configuration fingerprint, pinned MVTec tree and split manifest, and its trial identity.
- Both installed dataset pins are byte-identical to the received originals. Both pins give the same ten MVTec identities. The original protocol and result hashes are unchanged.
- All ten canonical pairs and their private copies passed runner provenance and content verification. The review checked their passed attempt status, saved effective config, original fit and evaluation logs, split manifest, calibration, fit metrics, model weights and bundle provenance. PatchCore originals remain in private saved batches v1 through v3, and RD4AD has five private checksum manifests. Each of the ten archived models also loaded successfully on CPU with the frozen model loader.
- Team sign-off on the combined review is outstanding. After it is recorded, Huzaima can run both approvals against the originals, compare the approval bytes and distribute the verified full-study checkpoint privately. Zain will need fresh scoped readiness for RAW-FABRID and authorized access for ZJU-mini. Hamza's 11-profile allocation requires ZJU-mini approval and the separate recorded full-ZJU go-ahead. [Coordinated handoff](TEAM_TASKS_MEMBER_A.md#verify-both-methods-and-promote-the-checkpoint)
