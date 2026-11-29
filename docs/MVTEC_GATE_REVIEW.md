# MVTec combined gate review

**29 November 2026.** All ten MVTec result and bundle pairs are verified. Both methods meet all D-33 mean thresholds, and RD4AD meets the D-59 peak allocation limit. Huzaima, Zain and Hamza approved the combined scientific gate with the low-confidence calibration recorded as a limitation. [Accepted decisions](DECISIONS.md) | [Checkpoint procedure](DISTRIBUTED_TRAINING.md#checkpoint-1-run-both-mvtec-benchmarks)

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

The flags are expected under the MVTec protocol. They require consideration in the paired review and are outside the runner's numerical gate thresholds. The three headline metrics use score rankings and sweeps over the test scores and heatmaps. The saved operating threshold controls binary flags and masks and can affect defect counts and downstream roll grades. MVTec has no roll-grade evidence. The observed false alarms below limit confidence in the operating points even though both methods clear the ranking-based gate. The frozen calibration and thresholds were preserved. [Evaluation code](../scripts/evaluate.py) | [Evaluation protocol](EVALUATION.md)

| Texture | Normal test images | PatchCore false alarms | RD4AD false alarms |
|---|---:|---:|---:|
| Carpet | 28 | 11 | 0 |
| Grid | 21 | 1 | 0 |
| Leather | 32 | 7 | 0 |
| Tile | 33 | 0 | 0 |
| Wood | 19 | 9 | 8 |
| **Total** | **133** | **28** | **8** |

Across the five textures, PatchCore flagged 28/133 normal images (21.05%, 210.53 per 1,000), and RD4AD flagged 8/133 (6.02%, 60.15 per 1,000). All eight RD4AD false alarms came from wood, which flagged 8/19 (42.11%, 421.05 per 1,000).

For all ten runs, the saved test counts matched the original attempt manifests, which contain one resized tile per test image. The manifests match the pinned row digests. The per-profile counts above follow from the exact saved rates and those verified denominators. In the earlier review and progress entry, the RD4AD wood numerator and denominator were both twice the values supported by the original run. Git history shows the doubled counts first appeared in those two documents in the same commit. The available evidence does not establish how the numbers were doubled. The original evaluation outputs and the six headline means are unchanged. [Canonical results](../results/mvtec/per_fabric/) | [Frozen evaluator](https://github.com/Zain-Shykh/LoomGuard/blob/67fb7f6ca2dec0365b63a7454ffb57b3138b6875/scripts/evaluate.py)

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
### Team approval

- **Huzaima Malik (Member A)** directly approved the combined scientific gate with the documented calibration limitation and Zain’s two reporting corrections. Huzaima authorized checkpoint approval and promotion after the scientific, integrity and provenance checks pass.
- **Zain (Member B)** reviewed the paired report at `29f2594`, recomputed all six means from the ten result files, and confirmed they match and pass. His review scope excluded Huzaima’s private RD4AD bundles and logs. He approved the combined gate with low-confidence calibration recorded, requested the two false-alarm corrections, and confirmed that scientific settings and thresholds must stay fixed without using test data for tuning. He approved full-pin promotion once Hamza confirmed, with private delivery and SHA-256.
- **Hamza (Member C)** approved the combined gate, as confirmed by Huzaima in his capacity as team checkpoint coordinator.

The approval covers the combined MVTec checkpoint. D-61 still governs RAW-FABRID and the later ZJU queues. [Decision record](DECISIONS.md) | [Coordinated handoff](TEAM_TASKS_MEMBER_A.md#verify-both-methods-and-promote-the-checkpoint)

## Checkpoint promotion

On 29 November the frozen runner approved all ten canonical pairs against the original gate pin, then approved the same pairs against the original full-study pin after the full-pin receipt passed. Both approval files match byte for byte and each passes its pin’s checkpoint context and ten-result inventory checks. The promoted `gate.json` SHA-256 is `3eefad91c0350d41c0aa13ca43248cc8c4ccb70a39f80fd4cb5469c4a5e5e175`. The checkpoint uses the immutable [scientific review and team approval record](https://github.com/Zain-Shykh/LoomGuard/blob/ccdf24a73f490e4b861cad634a9ba59fa1f08507/docs/MVTEC_GATE_REVIEW.md#team-approval).
