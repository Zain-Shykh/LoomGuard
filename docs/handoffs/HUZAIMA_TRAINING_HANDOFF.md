# Huzaima Malik · Member A

Huzaima set up and tested the local CUDA/PyTorch environment, investigated RD4AD convergence and FP16 instability, implemented the scoped FP32 frozen teacher and gate-only preparation, integrated and verified the distributed runner, independently checked Hamza's dataset handoff, and verified Zain's artifact transfer. Huzaima owns local RD4AD, result integration, scientific checkpoint review and RD4AD reporting. The [team work plan](../LoomGuard_Team_Work_Plan.md) and [evaluation protocol](../EVALUATION.md) govern the assignments and metrics.

## MVTec complete

All five local RD4AD profiles completed and their canonical and private outputs passed checksum verification. The detached restart skipped carpet and grid and completed leather, tile and wood in 2,441.6 seconds. The earlier interrupted leather attempt remains archived. The five-texture means are 99.3859% image AUROC, 97.8659% pixel AUROC and 94.3551% AUPRO@0.3 with 3.2001 GB peak allocated VRAM and zero skipped FP16 updates across the five profiles. All five calibrations are low-confidence. All three members approved the paired review with the calibration limitation. Both checkpoint files passed and are byte-identical. [Paired scientific review](../MVTEC_GATE_REVIEW.md) | [Promotion commands](../TEAM_TASKS_MEMBER_A.md#verify-both-methods-and-promote-the-checkpoint)

## START AFTER COMBINED MVTec GATE

Use the original full-study pin, the byte-identical gate-only and promoted approvals, and the clean frozen environment at `67fb7f6ca2dec0365b63a7454ffb57b3138b6875`. The full pin SHA-256 is `144a80d3f518a46b0183df1c3b5707627e58e128c89413a07907ca247374d40b`. Use the verified high-resolution tree at `data/RAW_FABRID` and keep all runs on the same local RTX 5060 Ti. Complete the roll and physical-scale checks before later scientific review. [Training-PC runbook](../TRAINING_PC_RUNBOOK.md#part-1-datasets-and-verification-phase-1)

| Order | D-61 job | Profiles | Iterations per profile | Total |
|---|---|---|---:|---:|
| 1 | `raw_fabrid_rd4ad_s0` | `unified`, fit seed 0 | 20,000 | 20,000 |
| 2 | `raw_fabrid_per_fabric_rd4ad` | `Rollo1A` through `Rollo7A` | 5,000 | 35,000 |
| 3 | `raw_fabrid_held_out_rd4ad` | `Rollo1A_held_out` through `Rollo7A_held_out` | 20,000 | 140,000 |
| 4 | `raw_fabrid_per_fabric_rd4ad_it1k` | `Rollo1A` through `Rollo7A` | 1,000 | 7,000 |
| 5 | `raw_fabrid_per_fabric_rd4ad_ov32` | `Rollo1A` through `Rollo7A` | 5,000 | 35,000 |
| 6 | `raw_fabrid_rd4ad_s1`, then `raw_fabrid_rd4ad_s2` | `unified` in each job, fit seeds 1 and 2 | 20,000 | 40,000 |
| | **Total** | **31 profiles** | | **277,000** |

The frozen configs use batch 16, split seed 0, FP16 student with GradScaler and scoped FP32 teacher. On MVTec the training loop measured 6.42 to 6.53 iterations/s, equivalent to 11.8 to 12.0 hours of loop time for this budget. Measured fit wall time including calibration projects to 12.2 to 12.4 hours at the same rate. Plan 13 to 20 hours elapsed for the full queue, with uncertainty from high-resolution RAW-FABRID decoding, repeated input checks, tile evaluation and roll grading. Re-estimate after unified seed 0 completes.

The 29 November checks showed 16,311 MiB VRAM (15,094 MiB free), about 14 GiB available RAM in WSL, 4 GiB swap and 897 GiB free Linux filesystem space. The mounted high-resolution tree uses 4.4 GiB. At roughly 160 MiB per bundle, 31 canonical and 31 private copies need about 9.7 GiB before attempt logs, evaluation output and staging. Allow 15 to 20 GiB of working headroom. The Windows D: volume backing this WSL filesystem had 27.73 GiB free at readiness. Check host-volume free space again before launch. Unified fitting uses eight data-loader workers. MVTec peak allocation is a baseline observation for planning. Measure RAW-FABRID peak RAM, VRAM and evaluation time on the first run.

From development main, print the frozen queue or check current status with no study execution.

```bash
cd "$HOME/projects/LoomGuard"
python3 scripts/run_local_raw_fabrid.py plan
python3 scripts/run_local_raw_fabrid.py status
```

Fresh Member A standard readiness passed on 29 November against the original full pin and promoted gate. All seven scoped split-manifest checks and the wrapper preflight passed. All 31 profiles are pending and the training lock was idle. The commands below reproduce readiness and preflight if the environment changes. Launch remains subject to Huzaima’s separate authorization.

```bash
cd "$HOME/projects/LoomGuard"
source artifacts/private-training-archive/tools/activate-rd4ad.sh
python scripts/distributed_study.py --shared artifacts/distributed/full-shared \
  --owner A --prepare --queue standard --review "$LOOMGUARD_ARCHIVE/logs/frozen-environment.txt" \
  --bundle-location "$LOOMGUARD_ARCHIVE/verified/member-a"
cd "$LOOMGUARD_PROJECT"
python3 scripts/run_local_raw_fabrid.py check
# Execute this launch only after Huzaima authorizes it.
python3 scripts/run_local_raw_fabrid.py start
```

The wrapper verifies the promoted checkpoint and current readiness on launch. It runs one profile at a time in the frozen checkout, skips verified completed outputs, and exports and checksum-verifies each result, bundle, attempt status, logs and split manifest. The runtime log records per-profile fit, fit/evaluation, RAM, VRAM and skipped updates. The worker stops on unexpected errors.

```bash
cd "$HOME/projects/LoomGuard"
runtime=artifacts/private-training-archive/runtime/raw-fabrid
tail -F "$runtime/training.log"                  # live profile and export log
python3 scripts/run_local_raw_fabrid.py status   # current profile, progress, PID and final exit
tail -F "$runtime/gpu.csv"                      # sampled device memory usage and utilization
python3 scripts/run_local_raw_fabrid.py stop     # safe interruption from a separate terminal
cat "$runtime/exit-code.txt"                    # once the worker exits
```

Success is `COMPLETED`, progress `31/31` and exit status `0`. A safe stop records `INTERRUPTED` and exit status `130`. Interrupted fitting or evaluation needs a fresh attempt for that profile. The runner can recover a staged publication. Keep old logs and resolve any canonical/archive conflict before retry. During fitting the runner writes the active profile's attempt and logs under the frozen checkout's `artifacts/distributed/`. Private profiles are verified under `verified/member-a/checksums/raw_fabrid/`.

## START AFTER ZJU-MINI APPROVAL

Huzaima has no ZJU training allocation. Review both five-profile mini sets and the first RAW-FABRID/roll evidence with Zain and Hamza. After explicit owner approval, use the full pin and record the review.

```bash
python scripts/distributed_study.py --shared artifacts/distributed/full-shared \
  --approve-mini --review "$MINI_REVIEW"
```

Distribute the full-study `gate.json` and `mini.json` privately. Verify each member's incoming results and bundles during integration.

## DEFERRED OR OPTIONAL

AITEX is inactive under D-61. The shipped RAW-FABRID patch benchmark is a separate possible study requiring protocol and implementation review. The [assignment ledger](../../configs/studies/distributed/assignments.yaml) is binding.

## Post-training evidence and restoration

Member A’s local workload completed with 36 verified RD4AD result/bundle pairs and 302,000 attempted iterations. See the [scientific review](../MEMBER_A_RD4AD_REVIEW.md), the [verification index](../evidence/member-a/verification-index.csv) and the [RAW-FABRID contribution to Checkpoint 2](../RAW_FABRID_ZJU_MINI_REVIEW.md). The remaining work is coordinator review of the received mini artifacts and authorized execution route, teammate evidence intake, and final study integration and CPU laptop acceptance after those dependencies are met.

The private archive is `artifacts/private-training-archive/` under the development checkout. Member A’s original export root is `verified/member-a/` within it. Its `results/`, `artifacts/`, and `checksums/` trees preserve relative paths. The full machine-readable mapping is `verification/member-a-post-training-2026-12-01/inventory.json` within the archive. Runtime logs and exit status are under `runtime/{mvtec-gate,raw-fabrid}/`. The gate and full pins remain under `incoming/member-b/pins/{gate,full}/`, and the byte-identical promoted gate is in the existing outgoing checkpoint packages. The initial unified PatchCore intake is under `incoming/member-b/raw-fabrid-unified/`.

To verify an export before retrieval, run `sha256sum --check --strict checksums/carpet.sha256` from the Member A export root for MVTec carpet. For RAW-FABRID use the corresponding path under `checksums/raw_fabrid/`, for example `checksums/raw_fabrid/unified/rd4ad_s0/unified.sha256`. The same relative file layout applies to a private destination. Use the inventory’s file list to restore each original into a new isolated export root. If a destination file exists, compare its bytes and stop on disagreement. Preserve the path from the manifest, including the status and original attempt logs. Run the same checksum check inside the destination. Keep canonical development JSONs on the results branch and private model artifacts in the isolated export root.

From the activated frozen source, load the original full pin and promoted gate with `load_pin` and `check_approval`. Use the ledger’s `run.result` and `run.bundle` with `verify_result(run, root / run.result, pin)` and `verify_bundle(run, root / run.bundle, result)` before using a restored pair. Use all three isolated member roots and the approved checkpoints for the final distributed check. Store credentials and private evidence outside Git. The existing archive and frozen copies share the D: backing volume. At review, D: had 21,128,585,216 bytes free (19.68 GiB) and WSL reported 887 GiB available. An independent backup or off-volume restore was not exercised.
