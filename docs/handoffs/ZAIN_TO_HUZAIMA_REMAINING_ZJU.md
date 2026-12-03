# Handoff: Member B's remaining ZJU-Leaper training to Member A

Prepared 2026-12-03 by Member B (Zain) for Member A (Huzaima). It is written so that an assistant with no earlier context can follow it. The reason for the handoff: Member B's weekly Kaggle GPU quota is nearly used up (about 2 h left when last read). Huzaima would run the work on the local RTX 5060 Ti.

**Member B's training is not finished.** 31 profiles have not been started.

## 1. Rules

- Run every job from a clean checkout of `67fb7f6ca2dec0365b63a7454ffb57b3138b6875`. Do not change `configs/`, `loomguard/`, `scripts/` or `pyproject.toml`.
- Do not change seeds, coreset ratios, iteration budgets, precision, splits or thresholds. Do not tune on test results.
- Do not run `--pin-datasets`, `--approve-gate` or `--approve-mini`. The three shared files already exist.
- Do not pass `--aitex-approval`. AITEX is excluded (D-61).
- Keep ZJU-Leaper, model bundles and the handoff zip private. This repository is public.

## 2. Settle these before launching

**Update 2026-12-04:** Zain recorded his approval in [D-63](../DECISIONS.md): the move (item 1), the ablation amendment (item 4) and the supplemental D-61 confirmation (Zain's part of item 2). Still open: agreement from Huzaima and Hamza, A's coordinator check, and the dataset authorization (item 3). The copy of this document inside the zip predates this update.

| # | Open item | Needed for |
|---|---|---|
| 1 | Recorded team approval to move these unstarted profiles from B to A ([runbook, "Export, retry and rebalance"](../DISTRIBUTED_TRAINING.md#export-retry-and-rebalance)) | all 31 |
| 2 | A's coordinator check of `mini.json`, the ten results and bundles, and Zain's D-61 confirmation against the RAW-FABRID review (PR #2). Zain has not recorded that confirmation yet. The 28 finished full-ZJU runs started before this review. | all 31, and the finished 28 |
| 3 | A private record of the ZJU-Leaper owners' permission that covers Huzaima's use | all 31 |
| 4 | An amendment to D-61 point 3 (an ablation runs on the same machine as its baseline). The baselines of the 20 ZJU ablations ran on Kaggle T4. | the 20 ablations only |

If item 4 is not approved, run only the 11 profiles. Member B can run the 20 ablations on Kaggle after the weekly quota resets.

The runner does not enforce items 1 to 4. It would start without them, so check them yourself.

## 3. What remains

### Part 1: 11 full ZJU PatchCore profiles (queue `zju_full`)

| Job ID in the revised plan | Profiles |
|---|---|
| `zju_held_out_patchcore_a` | `pattern3_held_out`, `pattern7_held_out`, `pattern12_held_out`, `pattern15_held_out`, `pattern19_held_out` |
| `zju_per_group_patchcore_a` | `group1` to `group5` |
| `zju_unified_patchcore_a` | `unified` |

### Part 2: 20 ZJU mini ablations (stage `ablation`, queue `mini`), only with item 4

Each job has the profiles `pattern1`, `pattern4`, `pattern8`, `pattern13`, `pattern16`.

| Job ID in the revised plan | Baseline it is compared with |
|---|---|
| `zju_mini_patchcore_cr1_a` | ZJU-mini PatchCore |
| `zju_mini_patchcore_cr25_a` | ZJU-mini PatchCore |
| `zju_res256_patchcore_a` | ZJU-mini PatchCore |
| `zju_res256_rd4ad_a` | ZJU-mini RD4AD |

Member C's 11 full ZJU RD4AD profiles are **not** part of this handoff.

## 4. Zip contents (`loomguard_handoff_B_to_A.zip`)

| Path in the zip | What it is |
|---|---|
| `shared/datasets.json` | full-study pin, SHA-256 `144a80d3f518a46b0183df1c3b5707627e58e128c89413a07907ca247374d40b` |
| `shared/gate.json` | MVTec gate approval, SHA-256 `3eefad91c0350d41c0aa13ca43248cc8c4ccb70a39f80fd4cb5469c4a5e5e175` |
| `shared/mini.json` | ZJU-mini approval, SHA-256 `a96b7a0780860f6dd97d1ab0840941ecf4a8183e972cc6712500dca49c5631df` |
| `plans/assignments-A-takeover-11.yaml` | revised ledger: moves Part 1 only |
| `plans/assignments-A-takeover-31.yaml` | revised ledger: moves Parts 1 and 2 (needs item 4) |
| `zju_mini_export/` | Member B's ten ZJU-mini results, ten model bundles, attempt logs, `MANIFEST.sha256` |
| `HANDOFF.md` | copy of this document |

Not in the zip:

- **The ZJU-Leaper dataset.** You need an authorized copy with exactly 213,400 files. Ask Zain for access to the private Kaggle dataset, or use Hamza's original copy. `--prepare` checks the content digest `c2d7b294f2d4c32ccdc0c4d59b5377ac23c3bc69357e5bdf3ea7de73e72995d0`.
- **The 28 finished full-ZJU result files and bundles.** They are in Zain's private Kaggle notebook outputs: `loomguard-zju-full-pc` (14 PatchCore, 2.93 GB), `loomguard-zju-full-rd4ad-a` (7 RD4AD, 1.32 GB), `loomguard-zju-full-rd4ad-b` (7 RD4AD, 1.32 GB). They are needed for integration, not for the 31 runs.
- **RAW-FABRID PatchCore result files and bundles.** They are in the private notebook `loomguard-standard-patchcore` (versions 5, 6, 7). Version 7 includes the `patchcore_cr1` bundles for the app.

The revised plans keep every config, profile and result path. Only the `job_id` (suffix `_a`) and `owner` of moved jobs differ. On 2026-12-03 both plans passed `--validate` in the frozen checkout, selected 11 and 31 profiles for owner A, and accepted the existing `gate.json` and `mini.json`. No training was run with them.

## 5. Setup and run (WSL Ubuntu)

```bash
unzip loomguard_handoff_B_to_A.zip -d ~/loomguard_handoff
(cd ~/loomguard_handoff && sha256sum -c --quiet SHA256SUMS)
(cd ~/loomguard_handoff/zju_mini_export && sha256sum -c --quiet MANIFEST.sha256)

cd <frozen checkout>                      # git rev-parse HEAD must print 67fb7f6c...
git status --porcelain -- configs loomguard scripts pyproject.toml   # must print nothing
mkdir -p data artifacts/distributed/full-shared artifacts/distributed/shared
ln -s <path to ZJU-Leaper, the folder containing Images> data/ZJU-Leaper
cp ~/loomguard_handoff/shared/*.json artifacts/distributed/full-shared/
cp ~/loomguard_handoff/plans/*.yaml artifacts/distributed/shared/
```

If a `datasets.json` or `gate.json` is already there, compare the SHA-256 values and keep your file if they match.

Choose one plan and use it for every command below:

```bash
SH="--shared artifacts/distributed/full-shared"
PLAN="--plan artifacts/distributed/shared/assignments-A-takeover-11.yaml"   # or -31.yaml after item 4

python scripts/distributed_study.py $PLAN $SH --validate
python scripts/distributed_study.py $PLAN $SH --owner A --queue zju_full --dry-run     # 11 profiles

python scripts/distributed_study.py $PLAN $SH --owner A --prepare --queue zju_full \
  --review "<your setup evidence and the approval reference>" --bundle-location "<your private storage root>"
python scripts/distributed_study.py $PLAN $SH --owner A --stage study --queue zju_full
```

Part 2, only with the 31 plan:

```bash
python scripts/distributed_study.py $PLAN $SH --owner A --prepare --queue mini \
  --review "<your setup evidence and the D-61 amendment reference>" --bundle-location "<your private storage root>"
python scripts/distributed_study.py $PLAN $SH --owner A --stage ablation --queue mini
```

Behaviour to expect:

- `--prepare` replaces your earlier readiness record (`artifacts/distributed/ready-A.json`). Prepare again before returning to another queue. Do not do this while another run is active.
- Keep one runner active at a time.
- An interrupted profile restarts from the beginning. A verified finished profile is skipped when you rerun the command.
- To run one profile: `--owner A --job zju_held_out_patchcore_a --profile pattern3_held_out`.
- Logs: `artifacts/distributed/attempts/<attempt>/fit.log` and `evaluate.log`.

## 6. Time, memory and disk

These come from Kaggle T4 runs. Nothing was measured on the RTX 5060 Ti.

- ZJU-mini PatchCore: fit 3.3 to 4.3 min, about 17 to 26 min per profile in total, peak RAM 4.7 GB, peak VRAM 1.47 GB.
- ZJU-mini RD4AD: fit about 30 min, about 35 to 39 min per profile, peak VRAM 3.2 GB.
- Full per-pattern PatchCore: 12 to 28 min per profile.
- Part 1 (11 profiles): rough estimate 10 to 14 h. The group, unified and held-out runs are larger than anything measured, so re-estimate after the first one. Watch RAM on `unified`.
- Part 2 (20 profiles): rough estimate 5 to 8 h.
- Disk: about 7 GB for ZJU-Leaper, and roughly 200 MB per bundle for each copy you keep.

## 7. Finished by Member B

| Set | Profiles | Where the numbers are |
|---|---:|---|
| MVTec PatchCore gate | 5 | `results/mvtec/` (committed), [gate review](../MVTEC_GATE_REVIEW.md) |
| RAW-FABRID PatchCore study and ablations | all assigned | [progress log](../PROGRESS_LOG.md) |
| ZJU-mini PatchCore and RD4AD | 10 | zip, `zju_mini_export/results/`; [progress log](../PROGRESS_LOG.md) |
| Full ZJU per-pattern PatchCore | 14 | [progress log](../PROGRESS_LOG.md) |
| Full ZJU per-pattern RD4AD, first batch (patterns 2, 3, 5, 6, 7, 9, 10) | 7 | [progress log](../PROGRESS_LOG.md) |
| Full ZJU per-pattern RD4AD, second batch | 7 | table below |

Second RD4AD batch, read from the Kaggle log (16,740 s). The result files have not been downloaded or verified here. Values are percent, except false alarms per 1,000 normal tiles.

| Pattern | AUPRO@0.3 | Pixel AUROC | Tile AUROC | Tile AP | Tile recall | False alarms |
|---|---:|---:|---:|---:|---:|---:|
| 11 | 75.15 | 91.44 | 81.84 | 34.58 | 0.00 | 7.94 |
| 12 | 79.53 | 93.31 | 88.41 | 45.50 | 0.69 | 8.23 |
| 14 | 82.86 | 95.40 | 81.49 | 28.35 | 1.71 | 10.86 |
| 15 | 71.05 | 86.91 | 85.63 | 64.36 | 35.55 | 6.91 |
| 17 | 76.51 | 86.64 | 75.95 | 27.46 | 0.00 | 9.40 |
| 18 | 58.00 | 76.87 | 70.76 | 23.56 | 0.67 | 1.79 |
| 19 | 74.66 | 86.98 | 77.36 | 29.61 | 2.53 | 6.34 |

Known limitation to report, not to tune: tile recall is very low on several patterns (RD4AD 10, 11, 17 and PatchCore 17, 18, 19 among them) although ranking metrics are higher.

## 8. What to send back

For each finished profile keep the canonical result JSON, the whole bundle directory, `status.json`, `fit.log`, `evaluate.log` and the manifest CSV, as in the runbook. Tell Zain and Hamza which plan you used. Integration (`--check-integration`) must be run with the same `--plan`.
