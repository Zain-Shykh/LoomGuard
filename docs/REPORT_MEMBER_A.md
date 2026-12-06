# LoomGuard final report — Member A contribution

Huzaima Malik · 6 December 2026

## 1. Study scope and RD4AD method

LoomGuard evaluates normal-only anomaly detection and localization for fabric inspection. The original matrix contains 171 active profiles: 100 PatchCore and 71 RD4AD. The 14 AITEX cells were intentionally inactive under D-61, giving 185 paths in the canonical ledger. Each active result/model pair was independently verified. Execution ownership was Huzaima 67, Zain 93 and Hamza 11. Huzaima completed 36 originally assigned RD4AD profiles and took over 31 unstarted Zain profiles under D-63: 11 full-ZJU PatchCore profiles and 20 ZJU-mini ablations, five of them RD4AD. The 28 earlier full-ZJU runs preceded the 4 December supplemental go-ahead and are retained with their original chronology. [Disposition](SCIENTIFIC_DISPOSITION.md) · [Historical study](../results/derived/loomguard-study-v1/historical-original.jsonl)

RD4AD uses a frozen ImageNet-pretrained Wide ResNet-50-2 teacher. A bottleneck and reverse decoder learn to reconstruct normal multiscale features. Anomalous regions produce larger teacher–student cosine distances. Under D-62 the teacher runs in FP32 with TF32 disabled within its forward pass, the student trains with FP16 autocast and GradScaler, and cosine loss is computed in FP32. Fits use a fixed iteration budget and retain the final state. Parent images are split before tiling. Training and calibration use normal images only. Tile operating decisions use the heatmap maximum, while the frozen ranking implementation uses its documented tile score. Native 256 × 256 tiles are the industrial default. Explicit resize and overlap ablations change the measurement grid. [Architecture](ARCHITECTURE.md) · [Evaluation protocol](EVALUATION.md)

Zain's [Member B contribution](REPORT_MEMBER_B.md) covers PatchCore and the application. Hamza owns the dataset, split, ZJU methodology and citation sections using the [dataset record](DATASETS.md) and [Member C handoff](handoffs/HAMZA_TRAINING_HANDOFF.md).

## 2. Verification and scientific views

The original matrix retains the historical thresholds and environments. The separately sealed correction covers five MVTec textures, 31 RAW-FABRID and 35 ZJU-Leaper RD4AD profiles. It reused two verified pilots and evaluated 69 additional serialized models. The original result, configuration, saved model and pinned validation/test membership remain traceable. The correction estimates a 1% validation false-alarm operating point on the serialized model, then applies the original and corrected thresholds to identical local test scores. It reused the registered scoring, mask processing and grading rules. This post-study methodological correction retains the original test populations and their separation from threshold selection.

The final **mixed-protocol comparative view** combines 100 original PatchCore and 71 corrected RD4AD measurements. The RD4AD correction ran on the local RTX 5060 Ti. PatchCore retains its original environments. Differences in rank metrics between the historical run and local reproduction are reported separately from the effect of changing the local threshold. The local rankings, including applicable per-fabric fields, agree exactly at the two thresholds. Runtime reflects the actual environments and the boundaries of each timer. [Release schema and reproduction](../results/derived/loomguard-study-v1/README.md) · [Corrected records](../results/derived/loomguard-study-v1/corrected-rd4ad.jsonl) · [Mixed view](../results/derived/loomguard-study-v1/final-comparative.jsonl)

All 71 corrections were independently sealed: 65 passed the historical comparison within protocol and six require review. Zero profiles failed or remained. The detached runner finished at 02:54:43 PKT on 6 December with state `finished_with_review` and exit 1. The original frozen integration also exited 1 because of the two RAW-FABRID criterion misses. The historical summarizer coverage check exited 1 for the two intentionally inactive AITEX method cells; table generation exited 0. The accepted disposition preserves those outcomes. [Recorded states and coverage](../results/derived/loomguard-study-v1/science-summary.json)

## 3. Detection and generalization

### Q1. MVTec AD

The five-texture historical gate remains the approved checkpoint. Original PatchCore and RD4AD macro image AUROC / pixel AUROC / AUPRO@0.30 were 99.18% / 97.24% / 90.88% and 99.39% / 97.87% / 94.36%, respectively. The historical review recorded 28/133 normal images flagged for PatchCore and 8/133 for RD4AD, with RD4AD's flags concentrated in wood (8/19). Corrected RD4AD separately measured 99.3859% / 97.8659% / 94.3551%. Its tile decisions were unchanged across all five textures while the cleaned masks changed in all five. These benchmark ranks do not establish an industrial operating point. [Historical gate](MVTEC_GATE_REVIEW.md) · [Corrected per-texture measurements](../results/derived/loomguard-study-v1/corrected-rd4ad.jsonl)

### Q2–Q4. RAW-FABRID and ZJU-Leaper

The two tables use equal-weight means across matched rolls or patterns, excluding ablations. Unified and group rows use within-fabric slices. AUROC, AUPRO and recall are percentages. FA is normal-tile false alarms per 1,000. RD4AD rows use the corrected measurements and PatchCore rows use the historical measurements.

| RAW-FABRID scope and method | Rolls | Tile AUROC | AUPRO | Recall | FA |
|---|---:|---:|---:|---:|---:|
| Per-roll PatchCore | 7 | 90.77 | 86.70 | 40.77 | 11.90 |
| Per-roll RD4AD | 7 | 88.53 | 84.57 | 41.08 | 7.29 |
| Unified PatchCore | 7 | 90.46 | 86.81 | 31.72 | 0.38 |
| Unified RD4AD, seed 0 | 7 | 90.33 | 85.93 | 42.71 | 1.58 |
| Held-out PatchCore | 7 | 88.74 | 81.85 | 40.49 | 143.38 |
| Held-out RD4AD | 7 | 86.01 | 76.81 | 41.40 | 142.93 |

PatchCore had higher mean detection ranking and localization AUPRO in the per-roll and held-out comparisons. Corrected unified RD4AD had higher macro recall than unified PatchCore, alongside higher false alarms. Held-out false alarms increased sharply for both methods relative to per-roll fitting. RAW-FABRID's retained visual verdict is SAME. Leave-one-roll-out measures transfer among visually similar rolls.

| ZJU-Leaper scope and method | Patterns | Image AUROC | AUPRO | Recall | FA |
|---|---:|---:|---:|---:|---:|
| Per-pattern PatchCore | 19 | 93.73 | 80.24 | 65.16 | 22.64 |
| Per-pattern RD4AD | 19 | 85.03 | 80.77 | 38.85 | 13.71 |
| Group PatchCore | 19 | 91.43 | 76.74 | 55.51 | 18.46 |
| Group RD4AD | 19 | 79.21 | 77.09 | 11.60 | 10.33 |
| Unified PatchCore | 19 | 88.08 | 71.03 | 22.53 | 10.57 |
| Unified RD4AD | 19 | 78.33 | 70.03 | 5.54 | 9.65 |
| Group PatchCore on held-out test patterns | 5 | 90.82 | 74.46 | 56.18 | 22.06 |
| Held-out PatchCore | 5 | 64.96 | 26.18 | 80.26 | 778.69 |
| Group RD4AD on held-out test patterns | 5 | 80.68 | 76.24 | 12.11 | 12.88 |
| Held-out RD4AD | 5 | 66.78 | 41.72 | 58.34 | 564.14 |

The 19 matched patterns use the original five mini baselines plus 14 later per-pattern results. Broader scopes reduced image ranking and AUPRO for both methods. PatchCore had higher macro image AUROC and recall in the per-pattern, group and unified comparisons. RD4AD was slightly ahead on per-pattern and group AUPRO. The five unseen-pattern pairs show lower ranking and localization with higher recall at much higher false-alarm rates. The outcome varies by pattern. Hardware, training budgets, model scope and score distributions constrain causal interpretation. [Matched headline table, historical and mixed views](../results/derived/loomguard-study-v1/matched-headlines.csv)

### Q5. Calibration and operating points

The approved RAW-FABRID unified band was 5–20 FA per 1,000 normal tiles. The original pooled PatchCore headline flagged 3/4,944 normal tiles and detected 216/712 defective tiles (0.61 FA per 1,000). Historical unified RD4AD seed 0 detected 308/712 and flagged 9/4,944 (1.82). Corrected RD4AD detected 298/712 and still flagged 9/4,944 (1.82). Both historical criterion misses are accepted documented limitations, and the corrected RD4AD headline remains below the band. Validation target control does not imply transfer to test-normal tiles. Small normal validation pools contribute 27 retained low-confidence flags across the correction matrix. [Calibration context](CALIBRATION_ANALYSIS.md) · [Per-profile thresholds and counts](../results/derived/loomguard-study-v1/corrected-rd4ad.jsonl)

All 71 thresholds changed, with 38 increases and 33 decreases. Comparing the two local thresholds, 24 profiles changed tile decisions, 66 changed cleaned masks and 31 changed predicted connected-component counts. There were 8,113 tile-decision flips, including 6,883 new flags and 1,230 removed flags. Dice and IoU each rose in 26 profiles, fell in 34 and tied in 11. Pixel overlap against ground truth pools pixels within the evaluated defective tiles under the frozen protocol. The table counts profile evaluations, which can share test images.

| Dataset | Profiles | Tile-decision flips | Profiles with changed masks |
|---|---:|---:|---:|
| MVTec AD | 5 | 0 | 5 |
| RAW-FABRID | 31 | 1,803 | 29 |
| ZJU-Leaper | 35 | 6,310 | 32 |

![Profiles with changed tile decisions, masks and component counts, and summed tile-decision flips by dataset](../results/derived/loomguard-study-v1/operating-point-effects.png)

Flagged and finite groups changed tile decisions in 20/26 and 4/45 profiles and masks in 25/26 and 41/45. Each group included three historical discrepancies. Their median absolute relative threshold changes were 2.67718% and 0.009272%. Dataset, regime and model allocation can confound these descriptive differences. Methodological consistency improved while operating performance moved in both directions. [Quantitative correction summary](../results/derived/loomguard-study-v1/science-summary.json)

### Q6. Grading and failure cases

RD4AD local grade agreement rose from 46/49 to 47/49 evaluated roll entries. The seven physical rolls appear in multiple experimental entries. The reference grades are all Reject, and component counts and normalized points vary even among correct grade labels.

| Corrected RD4AD case | Defective tiles detected | Normal tiles flagged | Localization or grading consequence |
|---|---:|---:|---|
| RAW-FABRID held-out Rollo7A, threshold 1.54346633 → 0.14300127 | 0/94 → 94/94 | 0/634 → 634/634 | Predicted components 0 → 26 versus 44 reference. Grade A → Reject, matching the reference. Cleaned masks changed on 47,707,706/47,710,208 pixels. |
| RAW-FABRID held-out Rollo6A | 53/53 → 20/53 | 668/731 → 0/731 | Dice 0.438223 → 0.294525. Predicted components 2,088 → 30. |
| ZJU-Leaper unified, threshold 2.025754 → 0.399001 | 0/16,289 → 930/16,289 | 0/110,307 → 1,140/110,307 | Corrected pooled recall 5.71% and FA 10.33. The numerical warning and historical review flag remain. |

Rollo7A illustrates that matching the Reject grade can coexist with classifying every normal tile as defective. Rollo6A trades much lower false alarms and fewer predicted regions for missed defects and lower Dice. Unified ZJU RD4AD recovers limited detection at the corrected operating point and still misses about 94% of defective tiles. The retained mask counts and grading table supply the quantitative evidence. Approved image panels for these cases were unavailable for this release. The project's Phase 5 requirement for at least three failure-case images per method remains open. [Local metrics, masks and counts](../results/derived/loomguard-study-v1/corrected-rd4ad.jsonl) · [Grading table](../results/derived/loomguard-study-v1/grading.csv) · [Phase 5 criteria](IMPLEMENTATION_PLAN.md#phase-5-cross-fabric-study)

### Q7. Ablations and seed sensitivity

Each RAW-FABRID ablation uses seven matched baseline rolls. PatchCore's 1% coreset changed mean tile AUROC by +0.13 percentage points and AUPRO by +0.08, reducing the bank by about 46,501 patches per roll. The 25% variant increased the bank by about 77,502 patches, with +0.19 points tile AUROC and −0.37 points AUPRO. Training on 50 or 200 tiles versus 600 changed tile AUROC by −1.01 or −0.21 points. The RD4AD 1k versus 5k iteration variant gained 0.90 points in tile AUROC and lost 0.39 in AUPRO, with a +1.16-point corrected macro recall difference. Fit time across those seven same-device baseline/variant pairs was 5,807.21 versus 1,183.50 seconds. The 32-pixel overlap variants raised AUPRO by 3.49 points for PatchCore and 0.78 for RD4AD. They change the test grid and denominators, so effects include the tiling policy. All seven RD4AD overlap model hashes matched their baseline hashes.

Each ZJU-mini ablation uses the five original mini baselines. The PatchCore 1% and 25% coresets changed image AUROC by +0.14 and +0.13 points and AUPRO by +1.06 and −0.42. Whole-image resize to 256 increased mean image AUROC by 0.55 points for PatchCore and 1.65 for RD4AD. It changed the tile and pixel grid. RD4AD resize recall improved on pattern8 and deteriorated on pattern16 in the historical comparison. The D-63 ablations and their T4 baselines mix setting and environment effects, precluding controlled same-device runtime conclusions.

| RAW-FABRID unified RD4AD seed | Tile AUROC (%) | Defective tiles detected, historical → corrected | Normal tiles flagged, historical → corrected |
|---|---:|---:|---:|
| 0, headline | 89.24 | 308/712 → 298/712 | 9/4,944 → 9/4,944 |
| 1 | 84.67 | 358/712 → 256/712 | 53/4,944 → 9/4,944 |
| 2 | 89.79 | 310/712 → 311/712 | 10/4,944 → 10/4,944 |

Seed 1 had the only historical rate in the band and the weakest ranking of the three. Its corrected recall and false alarms both declined. Seed 0 remains the registered headline. [Paired ablation deltas](../results/derived/loomguard-study-v1/paired-ablations.csv) · [Per-seed measures](../results/derived/loomguard-study-v1/corrected-rd4ad.jsonl)

## 4. Historical reproduction and saved-state integrity

| Historical review profile | Difference at the original threshold or in historical ranking |
|---|---|
| ZJU per-pattern pattern13 | 142 → 143 false-positive tiles out of 6,058 |
| ZJU per-pattern pattern15 | 37 → 36 out of 5,356 |
| ZJU per-pattern pattern4 | 45 → 44 out of 4,638 |
| ZJU held-out pattern15 | Image AP −0.000111702 |
| ZJU group4 | Pattern15 image AP −0.000118584 |
| ZJU unified | Pattern11 image AUROC +0.000117615. Pattern15, pattern5 and pattern8 image AP −0.000108086, +0.000118230 and −0.000129767. Pattern8 tile AP −0.000113821. |

The three counts each differ by one net normal tile, exceeding the original exact-count tolerance of zero. The other three profiles have seven AP or AUROC changes with absolute differences from 0.0001081 to 0.0001298, exceeding the original 0.0001 tolerance on a 0–1 scale. Original model and split fingerprints and historical test denominators matched. Local ranking deltas between the two thresholds were zero. The original example-level T4 score vectors are unavailable. Hardware and software differences are plausible contributors, and the exact cause remains unresolved. [Allowlisted diagnostic details](../results/derived/loomguard-study-v1/historical-discrepancies.json)

The historical runner wrote an FP16 student snapshot, including floating-point BatchNorm buffers, and calibrated the live FP32 model. The evaluator used the reloaded serialized model. Forty-five saved RD4AD states were finite. The other 26 contained 4,490 positive infinities across 51 tensors. The corrected protocol calibrates and evaluates the same serialized state. The original pre-save FP32 state was unavailable. The saved state cannot establish whether the values arose before or during conversion, and the underlying values remain unrecovered. Controlled diagnostics showed affected channels can emit their learned affine bias. The exact tensor names and per-tensor counts are retained in the [numerical inventory](../results/derived/loomguard-study-v1/numerical-warnings.json).

ZJU-mini pattern1 remains flagged at `decoder.d3.0.short.1.running_var`. Its corrected threshold moved from 0.23053749 to 0.23093884, changing 33,242 cleaned pixels. Dice moved from 0.688305 to 0.688071 and IoU from 0.524744 to 0.524473. The original `mini.json` remains the historical approval, as does the original MVTec `gate.json`. [Corrected profile table](../results/derived/loomguard-study-v1/corrected-rd4ad.jsonl)

## 5. Execution, limitations and reproducibility

Huzaima's training PC used a Ryzen 7 7700, 32 GB DDR5, and an RTX 5060 Ti with 16 GB nominal VRAM under Windows/WSL Ubuntu. The recorded local environment used Python 3.12.3, PyTorch 2.11.0+cu128, torchvision 0.26.0+cu128 and CUDA 12.8. The T4 runs with recorded software used Python 3.13.16, PyTorch 2.11.0+cu130 and CUDA 13.0. The early MVTec PatchCore rows record a reported T4 environment with less software detail.

The 36 originally assigned profiles took about 13 h 58 min across successful RAW-FABRID and MVTec wrappers, with 302,000 attempted RD4AD updates, three logged scaler skips and about 3.20 GiB peak PyTorch allocated VRAM. The 31-profile D-63 transfer elapsed 12 h 44 min on the calendar, with 39,126.31 s summed successful fit/evaluation wall time and a 3.234 GiB fit allocation peak. Power and monitor disruptions interrupted two evaluations. Recovery verified and reused their original completed fits. The final correction elapsed about 5 h 44 min from launch to completion, including its report recovery. Its duration describes serialized calibration, evaluation and verification rather than training. Report rendering resumed from sealed evidence after a plotting dependency failure. [Execution environment and training runbook](DISTRIBUTED_TRAINING.md) · [Per-profile original resources](../results/derived/loomguard-study-v1/historical-original.jsonl)

The private archive retains original and corrected evidence, with the frozen source and approval identities. The preservation audit covered 171 original pairs and 1,224 paths. The public reproduction procedure rebuilds or checks tables from existing records without models, dataset inference or training. A research reproduction from source requires authorized private inputs and the recorded environment. The original and corrected scoring environments and measured launch-to-completion correction time are recorded in the release. [Run state and timing](../results/derived/loomguard-study-v1/science-summary.json) The local demo has separate acceptance, including real-sample parity, grade and wrong-fabric behavior. Grading extrapolates under assumed scale for uploads and lacks a separate hole rule. Dataset rights and access follow the existing [dataset documentation](DATASETS.md). ZJU use is within the recorded private academic scope, while the original owners' permission email remains unavailable for independent review.

The repository records a written report, a reproducible repository and a Streamlit demo. Team integration still needs the final course format or rubric, citations and dataset review, independently checked evidence rows, and the required failure-case panels or an agreed disposition. Codex assisted with evidence processing and preparation of this contribution.
