# Status from Zain (Member B) to Huzaima (Member A), 2026-12-05

Everything done on my side while you were training, what the results were, what is left, and what I need from you. It is written so that you, or an assistant with no earlier context, can plan from it.

## 1. Summary

- My training share is finished apart from the 31 profiles I transferred to you (D-63), which you report as complete.
- The app is built and works with the real PatchCore models. It is **not deployed**.
- You report all 171 active result/model pairs verified, with only the two RAW-FABRID false-alarm misses failing the integration check. I have not verified this myself.
- The project is **not finished**. See section 6.

## 2. What I did while you were training

1. Handed my remaining ZJU runs to you: [handoff](ZAIN_TO_HUZAIMA_REMAINING_ZJU.md), D-63, bundle zip rebuilt and split after your copy arrived corrupted.
2. Recorded your and Hamza's agreement to D-63, as I relayed it. The quoted agreement does not mention the 28 earlier full-ZJU runs.
3. Gave your Kaggle account view access to my four private notebooks (standard PatchCore, full-ZJU PatchCore, two full-ZJU RD4AD).
4. Tested the app with the seven RAW-FABRID PatchCore 1% bundles (section 3).
5. Recorded D-64: the 10-second inference target is not achieved and is dropped.
6. Recorded D-65: deploy only if completely free.
7. Wrote drafts: [calibration analysis](../CALIBRATION_ANALYSIS.md) and [my report sections](../REPORT_MEMBER_B.md).
8. Passed the clean-clone install check.

All of this is on `main`. The progress log has the dated entries.

## 3. App: what is built and how it tested

**Built.** Streamlit, three pages: inspect one image (heatmap, mask, defect list, points, grade, sensitivity slider), roll stream, results tables. Upload validation, bundle download and caching, unknown-fabric warning. All scoring and grading goes through `Inspector`.

**Changes since you last saw it.**

- Fixed a crash on the Results page when only ablation results exist.
- Added four unmodified RAW-FABRID sample images (CC BY 4.0, credited), including one the model misses.
- The app now keeps one model in memory at a time.
- Added `app/requirements.txt` for Streamlit Community Cloud.

**Tests.** Full suite: 189 passed, 5 skipped, 1 deselected (before the last app changes). App tests after them: 28 passed. A fresh clone and new virtual environment installed, started and passed the app tests.

**Real-model smoke test** (PatchCore 1%, thresholds unchanged, laptop CPU):

| Case | Result |
|---|---|
| Roll 1, five defective test frames | 4 detected, 1 missed (`0000005`, score 1.477, tau 1.728) |
| Roll 1, four clean frames | all passed, but they are validation frames, so not an independent false-alarm check |
| Rolls 2, 3, 5, 6, one defective frame each | detected |
| Rolls 4 and 7, one defective frame each | missed, although the labelled defects are large (roll 4: 1.629 against 1.801; roll 7: 2.315 against 2.962) |
| Noise and checkerboard images | "unknown fabric" warning raised |
| Clean roll 1 frames against other rolls' models | warning only for roll 6 |
| Time per 1792 x 1024 image | about 22 to 45 s |
| Peak memory, one model | 888 MB |

This shows the app works. It is not an accuracy measurement.

**Not tested.** Reverse Distillation in the app; app output against `scripts/evaluate.py` on real data; a full real demo roll against its evaluation grade; offline use; real non-RAW-FABRID fabric; the hosted environment.

## 4. Deployment plan (nothing published yet)

Hugging Face now needs a paid plan to create a Docker or Gradio Space and has deprecated the Streamlit SDK. The plan is Streamlit Community Cloud (free for public apps) with model bundles in a free Hugging Face model repository. Its documented memory limit is 690 MB guaranteed to 2.7 GB maximum (figures dated February 2024).

Steps: team agrees to the release; create the model repository; upload the seven PatchCore 1% bundles (about 110 MB); set `hub_repo` in `assets/profiles.json`; hide "Reverse Distillation" until section 5 is settled; create the Community Cloud app from `app/streamlit_app.py` with Python 3.12.

## 5. Your five points

1. **RAW-FABRID thresholds.** Agreed: keep them and document the unmet criterion. My draft analyses PatchCore 1% per roll and uses your PR #2 figures for RD4AD. It does not yet cover the PatchCore 10% per-roll and held-out values; please add or send them.
2. **Pre-save FP32 states.** I have none. `RD4AD.save` writes only the float16 student and `fit.py` saves no checkpoint.
3. **Calibration mismatch.** Proposal, without retraining: recompute `tau` from the saved model on normal validation tiles only, then re-evaluate the affected profiles. Evaluation already scored the saved model, so ranking metrics should not change; threshold-based ones may. Keep the originals, report both, and label it a correction made after seeing test results. I confirmed one affected bundle (ZJU-mini pattern 1, `decoder.d3.0.short.1.running_var`); my other four ZJU-mini RD4AD bundles are finite. Note that a channel with infinite variance contributes nothing at inference, and that float16 rounding affects every RD4AD bundle slightly.
4. **CPU storage mapping.** Reproduced: all five of my ZJU-mini RD4AD bundles fail a stock load on CPU. Proposal: add `map_location="cpu"` to the `torch.load` call in `RD4AD.load` (`loomguard/models/rd4ad.py`) on `main`. This is frozen code, so it needs team approval; experiments keep running from the frozen checkout.
5. **Publishing results.** Publish metrics, tables and figures only. No bundles for ZJU-Leaper or MVTec and no dataset images from them. Result files carry `bundle_location` with account names and a machine ID, so redact those in published copies and keep the originals private.

## 6. What is left in the project

| Task | Suggested owner | Depends on |
|---|---|---|
| Decide section 5, points 3 and 4 | all three | your list of affected bundles |
| Recalibrate and re-evaluate affected RD4AD profiles | whoever holds the data and bundles | that decision |
| Merge PR #2 (it edits the progress log and may now conflict) | you | |
| Commit the final result files to `results/`, redacted | you | the corrections |
| Review the calibration and report drafts | all three | |
| Final report: problem, methods, datasets, protocol, results, failure analysis, limits | all three | final numbers |
| README: setup, how to reproduce each table, licences and citations | to agree | |
| One teammate reproduces one MVTec and one RAW-FABRID row from the README | someone who did not write the code | README |
| Test Reverse Distillation in the app | me | your seven RAW-FABRID RD4AD bundles and the CPU fix |
| App against `evaluate.py`, and the real demo roll grade | whoever has the dataset | |
| Deploy the app | me | team release approval |
| Tick acceptance criteria in the implementation plan | all three | the above |
| Phase 7 stretch goals | decide whether to skip | |
| Final test suite run and one end-to-end reproduction on the training PC | you | everything else |

## 7. Questions for you

1. Which are the 24 affected bundles? Are any RAW-FABRID, and in particular any used for a headline or by the app?
2. Do you accept the proposals for points 3, 4 and 5? What would you change?
3. Which compute would run the recalibration and re-evaluation, and how long do you estimate?
4. Can you send the seven RAW-FABRID `rd4ad` bundles for app testing, privately, and say whether any are affected?
5. Do you agree to releasing the seven RAW-FABRID PatchCore 1% bundles publicly and deploying the app?
6. Please confirm in writing that the ZJU-Leaper licence record (CC BY-NC-SA 4.0 text; academic or research use with citation) was sufficient for your local use. I have not seen the owners' permission email Hamza reported.
7. Do you accept the 28 earlier full-ZJU runs, which finished before the D-63 supplemental confirmation?
8. Did you download and verify everything you needed from my notebooks, so that I can later delete my local copies?
9. Where are the final tables and 12 figures, and who writes which report section?
10. What is the submission deadline you are planning against, and do we skip the stretch goals?
