# LoomGuard

Fabric defect inspection with deep learning, in PyTorch. LoomGuard learns what normal fabric looks like from **defect-free images only**, then flags defects it has never seen, shows where they are, and grades the fabric.

![LoomGuard app](docs/slides_assets/app_home.png)

## Highlights

- Two anomaly detection methods implemented from their papers, without an anomaly detection library: **PatchCore** ([Roth et al.](https://arxiv.org/abs/2106.08265)) and **Reverse Distillation** ([Deng and Li](https://arxiv.org/abs/2201.10703)).
- Compared on three datasets (MVTec AD, RAW-FABRID, ZJU-Leaper) across several training regimes: per fabric, per group, unified and held-out (unseen fabric).
- No defect data used for training or thresholds.
- Industrial output: heatmap, defect list in millimetres and a four-point roll grade.
- Streamlit app on top of the same pipeline the evaluation uses.

## How it works

```mermaid
flowchart LR
  A[Fabric image] --> B[256x256 tiles<br>native resolution]
  B --> C[Frozen WideResNet-50-2]
  C --> D[PatchCore<br>or Reverse Distillation]
  D --> E[Stitched heatmap]
  E --> F[Threshold from<br>normal images only]
  F --> G[Defect mask and sizes]
  G --> H[Four-point grade]
```

| | PatchCore | Reverse Distillation |
|---|---|---|
| Idea | Store features of normal patches; distance to the nearest one is the anomaly score | Train a decoder to rebuild normal features; reconstruction error is the anomaly score |
| Training | No gradient training, greedy coreset memory bank | Adam, 5,000 iterations, batch 16 |

Details with tensor shapes and diagrams: [Architecture](docs/ARCHITECTURE.md).

## Results

Values are percentages, except **FA**: false alarms per 1,000 defect-free test tiles.

**MVTec AD textures** (check against the published numbers):

| Method | Image AUROC | Pixel AUROC | AUPRO |
|---|---:|---:|---:|
| PatchCore | 99.18 | 97.24 | 90.88 |
| Reverse Distillation | 99.39 | 97.87 | 94.36 |

**RAW-FABRID** (mean over 7 rolls):

| Method | Training | Tile AUROC | AUPRO | Recall | FA |
|---|---|---:|---:|---:|---:|
| PatchCore | per roll | 90.77 | 86.70 | 40.77 | 11.90 |
| Reverse Distillation | per roll | 88.53 | 84.57 | 41.08 | 7.29 |
| PatchCore | unified | 90.46 | 86.81 | 31.72 | 0.38 |
| Reverse Distillation | unified | 90.33 | 85.93 | 42.71 | 1.58 |
| PatchCore | held out | 88.74 | 81.85 | 40.49 | 143.38 |
| Reverse Distillation | held out | 86.01 | 76.81 | 41.40 | 142.93 |

**ZJU-Leaper** (mean over 19 patterns; held out is 5 patterns):

| Method | Training | Image AUROC | AUPRO | Recall | FA |
|---|---|---:|---:|---:|---:|
| PatchCore | per pattern | 93.73 | 80.24 | 65.16 | 22.64 |
| Reverse Distillation | per pattern | 85.03 | 80.77 | 38.85 | 13.71 |
| PatchCore | unified | 88.08 | 71.03 | 22.53 | 10.57 |
| Reverse Distillation | unified | 78.33 | 70.03 | 5.54 | 9.65 |
| PatchCore | held out | 64.96 | 26.18 | 80.26 | 778.69 |
| Reverse Distillation | held out | 66.78 | 41.72 | 58.34 | 564.14 |

**What we learned**

- Ranking is good, but recall at a strict normal-only threshold is much lower than AUROC suggests.
- One model for many fabrics costs accuracy.
- An unseen fabric needs its own training: on ZJU-Leaper, held-out false alarms make the output unusable.
- A threshold calibrated on validation data does not guarantee the same false-alarm rate on test data.

All records are in [results/](results/derived/loomguard-study-v1/README.md). Metric definitions and splits are in [Evaluation](docs/EVALUATION.md).

## Quick start

Needs Python 3.11 or newer. Install PyTorch first.

```bash
git clone https://github.com/Zain-Shykh/LoomGuard.git
cd LoomGuard
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
# for GPU training use .../whl/cu128 instead
pip install -e ".[dev,app]"
streamlit run app/streamlit_app.py
pytest
```

The app opens a saved showcase without model weights. Compare PatchCore and Reverse Distillation on 67 frames from 17 fabrics across RAW-FABRID, MVTec AD and ZJU-Leaper. The 170 selected predictions include normal frames, successful detections, misses, false alarms and a localization failure. See Results for the study measurements.

For live uploads and whole-roll inspection, place a matching bundle under `artifacts/<dataset>/<fabric>/<method>/` (`model.pt`, `config.yaml`, `calibration.json`). Optional Hub lookup via `LOOMGUARD_HUB_REPO` uses the configured routes in `assets/profiles.json`. The [Hugging Face bundle repository](https://huggingface.co/Zain-1389/loomguard-bundles) hosts a subset of the study models. To generate a separate set of preview assets with your own bundles and data, see `python app/make_showcase.py --help` and pass an explicit `--out` directory.

## Training and evaluation

Download the datasets into `data/` as described in [Datasets](docs/DATASETS.md), then:

```bash
python scripts/verify_datasets.py
python scripts/fit.py --config configs/raw_fabrid_per_fabric_patchcore.yaml
python scripts/evaluate.py --config configs/raw_fabrid_per_fabric_patchcore.yaml
python scripts/study.py configs/studies/02_raw_fabrid.txt   # a whole list of runs, resumable
python scripts/summarize.py                                 # tables and plots in results/report/
```

## Project layout

```
loomguard/   data (tiling, manifests), models, eval, inspection, pipeline.py
scripts/     fit, evaluate, study, summarize
app/         Streamlit app
configs/     one YAML per run
results/     metric records
tests/       CPU tests, no dataset needed
docs/        architecture, datasets, evaluation, slides
```

## Datasets

| Dataset | Use | License |
|---|---|---|
| RAW-FABRID | Primary: localization, grading, demo | CC BY 4.0 |
| ZJU-Leaper | Cross-fabric benchmark | CC BY-NC-SA 4.0, academic and research use |
| MVTec AD textures | Implementation check | CC BY-NC-SA 4.0 |

The repository includes selected sample and showcase derivatives from the three datasets. MVTec AD and ZJU-Leaper examples are for noncommercial academic demonstration. See [showcase attribution and licensing](assets/showcase/ATTRIBUTION.md) for credits and modifications.

## Limitations

- A research and course project, not production ready.
- The model for the right fabric must be selected; a wrong one can pass a defective image.
- Some Reverse Distillation models saved in half precision contained infinite values. They were recalibrated and re-evaluated as saved; [the affected list](results/derived/loomguard-study-v1/numerical-warnings.json) is published.
- Six profiles did not reproduce within the original tolerance ([details](results/derived/loomguard-study-v1/historical-discrepancies.json)).
- Grading assumes the scale of RAW-FABRID (4 px/mm) for uploads and has no separate hole rule.

## Team

| Member | Work |
|---|---|
| Muhammad Zain | Architecture and core implementation, PatchCore experiments, app |
| Huzaima Malik | GPU setup, Reverse Distillation training and numerical analysis, results integration |
| Hamza | Dataset acquisition and verification, ZJU-Leaper experiments, cross-fabric evaluation |
