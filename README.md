# LoomGuard

Fabric inspection with deep learning. LoomGuard learns what normal fabric looks like from defect-free images only, flags defects it has never seen, shows where they are, and turns that into a quality grade.

Two methods are implemented from their papers in PyTorch and compared on the same data: **PatchCore** (stores normal patches) and **Reverse Distillation** (trains a decoder to rebuild normal features). A Streamlit app presents the result as a product: upload an image, get the heatmap, defect list and grade.

**Current state:** design phase complete; Phase 1 code complete (tiler, manifests, dataset class, dataset verification script); Phase 2 code complete (metrics, frozen backbone, PatchCore, `scripts/fit.py` and `scripts/evaluate.py`); Phase 3 code complete (RD4AD student, training loop, random-crop dataset, method dispatch in the scripts); Phase 4 code complete (calibration, mask cleanup, four-point grading, `Inspector`, operating-point and grading metrics); Phase 5 code complete (ZJU-Leaper and AITEX adapters, per-group and held-out regimes, ablation configs, `scripts/study.py`, `scripts/summarize.py`, `scripts/failure_cases.py`); Phase 6 code complete (Streamlit app: inspect image, roll stream, results; upload validation, bundle download, unknown-fabric warning, Space deployment files). The D-61 distributed study is underway. All ten MVTec results and model bundles are verified. The team approved the combined gate, and the frozen runner promoted it to the full-study pin. Huzaima’s RAW-FABRID readiness passed and the detached queue awaits his launch authorization. [Paired benchmark review](docs/MVTEC_GATE_REVIEW.md) | [Progress log](docs/PROGRESS_LOG.md)

## Team

| Member | Contributions and current responsibilities |
|---|---|
| A — Huzaima Malik | Local GPU setup and validation, RD4AD convergence and FP16 investigation, the scoped FP32 teacher correction, distributed runner review and gate-only preparation, independent dataset handoff verification and staging, local RD4AD runs, RAW-FABRID RD4AD, results integration and checkpoint review. |
| B — Zain | Repository owner, initial architecture and implementation, Kaggle setup and PatchCore experiments, original shared pin generation and distribution, artifact exports, the five completed MVTec PatchCore profiles, assigned ZJU RD4AD, app validation and deployment. |
| C — Hamza | Original dataset acquisition, preparation and verification, the four dataset manifests, handoff archive and verification reports, RAW-FABRID representation analysis, ZJU-Leaper verification, AITEX mask exclusion investigation, assigned full-ZJU RD4AD, dataset support and cross-fabric evaluation. |

**Training handoffs:** [Huzaima](docs/handoffs/HUZAIMA_TRAINING_HANDOFF.md) · [Zain](docs/handoffs/ZAIN_TRAINING_HANDOFF.md) · [Hamza](docs/handoffs/HAMZA_TRAINING_HANDOFF.md). The experimental checkout is pinned to `67fb7f6ca2dec0365b63a7454ffb57b3138b6875`. See the [current decision status](docs/LoomGuard_Decision_Resolutions.md#current-decision-status). The [team work plan](docs/LoomGuard_Team_Work_Plan.md) records the D-61 assignments and supporting evidence.

## Documents

| Document | Contents |
|---|---|
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | System design, both networks with tensor shapes and diagrams, calibration, grading, app, repository layout |
| [docs/DATASETS.md](docs/DATASETS.md) | Every dataset: what was verified, size, licence, layout, role |
| [docs/EVALUATION.md](docs/EVALUATION.md) | Metrics, splits, training regimes, ablations, published reference numbers, pass criteria |
| [docs/IMPLEMENTATION_PLAN.md](docs/IMPLEMENTATION_PLAN.md) | Phases with objective, tasks and acceptance criteria |
| [docs/MVTEC_GATE_REVIEW.md](docs/MVTEC_GATE_REVIEW.md) | Verified benchmark results, numerical acceptance, calibration review and checkpoint status |
| [docs/PROGRESS_LOG.md](docs/PROGRESS_LOG.md) | Dated log of work, measurements and decisions |
| [docs/DECISIONS.md](docs/DECISIONS.md) | Every agreed decision, the open ones, and what was dropped |
| [docs/WORKFLOW.md](docs/WORKFLOW.md) | How each phase is built: spec, headless developer session, review loop, commits |
| [docs/TRAINING_PC_RUNBOOK.md](docs/TRAINING_PC_RUNBOOK.md) | Ordered checklist for the machine with the GPU: setup, datasets, runs, what to record |
| [docs/DISTRIBUTED_TRAINING.md](docs/DISTRIBUTED_TRAINING.md) | Proposed three-person queues, shared checkpoints, Kaggle setup and result integration |
| [docs/specs/](docs/specs/) | One spec per phase, written from `TEMPLATE.md` by that phase's developer session before it codes |
| [LoomGuard Project Starter.md](LoomGuard%20Project%20Starter.md) | The original idea. Where it disagrees with `docs/`, `docs/` wins. |

Diagrams are Mermaid. In VS Code press `Ctrl+Shift+V` (needs the `bierner.markdown-mermaid` extension). GitHub renders them directly.

## The design in one screen

| Item | Decision |
|---|---|
| Backbone | WideResNet-50-2, ImageNet weights, frozen. 24.9 M parameters used (stem to layer3). |
| Model input | 256x256 tiles at the dataset's native resolution. Large images are tiled, never shrunk. |
| PatchCore | layer2 + layer3 features, 1,536-d patch vectors, 1,024 per tile, greedy coreset to a 10% memory bank |
| Reverse Distillation | Bottleneck 58.9 M + decoder 24.9 M trainable parameters. Cosine loss on three scales. Adam, 5,000 iterations, batch 16. |
| Threshold | One per fabric, set on held-out normal tiles for 1% false alarms. No defect data used. |
| Grading | Four-point system on connected defects, in millimetres, summed over a roll |
| Primary dataset | RAW-FABRID (4.1 GB, CC BY 4.0, masks, 7 rolls, 4 px/mm) |
| Cross-fabric benchmark | ZJU-Leaper (5.8 GB, 19 patterns in 5 groups, masks) |
| Sanity check | MVTec AD textures against published numbers |
| Main metrics | AUROC for detection, AUPRO for localization, false alarms per 1,000 tiles at the calibrated threshold |
| Hardware | Training on one RTX 5060 Ti (16 GB). Demo runs on CPU. |

## What changed from the starter file

| Starter | Now | Why |
|---|---|---|
| RAW-FABRID only to get the pipeline running | Primary dataset | Only core set with a permissive licence, verified masks, roll streams and a real physical scale |
| "No physical scale in public datasets" | Real millimetres on RAW-FABRID and TSFabrics | RAW-FABRID states 4 px/mm; TSFabrics states 127 PPI |
| Lusitano for realism and the demo | Dropped | No masks documented, 19 GB, expired certificate on the host |
| Tile size left open | 256 native tiles everywhere, tiler with even spacing | Thin defects vanish when images are shrunk |
| PatchCore memory grows with data | Capped at 600 tiles before coreset, float16 bank | Bounded memory and search time |
| RD4AD trained "by the paper" | Fixed iteration budget, last checkpoint | The official code picks the best epoch on the test set |
| Threshold at about 99% of normal tiles | Same idea, exact rule, one threshold for tile and pixel decisions | One source of truth; calibrated false-alarm rate is then tested |
| Grade per image | Grade per roll; single images show points only | One frame is 0.14 square yards, so a per-image grade is meaningless |
| Third method defaults to EfficientAD | Recommend Dinomaly (ViT-Small), decided after the main study | It targets the unified multi-fabric setting; EfficientAD needs ImageNet data in training and has no official code |
| Week-by-week plan | Phases with acceptance criteria | Progress is judged by evidence, not by dates |

## Team decisions (2026-11-12)

The full list is in [docs/DECISIONS.md](docs/DECISIONS.md). The ones that answer the questions raised by the design phase:

| Topic | Decision |
|---|---|
| Front end | Streamlit (course requirement) |
| Demo | Local team laptop or PC under D-67 |
| Demo bundles | Privately staged on the demo computer under D-67. |
| Grade cut-offs | A up to 20, B up to 40, C up to 60 points per 100 square yards, Reject above |
| Lusitano dataset | Dropped |

## Open decisions

- **Third method (O-01).** None, Dinomaly with ViT-Small, or EfficientAD. Decided at the Phase 7 gate, after the two-method study.
- **Other stretch goals (O-02).** Decided at the same gate.

## Setup

Install PyTorch first, from the index that fits the machine. `pip install -e .` does not pull it in.

```bash
# laptop (CPU only)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
# training PC (RTX 5060 Ti): needs PyTorch 2.7 or newer with CUDA 12.8 wheels
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128

pip install -e ".[dev,app]"   # app = Streamlit (Phase 6, needed by tests/test_app.py); the training PC can use ".[dev]"
pytest
```

## Final scientific results

The [Member A report](docs/REPORT_MEMBER_A.md) covers RD4AD, integration, the serialized-model calibration correction and comparative findings. The [derived results](results/derived/loomguard-study-v1/README.md) include the historical, corrected and mixed-protocol views and a data-only validation command. [D-68](docs/SCIENTIFIC_DISPOSITION.md) records the approved limitations. The local demo follows D-67.

## Running the app (CPU, no dataset)

```bash
pip install -e ".[app]"                       # after PyTorch, see above
streamlit run app/streamlit_app.py
```

The app needs model bundles: put them under `artifacts/<dataset>/<fabric>/<method>/` or set `LOOMGUARD_HUB_REPO` to the Hugging Face model repository that holds them (they are downloaded on first use). Without a bundle it starts and says so. Sample images and demo rolls are read from `assets/`; the Space deployment files are in `deploy/`. Details and the training-PC runbook: `docs/specs/phase-6-streamlit-app.md`.

## Running the cross-fabric study (training PC)

Each run is one config file; a study is a list of configs and is resumable:

```bash
python scripts/study.py configs/studies/01_zju_mini.txt      # then 02 to 05, see docs/specs/phase-5-cross-fabric-study.md
python scripts/summarize.py --check                          # which cells of EVALUATION 4.3 are still missing
python scripts/summarize.py                                  # tables, CSV and SVG plots in results/report/
```

The proposed three-machine workflow uses the same configs, profiles and result paths. Preview the assigned queues with `python scripts/distributed_study.py --owner A --dry-run` (also `B` or `C`). See the [three-person training runbook](docs/DISTRIBUTED_TRAINING.md) for approvals and execution.

## Team workflow

- Laptop: code, documentation, CPU unit tests on synthetic data. No datasets, no training.
- Training PC (RTX 5060 Ti, 16 GB): datasets, fitting, evaluation.
- Results (`results/*.json`) are committed. Datasets and model bundles are never committed.
