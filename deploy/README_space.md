---
title: LoomGuard
emoji: 🧵
colorFrom: indigo
colorTo: blue
sdk: streamlit
app_file: app/streamlit_app.py
pinned: false
---

# LoomGuard

Fabric inspection from defect-free images only: PatchCore and Reverse Distillation, heatmap, defect list and a roll-level
quality grade. Source, documents and licences: the LoomGuard repository. The saved preview uses selected RAW-FABRID, MVTec AD and
ZJU-Leaper frames, including labelled RAW-FABRID calibration normals. Dataset credits and terms are in `assets/showcase/ATTRIBUTION.md` and the app.
The MVTec AD and ZJU-Leaper examples are for noncommercial academic demonstration.

The project targets Streamlit Community Cloud using `app/streamlit_app.py` and `app/requirements.txt`.
This file records the earlier Hugging Face Space configuration. Saved predictions open without bundles. Optional live inference uses locally installed bundles or the routes in `assets/profiles.json` when `LOOMGUARD_HUB_REPO` is configured.
