# Hosting the preview on Streamlit Community Cloud

The hosted copy has no models. When no model bundle is found, the Inspect page shows five saved results (`assets/showcase/`) that the real PatchCore models produced on public RAW-FABRID frames: four defective frames, one of which the model misses, and one clean frame. Uploading an image and the roll stream need the models and stay in the local demo. The Results page reads the committed files in `results/`.

## Deploy

1. Sign in at https://share.streamlit.io with the GitHub account that owns the repository, and allow access to `Zain-Shykh/LoomGuard`.
2. Create app, then choose: repository `Zain-Shykh/LoomGuard`, branch `main`, main file `app/streamlit_app.py`.
3. In Advanced settings choose Python 3.12. No secrets are needed.
4. Deploy. The first build installs CPU PyTorch from `app/requirements.txt` and takes a few minutes.

## Rebuild the saved results

Only needed if the models or samples change. On a machine with the demo bundles:

    LOOMGUARD_BUNDLES=artifacts/demo/artifacts python app/make_showcase.py

## Limits

- The repository and the app are public. The saved results contain only RAW-FABRID frames (CC BY 4.0, credited in the app). No MVTec or ZJU-Leaper image and no model file is published.
- Community Cloud memory is limited and apps sleep when idle. The first visit after a sleep takes a moment.
