
# LoomGuard showcase attribution and provenance

This noncommercial academic demonstration uses selected test frames and RAW-FABRID calibration validation normals. The results illustrate inspection behavior, including false alarms and missed defects. See the [scientific release](https://github.com/Zain-Shykh/LoomGuard/tree/62f2c91e16ff947ddba41009971dc8032596236e/results/derived/loomguard-study-v1) for the full measurements and historical limitations.

| Dataset | Source and attribution | Terms for displayed source derivatives |
| --- | --- | --- |
| RAW-FABRID v1 | Rubén Pérez-Llorens, Teresa Albero-Albero and Javier Silvestre-Blanes. [RAW-FABRID](https://data.mendeley.com/datasets/db6g85xsyg/1), DOI 10.17632/db6g85xsyg.1. | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| MVTec AD | Paul Bergmann, Michael Fauser, David Sattlegger and Carsten Steger. [MVTec AD](https://www.mvtec.com/research-teaching/datasets/mvtec-ad), CVPR 2019. | [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) |
| ZJU-Leaper | Zhang et al. [ZJU-Leaper](https://nico-zck.github.io/zju-leaper/), DOI [10.1109/TAI.2021.3057027](https://doi.org/10.1109/TAI.2021.3057027). | [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/), academic and research use per the dataset notice |

The JPEGs are downscaled, recompressed source frames and heatmap overlays. Each image and its overlay follow the terms of the originating dataset above. PNGs are binary predictions made by LoomGuard, presented at the same display size as the preview. The JSON index records each relative dataset source ID, model identity, inference device, calibration threshold, and publication revision. Ground-truth annotations were used locally for outcome labels and localization checks.

Each source frame supports a comparison between both algorithms. RAW-FABRID uses the 1% PatchCore coreset and per-roll Reverse Distillation. MVTec AD uses the two per-texture baselines. ZJU-Leaper compares both per-pattern baselines and also shows the 1% PatchCore and 256 px Reverse Distillation variants. Grading is a single-image extrapolation of a roll-level metric. MVTec AD and ZJU-Leaper use an assumed physical scale.

The JSON index distinguishes models verified against the [pinned publication manifest](https://huggingface.co/Zain-1389/loomguard-bundles/blob/7196807793bc86f0795ec41232e60a67881c9580/publication-manifests/huzaimamalik.json) from comparison models sourced from the verified local study archive. For the latter, the index gives the study profile and file digests. The Hub snapshot contains the former collection.
