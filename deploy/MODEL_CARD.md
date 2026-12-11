---
license: cc-by-nc-sa-4.0
library_name: pytorch
pipeline_tag: image-segmentation
tags: [anomaly-detection, patchcore, reverse-distillation, fabric-inspection]
---

# LoomGuard models

Fabric defect detection models (PatchCore and Reverse Distillation) trained on defect-free images only.
Code, results and limitations: https://github.com/Zain-Shykh/LoomGuard

Layout: `<dataset>/<fabric>/<method>/` with `model.pt`, `config.yaml` and `calibration.json`. Load `model.pt` with
`torch.load(..., weights_only=True)`, as the code does.

| Folder | Trained on | License of these weights |
|---|---|---|
| `raw_fabrid/` | RAW-FABRID, DOI 10.17632/db6g85xsyg.1 (CC BY 4.0) | CC BY 4.0 |
| `zju_leaper/` | ZJU-Leaper, Zhang et al., DOI 10.1109/TAI.2021.3057027 (CC BY-NC-SA 4.0; authors limit use to academic and research work) | CC BY-NC-SA 4.0, academic and research use only |
| `mvtec/` | MVTec AD, Bergmann et al., CVPR 2019 (CC BY-NC-SA 4.0) | CC BY-NC-SA 4.0, non-commercial only |

The backbone is an ImageNet-pretrained WideResNet-50-2 from torchvision.

Research and course project, not for production use. Some Reverse Distillation models saved in half precision contain
infinite values; the list is in `results/derived/loomguard-study-v1/numerical-warnings.json` in the code repository.
