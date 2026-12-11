"""Run the trained models on a few test frames and store the results in assets/showcase/, so a hosted copy of the app can show
them without any model. Needs bundles (<bundles>/<dataset>/<fabric>/<method>/) and the datasets they were trained on.

    python app/make_showcase.py --bundles artifacts --data data

These are selected successful examples, not a measure of performance (that is the Results page). From a pool spread through
each fabric's test images, only results the model got right are kept: a defective frame flagged with its mask touching the real
defect, a normal frame not flagged. Frames that every model got right come first. For RD4AD, calibration.json in the bundle must be the corrected one.
"""
import argparse
import json
import sys
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "app")]
import streamlit_app as A  # noqa: E402
from loomguard.pipeline import Inspector  # noqa: E402
from loomguard.runs import build_rows  # noqa: E402

W = 768
DATASETS = {  # name, folder under --data, credit
    "raw_fabrid": ("RAW-FABRID", "RAW_FABRID", "RAW-FABRID, CC BY 4.0, DOI 10.17632/db6g85xsyg.1"),
    "zju_leaper": ("ZJU-Leaper", None, "ZJU-Leaper (Zhang et al., DOI 10.1109/TAI.2021.3057027), CC BY-NC-SA 4.0"),
    "mvtec": ("MVTec AD", None, "MVTec AD (Bergmann et al., CVPR 2019), CC BY-NC-SA 4.0"),
}
METHODS = (("PatchCore", ("patchcore", "patchcore_cr1")), ("Reverse Distillation", ("rd4ad",)))  # first directory that exists


def spread(items: list, n: int) -> list:
    """n items evenly spaced through the list (all of them if it is shorter)."""
    if len(items) <= n:
        return items
    return [items[(2 * i + 1) * len(items) // (2 * n)] for i in range(n)]


@lru_cache(maxsize=None)
def _rows(cfg_json: str):
    return build_rows(json.loads(cfg_json))


def test_frames(cfg: dict, fabric: str, defective: int, normal: int) -> list[tuple[str, bool, str]]:
    """(image, is defective, mask path) for a pool spread through the fabric's test images."""
    label: dict[str, bool] = {}
    masks: dict[str, str] = {}
    for r in _rows(json.dumps(cfg, sort_keys=True)):
        if r.fabric == fabric and r.split == "test":
            label[r.parent] = label.get(r.parent, False) or bool(r.label)
            masks[r.parent] = r.mask
    return [(p, bad, masks[p]) for bad, n in ((True, defective), (False, normal)) for p in spread(sorted(k for k in label if label[k] is bad), n)]


def correct(flagged: bool, mask: np.ndarray, truth: np.ndarray | None) -> bool:
    """truth is None for a normal frame. A defective frame counts only if the predicted mask touches the real defect."""
    if truth is None:
        return not flagged
    return flagged and bool((mask & truth).any())


def best(results: list[tuple], n: int) -> list[tuple]:
    """n frames, the ones more models got right first; frames no model got right are dropped. results: (frame, entries)."""
    return sorted((r for r in results if r[1]), key=lambda r: -len(r[1]))[:n]


def small(im: Image.Image) -> Image.Image:
    return im.resize((W, round(im.height * W / im.width)), Image.LANCZOS) if im.width > W else im


def fabric_entries(fdir: Path, data: Path | None, out: Path, device: str, defective: int, normal: int) -> list[dict]:
    dataset, fabric = fdir.parent.name, fdir.name
    title, folder, credit = DATASETS[dataset]
    first = [(label, next((fdir / d for d in dirs if (fdir / d / "model.pt").is_file()), None)) for label, dirs in METHODS]
    found = [(label, d) for label, d in first if d]
    if not found:
        return []
    cfg = yaml.safe_load((found[0][1] / "config.yaml").read_text())
    if data is not None:
        cfg["root"] = str(data / (folder or Path(cfg["root"]).name))
    inspectors = [(label, Inspector.load(d, device)) for label, d in found]
    results = {True: [], False: []}
    # ponytail: pool of 6x the wanted frames; raise it if a weak fabric comes out with too few examples
    for parent, bad, mask_rel in test_frames(cfg, fabric, 6 * defective, 6 * normal):
        img = Image.open(Path(cfg["root"]) / parent).convert("RGB")
        good = []
        for label, insp in inspectors:
            t0 = time.perf_counter()
            ins = insp.decide(insp.score_image(img), insp.tau)
            sec = time.perf_counter() - t0
            truth = None
            if bad:
                with Image.open(Path(cfg["root"]) / mask_rel) as m:
                    truth = np.asarray(m.convert("L").resize(ins.mask.shape[::-1], Image.NEAREST)) > 0
            if correct(ins.flagged, ins.mask, truth):
                good.append((label, ins, sec))
        results[bad].append((parent, good))
    entries = []
    for bad, wanted in ((True, defective), (False, normal)):
        for i, (parent, good) in enumerate(best(results[bad], wanted), 1):
            kind = "defect" if bad else "normal"
            frame = f"{dataset}_{fabric}_{kind}{i}"
            img = Image.open(Path(cfg["root"]) / parent).convert("RGB")
            small(img).save(out / f"{frame}.jpg", quality=85)
            for label, ins, sec in good:
                name = f"{frame}_{'patchcore' if label == 'PatchCore' else 'rd4ad'}"
                small(A.overlay(img, ins.heat, ins.tau)).save(out / f"{name}_overlay.jpg", quality=85)
                small(Image.fromarray(ins.mask.astype(np.uint8) * 255)).convert("L").save(out / f"{name}_mask.png")
                entries.append({"name": name, "frame": frame, "original": f"{frame}.jpg", "dataset": title, "method": label,
                                "title": f"{fabric}, {'defective' if bad else 'normal'} frame {i}", "profile": f"{title} {fabric}",
                                "truth": "defective" if bad else "normal", "flagged": bool(ins.flagged), "score": float(ins.score),
                                "tau": float(ins.tau), "tiles_flagged": int(ins.flagged_tiles.sum()), "tiles": int(len(ins.flagged_tiles)),
                                "seconds": round(sec, 1), "device": device,
                                "defects": [{"length_mm": round(d.length_mm, 1), "area_mm2": round(d.area_mm2, 1), "x": round(d.centre[0]),
                                             "y": round(d.centre[1]), "points": d.points} for d in ins.defects],
                                "points": int(ins.points), "grade": ins.grade.grade, "points_per_100": round(float(ins.grade.points_per_100)),
                                "scale": A.scale_label(ins.px_per_mm, ins.scale_assumed, False),
                                "credit": f"{credit}. Heatmap and mask computed by LoomGuard; images downscaled."})
                print(name, flush=True)
    return entries


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bundles", type=Path, default=ROOT / "artifacts")
    ap.add_argument("--data", type=Path, help="folder holding the datasets; default: the root in each bundle's config.yaml")
    ap.add_argument("--out", type=Path, default=ROOT / "assets" / "showcase")
    ap.add_argument("--defective", type=int, default=2, help="defective frames per fabric")
    ap.add_argument("--normal", type=int, default=1, help="normal frames per fabric")
    a = ap.parse_args(argv)
    fabrics = sorted(p for d in DATASETS for p in (a.bundles / d).glob("*") if p.is_dir() and p.name != "unified" and "held_out" not in p.name)
    if not fabrics:
        sys.exit(f"no bundles under {a.bundles}")
    a.out.mkdir(parents=True, exist_ok=True)
    for old in [*a.out.glob("*.jpg"), *a.out.glob("*.png")]:
        old.unlink()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    entries = [e for f in fabrics for e in fabric_entries(f, a.data, a.out, device, a.defective, a.normal)]
    (a.out / "index.json").write_text(json.dumps(entries, indent=1))
    print(f"{len(entries)} results from {len(fabrics)} fabrics in {a.out}")


if __name__ == "__main__":
    main()
