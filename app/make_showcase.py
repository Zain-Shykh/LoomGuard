
"""Save genuine inspection outputs for the Streamlit preview.

    python app/make_showcase.py --bundles bundles --data data --out /path/to/staging

Each model uses its own bundle configuration and calibration. Pass --provenance
to attach the exact publication identities and --resume-dir to keep completed
fabrics across runs. The preview includes selected successes and failures.
"""
import argparse
import hashlib
import json
import math
import shutil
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
DATASETS = {
    "raw_fabrid": ("RAW-FABRID", "RAW_FABRID", "Pérez-Llorens, Albero-Albero and Silvestre-Blanes, RAW-FABRID v1, DOI 10.17632/db6g85xsyg.1, CC BY 4.0"),
    "zju_leaper": ("ZJU-Leaper", "ZJU-Leaper", "Zhang et al., ZJU-Leaper, DOI 10.1109/TAI.2021.3057027, CC BY-NC-SA 4.0"),
    "mvtec": ("MVTec AD", "mvtec_ad", "Bergmann et al., MVTec AD, CVPR 2019, CC BY-NC-SA 4.0"),
}
METHODS = (("patchcore", ("patchcore_cr1", "patchcore")), ("rd4ad", ("rd4ad", "rd4ad_res256")))
METHOD_LABELS = {
    "patchcore_cr1": "PatchCore (1% coreset)",
    "patchcore": "PatchCore",
    "rd4ad": "Reverse Distillation",
    "rd4ad_res256": "Reverse Distillation (256 px ablation)",
}


def spread(items: list, n: int) -> list:
    """n items evenly spaced through the list, or all items if it is shorter."""
    if len(items) <= n:
        return items
    return [items[(2 * i + 1) * len(items) // (2 * n)] for i in range(n)]


@lru_cache(maxsize=None)
def _rows(cfg_json: str):
    return build_rows(json.loads(cfg_json))


def sample_frames(cfg: dict, fabric: str) -> dict[str, tuple[bool, str, str]]:
    """Test frames and RAW-FABRID calibration normals from this bundle's own split."""
    split = {k: cfg[k] for k in ("dataset", "root", "fabrics", "seed", "regime", "resize", "min_overlap")}
    frames: dict[str, tuple[bool, str, str]] = {}
    for r in _rows(json.dumps(split, sort_keys=True)):
        eligible = r.split == "test" or cfg["dataset"] == "raw_fabrid" and r.split == "val"
        if r.fabric == fabric and eligible:
            frames[r.parent] = (bool(r.label) or frames.get(r.parent, (False, "", ""))[0], r.mask, r.split)
    return frames


def correct(flagged: bool, mask: np.ndarray, truth: np.ndarray | None) -> bool:
    if truth is None:
        return not flagged
    return flagged and bool((mask & truth).any())


def best(results: list[tuple], n: int) -> list[tuple]:
    """Keep the best frames, ordered by the number of successful models."""
    return sorted((r for r in results if r[1]), key=lambda r: -len(r[1]))[:n]


def scan(fdir: Path, data: Path | None, provenance: dict, defective: int, normal: int) -> tuple:
    dataset, fabric = fdir.parent.name, fdir.name
    models, test_splits = [], []
    for method, variants in METHODS:
        for variant in variants:
            bundle = fdir / variant
            if not (bundle / "model.pt").is_file():
                continue
            key = bundle.relative_to(fdir.parents[1]).as_posix()
            if provenance and key not in provenance:
                raise ValueError(f"No provenance for {key}")
            cfg = yaml.safe_load((bundle / "config.yaml").read_text())
            if (cfg["dataset"], cfg["profile"], cfg["method"]) != (dataset, fabric, method):
                raise ValueError(f"Bundle identity mismatch: {key}")
            if data is not None:
                cfg["root"] = str(data / DATASETS[dataset][1])
            tau = json.loads((bundle / "calibration.json").read_text())
            if not math.isfinite(tau["tau"]):
                raise ValueError(f"Nonfinite calibration: {key}")
            models.append((key, bundle, cfg, tau))
            test_splits.append(sample_frames(cfg, fabric))
            break
    if not models:
        return [], []
    root = Path(models[0][2]["root"])
    common = set(test_splits[0]).intersection(*test_splits[1:])
    if any(Path(cfg["root"]).resolve() != root.resolve() for _, _, cfg, _ in models):
        raise ValueError(f"Different dataset roots for {dataset}/{fabric}")
    if any(len({split[p] for split in test_splits}) != 1 for p in common):
        raise ValueError(f"Model splits disagree on test labels or masks for {dataset}/{fabric}")
    frames = test_splits[0]
    pool = []
    for bad, wanted in ((True, defective), (False, normal)):
        for parent in spread(sorted(p for p in common if frames[p][0] == bad), 6 * wanted):
            _, mask, split = frames[parent]
            with Image.open(root / parent) as source:
                source.verify()
            if bad:
                with Image.open(root / mask) as truth:
                    truth.verify()
            pool.append((parent, bad, mask, split))
    if not pool:
        raise ValueError(f"No common test frames for {dataset}/{fabric}")
    return models, pool


def write_json(path: Path, value) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=1, ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(path)


def result_entry(name, frame, original, dataset, fabric, title, parent, bad, model, ins, sec, outcome, device, meta):
    variant = model[1].name
    credit = DATASETS[dataset][2]
    return {
        "name": name, "frame": frame, "original": original, "dataset": DATASETS[dataset][0],
        "method": METHOD_LABELS[variant], "algorithm": model[2]["method"], "variant": variant,
        "title": title, "profile": f"{DATASETS[dataset][0]} {fabric}", "source_sample": parent,
        "truth": "defective" if bad else "normal", "outcome": outcome, "flagged": bool(ins.flagged),
        "score": float(ins.score), "tau": float(ins.tau), "tiles_flagged": int(ins.flagged_tiles.sum()),
        "tiles": len(ins.flagged_tiles), "seconds": round(sec, 3), "device": device,
        "defects": [{"length_mm": round(d.length_mm, 1), "area_mm2": round(d.area_mm2, 1),
                     "x": round(d.centre[0]), "y": round(d.centre[1]), "points": d.points} for d in ins.defects],
        "points": int(ins.points), "grade": ins.grade.grade, "points_per_100": round(float(ins.grade.points_per_100), 2),
        "scale": A.scale_label(ins.px_per_mm, ins.scale_assumed, False),
        "inference_size": list(ins.mask.shape[::-1]), "low_confidence": model[3].get("low_confidence", False),
        "model": {k: meta[k] for k in ("experimental_profile", "regime", "fit_seed", "source_revision", "hub_directory",
                                      "hub_revision", "model_origin", "configuration", "calibration", "correction_status", "numerical_status",
                                      "historical_reproduction_flag", "files") if k in meta},
        "credit": f"{credit}. Source downscaled, overlay and predicted mask computed by LoomGuard.",
    }


def prediction_outcome(inspection, truth_image):
    truth = None if truth_image is None else np.asarray(
        truth_image.resize(inspection.mask.shape[::-1], Image.Resampling.NEAREST)
    ) > 0
    if correct(inspection.flagged, inspection.mask, truth):
        return "Correct"
    if truth is None:
        return "False alarm"
    if not inspection.flagged:
        return "Missed defect"
    return "Predicted region misses the annotated defect"


def save_prediction_images(out, name, image, inspection, size):
    A.overlay(image, inspection.heat, inspection.tau).resize(size, Image.Resampling.LANCZOS).save(
        out / f"{name}_overlay.jpg", quality=85
    )
    Image.fromarray(inspection.mask.astype(np.uint8) * 255).resize(
        size, Image.Resampling.NEAREST
    ).save(out / f"{name}_mask.png")


def render(fdir, models, pool, out, device, defective, normal, provenance):
    dataset, fabric = fdir.parent.name, fdir.name
    root = Path(models[0][2]["root"])
    inspectors = [Inspector.load(model[1], device) for model in models]
    candidates = {True: [], False: []}
    failure, audit = None, []
    splits = {parent: split for parent, _, _, split in pool}
    for parent, bad, mask_rel, split in pool:
        with Image.open(root / parent) as source:
            img = source.convert("RGB")
        truth_image = None
        if bad:
            with Image.open(root / mask_rel) as source:
                truth_image = source.convert("L")
        inspected = []
        for model, inspector in zip(models, inspectors):
            key = model[0]
            t0 = time.perf_counter()
            scored = inspector.score_image(img)
            if not all(torch.isfinite(x).all().item() for x in (scored.heat, scored.scores, scored.peaks)):
                audit.append({"source_sample": parent, "source_split": split, "bundle": key, "outcome": "Nonfinite model output"})
                continue
            ins = inspector.decide(scored, inspector.tau)
            sec = time.perf_counter() - t0
            outcome = prediction_outcome(ins, truth_image)
            audit.append({"source_sample": parent, "source_split": split, "bundle": key, "outcome": outcome,
                          "score": ins.score, "tau": ins.tau, "flagged": ins.flagged})
            inspected.append((model, ins, sec, outcome))
        if inspected:
            hits = sum(record[3] == "Correct" for record in inspected)
            candidates[bad].append((hits, parent, inspected))
            candidates[bad].sort(key=lambda item: -item[0])
            del candidates[bad][defective if bad else normal:]
            if failure is None and hits < len(inspected):
                failure = (bad, parent, inspected)

    chosen = [(bad, parent, inspected) for bad in (True, False) for _, parent, inspected in candidates[bad]]
    if failure and all(parent != failure[1] for _, parent, _ in chosen):
        chosen.append(failure)
    entries, kinds = [], {True: 0, False: 0}
    for bad, parent, inspected in chosen:
        kinds[bad] += 1
        kind = "defect" if bad else "normal"
        frame = f"{dataset}_{fabric}_{kind}{kinds[bad]}"
        original = f"{frame}.jpg"
        title = f"{fabric}, {'defective' if bad else 'normal'} frame {kinds[bad]}"
        with Image.open(root / parent) as source:
            img = source.convert("RGB")
        resized = img.copy()
        resized.thumbnail((W, W), Image.Resampling.LANCZOS)
        resized.save(out / original, quality=85)
        for model, ins, sec, outcome in inspected:
            name = f"{frame}_{model[2]['method']}"
            save_prediction_images(out, name, img, ins, resized.size)
            entry = result_entry(name, frame, original, dataset, fabric, title, parent, bad, model, ins, sec,
                                 outcome, device, provenance.get(model[0], {}))
            entry["source_split"] = splits[parent]
            entries.append(entry)
    return entries, audit


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundles", type=Path, default=ROOT / "artifacts")
    parser.add_argument("--data", type=Path)
    parser.add_argument("--out", type=Path, default=ROOT / "assets" / "showcase")
    parser.add_argument("--defective", type=int, default=2)
    parser.add_argument("--normal", type=int, default=1)
    parser.add_argument("--provenance", type=Path)
    parser.add_argument("--resume-dir", type=Path)
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args(argv)
    if min(args.defective, args.normal) < 1:
        parser.error("both frame counts must be positive")
    provenance = json.loads(args.provenance.read_text()) if args.provenance else {}
    if args.resume_dir and not provenance:
        parser.error("--resume-dir requires --provenance")
    fabrics = sorted(p for d in DATASETS for p in (args.bundles / d).glob("*")
                     if p.is_dir() and p.name != "unified" and "held_out" not in p.name)
    prepared = []
    for fabric in fabrics:
        models, pool = scan(fabric, args.data, provenance, args.defective, args.normal)
        if models:
            prepared.append((fabric, models, pool))
            print(f"Ready {fabric.parent.name}/{fabric.name}: {len(models)} model(s), "
                  f"{sum(x[1] for x in pool)} defective and {sum(not x[1] for x in pool)} normal candidates", flush=True)
    if not prepared:
        parser.error(f"no compatible bundles under {args.bundles}")
    if provenance and {m[0] for _, ms, _ in prepared for m in ms} != provenance.keys():
        parser.error("discovered bundles differ from the provenance selection")
    if args.preflight:
        return

    device = "cuda" if torch.cuda.is_available() else "cpu"
    args.out.mkdir(parents=True, exist_ok=True)
    if args.resume_dir:
        signature = hashlib.sha256(Path(__file__).read_bytes() + json.dumps(
            [provenance, str(args.data.resolve()) if args.data else None, args.defective, args.normal, device],
            sort_keys=True
        ).encode()).hexdigest()
        cache = args.resume_dir / signature
        cache.mkdir(parents=True, exist_ok=True)
    else:
        cache = None
    entries, assets = [], []
    for fabric, models, pool in prepared:
        destination = cache / fabric.parent.name / fabric.name if cache else args.out
        ready = destination / "complete.json"
        if cache and ready.is_file():
            saved = json.loads(ready.read_text())
        else:
            destination.mkdir(parents=True, exist_ok=True)
            generated, audit = render(fabric, models, pool, destination, device, args.defective, args.normal, provenance)
            saved = {"entries": generated, "candidates": audit}
            if cache:
                write_json(ready, saved)
        for e in saved["entries"]:
            assets.extend((destination / e["original"], destination / f"{e['name']}_overlay.jpg",
                           destination / f"{e['name']}_mask.png"))
        entries.extend(saved["entries"])
        print(f"Completed {fabric.parent.name}/{fabric.name}: {len(saved['entries'])} outputs on {device}", flush=True)
    for path in set(assets):
        if path.parent != args.out:
            shutil.copy2(path, args.out / path.name)
    keep = {p.name for p in assets}
    for old in [*args.out.glob("*.jpg"), *args.out.glob("*.png")]:
        if old.name not in keep:
            old.unlink()
    write_json(args.out / "index.json", entries)
    print(f"{len(entries)} results from {len(prepared)} fabrics in {args.out}", flush=True)


if __name__ == "__main__":
    main()
