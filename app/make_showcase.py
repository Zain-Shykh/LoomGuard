"""One-off: run the real models on a few public RAW-FABRID frames and store the results in assets/showcase/, so a hosted copy of
the app can show them instantly without any model. Needs the local demo bundles. Usage:
    LOOMGUARD_BUNDLES=artifacts/demo/artifacts python app/make_showcase.py
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "app")]
import streamlit_app as A  # noqa: E402
from loomguard.pipeline import Inspector  # noqa: E402

BUNDLES = Path(os.environ.get("LOOMGUARD_BUNDLES", ROOT / "artifacts" / "demo" / "artifacts"))
ROLL = ROOT / "artifacts" / "demo" / "assets" / "rolls" / "rollo1a"
OUT = ROOT / "assets" / "showcase"
CREDIT = "RAW-FABRID, CC BY 4.0, DOI 10.17632/db6g85xsyg.1 (unmodified frame; heatmap and mask computed by LoomGuard)"
W = 1024


def small(im: Image.Image) -> Image.Image:
    return im.resize((W, round(im.height * W / im.width)), Image.LANCZOS)


def run(src: Path, roll: str, title: str, name: str):
    insp = Inspector.load(str(BUNDLES / "raw_fabrid" / roll / "patchcore_cr1"), "cpu")
    img = Image.open(src).convert("RGB")
    t0 = time.perf_counter()
    ins = insp.decide(insp.score_image(img), insp.tau)
    sec = time.perf_counter() - t0
    small(img).save(OUT / f"{name}_original.jpg", quality=88)
    small(A.overlay(img, ins.heat, ins.tau)).save(OUT / f"{name}_overlay.jpg", quality=88)
    small(Image.fromarray(ins.mask.astype(np.uint8) * 255)).convert("L").save(OUT / f"{name}_mask.png")
    g = ins.grade
    return {"name": name, "title": title, "profile": f"RAW-FABRID roll {roll[5]}", "method": "PatchCore (1% coreset)",
            "flagged": bool(ins.flagged), "score": float(ins.score), "tau": float(ins.tau),
            "tiles_flagged": int(ins.flagged_tiles.sum()), "tiles": int(len(ins.flagged_tiles)), "seconds": round(sec, 1),
            "defects": [{"length_mm": round(d.length_mm, 1), "area_mm2": round(d.area_mm2, 1), "x": round(d.centre[0]),
                         "y": round(d.centre[1]), "points": d.points} for d in ins.defects],
            "points": int(ins.points), "grade": g.grade, "points_per_100": round(float(g.points_per_100)),
            "scale": A.scale_label(ins.px_per_mm, ins.scale_assumed, False), "credit": CREDIT}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    entries = []
    for s in json.loads((ROOT / "assets" / "samples" / "samples.json").read_text()):
        roll = s["profile"].split("/")[1]
        e = run(ROOT / "assets" / "samples" / s["file"], roll, s["title"], Path(s["file"]).stem)
        entries.append(e); print(e["name"], e["flagged"], round(e["score"], 3), flush=True)
    for f in json.loads((ROLL / "roll.json").read_text())["frames"]:  # first clean frame of the demo roll
        e = run(ROLL / f, "Rollo1A", "Roll 1, clean frame", Path(f).stem + "_clean")
        if not e["flagged"]:
            entries.append(e); print(e["name"], "clean", flush=True); break
        for p in OUT.glob(Path(f).stem + "_clean_*"): p.unlink()
    (OUT / "index.json").write_text(json.dumps(entries, indent=1))


if __name__ == "__main__":
    main()
