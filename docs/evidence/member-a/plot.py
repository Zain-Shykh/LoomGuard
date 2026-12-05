"""Regenerate the Member A figures from the adjacent CSVs (standard library only)."""
import csv
from math import log10, log1p
from pathlib import Path
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parent
WIDTH, HEIGHT = 820, 435
LEFT, TOP, RIGHT, BOTTOM = 80, 58, 778, 346


def rows(name):
    with (ROOT / f"{name}.csv").open(newline="") as stream:
        return list(csv.DictReader(stream))


def line(x1, y1, x2, y2, color="#d4dce5", dash=""):
    return f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" stroke="{color}" stroke-dasharray="{dash}"/>'


def text(x, y, value, size=12, anchor="start"):
    return (f'<text x="{x:.2f}" y="{y:.2f}" text-anchor="{anchor}" font-size="{size}" '
            f'fill="#162b43">{escape(str(value))}</text>')


def point(x, y, color, value):
    return (f'<circle cx="{x:.2f}" cy="{y:.2f}" r="5" fill="{color}" stroke="white" stroke-width="1">'
            f'<title>{escape(value)}</title></circle>')


def write_svg(name, title, caption, elements):
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {HEIGHT}" role="img">'
           f'<title>{escape(title)}</title><desc>{escape(caption)}</desc>'
           '<rect width="100%" height="100%" fill="white"/><g font-family="sans-serif">')
    body = [text(24, 27, title, 20), text(24, 45, caption), *elements]
    (ROOT / f"{name}.svg").write_text(svg + "\n" + "\n".join(body) + "\n</g></svg>\n")


def axes(x, y, xs, ys, xlabel, ylabel):
    elements = []
    for v in xs:
        elements += [line(x(v), TOP, x(v), BOTTOM), text(x(v), BOTTOM + 18, f"{v:,}", anchor="middle")]
    for v in ys:
        elements += [line(LEFT, y(v), RIGHT, y(v)), text(LEFT - 9, y(v)+4, f"{v:,}", anchor="end")]
    return elements + [line(LEFT, BOTTOM, RIGHT, BOTTOM, "#162b43"), line(LEFT, TOP, LEFT, BOTTOM, "#162b43"),
                       text((LEFT+RIGHT)/2, BOTTOM + 38, xlabel, anchor="middle"),
                       f'<g transform="translate(18,{(TOP+BOTTOM)/2}) rotate(-90)">{text(0,0,ylabel,anchor="middle")}</g>']


def calibration():
    def x(v):
        return LEFT+(RIGHT-LEFT)*log1p(v)/log1p(1000)

    def y(v):
        return BOTTOM-(BOTTOM-TOP)*v/100

    styles = {"":("Per roll","#2368a2"), "held_out":("Held-out","#b33042"), "it1k":("1k updates","#008377"),
              "ov32":("Overlap 32","#b36a00"), "s0":("Unified seed 0","#632fa0"),
              "seeds":("Unified seeds 1–2","#536575")}
    elements = [f'<rect x="{x(5):.2f}" y="{TOP}" width="{x(20)-x(5):.2f}" height="{BOTTOM-TOP}" fill="#e6f4e8"/>']
    elements += axes(x,y,[0,1,5,20,100,300,1000],[0,20,40,60,80,100],
                     "False alarms per 1,000 normal test tiles (log(1+x) axis)","Defective tile recall (%)")
    for r in rows("raw-fabrid-rd4ad"):
        key = "held_out" if r["regime"] == "held_out" else "seeds" if r["tag"] in ("s1","s2") else r["tag"]
        far, recall = float(r["false_alarms_per_1000"]), 100*float(r["tile_recall"])
        label, color = styles[key]
        elements.append(point(x(far),y(recall),color,f'{label} · {r["fabric"]} · {far:.2f}/1,000 · {recall:.2f}% recall'))
    for index,(label,color) in enumerate(styles.values()):
        pos = 44+index*126
        elements += [point(pos, 412, color, label), text(pos+9, 416, label, 11)]
    write_svg("calibration","RAW-FABRID calibrated detection across 31 RD4AD profiles",
              "Each point is one profile. The shaded band is the approved false-alarm range.",elements)


def grading():
    def x(v):
        return LEFT+(RIGHT-LEFT)*log10(1+v)/log10(1+3500)

    def y(v):
        return BOTTOM-(BOTTOM-TOP)*log10(1+v)/log10(1+60000)

    styles = {"per_fabric":("Per roll","#2368a2"),"unified":("Unified seed 0","#632fa0"),"held_out":("Held-out","#b33042")}
    elements = axes(x,y,[0,10,60,300,1000,3000],[0,10,60,300,1000,6000,50000],
                    "Ground-truth points per 100 yd² (log(1+x) axis)","Predicted points per 100 yd² (log(1+x) axis)")
    elements += [line(x(0),y(0),x(3500),y(3500),"#65748a","5 4"),line(LEFT,y(60),RIGHT,y(60),"#bc6c00","3 4"),
                 text(RIGHT-5,y(60)-6,"Reject above 60",11,"end")]
    for r in rows("roll-grading"):
        if r["method"] != "rd4ad" or r["tag"] not in ("","s0"):
            continue
        label,color = styles[r["regime"]]
        observed,predicted = float(r["points_per_100_gt"]),float(r["points_per_100_pred"])
        elements.append(point(x(observed),y(predicted),color,f'{label} · {r["roll"]} · {observed:.0f} GT · {predicted:.0f} predicted'))
    for index,(label,color) in enumerate(styles.values()):
        pos = 165+index*170
        elements += [point(pos,412,color,label),text(pos+9,416,label)]
    write_svg("grading","RAW-FABRID roll grading across the three RD4AD headlines",
              "All seven ground-truth grades are Reject. The diagonal marks exact points agreement.",elements)


if __name__ == "__main__":
    calibration()
    grading()
