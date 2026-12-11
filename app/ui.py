"""HTML for the app's custom pieces: header, hero, drag-to-compare viewer and the pipeline strip. No model code here."""
import base64
import html
import io
from pathlib import Path

from PIL import Image

REPO = "https://github.com/Zain-Shykh/LoomGuard"
MODELS = "https://huggingface.co/Zain-1389/loomguard-bundles"
PAPERS = {"PatchCore": "https://arxiv.org/abs/2106.08265", "Reverse Distillation": "https://arxiv.org/abs/2201.10703"}
FONTS = "https://fonts.googleapis.com/css2?family=Archivo:wdth,wght@62..125,400..750&display=swap"  # offline: system sans


def data_uri(src: Path | Image.Image, width: int = 1280) -> str:
    """An image file or PIL image as a data URI, at most `width` wide. Masks stay PNG, photographs become JPEG."""
    im = src if isinstance(src, Image.Image) else Image.open(src)
    if im.width > width:
        im = im.resize((width, round(im.height * width / im.width)), Image.LANCZOS)
    fmt, buf = ("PNG" if im.mode in ("L", "1") else "JPEG"), io.BytesIO()
    (im if fmt == "PNG" else im.convert("RGB")).save(buf, fmt, quality=86)
    return f"data:image/{fmt.lower()};base64,{base64.b64encode(buf.getvalue()).decode()}"


def brand_links() -> str:
    return (f'<nav class="lg-links" aria-label="Project links"><a href="{REPO}" target="_blank">Code</a>'
            f'<a href="{MODELS}" target="_blank">Models</a></nav>')


def hero(original: str | None, overlay: str | None, caption: str = "") -> str:
    """The inspection booth. With a real result, a scan line sweeps the frame once and leaves the model's heatmap behind it."""
    frame = ""
    if original and overlay:
        frame = (f'<figure class="lg-scan"><div class="lg-scan-frame"><img src="{original}" alt="A frame of woven fabric">'
                 f'<img class="lg-scan-heat" src="{overlay}" alt="The same frame with the defect highlighted in red">'
                 f'<span class="lg-scan-line"></span></div><figcaption>{html.escape(caption)}</figcaption></figure>')
    return ('<section class="lg-booth"><div class="lg-copy">'
            '<h2>Finds the flaw before it leaves the loom.</h2>'
            "<p>LoomGuard learned what good cloth looks like from <strong>44,244 defect-free images</strong>. "
            "It was never shown a defect, yet it points to one, measures it and grades the fabric.</p>"
            f'</div>{frame}</section>')


def compare(original: str, overlay: str, mask: str | None, ratio: float) -> str:
    """Self-contained document for st.iframe: drag (or use arrow keys) to move between the frame and what the model saw."""
    switch = ('<div class="sw" role="group" aria-label="Right-hand image"><button aria-pressed="true" data-i="0">Heatmap</button>'
              '<button aria-pressed="false" data-i="1">Defect mask</button></div>') if mask else ""
    second = f'<img class="r" hidden src="{mask}" alt="Predicted defect mask">' if mask else ""
    return f"""<!doctype html><meta charset="utf-8"><style>
@import url('{FONTS}');
*{{box-sizing:border-box;margin:0}} html{{overflow:hidden}} body{{font-family:Archivo,system-ui,sans-serif;color:#1C2237;padding:2px}}
.v{{position:relative;aspect-ratio:{ratio:.4f};max-height:640px;margin:auto;overflow:hidden;border-radius:6px;background:#1C2450;--x:35%}}
.v img{{position:absolute;inset:0;width:100%;height:100%;object-fit:fill;display:block;user-select:none}}
.v img[hidden]{{display:none}} .v .l{{clip-path:inset(0 calc(100% - var(--x)) 0 0)}}
.line{{position:absolute;top:0;bottom:0;left:var(--x);width:2px;margin-left:-1px;background:#fff;box-shadow:0 0 0 1px rgba(28,36,80,.45);pointer-events:none}}
.line::after{{content:"\\2194";position:absolute;top:50%;left:50%;translate:-50% -50%;width:34px;height:34px;border-radius:50%;
background:#D2362B;color:#fff;border:2px solid #fff;display:grid;place-items:center;font-size:17px}}
input{{position:absolute;inset:0;width:100%;height:100%;opacity:0;cursor:ew-resize}}
.v:focus-within{{outline:3px solid #3F57C4}}
.bar{{display:flex;justify-content:space-between;align-items:center;gap:12px;flex-wrap:wrap;padding:10px 0 2px;font-size:13px;color:#5E6785}}
.sw button{{font:inherit;padding:5px 14px;border:1px solid #C9CEDD;background:#fff;color:#1C2237;cursor:pointer}}
.sw button:first-child{{border-radius:6px 0 0 6px}} .sw button:last-child{{border-radius:0 6px 6px 0;margin-left:-1px}}
.sw button[aria-pressed=true]{{background:#1C2450;border-color:#1C2450;color:#fff}}
.key{{display:flex;align-items:center;gap:8px}} .key i{{width:90px;height:8px;border-radius:4px;background:linear-gradient(90deg,#fff6a8,#ff8000,#ff0000)}}
</style>
<div class="v" style="width:min(100%,{640 * ratio:.0f}px)">
<img class="r" src="{overlay}" alt="Heatmap overlay">{second}<img class="l" src="{original}" alt="Original frame">
<span class="line"></span><input type="range" min="0" max="100" value="35" aria-label="Compare the original with the model's view">
</div>
<div class="bar"><span>Drag to compare: original on the left, model on the right.</span>
<span class="key">normal<i></i>past threshold</span>{switch}</div>
<script>
const v=document.querySelector('.v'), r=document.querySelectorAll('.r');
document.querySelector('input').addEventListener('input',e=>v.style.setProperty('--x',e.target.value+'%'));
document.querySelectorAll('.sw button').forEach(b=>b.addEventListener('click',()=>{{
  document.querySelectorAll('.sw button').forEach(o=>o.setAttribute('aria-pressed',o===b));
  r.forEach((img,i)=>img.hidden=String(i)!==b.dataset.i);
}}));
</script>"""


def pipeline(original: str, overlay: str, mask: str, columns: int, rows: int) -> str:
    """One real frame carried through the four stages."""
    grid = f'style="background-size:calc(100%/{columns}) calc(100%/{rows})"'
    stages = [("The frame", "Fabric at native resolution. Nothing is shrunk, so a one-pixel broken thread survives.", original, ""),
              ("Cut into tiles", f"{columns * rows} tiles of 256 by 256 pixels, each read by a frozen WideResNet-50-2.", original,
               f'<span class="lg-grid" {grid}></span>'),
              ("Scored", "Each tile gets a heatmap of how far it is from normal cloth. The heatmaps are stitched back.", overlay, ""),
              ("Measured", "Pixels above the threshold become a mask, then defects with lengths and penalty points.", mask, "")]
    return '<ol class="lg-pipe">' + "".join(
        f'<li><div class="lg-pipe-img"><img src="{src}" alt="">{extra}</div><h4>{title}</h4><p>{text}</p></li>'
        for title, text, src, extra in stages) + "</ol>"
