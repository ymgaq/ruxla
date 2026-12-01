"""Builds site/project/og-image.png, the preview of links to the project page:
the README banner above the overview diagram, 1200x630 (rendered at 2x).
Needs Pillow and NumPy.

    python scripts/make_og_image.py
"""
import numpy as np
from PIL import Image

root = str(__import__("pathlib").Path(__file__).resolve().parent.parent)
out = f"{root}/site/project/og-image.png"
W, H = 2400, 1260
banner = np.asarray(Image.open(f"{root}/docs/assets/ruxla-banner.png").convert("RGB")).astype(np.int16)
over = np.asarray(Image.open(f"{root}/docs/assets/ruxla-overview.png").convert("RGB")).astype(np.int16)

def to_white(a, bg):
    """Pixels within 3 of the background color become pure white."""
    a = a.copy()
    near = np.abs(a - np.array(bg)).max(axis=2) <= 3
    a[near] = 255
    return a

def bbox(a, pad):
    ink = (a < 250).any(axis=2)
    ys, xs = np.where(ink)
    return a[max(ys.min() - pad, 0):ys.max() + pad, max(xs.min() - pad, 0):xs.max() + pad]

banner = bbox(to_white(banner, banner[2, 2]), 10)
over = bbox(over, 10)
b = Image.fromarray(banner.astype(np.uint8))
o = Image.fromarray(over.astype(np.uint8))
bh = 400
b = b.resize((round(b.width * bh / b.height), bh), Image.LANCZOS)
ow = 2240
o = o.resize((ow, round(o.height * ow / o.width)), Image.LANCZOS)
gap = 46
top = (H - (b.height + gap + o.height)) // 2
canvas = Image.new("RGB", (W, H), "white")
canvas.paste(b, ((W - b.width) // 2, top))
canvas.paste(o, ((W - o.width) // 2, top + b.height + gap))
canvas.resize((1200, 630), Image.LANCZOS).save(out, optimize=True)
