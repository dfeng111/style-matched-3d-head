"""Prepare a drawn side view as depth evidence for the fitter.

After M0 / M1 on the side view (its own stem), it is aligned to the front view's crop frame by the eye line
and the chin (vertical offset and scale) and reduced to the face (the parse's skin, brow, eye, nose and mouth
classes, else the 7-class face mask) on white. The result is written where the fitter's profile term reads
side views: view_+090.png (nose toward image-right) or view_-090.png (left-facing), with mv.json.

Usage: python module2_vroid_fitter/side_view.py <front stem> <side stem> [--facing right|left|auto]
Writes outputs/side/<front stem>/{view_+090.png, side_aligned.png, face_aligned_mask.png, mv.json}
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]
M0, M1 = ROOT / "outputs" / "m0", ROOT / "outputs" / "m1"
OUT = ROOT / "outputs" / "side"
FACE19 = (1, 2, 3, 4, 5, 6, 10, 11, 12, 13)


def eye_chin(stem):
    f = json.loads((M1 / f"{stem}.json").read_text())
    eyes = f["eyes"]
    eye_y = float(np.mean([e["center"][1] for e in eyes])) if eyes else None
    chin = f["chin"]
    lp = M1 / f"{stem}_landmarks28.json"
    if lp.exists():
        k = json.loads(lp.read_text()).get("keypoints")
        if k and k[2][2] >= 0.5:
            chin = k[2][:2]
    return eye_y, (float(chin[1]) if chin else None)


def face_mask(stem):
    p19p = M1 / f"{stem}_parse19.png"
    if p19p.exists():
        p19 = np.asarray(Image.open(p19p))
        m = np.isin(p19, FACE19)
        if m.sum() > 2000:
            m = ndimage.binary_fill_holes(ndimage.binary_opening(m, iterations=2))
            lab, n = ndimage.label(m)
            if n > 1:
                m = lab == (1 + int(np.argmax(ndimage.sum(m, lab, range(1, n + 1)))))
            return m, "parse19"
    m = np.asarray(Image.open(M1 / f"{stem}_face_mask.png").convert("L")) > 127
    return m, "face_mask"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("front")
    ap.add_argument("side")
    ap.add_argument("--facing", choices=["right", "left", "auto"], default="auto", help="which way the nose points in the side view (auto: decided "
                                                                                        "from the face's place in the head box)")
    a = ap.parse_args()
    ef, cf = eye_chin(a.front)
    es, cs = eye_chin(a.side)
    if None in (ef, cf, es, cs):
        raise SystemExit(f"eye line / chin missing: front {ef, cf} side {es, cs}")
    Hf, Hs = cf - ef, cs - es
    k = Hf / Hs
    img = np.asarray(Image.open(M0 / f"{a.side}.png").convert("RGBA"), np.float32) / 255.0
    rgb = img[..., :3] * img[..., 3:] + (1 - img[..., 3:])
    mask, src = face_mask(a.side)
    ys, xs = np.nonzero(mask)
    facing = a.facing
    if facing == "auto":
        f = json.loads((M1 / f"{a.side}.json").read_text())
        hb = f.get("head_bbox") or f["face_bbox"]
        facing = "right" if xs.mean() > 0.5 * (hb[0] + hb[2]) else "left"
    H, W = mask.shape
    cx = float(xs.mean())
    yy, xx = np.mgrid[0:H, 0:W]
    ys_src = es + (yy - ef) / k
    xs_src = cx + (xx - 512) / k
    coords = [ys_src.ravel(), xs_src.ravel()]
    aligned = np.stack([ndimage.map_coordinates(rgb[..., c], coords, order=1, mode="constant", cval=1.0).reshape(H, W) for c in range(3)], -1)
    m_al = ndimage.map_coordinates(mask.astype(np.float32), coords, order=1, mode="constant", cval=0.0).reshape(H, W) > 0.5
    face_only = np.where(m_al[..., None], aligned, 1.0)
    out = OUT / a.front
    out.mkdir(parents=True, exist_ok=True)
    view = "+090" if facing == "right" else "-090"
    Image.fromarray((face_only * 255).astype(np.uint8)).save(out / f"view_{view}.png")
    Image.fromarray((aligned * 255).astype(np.uint8)).save(out / "side_aligned.png")
    Image.fromarray((m_al * 255).astype(np.uint8)).save(out / "face_aligned_mask.png")
    rec = {"offset": [0, 0], "scale": 1.0, "source": a.side, "facing": facing, "mask_source": src,
           "front": {"eye_y": ef, "chin_y": cf}, "side": {"eye_y": es, "chin_y": cs}, "scale_side_to_front": round(k, 4),
           "views": [view]}
    (out / "mv.json").write_text(json.dumps(rec, indent=1))
    print(f"{a.front} <- {a.side}: facing {facing}, scale {k:.3f} (face height {Hs:.0f} -> {Hf:.0f} px), mask {src} {int(mask.sum())} px -> {out}")


if __name__ == "__main__":
    main()
