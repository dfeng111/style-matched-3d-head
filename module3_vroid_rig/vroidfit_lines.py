"""Clean the drawing's line work before it is baked.

Works on the M0 crop (the fitter's frame) and returns, at U x that resolution: img, the drawing enlarged and,
inside the line windows (each eye, the nose, the mouth), cleaned by a curve on each pixel's darkness below the
local skin colour (noise removed, ink kept, the eye openings left as drawn); skin, the local skin colour;
ink_a and ink_c, the ink's coverage and colour; nose, the nose window's three treatments; and outline (at the
crop's resolution), the drawn silhouette lines the bake must not sample.
Usage (previews): python module3_vroid_rig/vroidfit_lines.py <stem> [--out dir]
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / _d) for _d in ("module1_perception", "module2_vroid_fitter", "module3_vroid_rig", "module4_skin_bake", "evaluation") if str(Path(__file__).resolve().parents[1] / _d) not in sys.path]
import vroidfit_common as vc  # noqa: E402

U = 4
UH = 8
T0, T1 = 0.035, 0.11
LW = np.array([0.299, 0.587, 0.114])
FACE_CLASSES = (1, 2, 3, 4, 5, 10, 11, 12, 13)
OUTLINE_PX = 8


def sstep(x, a, b):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def windows(mk, H, W):
    """Crop-frame boxes (x0, y0, x1, y1) of the line windows: each eye (the opening's box grown 0.35 w
    sideways, 0.9 h up for the double-lid line, 0.35 h down), the nose (around the tip and base
    marks), the mouth (corners and slit).
    """
    out = {}
    for side, nm in ((-1, "eye_L"), (1, "eye_R")):
        p = np.asarray(mk["opening"][side], float)
        x0, x1, y0, y1 = p[:, 0].min(), p[:, 0].max(), p[:, 1].min(), p[:, 1].max()
        w, h = x1 - x0, y1 - y0
        out[nm] = (x0 - 0.35 * w, y0 - 0.9 * h, x1 + 0.35 * w, y1 + 0.35 * h)
    P = mk["points"]
    eye_w = np.mean([np.ptp(np.asarray(mk["opening"][s], float)[:, 0]) for s in (-1, 1)])
    nt, nb = np.asarray(P["nose_tip_center"], float), np.asarray(P["nose_base_center"], float)
    nc = 0.5 * (nt + nb)
    out["nose"] = (nc[0] - 0.35 * eye_w, min(nt[1], nb[1]) - 0.45 * eye_w, nc[0] + 0.35 * eye_w, max(nt[1], nb[1]) + 0.25 * eye_w)
    mL, mR, ml = (np.asarray(P[k], float) for k in ("mouth_corner_L", "mouth_corner_R", "lower_lip_center"))
    mw = abs(mR[0] - mL[0])
    my = np.mean([mL[1], mR[1], ml[1]])
    out["mouth"] = (min(mL[0], mR[0]) - 0.30 * mw, my - 0.30 * mw, max(mL[0], mR[0]) + 0.30 * mw, my + 0.30 * mw)
    return {k: (int(max(np.floor(a), 0)), int(max(np.floor(b), 0)), int(min(np.ceil(c), W)), int(min(np.ceil(d), H)))
            for k, (a, b, c, d) in out.items()}


def clean_window(reg, om):
    """reg (h, w, 3) 0..1 at the crop's resolution, om its opening mask -> (out, skin, m2, dirv) at
    UH x (float32) and om at UH x.
    """
    reg = reg.astype(np.float32)
    h, w = reg.shape[:2]
    lum = reg @ LW
    skin_l = float(np.median(lum))
    skin_c = np.median(reg.reshape(-1, 3)[lum.reshape(-1) > 0.97 * skin_l], 0)
    ink0 = ndimage.binary_dilation((np.linalg.norm(reg - skin_c, axis=2) > 0.05) | om, iterations=2)
    wgt = ndimage.gaussian_filter((~ink0).astype(float), 6)
    skin = np.stack([ndimage.gaussian_filter(reg[..., k] * (~ink0), 6) for k in range(3)], -1) / np.maximum(wgt, 1e-6)[..., None]
    skin = np.where((wgt > 0.02)[..., None], skin, skin_c)
    up = np.clip(cv2.resize(reg.astype(np.float32), (w * UH, h * UH), interpolation=cv2.INTER_CUBIC), 0, 1)
    sk = cv2.resize(skin.astype(np.float32), (w * UH, h * UH), interpolation=cv2.INTER_CUBIC)
    omh = cv2.resize(om.astype(np.float32), (w * UH, h * UH), interpolation=cv2.INTER_LINEAR) > 0.5
    diff = sk - up
    drop = diff @ LW.astype(np.float32)
    drop_s = ndimage.gaussian_filter(drop, 0.20 * UH)
    m = np.maximum(drop_s, 0) * sstep(drop_s, T0, T1)
    m2 = m + 0.8 * (m - ndimage.gaussian_filter(m, 0.6 * UH))
    m2 = np.clip(m2, 0, ndimage.maximum_filter(m, size=int(1.5 * UH) | 1))
    dirv = diff / np.maximum(drop, 0.02)[..., None]
    dirv = np.stack([ndimage.gaussian_filter(dirv[..., k], 0.25 * UH) for k in range(3)], -1)
    out = sk - dirv * m2[..., None]
    out = np.where(omh[..., None], up, out)
    m2 = np.where(omh, 0.0, m2)
    return np.clip(out, 0, 1), sk, m2, dirv, omh


def down(a, f):
    h, w = a.shape[0] // f, a.shape[1] // f
    sh = (h, f, w, f) + a.shape[2:]
    return a[:h * f, :w * f].reshape(sh).mean((1, 3))


def clean_drawing(stem, need=("img", "skin", "ink_a", "ink_c")):
    """Clean the line work of a stem's drawing -> a dict: img, skin, ink_a, ink_c at U x the crop's resolution;
    outline and open, masks at the crop's resolution; nose, the nose window's treatments; H, W, rec. need: the
    arrays at U to keep (the others are returned as None).
    """
    rgba = np.asarray(Image.open(vc.M0 / f"{stem}.png").convert("RGBA"), np.float64) / 255.0
    rgb, alpha = rgba[..., :3], rgba[..., 3]
    H, W = alpha.shape
    mk = vc.load_marks(stem, frame="crop")
    openm = vc.poly_mask(mk["opening"][-1], (H, W)) | vc.poly_mask(mk["opening"][1], (H, W))
    p19 = np.asarray(Image.open(vc.M1 / f"{stem}_parse19.png"))
    big = lambda a, inter=cv2.INTER_CUBIC: cv2.resize(a.astype(np.float32), (W * U, H * U), interpolation=inter)  # noqa: E731
    img = np.clip(big(rgb), 0, 1)
    skin = img.copy() if "skin" in need else None
    ink_a = np.zeros((H * U, W * U), np.float32)
    ink_c = np.zeros((H * U, W * U, 3), np.float32) if "ink_c" in need else None
    face = np.isin(p19, FACE_CLASSES) & (alpha > 0.5)
    edge = face ^ ndimage.binary_erosion(face, iterations=1)
    edge |= (alpha > 0.5) ^ ndimage.binary_erosion(alpha > 0.5, iterations=1)
    band = ndimage.binary_dilation(edge, iterations=OUTLINE_PX)
    skin_lum = float(np.median((rgb @ LW)[(p19 == 1) & (alpha > 0.5)]))
    outline = band & ((rgb @ LW) < 0.80 * skin_lum)
    outline = ndimage.binary_dilation(outline, iterations=1)
    wins = windows(mk, H, W)
    nose = {}
    rec = {"windows": wins}
    for name, (x0, y0, x1, y1) in wins.items():
        reg, om = rgb[y0:y1, x0:x1], openm[y0:y1, x0:x1]
        out, sk, m2, dirv, omh = clean_window(reg, om)
        peak = ndimage.maximum_filter(m2, size=int(2 * UH) | 1)
        a = np.where(peak > 1e-4, m2 / np.maximum(peak, 1e-4), 0.0)
        kc = sk - dirv * peak[..., None]
        f = UH // U
        outd, skd, ad, kcd, m2d = down(out, f), down(sk, f), down(a, f), down(kc, f), down(m2, f)
        hh, ww = outd.shape[:2]
        yy, xx = np.mgrid[0:hh, 0:ww]
        dist = np.minimum(np.minimum(yy, hh - 1 - yy), np.minimum(xx, ww - 1 - xx))
        fw = np.clip(dist / 12.0, 0, 1)[..., None]
        sl = (slice(y0 * U, y0 * U + hh), slice(x0 * U, x0 * U + ww))
        img[sl] = fw * outd + (1 - fw) * img[sl]
        if skin is not None:
            skin[sl] = fw * skd + (1 - fw) * skin[sl]
        ink_a[sl] = np.maximum(ink_a[sl], fw[..., 0] * ad)
        if ink_c is not None:
            ink_c[sl] = np.where((fw * ad[..., None]) > 0, kcd, ink_c[sl])
        rec[name] = {"ink_px": int((m2d > 0.05).sum()), "peak_darkness": round(float(m2d.max()), 3)}
        if name == "nose":
            nose = nose_variants(outd, skd, m2d, reg, om)
            nose["slice"] = sl
            nose["fw"] = fw
            rec["nose"].update(nose.pop("rec"))
    out = {"img": img, "skin": skin, "ink_a": ink_a, "ink_c": ink_c, "outline": outline, "open": openm, "nose": nose,
           "H": H, "W": W, "rec": rec}
    for k in ("img", "skin", "ink_a", "ink_c"):
        if k not in need:
            out[k] = None
    return out


def nose_variants(out, sk, m2, reg, om):
    """The nose window's three treatments (at U): 3 = the cleaned wedge (out), 1 = the mark
    removed (the local skin), 2 = a soft shadow: the mark's own lighter brown, laid with 0.75
    x a Gaussian of the mark (sigma 1.5 mm).
    """
    mark = m2 > 0.03
    lab, n = ndimage.label(mark)
    if n > 1:
        sizes = ndimage.sum(mark, lab, range(1, n + 1))
        mark = np.isin(lab, 1 + np.nonzero(sizes > 0.10 * sizes.max())[0])
    core = mark.astype(float)
    sig = 1.5 / 0.40 * U
    G = ndimage.gaussian_filter(core, sig)
    G = G / max(G.max(), 1e-9)
    rl = reg @ LW
    sl = float(np.median(rl))
    mid = (rl < 0.93 * sl) & (rl > 0.60 * sl) & ~om
    shadow = np.median(reg[mid], 0) if mid.sum() > 5 else np.median(sk.reshape(-1, 3), 0) * np.array([0.85, 0.75, 0.72])
    k = 0.75 * G[..., None]
    v2 = sk * (1 - k) + shadow * k
    return {1: sk.copy(), 2: v2, 3: out.copy(), "mark": mark,
            "rec": {"mark_px": int(mark.sum()), "shadow_rgb": [round(float(c) * 255, 1) for c in shadow], "blur_sigma_px": round(sig, 1)}}


def with_nose(C, variant):
    """The cleaned drawing with the nose window in treatment `variant` (1, 2 or 3; 3 = C['img'] as cleaned)."""
    img = C["img"].copy()
    if variant == 3 or not C["nose"]:
        return img
    sl, fw = C["nose"]["slice"], C["nose"]["fw"]
    img[sl] = fw * C["nose"][variant] + (1 - fw) * img[sl]
    return img


def nose_window(C, variant):
    """Only the nose window of with_nose(C, variant) (small): (array at U, (row0, col0) at U)."""
    sl, fw = C["nose"]["slice"], C["nose"]["fw"]
    base = C["img"][sl]
    win = base if variant == 3 else fw * C["nose"][variant] + (1 - fw) * base
    return win.astype(np.float32), (sl[0].start, sl[1].start)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stems", nargs="*", default=["AN_A01"])
    ap.add_argument("--out", default=str(vc.OUT / "scratch" / "lines"))
    args = ap.parse_args()
    od = Path(args.out)
    od.mkdir(parents=True, exist_ok=True)
    for s in args.stems:
        stem = vc.stem_of(s)
        C = clean_drawing(stem)
        rgb = np.asarray(Image.open(vc.M0 / f"{stem}.png").convert("RGB"), np.float64) / 255.0
        H, W = C["H"], C["W"]
        tiles = []
        for name, (x0, y0, x1, y1) in C["rec"]["windows"].items():
            o = cv2.resize(rgb[y0:y1, x0:x1].astype(np.float32), ((x1 - x0) * U, (y1 - y0) * U), interpolation=cv2.INTER_NEAREST)
            sl = (slice(y0 * U, y1 * U), slice(x0 * U, x1 * U))
            row = [o, C["img"][sl], np.repeat(C["ink_a"][sl][..., None], 3, -1)]
            if name == "nose":
                row += [with_nose(C, 1)[sl], with_nose(C, 2)[sl]]
            tiles.append(np.concatenate([np.clip(t, 0, 1) for t in row], 1))
        Wd = max(t.shape[1] for t in tiles)
        sheet = np.ones((sum(t.shape[0] for t in tiles), Wd, 3))
        y = 0
        for t in tiles:
            sheet[y:y + t.shape[0], :t.shape[1]] = t
            y += t.shape[0]
        Image.fromarray((sheet * 255).astype(np.uint8)).save(od / f"lines_{stem}.png")
        Image.fromarray((C["outline"] * 255).astype(np.uint8)).save(od / f"outline_{stem}.png")
        (od / f"lines_{stem}.json").write_text(json.dumps(C["rec"], indent=1))
        print(stem, json.dumps(C["rec"])[:400], flush=True)


if __name__ == "__main__":
    main()
