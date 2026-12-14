"""The brows (optional), taken from the drawings' display versions with hair (refs_anime/<id>_hair.png); the
fitting drawings (refs_anime/<id>.png) are bald and have no brows.

The hair drawing is registered onto the fitting drawing by the two eye windows (normalised cross-correlation
of the luminance); the brow strokes are the difference hair - bald in a band above each eye, minus the hair;
where the hair covers a brow, the other brow mirrored about the face's mid-line fills it in. The ink (coverage
and colour) is resampled into the M0 crop frame at U x.
Usage (preview): python module3_vroid_rig/vroidfit_brows.py <stem>
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / _d) for _d in ("module1_perception", "module2_vroid_fitter", "module3_vroid_rig", "module4_skin_bake", "evaluation") if str(Path(__file__).resolve().parents[1] / _d) not in sys.path]
import vroidfit_common as vc  # noqa: E402
import vroidfit_lines as vl  # noqa: E402


MIRROR_FROM = None

def load(a):
    p = vc.CF / "refs_anime"
    bald = np.asarray(Image.open(p / f"{a}.png").convert("RGB"), np.float64) / 255.0
    hair = np.asarray(Image.open(p / f"{a}_hair.png").convert("RGB"), np.float64) / 255.0
    return bald, hair


def register(bald, hair, boxes, r=12):
    """Integer shift (dy, dx) of the hair drawing that best matches the bald one
    over the eye boxes, and its score.
    """
    lb, lh = bald @ vl.LW, hair @ vl.LW
    best, arg = -1e9, (0, 0)
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            s = 0.0
            for (x0, y0, x1, y1) in boxes:
                A = lb[y0:y1, x0:x1]
                B = lh[y0 + dy:y1 + dy, x0 + dx:x1 + dx]
                A, B = A - A.mean(), B - B.mean()
                s += float((A * B).sum() / np.sqrt((A * A).sum() * (B * B).sum() + 1e-12))
            if s > best:
                best, arg = s, (dy, dx)
    return arg, best


def brows(stem):
    a = vc.aid(stem)
    bald, hair = load(a)
    Hs, Ws = bald.shape[:2]
    mk = vc.load_marks(stem)
    boxes, cen = [], []
    for side in (-1, 1):
        p = np.asarray(mk["opening"][side], float)
        x0, x1, y0, y1 = p[:, 0].min(), p[:, 0].max(), p[:, 1].min(), p[:, 1].max()
        boxes.append((int(x0), int(y0), int(x1), int(y1)))
        cen.append(((x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0))
    (dy, dx), score = register(bald, hair, boxes)
    hair_r = np.roll(np.roll(hair, -dy, 0), -dx, 1)
    diff = hair_r - bald
    mag = np.linalg.norm(diff, axis=2)
    mid_x = 0.5 * (cen[0][0] + cen[1][0])
    vis, band = {}, {}
    for k, side in enumerate((-1, 1)):
        cx, cy, w, h = cen[k]
        top = boxes[k][1]
        y0, y1 = int(max(top - 1.4 * h, 0)), int(top - 0.05 * h)
        x0, x1 = int(cx - 0.75 * w), int(cx + 0.75 * w)
        m = np.zeros((Hs, Ws), bool)
        m[y0:y1, x0:x1] = mag[y0:y1, x0:x1] > 0.06
        hairm = np.zeros((Hs, Ws), bool)
        for x in range(x0, x1):
            col = m[y0:y1, x]
            if col[0]:
                k = np.argmin(col) if (~col).any() else len(col)
                hairm[y0:y0 + k, x] = True
        hairm = ndimage.binary_dilation(hairm, structure=np.ones((3, 1), bool), iterations=1)
        brow = m & ~hairm & (mag > 0.10)
        bald_ink = ndimage.binary_dilation((bald @ vl.LW) < 0.85 * float(np.median((bald @ vl.LW)[y0:y1, x0:x1])), iterations=3)
        brow &= ~bald_ink
        lab2, n2 = ndimage.label(ndimage.binary_closing(brow, iterations=1))
        keep = np.zeros(n2 + 1, bool)
        for i, sl in enumerate(ndimage.find_objects(lab2), 1):
            comp = lab2[sl] == i
            hh, ww = comp.shape
            if comp.sum() >= 12 and ww >= 1.5 * hh:
                keep[i] = True
        brow = keep[lab2] & brow
        hairm = hairm & ~ndimage.binary_dilation(brow, iterations=1)
        vis[side], band[side] = brow, (x0, y0, x1, y1, hairm)
    full = {}
    for side in (-1, 1):
        other = vis[-side]
        ys, xs = np.nonzero(other)
        mir = np.zeros_like(other)
        xm = np.round(2 * mid_x - xs).astype(int)
        ok = (xm >= 0) & (xm < Ws)
        mir[ys[ok], xm[ok]] = True
        mir = ndimage.binary_closing(mir, iterations=1)
        x0, y0, x1, y1, hairm = band[side]
        add = mir & ndimage.binary_dilation(hairm, iterations=2) & ~vis[side]
        full[side] = vis[side] | add
    src_side = None
    if MIRROR_FROM:
        src_side = (-1 if MIRROR_FROM == "L" else 1) if MIRROR_FROM in ("L", "R") else (-1 if vis[-1].sum() >= vis[1].sum() else 1)
        ys, xs = np.nonzero(full[src_side])
        mir = np.zeros_like(full[src_side])
        xm = np.round(2 * mid_x - xs).astype(int)
        ok = (xm >= 0) & (xm < Ws)
        mir[ys[ok], xm[ok]] = True
        full[-src_side] = ndimage.binary_closing(mir, iterations=1)
        vis[-src_side] = np.zeros_like(mir)
    stroke = ndimage.binary_dilation(full[-1] | full[1], iterations=1)
    peak = ndimage.maximum_filter(mag * stroke, size=5)
    a = np.where(stroke, np.clip(mag / np.maximum(peak, 1e-6), 0, 1), 0.0)
    c = np.clip(bald + diff / np.maximum(a, 0.05)[..., None], 0, 1)
    for side in (-1, 1):
        add = full[side] & ~vis[side]
        if add.any():
            ys, xs = np.nonzero(add)
            xo = np.clip(np.round(2 * mid_x - xs).astype(int), 0, Ws - 1)
            a[ys, xs] = a[ys, xo]
            c[ys, xs] = c[ys, xo]
    if src_side is not None:
        ys, xs = np.nonzero(stroke & ((np.arange(Ws)[None, :] - mid_x) * (-src_side) > 0))
        xo = np.clip(np.round(2 * mid_x - xs).astype(int), 0, Ws - 1)
        a[ys, xs] = a[ys, xo]
        c[ys, xs] = c[ys, xo]
    rec = {"shift_dy_dx": [int(dy), int(dx)], "ncc": round(score / 2, 3),
           "mirror_from": None if src_side is None else ("L" if src_side == -1 else "R"),
           "brow_px": {("L" if s == -1 else "R"): int(vis[s].sum()) for s in (-1, 1)},
           "filled_from_mirror_px": {("L" if s == -1 else "R"): int((full[s] & ~vis[s]).sum()) for s in (-1, 1)}}
    return a, c, rec


def to_crop(stem, a, c, U=vl.U):
    """Resample the 590-px brow ink into the M0 crop frame at U x (crop = (src - origin) * scale), only over the
    brows' box: (A, C, (row0, col0)) in U x crop pixels.
    """
    o, s = vc.m0_map(stem)
    ys, xs = np.nonzero(a > 0.01)
    if len(xs) == 0:
        return np.zeros((1, 1), np.float32), np.zeros((1, 1, 3), np.float32), (0, 0)
    cx0, cx1 = ((xs.min() - 3 - o[0]) * s * U), ((xs.max() + 4 - o[0]) * s * U)
    cy0, cy1 = ((ys.min() - 3 - o[1]) * s * U), ((ys.max() + 4 - o[1]) * s * U)
    r0, c0 = int(max(np.floor(cy0), 0)), int(max(np.floor(cx0), 0))
    r1, c1 = int(np.ceil(cy1)), int(np.ceil(cx1))
    yy, xx = np.mgrid[r0:r1, c0:c1].astype(np.float32)
    sx = ((xx + 0.5) / U - 0.5) / s + o[0]
    sy = ((yy + 0.5) / U - 0.5) / s + o[1]
    A = ndimage.map_coordinates(a, [sy, sx], order=1, mode="constant").astype(np.float32)
    Cc = np.stack([ndimage.map_coordinates(c[..., k], [sy, sx], order=1, mode="nearest") for k in range(3)], -1).astype(np.float32)
    return A, Cc, (r0, c0)


def brow_source(stem):
    a, c, rec = brows(stem)
    A, Cc, off = to_crop(stem, a, c)
    return {"a": A, "c": Cc, "off": off, "rec": rec}


def sample(src, fy, fx):
    """Brow coverage and colour at U x crop coordinates (fy, fx) (0 outside the box)."""
    r0, c0 = src["off"]
    a = ndimage.map_coordinates(src["a"], [fy - r0, fx - c0], order=1, mode="constant")
    c = np.stack([ndimage.map_coordinates(src["c"][..., k], [fy - r0, fx - c0], order=1, mode="nearest") for k in range(3)], 1)
    return a, c


if __name__ == "__main__":
    for s in sys.argv[1:] or ["AN_A01"]:
        stem = vc.stem_of(s)
        a, c, rec = brows(stem)
        bald, hair = load(vc.aid(stem))
        out = bald * (1 - a[..., None]) + c * a[..., None]
        d = vc.OUT / "scratch" / "brows"
        d.mkdir(parents=True, exist_ok=True)
        ys, xs = np.nonzero(a > 0.05)
        if len(xs) == 0:
            mk = vc.load_marks(stem)
            P = np.concatenate([np.asarray(mk["opening"][s_], float) for s_ in (-1, 1)])
            ys, xs = np.array([P[:, 1].min() - 60, P[:, 1].min()]).astype(int), np.array([P[:, 0].min(), P[:, 0].max()]).astype(int)
        box = (max(xs.min() - 40, 0), max(ys.min() - 40, 0), min(xs.max() + 40, 590), min(ys.max() + 60, 590))
        tiles = [Image.fromarray((x[box[1]:box[3], box[0]:box[2]] * 255).astype(np.uint8)) for x in (hair, bald, out)]
        tiles.append(Image.fromarray((a[box[1]:box[3], box[0]:box[2]] * 255).astype(np.uint8)).convert("RGB"))
        w, h = tiles[0].size
        sh = Image.new("RGB", (w, h * 4))
        for i, t in enumerate(tiles):
            sh.paste(t, (0, h * i))
        sh = sh.resize((w * 3, h * 12), Image.NEAREST)
        sh.save(d / f"brows_{stem}.png")
        print(stem, json.dumps(rec), flush=True)
