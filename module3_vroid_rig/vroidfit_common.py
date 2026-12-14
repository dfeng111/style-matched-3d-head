"""Shared helpers of the VRoid-template fit on the anime benchmark drawings: the hand-annotated marks, the
template's feature vertices that answer them, and point / polyline / polygon helpers for the common metrics.

The marks (data/anime_benchmark/marks_anime/<id>_marks.json, 590-px source pixels) are read and
converted to the M0 crop frame the fitter works in (crop = (source - origin) * scale). Mark ->
template feature: eye_outer_L|R / eye_inner_L|R -> the socket rim's canonical x-extremes (L =
image-left = the fitter's xneg side), nose_tip_center / nose_base_center -> mid-line skin vertices,
mouth_corner_L|R -> the mouth seam's x-extremes.
"""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CF = ROOT / "data" / "anime_benchmark"
M0, M1 = ROOT / "outputs" / "m0", ROOT / "outputs" / "m1"
OUT = ROOT / "outputs" / "vroidfit"
TPL = ROOT / "outputs" / "template" / "head.npz"
IDS = ["A01", "A02", "A03", "A04", "A05"]
OUTLINE = ["face_temple_L", "face_cheek_L", "face_jaw_back_L", "face_jaw_mid_L", "chin_bottom_center",
           "face_jaw_mid_R", "face_jaw_back_R", "face_cheek_R", "face_temple_R"]
NOSE_MOUTH = ["nose_tip_center", "nose_base_center", "mouth_corner_L", "mouth_corner_R", "lower_lip_center"]
NO_COUNTERPART = ["upper_lip_center", "upper_lip_peak_L", "upper_lip_peak_R", "nose_alar_L", "nose_alar_R",
                  "nose_root_center", "nose_bridge_mid_center"]
TPL_NOSE_TIP, TPL_NOSE_BASE = 394, 393
TPL_MOUTH_MID = (512, 580)


def stem_of(a):
    return a if a.startswith("AN_") else "AN_" + a


def aid(stem):
    return stem[3:] if stem.startswith("AN_") else stem


def m0_map(stem):
    """Return (origin, scale) with crop px = (source px - origin) * scale, as M0 writes
    it (letterbox-stripped source).
    """
    m0 = json.loads((M0 / f"{stem_of(stem)}.json").read_text())
    ox, oy = m0["crop_box"][:2]
    lb = m0.get("letterbox_offset") or [0, 0]
    return np.array([ox - lb[0], oy - lb[1]], float), float(m0["out_to_orig_scale"])


def to_crop(stem, xy):
    o, s = m0_map(stem)
    return (np.asarray(xy, float) - o) * s


def to_src(stem, xy):
    o, s = m0_map(stem)
    return np.asarray(xy, float) / s + o


def load_marks(stem, nc=False, frame="src"):
    """The hand-annotated marks. frame 'src' = 590-px picture, 'crop' = the M0 crop the fitter sees.
    Returns {"points": {name: (2,)}, "upper": {-1|1: (60, 2)}, "lower": {...}, "crease": {...} or None,
      "opening": {side: closed polygon (n, 2)}}; sides use the fitter's convention (-1 = image-left = 'L').
    """
    d = json.loads((CF / ("marks_anime_nc" if nc else "marks_anime") / f"{aid(stem)}_marks.json").read_text())
    conv = (lambda p: to_crop(stem, p)) if frame == "crop" else (lambda p: np.asarray(p, float))
    out = {"points": {k: conv(v) for k, v in d["points"].items()}, "upper": {}, "lower": {}, "crease": {}, "opening": {}}
    for side, key in ((-1, "L"), (1, "R")):
        up, lo = conv(d["eye_upper"][key]), conv(d["eye_lower"][key])
        out["upper"][side], out["lower"][side] = up, lo
        cr = (d.get("crease") or {}).get(key)
        out["crease"][side] = conv(cr) if cr else None
        out["opening"][side] = np.concatenate([up, lo[::-1][1:-1]])
    out["source"] = d.get("source")
    return out


def corner_names(side):
    k = "L" if side == -1 else "R"
    return f"eye_outer_{k}", f"eye_inner_{k}"


def template_features(V, rims, mouth_seam=None):
    """Feature vertex indices on the (canonical, undeformed) template: per side the outer / inner rim corner
    (canonical x-extremes; side -1 = xneg: outer = min x), nose tip / base, mouth seam corners.
    """
    feats = {}
    for side, idx in rims.items():
        idx = np.asarray(idx)
        lo, hi = int(idx[np.argmin(V[idx, 0])]), int(idx[np.argmax(V[idx, 0])])
        outer, inner = (lo, hi) if side == -1 else (hi, lo)
        k = "L" if side == -1 else "R"
        feats[f"eye_outer_{k}"], feats[f"eye_inner_{k}"] = outer, inner
    feats["nose_tip_center"], feats["nose_base_center"] = TPL_NOSE_TIP, TPL_NOSE_BASE
    if mouth_seam is not None:
        seam = np.asarray(mouth_seam)
        feats["mouth_corner_L"] = int(seam[np.argmin(V[seam, 0])])
        feats["mouth_corner_R"] = int(seam[np.argmax(V[seam, 0])])
    return feats


def mouth_seam(V, F, part, mouth_xyz):
    """The skin's slit at the mouth (boundary vertices of the skin within 0.15 of the mouth landmark), as the
    fitter finds it (m3_fit_face.load_template).
    """
    Fs = F[part == 0]
    E = np.sort(np.concatenate([Fs[:, [0, 1]], Fs[:, [1, 2]], Fs[:, [2, 0]]]), 1)
    uq, cnt = np.unique(E, axis=0, return_counts=True)
    bverts = np.unique(uq[cnt == 1])
    return bverts[np.linalg.norm(V[bverts] - mouth_xyz, axis=1) < 0.15]


def densify(poly, step=0.5, closed=False):
    P = np.asarray(poly, float)
    if closed:
        P = np.concatenate([P, P[:1]])
    out = [P[0]]
    for a, b in zip(P[:-1], P[1:]):
        n = max(1, int(np.ceil(np.linalg.norm(b - a) / step)))
        t = np.arange(1, n + 1)[:, None] / n
        out.append(a + t * (b - a))
    return np.concatenate([np.atleast_2d(o) for o in out])


def point_to_polyline(p, poly):
    """Distance from point p to an open polyline."""
    P = np.asarray(poly, float)
    a, b = P[:-1], P[1:]
    ab = b - a
    t = np.clip(((p - a) * ab).sum(1) / np.maximum((ab * ab).sum(1), 1e-12), 0, 1)
    q = a + t[:, None] * ab
    return float(np.linalg.norm(q - p, axis=1).min())


def two_way_mean(A, B):
    """Symmetric mean nearest distance between two densified point sets (the lid-line metric)."""
    from scipy.spatial import cKDTree
    da, _ = cKDTree(B).query(A)
    db, _ = cKDTree(A).query(B)
    return 0.5 * (float(da.mean()) + float(db.mean()))


def poly_mask(poly, shape):
    from PIL import Image, ImageDraw
    im = Image.new("L", (shape[1], shape[0]), 0)
    ImageDraw.Draw(im).polygon([tuple(map(float, p)) for p in poly], fill=255)
    return np.asarray(im) > 0


def ordered_loop(V2, edges):
    """Order the vertices of a closed boundary loop given its edges (indices into V2's rows). Returns indices."""
    edges = np.asarray(edges)
    nb = {}
    for a, b in edges:
        nb.setdefault(int(a), []).append(int(b))
        nb.setdefault(int(b), []).append(int(a))
    start = int(edges[0, 0])
    loop, prev, cur = [start], None, start
    while True:
        nxt = [n for n in nb[cur] if n != prev]
        if not nxt or nxt[0] == start:
            break
        prev, cur = cur, nxt[0]
        loop.append(cur)
        if len(loop) > len(nb) + 1:
            break
    return np.array(loop)


def split_lids(loop_xy, outer, inner):
    """Split a closed projected rim polygon (n, 2), ordered, into the upper and lower lid polylines between the
    points nearest to the outer and inner corners (image y down: the upper lid has the smaller mean y).
    """
    n = len(loop_xy)
    io = int(np.argmin(np.linalg.norm(loop_xy - outer, axis=1)))
    ii = int(np.argmin(np.linalg.norm(loop_xy - inner, axis=1)))
    a = [(io + k) % n for k in range(((ii - io) % n) + 1)]
    b = [(ii + k) % n for k in range(((io - ii) % n) + 1)]
    pa, pb = loop_xy[a], loop_xy[b]
    return (pa, pb) if pa[:, 1].mean() < pb[:, 1].mean() else (pb, pa)
