"""Gaze for the fitted heads: the eye surface stays and only the iris moves, under four position morph targets
(LookLeft / LookRight / LookUp / LookDown; "left" is the character's left).

The eye texture keeps only the sclera, filled in where the iris was drawn; the drawn iris becomes a thin
alpha-masked shell on the eye surface or, with --flat-iris, on a flat disc behind the fitted rim.

Reads: asm.npz, params.json, the M0 crop, the marks, <tex-dir>/<stem>/atlas.png + atlas_uv.npz
Writes <tex-dir>/<stem>/: atlas_sclera.png, iris.png, gaze.npz (shell V, F, UV, offsets), gaze.json
Usage: python module3_vroid_rig/vroidfit_gaze.py --asm-dir <asm> --m3-dir <m3> --tex-dir <tex> [stems]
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
import vroidfit_assemble as va  # noqa: E402
from vroidfit_texture import raster_uv  # noqa: E402
from m4_eyes import pose_tensors, project_np  # noqa: E402

SHELL_OFF = 0.0008
GAZE = {"LookLeft": (0.30, 0.0), "LookRight": (-0.30, 0.0), "LookUp": (0.0, 0.20), "LookDown": (0.0, -0.20)}
TEXN = 512
RING_KEEP = False
FLAT_OFF_MM = None
COVER_MARGIN_MM = 0.2
GAZE_ROTATE = None
GAZE_TRAVEL_MM = {"h": 7.4, "v": 4.05}
GAZE_SINK_IN = False
GAZE_SINK_MAX_MM = 2.0
DISC_CAP = False
COVER_GATE = False
IRIS_FIT_CHROMA = False
IRIS_FIT_C_ADD, IRIS_FIT_L_MIN = 6.0, 40.0
COVER_PARTS = ("face",)
DISC_CAP_MAX_MM = 3.0
PATH_MARGIN_MM = 0.1
GAZE_SINK_MM = 0.0
CLEAN_WHITE = False
WHITE_FILL = 1.05
WHITE_PURE = 1.04
DISC_FADE = 1.07
IRIS_MASK = False
SCLERA_KEEP_WHITE = False
IRIS_GROW_WHITENED = 0
IRIS_REACH = 1.15
IRIS_DARK = 0.5
IRIS_EDGE_PX = 2.0
DISC_OPAQUE_PX = 1.0
DISC_FADE_PX = 1.0
FILL_PURE_PX = 3.1
FILL_OUT_PX = 3.8
FILL_EDGE_PX = 1.5


def iris_mask(rgb, opening, ell):
    """Return the mask of the iris as drawn (crop px): the 1.0 x ellipse in the opening and every dark or
      iris-coloured pixel of the opening joined to it within IRIS_REACH x the ellipse. Outside the ellipse,
      pixels within IRIS_EDGE_PX of the opening's edge (the band's fringe, the lower lid line) are left out.
    """
    lum = (rgb @ np.array([0.299, 0.587, 0.114], np.float32)) / 255.0
    hsv = cv2.cvtColor(np.clip(rgb, 0, 255).astype(np.uint8), cv2.COLOR_RGB2HSV).astype(np.float32) / np.array([180.0, 255.0, 255.0], np.float32)
    shape = lum.shape
    e10 = ellipse_mask(shape, ell, 1.0) & opening
    cand = opening & ((lum < IRIS_DARK) | ((hsv[..., 1] > 0.30) & (hsv[..., 2] < 0.95))) & ellipse_mask(shape, ell, IRIS_REACH)
    din = ndimage.distance_transform_edt(opening)
    cand &= e10 | (din > IRIS_EDGE_PX)
    core = ellipse_mask(shape, ell, 0.9) & opening
    lab, n = ndimage.label(cand | core)
    keep = np.unique(lab[core & (lab > 0)])
    D = (np.isin(lab, keep) & (lab > 0)) | e10
    return ndimage.binary_fill_holes(D) & opening


def harmonic_fill(img, unknown, known, iters=600):
    """Fill the unknown pixels smoothly (Jacobi on the 4-neighbour Laplace equation) from the known
    ones around them; pixels neither known nor unknown take no part (a no-flux edge). img (H, W,
    3) float; returns the filled copy.
    """
    out = img.astype(np.float64).copy()
    ys, xs = np.nonzero(unknown)
    if len(ys) == 0:
        return out
    y0, y1 = max(ys.min() - 2, 0), min(ys.max() + 3, img.shape[0])
    x0, x1 = max(xs.min() - 2, 0), min(xs.max() + 3, img.shape[1])
    X = out[y0:y1, x0:x1]
    U_ = unknown[y0:y1, x0:x1]
    K = known[y0:y1, x0:x1]
    act = (U_ | K).astype(np.float64)
    if K.any():
        X[U_] = np.median(X[K], axis=0)
    for _ in range(iters):
        num = np.zeros_like(X)
        den = np.zeros(X.shape[:2])
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            sh = np.roll(np.roll(X * act[..., None], dy, 0), dx, 1)
            sa = np.roll(np.roll(act, dy, 0), dx, 1)
            num += sh
            den += sa
        new = num / np.maximum(den, 1e-9)[..., None]
        X[U_] = new[U_]
    out[y0:y1, x0:x1] = X
    return out


def grow_whitened(rgb, opening, Mm, rounds):
    """Grow the iris mask Mm by the dark drawn pixels that the eye-white fill of run() would lighten by > 0.25
    where they are seen at rest (past the disc's alpha-0.5 edge), joined to the mask through dark pixels
    within FILL_OUT_PX; repeated `rounds` times or until none is added. Returns the mask and a record.
    """
    lw_ = np.array([0.299, 0.587, 0.114], np.float32)
    lum_ = (rgb @ lw_) / 255.0
    chroma_ = (rgb.max(-1) - rgb.min(-1)) / 255.0
    din_ = ndimage.distance_transform_edt(opening)
    eight = np.ones((3, 3), bool)
    added, left = [], None
    for _ in range(rounds + 1):
        dout = ndimage.distance_transform_edt(~Mm)
        ell_in = opening & (dout <= FILL_OUT_PX) & (Mm | (din_ > FILL_EDGE_PX))
        filled = harmonic_fill(rgb, ell_in, opening & ~ell_in & (lum_ >= 0.5))
        w_ = np.clip((FILL_OUT_PX - dout) / (FILL_OUT_PX - FILL_PURE_PX), 0.0, 1.0)[..., None]
        if SCLERA_KEEP_WHITE:
            ramp_ = np.clip((dout - DISC_OPAQUE_PX) / DISC_FADE_PX, 0.0, 1.0)
            soft_ = np.clip(ndimage.gaussian_filter(((lum_ >= 0.55) & (chroma_ < 0.16)).astype(np.float32), 0.7), 0.0, 1.0)
            w_ = (1.0 - (soft_ * ramp_)[..., None]) * w_
        scl = np.where(ell_in[..., None], w_ * filled + (1 - w_) * rgb, rgb)
        whit = opening & (lum_ < 0.6) & ((scl @ lw_) / 255.0 - lum_ > 0.25) & (dout > DISC_OPAQUE_PX + 0.5 * DISC_FADE_PX)
        left = int(whit.sum())
        if len(added) == rounds:
            break
        dark = opening & (lum_ < 0.6) & ~Mm & (din_ > FILL_EDGE_PX) & (dout <= FILL_OUT_PX)
        lab, n = ndimage.label(dark, structure=eight)
        touch = np.unique(lab[ndimage.binary_dilation(Mm, structure=eight) & (lab > 0)])
        add = np.isin(lab, touch) & (lab > 0) & whit
        if not add.any():
            break
        Mm = Mm | add
        added.append(int(add.sum()))
    return Mm, {"rounds": rounds, "added_px_per_round": added, "whitened_px_seen_at_rest_left": left}


class Plane:
    """The iris disc's plane: the fitted rim's socket frame (as Ball) with h = the rim's mean height - off. q > 0
    bounds the region the shell grid may use (1.6 x / 1.8 x the opening's half extents).
    """

    def __init__(self, V, loop, off):
        self.c, self.u, self.v, self.n, loc = va.socket_frame(V, loop)
        self.a0, self.b0 = 0.5 * (loc[:, 0].max() + loc[:, 0].min()), 0.5 * (loc[:, 1].max() + loc[:, 1].min())
        self.hw, self.hh = 0.5 * (loc[:, 0].max() - loc[:, 0].min()), 0.5 * (loc[:, 1].max() - loc[:, 1].min())
        self.ax, self.ay = 1.6 * self.hw, 1.8 * self.hh
        self.loc = loc
        self.h_rim_mean = float(loc[:, 2].mean())
        self.h0 = self.h_rim_mean - off

    def q(self, a, b):
        return 1 - ((a - self.a0) / self.ax) ** 2 - ((b - self.b0) / self.ay) ** 2

    def height(self, a, b):
        return np.full(np.shape(a), self.h0)

    def point(self, a, b, off=0.0):
        a = np.atleast_1d(a)
        return self.c + np.outer(a, self.u) + np.outer(np.atleast_1d(b), self.v) + np.outer(np.full(len(a), self.h0 + off), self.n)


def cover_field(V, F, faces, plane, n=420):
    """The highest h (toward the viewer) of the triangles `faces` over a grid in the plane's (a, b), NaN
    where none: (grid a, grid b, H).
    """
    X = V - plane.c
    a, b, h = X @ plane.u, X @ plane.v, X @ plane.n
    ga = np.linspace(plane.a0 - plane.ax, plane.a0 + plane.ax, n)
    gb = np.linspace(plane.b0 - plane.ay, plane.b0 + plane.ay, n)
    Hf = np.full((n, n), -np.inf)
    da, db = ga[1] - ga[0], gb[1] - gb[0]
    for f in faces:
        (xa, ya), (xb, yb), (xc, yc) = np.stack([a[F[f]], b[F[f]]], 1)
        i0, i1 = int(np.floor((min(xa, xb, xc) - ga[0]) / da)), int(np.ceil((max(xa, xb, xc) - ga[0]) / da))
        j0, j1 = int(np.floor((min(ya, yb, yc) - gb[0]) / db)), int(np.ceil((max(ya, yb, yc) - gb[0]) / db))
        i0, j0, i1, j1 = max(i0, 0), max(j0, 0), min(i1, n - 1), min(j1, n - 1)
        if i1 < i0 or j1 < j0:
            continue
        A_, B_ = np.meshgrid(ga[i0:i1 + 1], gb[j0:j1 + 1], indexing="ij")
        den = (yb - yc) * (xa - xc) + (xc - xb) * (ya - yc)
        if abs(den) < 1e-18:
            continue
        w1 = ((yb - yc) * (A_ - xc) + (xc - xb) * (B_ - yc)) / den
        w2 = ((yc - ya) * (A_ - xc) + (xa - xc) * (B_ - yc)) / den
        w3 = 1 - w1 - w2
        ins = (w1 >= 0) & (w2 >= 0) & (w3 >= 0)
        hh = w1 * h[F[f][0]] + w2 * h[F[f][1]] + w3 * h[F[f][2]]
        sub = Hf[i0:i1 + 1, j0:j1 + 1]
        upd = ins & (hh > sub)
        sub[upd] = hh[upd]
    Hf[~np.isfinite(Hf)] = np.nan
    return ga, gb, Hf


def cover_field_gate(V, F, part, part_name, plane, n=420):
    """The front-most surface (highest h) of the Loop-smoothed head (as head_morphs.glb writes it), every part,
    over the plane's (a, b) grid; NaN where that surface is an eye surface or where there is none. Returns
    (grid a, grid b, H) as cover_field does.
    """
    from vroidfit_render import subdivide_skin
    Vs, Fs, Ps = subdivide_skin(V, F, part)[:3]
    eye_codes = np.unique(part[np.isin(part_name.astype(str), ("eye_L", "eye_R"))])
    X = Vs - plane.c
    a, b, h = X @ plane.u, X @ plane.v, X @ plane.n
    ga = np.linspace(plane.a0 - plane.ax, plane.a0 + plane.ax, n)
    gb = np.linspace(plane.b0 - plane.ay, plane.b0 + plane.ay, n)
    Hf = np.full((n, n), -np.inf)
    Ef = np.zeros((n, n), bool)
    da, db = ga[1] - ga[0], gb[1] - gb[0]
    amin, amax, bmin, bmax = a[Fs].min(1), a[Fs].max(1), b[Fs].min(1), b[Fs].max(1)
    near = (amax >= ga[0]) & (amin <= ga[-1]) & (bmax >= gb[0]) & (bmin <= gb[-1])
    for fi in np.nonzero(near)[0]:
        f = Fs[fi]
        (xa, ya), (xb, yb), (xc, yc) = np.stack([a[f], b[f]], 1)
        i0, i1 = int(np.floor((min(xa, xb, xc) - ga[0]) / da)), int(np.ceil((max(xa, xb, xc) - ga[0]) / da))
        j0, j1 = int(np.floor((min(ya, yb, yc) - gb[0]) / db)), int(np.ceil((max(ya, yb, yc) - gb[0]) / db))
        i0, j0, i1, j1 = max(i0, 0), max(j0, 0), min(i1, n - 1), min(j1, n - 1)
        if i1 < i0 or j1 < j0:
            continue
        A_, B_ = np.meshgrid(ga[i0:i1 + 1], gb[j0:j1 + 1], indexing="ij")
        den = (yb - yc) * (xa - xc) + (xc - xb) * (ya - yc)
        if abs(den) < 1e-18:
            continue
        w1 = ((yb - yc) * (A_ - xc) + (xc - xb) * (B_ - yc)) / den
        w2 = ((yc - ya) * (A_ - xc) + (xa - xc) * (B_ - yc)) / den
        w3 = 1 - w1 - w2
        ins = (w1 >= 0) & (w2 >= 0) & (w3 >= 0)
        hh = w1 * h[f[0]] + w2 * h[f[1]] + w3 * h[f[2]]
        sub = Hf[i0:i1 + 1, j0:j1 + 1]
        upd = ins & (hh > sub)
        sub[upd] = hh[upd]
        Ef[i0:i1 + 1, j0:j1 + 1][upd] = bool(np.isin(Ps[fi], eye_codes))
    Hf[~np.isfinite(Hf) | Ef] = np.nan
    return ga, gb, Hf


def field_at(field, a, b):
    ga, gb, Hf = field
    i = np.clip(np.round((a - ga[0]) / (ga[1] - ga[0])).astype(int), 0, len(ga) - 1)
    j = np.clip(np.round((b - gb[0]) / (gb[1] - gb[0])).astype(int), 0, len(gb) - 1)
    return Hf[i, j]


class Ball:
    """The eyeball exactly as vroidfit_assemble.eyeball builds it (socket frame from the fitted rim)."""

    def __init__(self, V, loop, margin=0.006):
        self.c, self.u, self.v, self.n, loc = va.socket_frame(V, loop)
        self.a0, self.b0 = 0.5 * (loc[:, 0].max() + loc[:, 0].min()), 0.5 * (loc[:, 1].max() + loc[:, 1].min())
        self.hw, self.hh = 0.5 * (loc[:, 0].max() - loc[:, 0].min()), 0.5 * (loc[:, 1].max() - loc[:, 1].min())
        self.ax, self.ay, self.az = 1.15 * self.hw, 1.2 * self.hh, 0.45 * self.hw
        cap = self.az * np.sqrt(np.clip(1 - ((loc[:, 0] - self.a0) / self.ax) ** 2 - ((loc[:, 1] - self.b0) / self.ay) ** 2, 0, None))
        self.cz = float(np.min(loc[:, 2] - margin - cap))

    def q(self, a, b):
        return 1 - ((a - self.a0) / self.ax) ** 2 - ((b - self.b0) / self.ay) ** 2

    def point(self, a, b, off=0.0):
        h = self.cz + self.az * np.sqrt(np.clip(self.q(a, b), 0, None)) + off
        return self.c + np.outer(a, self.u) + np.outer(b, self.v) + np.outer(h, self.n)


LIFT_MIN = 0.5 * SHELL_OFF


def lift_shell(P, Fq, surf, n_iter=6, k=7):
    """Raise shell vertices along the socket normal until every shell triangle lies at least LIFT_MIN above the
    eye surface `surf` at k x k barycentric samples. Returns the lifted positions and the largest lift.
    """
    s, t = np.meshgrid(np.linspace(0, 1, k), np.linspace(0, 1, k))
    m = s + t <= 1.0
    bary = np.stack([1 - s[m] - t[m], s[m], t[m]], 1)
    P = P.copy()
    total = np.zeros(len(P))
    for _ in range(n_iter):
        S = np.einsum("kj,tjc->tkc", bary, P[Fq])
        rel = S - surf.c
        a, b, h = rel @ surf.u, rel @ surf.v, rel @ surf.n
        need = surf.height(a.ravel(), b.ravel()).reshape(a.shape) + LIFT_MIN - h
        need = np.where(surf.q(a, b) > 0.0, need, 0.0).max(1)
        if need.max() <= 1e-9:
            break
        lift = np.zeros(len(P))
        np.maximum.at(lift, Fq.ravel(), np.repeat(np.clip(need, 0, None), 3))
        P = P + lift[:, None] * surf.n
        total += lift
    return P, float(total.max())


def drawn_iris(rgb, opening):
    """Iris of one opening: the ellipse (cx, cy, rx, ry) in the crop frame fitted to the largest compact
    non-sclera component (width from its widest row, bottom from its lowest pixel, ry >= 1.12 rx), the visible
    iris mask and the sclera mask; None when no iris is found.
    """
    hsv = cv2.cvtColor(rgb.astype(np.uint8), cv2.COLOR_RGB2HSV).astype(np.float32) / np.array([180.0, 255.0, 255.0])
    sclera = opening & (hsv[..., 2] > 0.70) & (hsv[..., 1] < 0.25)
    if IRIS_FIT_CHROMA:
        lab_ = cv2.cvtColor(rgb.astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)
        L_ = lab_[..., 0] * (100.0 / 255.0)
        ch_ = np.hypot(lab_[..., 1] - 128.0, lab_[..., 2] - 128.0)
        sure_ = opening & (hsv[..., 2] > 0.85) & (hsv[..., 1] < 0.15)
        if sure_.sum() < 50:
            sure_ = opening & (L_ >= np.percentile(L_[opening], 80))
        cw_ = float(np.percentile(ch_[sure_], 90)) + IRIS_FIT_C_ADD
        extra_ = opening & (ch_ <= cw_) & (L_ >= IRIS_FIT_L_MIN) & ~sclera
        sclera = sclera | ndimage.binary_erosion(extra_, iterations=2)
    raw = opening & ~sclera
    ys, xs = np.nonzero(opening)
    eye_h = ys.max() - ys.min() + 1
    r = max(2, int(0.12 * eye_h))
    disc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    core = cv2.morphologyEx(raw.astype(np.uint8), cv2.MORPH_OPEN, disc) > 0
    lab, n = ndimage.label(core)
    if n == 0:
        return None
    comp = lab == (1 + int(np.argmax(ndimage.sum(core, lab, range(1, n + 1)))))
    comp = ndimage.binary_fill_holes(ndimage.binary_closing(comp, iterations=3)) & opening
    cy_, cx_ = np.nonzero(comp)
    widths = comp.sum(1)
    row = int(np.argmax(widths))
    xr = np.nonzero(comp[row])[0]
    rx = 0.5 * (xr.max() - xr.min() + 1)
    cx = 0.5 * (xr.max() + xr.min())
    bottom = cy_.max() + 0.5
    ry = max(1.12 * rx, 0.5 * (bottom - cy_.min()))
    cy = bottom - ry
    visible = comp | (opening & ~sclera & (((np.arange(rgb.shape[1])[None, :] - cx) / rx) ** 2 + ((np.arange(rgb.shape[0])[:, None] - cy) / ry) ** 2 <= 1.0))
    return (float(cx), float(cy), float(rx), float(ry)), visible, sclera


def ellipse_mask(shape, e, scale=1.0):
    cx, cy, rx, ry = e
    yy, xx = np.mgrid[0:shape[0], 0:shape[1]]
    return ((xx - cx) / (rx * scale)) ** 2 + ((yy - cy) / (ry * scale)) ** 2 <= 1.0


def run(stem, asm_dir, m3_dir, tex_dir):
    z = np.load(Path(asm_dir) / stem / "asm.npz")
    V = z["V"].astype(np.float64)
    params = json.loads((Path(m3_dir) / stem / "params.json").read_text())
    pose = pose_tensors(params)
    rgba = np.asarray(Image.open(vc.M0 / f"{stem}.png").convert("RGBA"), np.float32)
    rgb = rgba[..., :3]
    H, W = rgb.shape[:2]
    mk = vc.load_marks(stem, frame="crop")
    t = np.load(vc.TPL, allow_pickle=True)
    edges = {-1: t["eye_rim_edges_xneg"], 1: t["eye_rim_edges_xpos"]}
    shells, rec = [], {"stem": stem}
    bowl = "eye_surface" in z.files
    if bowl:
        import vroidfit_bowl as vb
        rec["eye_surface"] = "bowl: the shell sits SHELL_OFF above the mesh's own front triangles, slides over them"
    texn = 1024 if (RING_KEEP and bowl) else TEXN
    iris_tex = np.zeros((texn, 2 * texn, 4), np.uint8)
    rec["iris_texture_px_per_eye"] = texn
    sclera_img = rgb.copy()
    ell_all = np.zeros((H, W), bool)
    for k, side in enumerate((-1, 1)):
        name = "L" if side == -1 else "R"
        opening = vc.poly_mask(mk["opening"][side], (H, W))
        res = drawn_iris(rgb, opening)
        if res is None:
            rec[name] = "no iris found"
            continue
        ell, visible, sclera = res
        ell_in = ellipse_mask((H, W), ell, 1.12)
        if RING_KEEP and bowl:
            ell_in &= ellipse_mask((H, W), ell, 1.0) & opening
        if CLEAN_WHITE and FLAT_OFF_MM is not None:
            ell_in = ellipse_mask((H, W), ell, WHITE_FILL) & opening
        dout = None
        if IRIS_MASK and CLEAN_WHITE and FLAT_OFF_MM is not None:
            Dm = iris_mask(rgb, opening, ell)
            Mm = Dm | ellipse_mask((H, W), ell, 1.04)
            if IRIS_GROW_WHITENED:
                Mm, grown_ = grow_whitened(rgb, opening, Mm, int(IRIS_GROW_WHITENED))
                rec.setdefault("iris_mask_grow_whitened", {})[name] = grown_
            dout = ndimage.distance_transform_edt(~Mm)
            din_ = ndimage.distance_transform_edt(opening)
            ell_in = opening & (dout <= FILL_OUT_PX) & (Mm | (din_ > FILL_EDGE_PX))
            de_ = np.sqrt(((np.arange(W)[None, :] - ell[0]) / ell[2]) ** 2 + ((np.arange(H)[:, None] - ell[1]) / ell[3]) ** 2)
            rec.setdefault("iris_mask", {})[name] = {
                "drawn_iris_px": int(Dm.sum()), "beyond_1_04_x_px": int((Dm & (de_ > 1.04)).sum()),
                "reach_x_ellipse_max": round(float(de_[Dm].max()), 3), "fill_px": int(ell_in.sum())}
        ell_all |= ell_in
        known = (sclera & ~ell_in).astype(np.float32)
        sg = max(2.0, 0.3 * ell[2])
        num = np.stack([ndimage.gaussian_filter(rgb[..., c] * known, sg) for c in range(3)], -1)
        den = ndimage.gaussian_filter(known, sg)[..., None]
        fill = num / np.maximum(den, 1e-6)
        big = np.stack([ndimage.gaussian_filter(rgb[..., c] * known, 3 * sg) for c in range(3)], -1) / np.maximum(ndimage.gaussian_filter(known, 3 * sg)[..., None], 1e-6)
        fill = np.where(den > 0.05, fill, big)
        if CLEAN_WHITE and FLAT_OFF_MM is not None:
            lum_ = (rgb @ np.array([0.299, 0.587, 0.114], np.float32)) / 255.0
            known_w = opening & ~ell_in & (lum_ >= (0.5 if dout is not None else 0.6))
            filled = harmonic_fill(rgb, ell_in, known_w)
            yy_, xx_ = np.mgrid[0:H, 0:W]
            de = np.sqrt(((xx_ - ell[0]) / ell[2]) ** 2 + ((yy_ - ell[1]) / ell[3]) ** 2)
            w_ = np.clip((WHITE_FILL - de) / (WHITE_FILL - WHITE_PURE), 0.0, 1.0)[..., None]
            if dout is not None:
                w_ = np.clip((FILL_OUT_PX - dout) / (FILL_OUT_PX - FILL_PURE_PX), 0.0, 1.0)[..., None]
                if SCLERA_KEEP_WHITE:
                    chroma_ = (rgb.max(-1) - rgb.min(-1)) / 255.0
                    keep_ = (dout > DISC_OPAQUE_PX) & (lum_ >= 0.55) & (chroma_ < 0.16)
                    rec.setdefault("sclera_keep_drawn_white_px", {})[name] = int((keep_ & ell_in & (dout <= FILL_OUT_PX)).sum())
                    ramp_ = np.clip((dout - DISC_OPAQUE_PX) / DISC_FADE_PX, 0.0, 1.0)
                    soft_ = np.clip(ndimage.gaussian_filter(((lum_ >= 0.55) & (chroma_ < 0.16)).astype(np.float32), 0.7), 0.0, 1.0)
                    k_ = (soft_ * ramp_)[..., None]
                    w_ = (1.0 - k_) * w_
            sclera_img = np.where(ell_in[..., None], w_ * filled + (1 - w_) * rgb, sclera_img)
        elif bowl:
            fine = np.zeros_like(rgb)
            have = np.zeros((H, W), bool)
            known = (opening & ~ell_in & (rgb.max(-1) > 0.45 * 255)).astype(np.float32)
            for s_ in (1.5, 3.0, 6.0, 12.0, 24.0):
                num_ = np.stack([ndimage.gaussian_filter(rgb[..., c] * known, s_) for c in range(3)], -1)
                den_ = ndimage.gaussian_filter(known, s_)
                new_ = (den_ > 0.15) & ~have
                fine[new_] = num_[new_] / den_[new_][:, None]
                have |= new_
            fine[~have] = fill[~have]
            yy_, xx_ = np.mgrid[0:H, 0:W]
            de = np.sqrt(((xx_ - ell[0]) / ell[2]) ** 2 + ((yy_ - ell[1]) / ell[3]) ** 2)
            w_ = np.clip((1.12 - de) / 0.04, 0.0, 1.0)[..., None]
            sclera_img = np.where(ell_in[..., None], w_ * fine + (1 - w_) * rgb, sclera_img)
        else:
            sclera_img[ell_in] = fill[ell_in]
        flat = FLAT_OFF_MM is not None
        if flat:
            ball = Plane(V, vc.ordered_loop(None, edges[side]), FLAT_OFF_MM / 243.2)
        else:
            ball = vb.EyeSurface(V, z["F"], z["part_name"], side) if bowl else Ball(V, vc.ordered_loop(None, edges[side]))
        aa, bb = np.meshgrid(np.linspace(ball.a0 - ball.ax, ball.a0 + ball.ax, 220), np.linspace(ball.b0 - ball.ay, ball.b0 + ball.ay, 220))
        aa, bb = aa.ravel(), bb.ravel()
        inb = ball.q(aa, bb) > 0.02
        aa, bb = aa[inb], bb[inb]
        xy, _ = project_np(ball.point(aa, bb).astype(np.float32), pose)
        xi, yi = np.clip(np.round(xy[:, 0]).astype(int), 0, W - 1), np.clip(np.round(xy[:, 1]).astype(int), 0, H - 1)
        sel = ellipse_mask((H, W), ell, 1.15)[yi, xi]
        if dout is not None:
            sel |= (dout <= DISC_OPAQUE_PX + DISC_FADE_PX + 1.0)[yi, xi]
        if sel.sum() < 20:
            rec[name] = "iris footprint too small"
            continue
        a_lo, a_hi, b_lo, b_hi = aa[sel].min(), aa[sel].max(), bb[sel].min(), bb[sel].max()
        G = 33
        ga, gb = np.meshgrid(np.linspace(a_lo, a_hi, G), np.linspace(b_lo, b_hi, G))
        ga, gb = ga.ravel(), gb.ravel()
        ok = ball.q(ga, gb) > 0.0
        Pv = ball.point(ga, gb, 0.0 if flat else SHELL_OFF)
        uv = np.stack([(ga - a_lo) / (a_hi - a_lo), (gb - b_lo) / (b_hi - b_lo)], 1)
        quads = []
        for i in range(G - 1):
            for j in range(G - 1):
                v00, v01, v10, v11 = i * G + j, i * G + j + 1, (i + 1) * G + j, (i + 1) * G + j + 1
                if ok[[v00, v01, v10, v11]].all():
                    quads += [[v00, v01, v11], [v00, v11, v10]]
        Fq = np.array(quads)
        cap_k, cap_rec = 0.0, None
        if DISC_CAP and flat and GAZE_ROTATE is not None:
            pr0, _ = project_np(Pv.astype(np.float32), pose)
            if dout is not None:
                dvv0 = ndimage.map_coordinates(dout.astype(np.float32), [pr0[:, 1], pr0[:, 0]], order=1, mode='nearest')
                tri0 = dvv0[Fq].min(1) <= DISC_OPAQUE_PX + 0.5 * DISC_FADE_PX
                op0 = np.zeros(len(Pv), bool)
                op0[np.unique(Fq[tri0])] = True
            else:
                dv0 = np.sqrt(((pr0[:, 0] - ell[0]) / ell[2]) ** 2 + ((pr0[:, 1] - ell[1]) / ell[3]) ** 2)
                op0 = dv0 <= 1.04
            face_f0 = np.nonzero(np.isin(z['part_name'].astype(str), COVER_PARTS))[0]
            cov0 = (cover_field_gate(V, z['F'], z['part'], z['part_name'], ball) if COVER_GATE else
                    cover_field(V, z['F'], face_f0, ball))
            rel_ = Pv - ball.c
            av_, bv_ = rel_ @ ball.u, rel_ @ ball.v
            ca_, cb_ = av_[op0].mean(), bv_[op0].mean()
            r2_ = (av_ - ca_) ** 2 + (bv_ - cb_) ** 2
            ctr_ = ball.c + ca_ * ball.u + cb_ * ball.v + ball.h0 * ball.n
            RPn_ = GAZE_ROTATE / 243.2
            piv_ = ctr_ - RPn_ * ball.n
            m_rest, m_path = COVER_MARGIN_MM / 243.2, PATH_MARGIN_MM / 243.2
            us_c = np.arange(1, 81) / 80.0
            def _clr(P):
                rl = P - ball.c
                Hc = field_at(cov0, rl @ ball.u, rl @ ball.v)
                mm_ = op0 & np.isfinite(Hc)
                return float(np.min(Hc[mm_] - (rl @ ball.n)[mm_])) if mm_.any() else np.inf
            def _worst(k):
                P = Pv - (k * r2_)[:, None] * ball.n[None, :]
                w = {'rest': _clr(P) - m_rest}
                for gname_, (fa_, fb_) in GAZE.items():
                    e_ = np.sign(fa_) * ball.u if fa_ != 0 else np.sign(fb_) * ball.v
                    th_ = (GAZE_TRAVEL_MM['h' if fa_ != 0 else 'v'] / 243.2) / RPn_
                    dP_ = th_ * np.cross(np.cross(ball.n, e_)[None, :], P - piv_)
                    cl_ = np.array([_clr(P + u_ * dP_) for u_ in us_c])
                    w[gname_] = min(float((cl_[:-1] - m_path).min()), float(cl_[-1] - m_rest))
                return w
            w0_ = _worst(0.0)
            kmax = (DISC_CAP_MAX_MM / 243.2) / max(float(r2_[op0].max()), 1e-12)
            if min(w0_.values()) < 0:
                lo_k, hi_k = 0.0, kmax
                if min(_worst(hi_k).values()) >= 0:
                    for _ in range(24):
                        mid_k = 0.5 * (lo_k + hi_k)
                        lo_k, hi_k = (lo_k, mid_k) if min(_worst(mid_k).values()) >= 0 else (mid_k, hi_k)
                cap_k = hi_k
            Pv = Pv - (cap_k * r2_)[:, None] * ball.n[None, :]
            wk_ = _worst(cap_k)
            cap_rec = {'sag_at_the_opaque_edge_mm': round(cap_k * float(r2_[op0].max()) * 243.2, 3),
                       'opaque_edge_radius_mm': round(float(np.sqrt(r2_[op0].max())) * 243.2, 2),
                       'sag_at_r_10_mm': round(cap_k * (10.0 / 243.2) ** 2 * 243.2, 3),
                       'worst_clearance_over_margin_mm_flat': {k_: round(v_ * 243.2, 2) for k_, v_ in w0_.items()},
                       'worst_clearance_over_margin_mm_capped': {k_: round(v_ * 243.2, 2) for k_, v_ in wk_.items()},
                       'at_the_bound': bool(cap_k >= kmax * 0.999)}
            del cov0
        lift_rest = 0.0
        if bowl and not flat:
            Pv, lift_rest = lift_shell(Pv, Fq, ball)
        ts, tt = np.meshgrid((np.arange(texn) + 0.5) / texn, (np.arange(texn) + 0.5) / texn)
        ta = a_lo + ts.ravel() * (a_hi - a_lo)
        tb = b_lo + (1 - tt.ravel()) * (b_hi - b_lo)
        Pt_ = ball.point(ta, tb)
        if cap_k:
            Pt_ = Pt_ - (cap_k * ((ta - ca_) ** 2 + (tb - cb_) ** 2))[:, None] * ball.n[None, :]
        txy, _ = project_np(Pt_.astype(np.float32), pose)
        fx, fy = txy[:, 0], txy[:, 1]
        cx, cy, rx, ry = ell
        dist = np.sqrt(((fx - cx) / rx) ** 2 + ((fy - cy) / ry) ** 2)
        alpha = np.clip((1.04 - dist) * min(rx, ry) / 2.0 + 0.5, 0, 1)
        if CLEAN_WHITE:
            alpha = np.clip((DISC_FADE - dist) / (DISC_FADE - 1.04), 0, 1)
        dd_t = None
        if dout is not None:
            dd_t = ndimage.map_coordinates(dout.astype(np.float32), [fy, fx], order=1, mode="nearest")
            alpha = np.clip(1.0 - (dd_t - DISC_OPAQUE_PX) / DISC_FADE_PX, 0, 1)
        xi2, yi2 = np.clip(np.round(fx).astype(int), 0, W - 1), np.clip(np.round(fy).astype(int), 0, H - 1)
        drawn_px = ellipse_mask((H, W), ell, 0.98) & opening
        _, (iy, ix) = ndimage.distance_transform_edt(~drawn_px, return_indices=True)
        vis_here = drawn_px[yi2, xi2]
        if RING_KEEP and bowl:
            vis_here = (ellipse_mask((H, W), ell, 1.08 if CLEAN_WHITE else 1.06) & opening)[yi2, xi2]
        if dd_t is not None:
            vis_here = (dd_t <= DISC_OPAQUE_PX + DISC_FADE_PX) & opening[yi2, xi2]
        seen = rgb[yi2, xi2]
        if RING_KEEP and bowl:
            seen = np.stack([ndimage.map_coordinates(rgb[..., c], [fy, fx], order=1, mode="nearest") for c in range(3)], 1)
        col = np.where(vis_here[:, None], seen, rgb[iy[yi2, xi2], ix[yi2, xi2]])
        tex = np.concatenate([col, alpha[:, None] * 255.0], 1).reshape(texn, texn, 4)
        iris_tex[:, k * texn:(k + 1) * texn] = np.clip(tex, 0, 255).astype(np.uint8)
        uv_atlas = np.stack([(uv[:, 0] + k) / 2.0, uv[:, 1]], 1)
        offs = {}
        lifts = {}
        flat_rec = None
        if flat:
            pr, _ = project_np(Pv.astype(np.float32), pose)
            dv = np.sqrt(((pr[:, 0] - cx) / rx) ** 2 + ((pr[:, 1] - cy) / ry) ** 2)
            opaque = dv <= (0.5 * (1.04 + DISC_FADE) if CLEAN_WHITE else 1.04)
            if dout is not None:
                dvv = ndimage.map_coordinates(dout.astype(np.float32), [pr[:, 1], pr[:, 0]], order=1, mode="nearest")
                tri_in = dvv[Fq].min(1) <= DISC_OPAQUE_PX + 0.5 * DISC_FADE_PX
                opaque = np.zeros(len(Pv), bool)
                opaque[np.unique(Fq[tri_in])] = True
            face_f = np.nonzero(np.isin(z["part_name"].astype(str), COVER_PARTS))[0]
            cov = (cover_field_gate(V, z["F"], z["part"], z["part_name"], ball) if COVER_GATE else
                   cover_field(V, z["F"], face_f, ball))
            rel0 = Pv - ball.c
            a_v, b_v = rel0 @ ball.u, rel0 @ ball.v
            marg = COVER_MARGIN_MM / 243.2

            def clearance(s, fa, fb, a_v=a_v, b_v=b_v, opaque=opaque, cov=cov, ball=ball):
                Hc = field_at(cov, a_v + s * fa * ball.hw, b_v + s * fb * ball.hh)
                m = opaque & np.isfinite(Hc)
                return float(np.min(Hc[m] - ball.h0)) if m.any() else np.inf

            flat_rec = {"disc_behind_rim_mean_mm": FLAT_OFF_MM, "rim_h_mm": [round(float(ball.loc[:, 2].min() - ball.h_rim_mean) * 243.2, 2),
                                                                          round(float(ball.loc[:, 2].max() - ball.h_rim_mean) * 243.2, 2)],
                        "gaze": {}}
            rot = None
            if GAZE_ROTATE is not None:
                ctr_ab = np.array([a_v[opaque].mean(), b_v[opaque].mean()])
                ctr = ball.c + ctr_ab[0] * ball.u + ctr_ab[1] * ball.v + ball.h0 * ball.n
                RPn = GAZE_ROTATE / 243.2
                piv = ctr - RPn * ball.n
                rot = {}

                def clearance_rot(s, dP, Pv=Pv, opaque=opaque, cov=cov, ball=ball):
                    P2 = Pv + s * dP
                    rel = P2 - ball.c
                    a2, b2, h2 = rel @ ball.u, rel @ ball.v, rel @ ball.n
                    Hc = field_at(cov, a2, b2)
                    m = opaque & np.isfinite(Hc)
                    return float(np.min(Hc[m] - h2[m])) if m.any() else np.inf
                for gname, (fa, fb) in GAZE.items():
                    e = np.sign(fa) * ball.u if fa != 0 else np.sign(fb) * ball.v
                    travel = GAZE_TRAVEL_MM["h" if fa != 0 else "v"]
                    th = (travel / 243.2) / RPn
                    dP = th * np.cross(np.cross(ball.n, e)[None, :], Pv - piv)
                    sink_mm = 0.0
                    if GAZE_SINK_MM:
                        sink_mm = GAZE_SINK_MM * travel / GAZE_TRAVEL_MM["h"]
                    dctr = th * np.cross(np.cross(ball.n, e), ctr - piv)
                    inward = fa != 0 and np.sign(dctr[0]) != np.sign(ctr[0])
                    pmarg = PATH_MARGIN_MM / 243.2
                    if GAZE_SINK_IN and inward:
                        us_ = np.arange(1, 81) / 80.0
                        pmin = lambda sk: min(clearance_rot(u, dP - (sk / 243.2) * ball.n[None, :]) for u in us_)
                        if pmin(0.0) < pmarg:
                            lo_, hi_ = 0.0, GAZE_SINK_MAX_MM
                            for _ in range(12):
                                mid_ = 0.5 * (lo_ + hi_)
                                lo_, hi_ = (lo_, mid_) if pmin(mid_) >= pmarg else (mid_, hi_)
                            sink_mm = hi_
                    if sink_mm:
                        dP = dP - (sink_mm / 243.2) * ball.n[None, :]
                    r_along = (Pv[opaque] - ctr) @ e
                    lo, hi = 0.0, 1.0
                    path = None
                    if IRIS_MASK:
                        us = np.arange(1, 81) / 80.0
                        cl = np.array([clearance_rot(u, dP) for u in us])
                        ok_k = cl >= pmarg
                        ok_k[-1] = cl[-1] >= marg
                        badk = np.nonzero(~ok_k)[0]
                        s = 1.0 if len(badk) == 0 else (0.0 if badk[0] == 0 else float(us[badk[0] - 1]))
                        path = {"min_clearance_on_the_way_mm": round(float(cl.min()) * 243.2, 2), "at_share": round(float(us[int(np.argmin(cl))]), 3)}
                    elif clearance_rot(1.0, dP) < marg:
                        for _ in range(20):
                            mid = 0.5 * (lo + hi)
                            lo, hi = (mid, hi) if clearance_rot(mid, dP) >= marg else (lo, mid)
                        s = lo
                    else:
                        s = 1.0
                    rot[gname] = (dP, clearance_rot, travel)
                    flat_rec["gaze"][gname] = {"safe_share_of_step": round(s, 3),
                                               **({"path": path} if path else {}),
                                               "clearance_at_full_step_mm": round(clearance_rot(1.0, dP) * 243.2, 2),
                                               "turn_deg_at_full": round(float(np.degrees(th)), 2),
                                               "iris_centre_travel_at_full_mm": travel,
                                               "back_along_normal_at_full_mm": round(sink_mm, 2),
                                               "toward_the_inner_corner": bool(inward),
                                               "leading_edge_sinks_mm": round(float(th * r_along.max()) * 243.2, 2),
                                               "trailing_edge_rises_mm": round(float(-th * r_along.min()) * 243.2, 2)}
                flat_rec["rotate"] = {"pivot_behind_disc_centre_mm": GAZE_ROTATE,
                                      "about": "the linear target d(p) = theta (axis x (p - pivot)), axis = n x e, e the motion "
                                               "direction in the disc's plane; theta from the iris centre's travel at full weight"}
            else:
                for gname, (fa, fb) in GAZE.items():
                    lo, hi = 0.0, 1.0
                    if clearance(1.0, fa, fb) < marg:
                        for _ in range(20):
                            mid = 0.5 * (lo + hi)
                            lo, hi = (mid, hi) if clearance(mid, fa, fb) >= marg else (lo, mid)
                        s = lo
                    else:
                        s = 1.0
                    flat_rec["gaze"][gname] = {"safe_share_of_step": round(s, 3), "clearance_at_full_step_mm": round(clearance(1.0, fa, fb) * 243.2, 2)}
            flat_state = (ball, ga, gb, Pv, clearance, rot)
            mo_p = Path(asm_dir) / stem / "morphs.npz"
            if mo_p.exists():
                mo = np.load(mo_p)
                flat_rec["closed"] = {}
                for ex in ("blink", "blink_l", "blink_r", "joy"):
                    if ex not in mo.files:
                        continue
                    covx = cover_field(V + mo[ex].astype(np.float64)[:len(V)], z["F"], face_f, ball)
                    Hc = field_at(covx, a_v, b_v)
                    m = opaque & np.isfinite(Hc)
                    flat_rec["closed"][ex] = {"opaque_iris_covered_share": round(float(m.sum() / max(opaque.sum(), 1)), 3),
                                              "min_clearance_mm": round(float(np.min(Hc[m] - ball.h0)) * 243.2, 2) if m.any() else None}
        for gname, (fa, fb) in (() if flat else GAZE.items()):
            Pn = ball.point(ga + fa * ball.hw, gb + fb * ball.hh, SHELL_OFF)
            if bowl:
                Pn, lifts[gname] = lift_shell(Pn, Fq, ball)
            offs[gname] = Pn - Pv
        shells.append({"side": side, "V": Pv, "F": Fq, "uv": uv_atlas, "offs": offs, "flat": flat_state if flat else None, "name": name})
        rec[name] = {"ellipse_px": [round(v, 1) for v in ell], "shell_vertices": int(ok.sum()), "shell_triangles": int(len(Fq)),
                     "gaze_range": {"a": round(0.30 * ball.hw, 4), "b": round(0.20 * ball.hh, 4)}}
        if bowl and not flat:
            rec[name]["lift_mm"] = {"rest": round(lift_rest * 243.2, 3), **{g: round(v * 243.2, 3) for g, v in lifts.items()}}
        if flat_rec is not None:
            if cap_rec is not None:
                flat_rec['disc_cap'] = cap_rec
            rec[name]["flat_iris"] = flat_rec
    if FLAT_OFF_MM is not None and shells:
        axis = {"h": ("LookLeft", "LookRight"), "v": ("LookUp", "LookDown")}
        share = {}
        for ax_, gs in axis.items():
            share[ax_] = min(rec[s_["name"]]["flat_iris"]["gaze"][g]["safe_share_of_step"] for s_ in shells for g in gs)
        travel_rec = {}
        for s_ in shells:
            ball, ga, gb, Pv, clearance, rot = s_["flat"]
            travel_rec[s_["name"]] = {}
            for gname, (fa, fb) in GAZE.items():
                sh = share["h"] if gname in axis["h"] else share["v"]
                if rot is not None:
                    dP, clr, travel = rot[gname]
                    s_["offs"][gname] = sh * dP
                    tr = sh * travel
                    rec[s_["name"]]["flat_iris"]["gaze"][gname].update(share_of_step=round(sh, 3),
                                                                         clearance_mm=round(clr(sh, dP) * 243.2, 2),
                                                                         iris_centre_travel_mm=round(tr, 2))
                else:
                    s_["offs"][gname] = ball.point(ga + sh * fa * ball.hw, gb + sh * fb * ball.hh, 0.0) - Pv
                    tr = sh * (abs(fa) * ball.hw + abs(fb) * ball.hh) * 243.2
                    rec[s_["name"]]["flat_iris"]["gaze"][gname].update(share_of_step=round(sh, 3),
                                                                         clearance_mm=round(clearance(sh, fa, fb) * 243.2, 2),
                                                                         iris_centre_travel_mm=round(tr, 2))
                travel_rec[s_["name"]][gname] = round(float(tr), 2)
            rec[s_["name"]]["gaze_range"] = {"a": round(share["h"] * 0.30 * ball.hw, 4), "b": round(share["v"] * 0.20 * ball.hh, 4)}
        rec["flat_iris_gaze_share"] = share
        rec["iris_centre_travel_mm_at_weight_1"] = travel_rec
    d = Path(tex_dir) / stem
    atlas = np.asarray(Image.open(d / "atlas.png").convert("RGB")).copy()
    uvz = np.load(d / "atlas_uv.npz")
    pname = z["part_name"].astype(str)
    F = z["F"]
    eyef = np.nonzero(np.char.startswith(pname, "eye"))[0]
    res_ = atlas.shape[0]
    fid, bary = raster_uv(uvz["uv_faces"][eyef].astype(np.float64), res_)
    hit = fid >= 0
    P = (bary[hit][:, :, None] * V[F[eyef][fid[hit]]]).sum(1)
    xy, _ = project_np(P.astype(np.float32), pose)
    xi, yi = np.clip(np.round(xy[:, 0]).astype(int), 0, W - 1), np.clip(np.round(xy[:, 1]).astype(int), 0, H - 1)
    inside = ell_all[yi, xi]
    ys_h, xs_h = np.nonzero(hit)
    atlas[ys_h[inside], xs_h[inside]] = np.clip(sclera_img[yi[inside], xi[inside]], 0, 255).astype(np.uint8)
    Image.fromarray(atlas).save(d / "atlas_sclera.png")
    Image.fromarray(iris_tex, "RGBA").save(d / "iris.png")
    Vs, Fs, UVs, Os = [], [], [], {g: [] for g in GAZE}
    off = 0
    for s in shells:
        Vs.append(s["V"])
        Fs.append(s["F"] + off)
        UVs.append(s["uv"])
        for g in GAZE:
            Os[g].append(s["offs"][g])
        off += len(s["V"])
    np.savez(d / "gaze.npz", V=np.concatenate(Vs), F=np.concatenate(Fs), uv=np.concatenate(UVs),
             **{g: np.concatenate(Os[g]) for g in GAZE})
    (d / "gaze.json").write_text(json.dumps(rec, indent=1))
    print(json.dumps(rec)[:400], flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stems", nargs="*", default=[vc.stem_of(a) for a in vc.IDS])
    ap.add_argument("--asm-dir", required=True)
    ap.add_argument("--m3-dir", required=True)
    ap.add_argument("--tex-dir", required=True)
    ap.add_argument("--ring-keep-drawing", action="store_true",
                    help="apply the sclera fill only under the shell's footprint and on the drawn iris (atlas_sclera.png)")
    ap.add_argument("--flat-iris", type=float, default=None, metavar="MM",
                    help="the iris on a flat disc MM behind the fitted rim's mean plane, sliding in that plane (as in VRoid's own eyes)")
    ap.add_argument("--sclera-keep-drawn-white", action="store_true", help="past the disc's opaque part the drawn eye white is kept, not the fill")
    ap.add_argument("--iris-mask-grow-whitened", type=int, default=0, help="rounds in which the iris mask takes the dark drawn pixels the eye-white "
                                                                           "fill would whiten where seen at rest (0 = off)")
    ap.add_argument("--clean-white", action="store_true",
                    help="the eye white under the flat disc is a smooth fill from the visible eye white; the disc is opaque to 1.04 x the ellipse")
    ap.add_argument("--iris-mask", action="store_true",
                    help="with --clean-white: the disc's mask and the eye-white fill follow the iris as drawn, not the fitted ellipse")
    ap.add_argument("--gaze-sink-in", action="store_true",
                    help="with --gaze-rotate --iris-mask: the targets toward the inner corner sink just enough to stay behind the lid at every weight")
    ap.add_argument("--gaze-sink", type=float, default=0.0, metavar="MM",
                    help="with --gaze-rotate: the Look targets also move the disc MM back along its normal at full weight")
    ap.add_argument("--gaze-rotate", type=float, default=None, metavar="PIVOT_MM",
                    help="the Look targets turn the flat disc about a pivot PIVOT_MM behind its centre (VRoid's eye bone: 55.9)")
    ap.add_argument("--cover-with-lid", action="store_true", help="the socket lining counts as lid skin that the disc stays behind")
    ap.add_argument("--iris-fit-chroma", action="store_true", help="fit the drawn iris with each head's own eye white (by its chroma)")
    ap.add_argument("--cover-gate", action="store_true", help="the lid bound taken on the Loop-smoothed head: its first surface, where that is not "
                                                              "an eye surface")
    ap.add_argument("--disc-cap", action="store_true", help="curve the disc back toward its edge, per eye just enough for the gaze (with "
                                                            "--flat-iris --gaze-rotate)")
    ap.add_argument("--iris-edge-px", type=float, default=None, help="IRIS_EDGE_PX: px from the opening's edge within which the iris mask leaves "
                                                                     "pixels out (default 2.0)")
    args = ap.parse_args()
    global RING_KEEP, FLAT_OFF_MM, GAZE_ROTATE, CLEAN_WHITE, IRIS_MASK, GAZE_SINK_MM, GAZE_SINK_IN
    GAZE_SINK_MM = args.gaze_sink
    global DISC_CAP, IRIS_EDGE_PX, COVER_PARTS
    if args.cover_with_lid:
        COVER_PARTS = ("face", "lid")
    DISC_CAP = args.disc_cap
    global COVER_GATE
    COVER_GATE = args.cover_gate
    global IRIS_FIT_CHROMA
    IRIS_FIT_CHROMA = args.iris_fit_chroma
    if args.iris_edge_px is not None:
        IRIS_EDGE_PX = float(args.iris_edge_px)
    GAZE_SINK_IN = args.gaze_sink_in
    CLEAN_WHITE = args.clean_white
    global SCLERA_KEEP_WHITE
    SCLERA_KEEP_WHITE = args.sclera_keep_drawn_white
    global IRIS_GROW_WHITENED
    IRIS_GROW_WHITENED = args.iris_mask_grow_whitened
    IRIS_MASK = args.iris_mask
    RING_KEEP = args.ring_keep_drawing
    FLAT_OFF_MM = args.flat_iris
    GAZE_ROTATE = args.gaze_rotate
    for s in args.stems:
        run(vc.stem_of(s), args.asm_dir, args.m3_dir, args.tex_dir)


if __name__ == "__main__":
    main()
