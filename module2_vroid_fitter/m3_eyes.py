"""Eye level of M3: the eye-opening targets for the fitter, the iris measurement and
the painting of the eye surface.

From the portrait (M1), the eye-class blob under each detected eye gives the opening contour (a fitter
target, like the jaw contour) and its non-white, non-dark pixels give the iris: its extent as a
fraction of the opening and its median colour. On the template the skin's socket rim is the opening;
the iris and pupil are painted as ellipses on the eye surface, sized by those fractions, with left and
right averaged (symmetric canonical head).
"""
import numpy as np
from scipy import ndimage

C_EYE = 2
SKIN_RGB, WHITE_RGB, MOUTH_RGB = (236, 214, 198), (255, 255, 255), (196, 92, 96)
PUPIL_FRAC = 0.45
DEFAULT_SPEC = {"iris_fx": 0.55, "iris_fy": 0.85, "iris_rgb": [70, 95, 150], "pupil_rgb": [32, 43, 68], "n_measured": 0}


def eye_blobs(labels, eyes, face_h):
    """Per detected M1 eye: the eye-class blob under its box -> {bbox, boundary (n, 2), mask, ok} or None. `ok` =
    large enough to constrain the opening (a sliver behind hair or glasses must not shrink the eye).
    """
    lab, n = ndimage.label(labels == C_EYE)
    out = []
    for e in eyes:
        x0, y0, x1, y1 = [int(v) for v in e["box"]]
        sub = lab[y0:y1, x0:x1]
        ids, counts = np.unique(sub[sub > 0], return_counts=True)
        if len(ids) == 0:
            out.append(None)
            continue
        blob = lab == ids[np.argmax(counts)]
        ys, xs = np.nonzero(blob)
        bb = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
        edge = blob & ~ndimage.binary_erosion(blob, iterations=1)
        ey, ex = np.nonzero(edge)
        pts = np.stack([ex, ey], 1).astype(np.float32)
        if len(pts) > 200:
            pts = pts[np.random.default_rng(0).choice(len(pts), 200, replace=False)]
        ok = (bb[2] - bb[0]) >= 0.12 * face_h and (bb[3] - bb[1]) >= 0.05 * face_h
        out.append({"bbox": bb, "boundary": pts, "mask": blob, "ok": bool(ok)})
    return out


def opening_mask(rgb, blob, dark=0.30, band=0.12):
    """The eye opening (sclera + iris) inside an eye blob: the blob without its line work. Dark pixels count as a
    lid line only within `band` of the blob height from the blob's boundary; dark pixels deeper inside are the
    iris or the pupil. Largest component, holes filled.
    """
    Y = rgb.astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32) / 255.0
    ys = np.nonzero(blob)[0]
    bh = max(4.0, ys.max() - ys.min() + 1) if len(ys) else 4.0
    dist = ndimage.distance_transform_edt(blob)
    line = (Y < dark) & blob & (dist <= max(3.0, band * bh))
    op = blob & ~line
    op = ndimage.binary_opening(op, iterations=1)
    op = ndimage.binary_fill_holes(op)
    lab, n = ndimage.label(op)
    if n > 1:
        sizes = ndimage.sum(op, lab, range(1, n + 1))
        op = lab == (1 + int(np.argmax(sizes)))
    return op


def boundary_points(mask, n_max=200, seed=0):
    """Up to n_max boundary pixels of a mask as (x, y) float points (a chamfer target)."""
    edge = mask & ~ndimage.binary_erosion(mask, iterations=1)
    ey, ex = np.nonzero(edge)
    pts = np.stack([ex, ey], 1).astype(np.float32)
    if len(pts) > n_max:
        pts = pts[np.random.default_rng(seed).choice(len(pts), n_max, replace=False)]
    return pts


def hue_sat(px):
    """Hue in [0, 1) and saturation of (n, 3) RGB values in [0, 1]."""
    mx, mn = px.max(1), px.min(1)
    d = mx - mn
    r, g, b = px[:, 0], px[:, 1], px[:, 2]
    h = np.zeros(len(px))
    m = d > 1e-6
    rc = (mx == r) & m
    gc = (mx == g) & m & ~rc
    bc = m & ~rc & ~gc
    h[rc] = ((g - b)[rc] / d[rc]) % 6
    h[gc] = (b - r)[gc] / d[gc] + 2
    h[bc] = (r - g)[bc] / d[bc] + 4
    return h / 6.0, np.where(mx > 0, d / np.maximum(mx, 1e-6), 0.0)


def measure_iris(rgb, mask):
    """Iris extent (fraction of the opening's width / height) and colour from one eye blob's pixels; None when
    the blob has too few iris pixels.
    """
    px = rgb[mask].astype(np.float32) / 255.0
    mx = px.max(1)
    hue, sat = hue_sat(px)
    sclera = (mx > 0.8) & (sat < 0.2)
    dark = mx < 0.22
    iris = ~sclera & ~dark
    if iris.sum() < 30:
        return None
    ys, xs = np.nonzero(mask)
    bx0, bx1 = np.percentile(xs, [2, 98])
    by0, by1 = np.percentile(ys, [2, 98])
    ix0, ix1 = np.percentile(xs[iris], [5, 95])
    iy0, iy1 = np.percentile(ys[iris], [5, 95])
    bins = (hue[iris] * 12).astype(int) % 12
    w = sat[iris]
    k = int(np.argmax(np.bincount(bins, weights=w, minlength=12)))
    band = np.isin(bins, [(k - 1) % 12, k, (k + 1) % 12])
    sel = band if (band.sum() >= 30 and w[band].sum() >= 0.4 * max(w.sum(), 1e-6)) else np.ones(len(bins), bool)
    return {"fx": float(np.clip((ix1 - ix0) / max(1.0, bx1 - bx0), 0.3, 1.0)),
            "fy": float(np.clip((iy1 - iy0) / max(1.0, by1 - by0), 0.4, 1.0)),
            "rgb": np.median(px[iris][sel], axis=0) * 255.0, "n": int(iris.sum())}


def symmetric_spec(measures):
    """One iris spec for both eyes: pixel-weighted mean of the measured eyes; the default if none."""
    ms = [m for m in measures if m]
    if not ms:
        return dict(DEFAULT_SPEC)
    w = np.array([m["n"] for m in ms], float)
    w /= w.sum()
    fx = float(sum(wi * m["fx"] for wi, m in zip(w, ms)))
    fy = float(sum(wi * m["fy"] for wi, m in zip(w, ms)))
    rgb = sum(wi * m["rgb"] for wi, m in zip(w, ms))
    return {"iris_fx": round(fx, 3), "iris_fy": round(fy, 3), "iris_rgb": [int(round(c)) for c in rgb],
            "pupil_rgb": [int(round(0.45 * c)) for c in rgb], "n_measured": len(ms)}


def eye_boxes(V, rims):
    """{side: (cx, cy, half_w, half_h)} of each socket rim; `rims` = {side: skin vertex indices}."""
    boxes = {}
    for side, idx in rims.items():
        rim = V[np.asarray(idx)]
        boxes[side] = (float(rim[:, 0].mean()), float(rim[:, 1].mean()),
                       0.5 * float(rim[:, 0].max() - rim[:, 0].min()), 0.5 * float(rim[:, 1].max() - rim[:, 1].min()))
    return boxes


def paint(V, F, part, boxes, spec):
    """Per-face colours for a (deformed) head: skin, eye white, iris, pupil, mouth. The iris ellipse is centred
    on the socket rim with semi-axes iris_fx x rim half-width and iris_fy x rim half-height; the pupil is
    PUPIL_FRAC of it. Works on the base mesh and on subdivided copies (boxes come from the base rims).
    """
    colors = np.empty((len(F), 3), np.uint8)
    colors[part == 0] = SKIN_RGB
    colors[part == 1] = WHITE_RGB
    colors[part == 3] = MOUTH_RGB
    C = V[F].mean(1)
    eye_faces = np.where(part == 1)[0]
    for side, (cx, cy, hw, hh) in boxes.items():
        ax, ay = max(1e-6, spec["iris_fx"] * hw), max(1e-6, spec["iris_fy"] * hh)
        mine = eye_faces[np.sign(C[eye_faces, 0]) == side]
        d = ((C[mine, 0] - cx) / ax) ** 2 + ((C[mine, 1] - cy) / ay) ** 2
        colors[mine[d < 1]] = spec["iris_rgb"]
        colors[mine[d < PUPIL_FRAC ** 2]] = spec["pupil_rgb"]
    return colors
