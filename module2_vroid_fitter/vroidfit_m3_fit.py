"""Fit a canonical bald head template to M1 features or hand-annotated marks, with pose as a separate parameter.

The fit runs coarse to fine: pose, rig level, joint level, eye level. With --marks the marks replace M1's
automatic features: the eye openings (closed lid lines), the eye corners, nose tip and base, mouth corners and
slit centre, the chin and the face-outline points.

Inputs:  outputs/template/head.npz, outputs/m1/<stem>.json, <stem>_parts.png, <stem>_rgba.png, the marks
Outputs: outputs/m3/<stem>/canonical.glb, canonical.npz, params.json, overlay.jpg,
  canonical_views.jpg, eyes_front.jpg
Usage:   python module2_vroid_fitter/vroidfit_m3_fit.py [--marks marks] [<stem> ...]
"""
import argparse
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as Fn
import trimesh
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage
from scipy.spatial import ConvexHull

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / _d) for _d in ("module1_perception", "module2_vroid_fitter", "module3_vroid_rig", "module4_skin_bake", "evaluation") if str(Path(__file__).resolve().parents[1] / _d) not in sys.path]
import vroidfit_common as vc  # noqa: E402
from m3_eyes import boundary_points, eye_blobs, eye_boxes, measure_iris, opening_mask, paint, symmetric_spec  # noqa: E402
from render_mesh import VIEWS, normalise, render, subdivide_parts  # noqa: E402
from vroid_prior import TorchDepthPrior  # noqa: E402
import line_art  # noqa: E402
import joint_level  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
TPL = ROOT / "outputs" / "template" / "head.npz"
M1 = ROOT / "outputs" / "m1"
OUT = ROOT / "outputs" / "m3"
SHAPE_NAMES = joint_level.NAMES
SHAPE_CLAMP = {"mouth_w": (-0.75, 0.5), "mouth_curve": (-0.5, 0.5)}
MOUTH_KEYS = ("mouth", "mouth_xneg", "mouth_xpos")
NOSE_Y_W_SHAPE = 1.0
SHAPE_L2 = 2e-4
WIDTH_L2 = 0.05
EYE_NAMES = ["eye_w", "eye_h", "eye_tilt"]
C_HAIR, C_FACE, C_SKIN, C_CLOTHES = 1, 4, 5, 6
YAW_PRIOR = 0.002
YAW_PRIOR_STRONG = 0.02
NORMAL_W = 0.03
NORMAL_PRIOR = 0.01
LM28_CONF = 0.5
NOSE_Y_W = 0.3
PRIOR_PATH = ROOT / "outputs" / "prior" / "shape_prior.json"
SHAPE_PRIOR_W = 0.1
DEPTH_PRIOR_PATH = ROOT / "outputs" / "prior" / "vroid_pca.npz"
DEPTH_PRIOR_W = 0.0
DEPTH_PRIOR_S0 = 2.0
DEPTH = None
NORMALS_SUFFIX = "_normals_toon"
NORMALS_MODE = "toon"
FLAT_TAU = 0.10


def normals_suffix_for(stem):
    """Return the suffix of the predicted-normal file the fitter uses for this stem and the flatness record (None
    unless NORMALS_MODE is "auto").
    """
    if NORMALS_MODE == "toon":
        return "_normals_toon", None
    if NORMALS_MODE == "auto":
        fp = M1 / f"{stem}_flatness.json"
        if fp.exists():
            fl = json.loads(fp.read_text())
            if fl.get("shaded_frac") is not None:
                return ("_normals_toon" if fl["shaded_frac"] < FLAT_TAU else "_normals"), fl
        return "_normals", None
    return NORMALS_SUFFIX, None
EYE_SOURCE, EYE_SCALE, EYE_LEVEL = "opening", 1.0, True
EYE_YAW = True
DEBUG_STAGES = bool(__import__("os").environ.get("M3_DEBUG_STAGES"))
RELAX_POSE_PRIOR = False
TOON_FALLBACK, TOON_FALLBACK_W = False, 0.7
C_EYE = 2
PCA_PATH = ROOT / "outputs" / "prior" / "vroid_pca.npz"
PCA_K, PCA_L2, PCA_ONLY = 0, 0.02, False
RIG_PATH = ROOT / "outputs" / "prior" / "rig_space.npz"
RIG_K = 30
RIG_L2 = 0.1
RIG_CLAMP = 3.0
RIG = None
LINE_W = 2.0
PCA = None
PRIOR = None
SIDE_DIR = ROOT / "outputs" / "side"
SIDE_W = 3.0
SIDE_ROWS = 24
SIDE_TOP, SIDE_BOTTOM = -0.1, 0.92
SIDE_VIEWS = (-90.0, 90.0)
SIDE_DEPTH_LOCK = 0.05
MARKS = None
MARK_W = {"corner": 1.0, "nose_base": 0.5, "outline": 1.0, "cranium": 1.0}
MARK_T = {}
CRANIUM = False


def cap_rows():
    z = np.load(vc.OUT / "template_full.npz", allow_pickle=True)
    return np.unique(z["cap_l2g"])


def load_prior():
    if PRIOR_PATH.exists():
        p = json.loads(PRIOR_PATH.read_text())
        return {"names": p["names"], "mean": torch.tensor(p.get("center", p["mean"]), dtype=torch.float32),
                "inv": torch.tensor(p["inv_cov"], dtype=torch.float32), "std": p["std"]}
    return None


def template_measurements(V, Lp, tpl, lm_i):
    """The six frontal 2D measurements of module2_vroid_fitter/shape_prior.py evaluated on the deformed
    template (canonical frame, x right, y up): iod/W, H/W, eye width/W, eye height/width, tilt (deg, + =
    outer corner up), jaw width/W.
    """
    eye_l, eye_r = Lp[lm_i["eye_xneg"]], Lp[lm_i["eye_xpos"]]
    eye_y = 0.5 * (eye_l[1] + eye_r[1])
    H = eye_y - Lp[lm_i["chin"]][1]
    skin = tpl["skin_v"]
    band = skin & ((V[:, 1] - eye_y).abs() < 0.03) & (V[:, 2] > -0.05)
    W = V[band, 0].max() - V[band, 0].min()
    ews, ehs, tilts = [], [], []
    for side, idx in tpl["rims"].items():
        R = V[idx]
        ews.append(R[:, 0].max() - R[:, 0].min())
        ehs.append(R[:, 1].max() - R[:, 1].min())
        outer, inner = R[torch.argmax(side * R[:, 0])], R[torch.argmin(side * R[:, 0])]
        tilts.append(torch.atan2(outer[1] - inner[1], (outer[0] - inner[0]).abs()))
    ew, eh = 0.5 * (ews[0] + ews[1]), 0.5 * (ehs[0] + ehs[1])
    bandj = skin & ((V[:, 1] - (eye_y - 0.6 * H)).abs() < 0.03) & (V[:, 2] > 0.0)
    Wj = V[bandj, 0].max() - V[bandj, 0].min()
    return torch.stack([(eye_r[:2] - eye_l[:2]).norm() / W, H / W, ew / W, eh / ew,
                        torch.rad2deg(0.5 * (tilts[0] + tilts[1])), Wj / W])


def load_template():
    d = np.load(TPL, allow_pickle=True)
    names = [str(n) for n in d["landmark_names"]]
    base = trimesh.Trimesh(d["vertices"], d["faces"], process=False)
    skin_v = np.zeros(len(d["vertices"]), bool)
    skin_v[np.unique(d["faces"][d["face_part"] == 0])] = True
    Fs = d["faces"][d["face_part"] == 0]
    skin_edges = np.unique(np.sort(np.concatenate([Fs[:, [0, 1]], Fs[:, [1, 2]], Fs[:, [2, 0]]]), 1), axis=0)
    E = np.sort(np.concatenate([Fs[:, [0, 1]], Fs[:, [1, 2]], Fs[:, [2, 0]]]), 1)
    uq, cnt = np.unique(E, axis=0, return_counts=True)
    bverts = np.unique(uq[cnt == 1])
    lm_xyz = np.asarray(d["landmark_xyz"], np.float32)
    mouth = lm_xyz[names.index("mouth")]
    seam = bverts[np.linalg.norm(d["vertices"][bverts] - mouth, axis=1) < 0.15]
    c_neg, c_pos = seam[np.argmin(d["vertices"][seam, 0])], seam[np.argmax(d["vertices"][seam, 0])]
    lm_xyz[names.index("mouth")] = d["vertices"][seam].mean(0)
    lm_xyz = np.concatenate([lm_xyz, d["vertices"][[c_neg, c_pos]].astype(np.float32)])
    names = names + ["mouth_xneg", "mouth_xpos"]
    return {"V": torch.tensor(d["vertices"], dtype=torch.float32), "F": d["faces"], "part": d["face_part"],
            "mouth_y": float(d["vertices"][seam, 1].mean()), "mouth_hw": float(0.5 * (d["vertices"][c_pos, 0] - d["vertices"][c_neg, 0])),
            "mouth_seam": torch.tensor(seam, dtype=torch.long), "nose_y": float(lm_xyz[names.index("nose")][1]),
            "N": torch.tensor(np.asarray(base.vertex_normals), dtype=torch.float32),
            "skin_v": torch.tensor(skin_v), "skin_edges": torch.tensor(skin_edges),
            "lm_names": names, "lm_xyz": torch.tensor(lm_xyz, dtype=torch.float32),
            "lm": {n: i for i, n in enumerate(names)},
            "jaw": torch.tensor(d["jaw_idx"], dtype=torch.long),
            "rims": {-1: torch.tensor(d["eye_rim_xneg"], dtype=torch.long), 1: torch.tensor(d["eye_rim_xpos"], dtype=torch.long)},
            "rim_edges": {-1: torch.tensor(d["eye_rim_edges_xneg"], dtype=torch.long), 1: torch.tensor(d["eye_rim_edges_xpos"], dtype=torch.long)},
            "eye_r": {-1: float(d["eye_r_xneg"]), 1: float(d["eye_r_xpos"])},
            "eye_y": float(d["eye_y"]), "chin_y": float(d["chin_y"]), "top_y": float(d["top_y"])}


def load_pca(tpl, k):
    """The first k VRoid principal components as displacement fields in template units (one standard deviation
    each), plus the 12 nearest template vertices of every landmark point (landmarks move with the mean
    displacement of their neighbours).
    """
    d = np.load(PCA_PATH, allow_pickle=True)
    k = int(min(k, len(d["components"])))
    comps = d["components"][:k].astype(np.float32).reshape(k, -1, 3)
    sd = np.sqrt(d["lam"][:k]).astype(np.float32)
    V, L = tpl["V"].numpy(), tpl["lm_xyz"].numpy()
    nn = np.argsort(np.linalg.norm(V[None] - L[:, None], axis=2), axis=1)[:, :12]
    return {"U": torch.tensor(comps * sd[:, None, None]), "lm_nn": torch.tensor(nn, dtype=torch.long), "k": k}


def load_rig(tpl, k):
    """The rig space as displacement fields on every template vertex (skin vertices from the components, the eye
    surface and the mouth following their nearest skin vertex), one sigma each; the template's coefficients;
    the 12 nearest skin vertices of every landmark (landmarks move with their mean displacement).
    """
    d = np.load(RIG_PATH, allow_pickle=True)
    k = int(min(k, int(d["k"])))
    comps, sd, skin_idx = d["components"][:k].astype(np.float32), d["sd"][:k].astype(np.float32), d["skin_idx"]
    V, L = tpl["V"].numpy(), tpl["lm_xyz"].numpy()
    other = np.setdiff1d(np.arange(len(V)), skin_idx)
    near = np.argmin(np.linalg.norm(V[other][:, None] - V[skin_idx][None], axis=2), axis=1)
    U = np.zeros((k, len(V), 3), np.float32)
    U[:, skin_idx] = comps * sd[:, None, None]
    U[:, other] = U[:, skin_idx][:, near]
    nn = np.argsort(np.linalg.norm(V[skin_idx][None] - L[:, None], axis=2), axis=1)[:, :12]
    return {"U": torch.tensor(U), "lm_nn": torch.tensor(skin_idx[nn], dtype=torch.long), "k": k,
            "c0": torch.tensor(d["c_tpl"][:k].astype(np.float32)), "n_heads": int(d["n_heads"])}


def deform(V, p, tpl):
    """Apply the joint level (module2_vroid_fitter/joint_level.py): regional transforms, joints with weights,
    scales, translations and a corner lift, plus depth axes for the nose and chin that a side view can drive.
    """
    return joint_level.apply(V, p, tpl)


def deform_eyes(X, p, centres, tpl):
    """Eye level: scale (w, h) and tilt each eye opening about its own centre, mirrored left / right. The weight
    is 1 up to 1.1x the socket radius (rim and eye surface move as one) and falls off as a Gaussian beyond it,
    so the nose bridge and brow follow only a little and the other eye not at all.
    """
    out = X
    for side, c in centres.items():
        d = X[:, :2] - c[:2]
        r = torch.linalg.norm(d, dim=1)
        R0 = tpl["eye_r"][side]
        w = torch.where(r <= 1.1 * R0, torch.ones_like(r), torch.exp(-((r - 1.1 * R0) / (0.8 * R0)) ** 2))
        t = side * p["eye_tilt"]
        ct, st = torch.cos(t), torch.sin(t)
        sx, sy = d[:, 0] * (1 + p["eye_w"]), d[:, 1] * (1 + p["eye_h"])
        dx, dy = ct * sx - st * sy, st * sx + ct * sy
        out = out + torch.stack([dx - d[:, 0], dy - d[:, 1], torch.zeros_like(r)], 1) * w[:, None]
    return out


def rotation(roll, yaw, pitch):
    """Return R = Rz(roll) @ Ry(yaw) @ Rx(pitch); angles in radians; canonical frame:
    y up, face +z, image-right +x.
    """
    cr, sr, cy, sy, cp, sp = torch.cos(roll), torch.sin(roll), torch.cos(yaw), torch.sin(yaw), torch.cos(pitch), torch.sin(pitch)
    one, zero = torch.ones_like(roll), torch.zeros_like(roll)
    Rz = torch.stack([torch.stack([cr, -sr, zero]), torch.stack([sr, cr, zero]), torch.stack([zero, zero, one])])
    Ry = torch.stack([torch.stack([cy, zero, sy]), torch.stack([zero, one, zero]), torch.stack([-sy, zero, cy])])
    Rx = torch.stack([torch.stack([one, zero, zero]), torch.stack([zero, cp, -sp]), torch.stack([zero, sp, cp])])
    return Rz @ Ry @ Rx


def project(V3, pose):
    """Weak-perspective projection to crop pixels (y down); returns (xy, the rotated points)."""
    R = rotation(pose["roll"], pose["yaw"], pose["pitch"])
    Vc = V3 @ R.T
    xy = Vc[:, :2] * torch.stack([pose["scale"], -pose["scale"]])
    return xy + torch.stack([pose["tx"], pose["ty"]]), Vc


def convex_hull_mask(mask):
    """Filled convex hull of a binary mask (polygon of the hull vertices of its outline)."""
    outline = mask & ~ndimage.binary_erosion(mask)
    ys, xs = np.nonzero(outline)
    if len(xs) < 3:
        return mask.copy()
    pts = np.stack([xs, ys], 1)
    hull = pts[ConvexHull(pts).vertices]
    img = Image.new("L", mask.shape[::-1], 0)
    ImageDraw.Draw(img).polygon([(int(x), int(y)) for x, y in hull], fill=1)
    return np.asarray(img, bool)


def side_targets(stem, eye_y, chin_y):
    """Profiles from the +/-90 degree side views (drawn or generated): per row from SIDE_TOP face
    heights above the eye line down to SIDE_BOTTOM of the way to the chin, the front edge of the
    largest non-white component in crop pixels, nose side positive and centred. Returns None when
    the term is off or the views are missing.
    """
    d = SIDE_DIR / stem
    if SIDE_W <= 0 or not (d / "mv.json").exists():
        return None
    mv = json.loads((d / "mv.json").read_text())
    off, sc = mv["offset"], mv["scale"]
    drawn = "front" in mv
    rows = eye_y + np.linspace(-SIDE_TOP, SIDE_BOTTOM, SIDE_ROWS) * (chin_y - eye_y)
    out = {"rows": torch.tensor(rows, dtype=torch.float32), "views": {}, "drawn": drawn,
           "eye_row": torch.tensor(float(mv["front"]["eye_y"])) if drawn else None}
    for vy in SIDE_VIEWS:
        p = d / f"view_{int(vy):+04d}.png"
        if not p.exists():
            continue
        a = np.asarray(Image.open(p).convert("RGB"))
        m = a.min(2) < 235
        lab, n = ndimage.label(m)
        if n == 0:
            continue
        m = lab == (1 + int(np.argmax(ndimage.sum(m, lab, range(1, n + 1)))))
        yv = np.round((rows + off[1]) * sc).astype(int)
        prof = np.full(SIDE_ROWS, np.nan)
        for i, r in enumerate(yv):
            if 0 <= r < m.shape[0]:
                xs = np.where(m[r])[0]
                if len(xs):
                    prof[i] = (xs.max() if vy > 0 else xs.min()) + 0.5
        valid = np.isfinite(prof)
        if valid.sum() < SIDE_ROWS // 2:
            continue
        depth = (prof if vy > 0 else -prof) / sc
        depth = np.nan_to_num(depth - np.nanmean(depth))
        out["views"][vy] = {"depth": torch.tensor(depth, dtype=torch.float32), "valid": torch.tensor(valid)}
    return out if out["views"] else None


def targets(stem):
    f = json.loads((M1 / f"{stem}.json").read_text())
    labels = np.asarray(Image.open(M1 / f"{stem}_parts.png"))
    H, W = labels.shape
    lm, src = {}, {}
    eyes = sorted(f["eyes"], key=lambda e: e["center"][0])
    if len(eyes) == 2:
        lm["eye_xneg"], lm["eye_xpos"] = eyes[0]["center"], eyes[1]["center"]
    elif len(eyes) == 1:
        lm["eye_any"] = eyes[0]["center"]
    if f["mouth"]:
        lm["mouth"] = f["mouth"]

    K, contour28, dropped = None, [], []
    lpath = M1 / f"{stem}_landmarks28.json"
    p19 = np.asarray(Image.open(M1 / f"{stem}_parse19.png")) if (M1 / f"{stem}_parse19.png").exists() else None
    FACE19 = (1, 2, 3, 4, 5, 6, 10, 11, 12, 13)

    def on_face(pt, r=8):
        if p19 is None:
            return True
        x, y = int(pt[0]), int(pt[1])
        win = p19[max(0, y - r):y + r + 1, max(0, x - r):x + r + 1]
        return bool(win.size) and bool(np.isin(win, FACE19).any())

    if lpath.exists():
        lj = json.loads(lpath.read_text())
        if "keypoints" in lj:
            K = np.asarray(lj["keypoints"], float)

            def mean_pts(idx, need):
                sel = K[[i for i in idx if K[i, 2] >= LM28_CONF]]
                return sel[:, :2].mean(0).tolist() if len(sel) >= need else None

            e_l, e_r = mean_pts(range(11, 17), 4), mean_pts(range(17, 23), 4)
            if e_l and e_r:
                lm.pop("eye_any", None)
                lm["eye_xneg"], lm["eye_xpos"] = sorted([e_l, e_r], key=lambda p: p[0])
                src["eyes"] = "lm28"
            if K[23, 2] >= LM28_CONF:
                if on_face(K[23]):
                    lm["nose"], src["nose"] = K[23, :2].tolist(), "lm28"
                else:
                    dropped.append("nose")
            m28 = mean_pts(range(24, 28), 3)
            if m28:
                if on_face(m28):
                    lm["mouth"], src["mouth"] = m28, "lm28"
                else:
                    dropped.append("mouth")
                    lm.pop("mouth", None)
            if src.get("mouth") == "lm28" and K[24, 2] >= LM28_CONF and K[26, 2] >= LM28_CONF:
                l, r = sorted([K[24, :2].tolist(), K[26, :2].tolist()], key=lambda q: q[0])
                lm["mouth_xneg"], lm["mouth_xpos"], src["mouth_corners"] = l, r, "lm28"
            contour28 = [K[i, :2] for i in (0, 1, 3, 4) if K[i, 2] >= LM28_CONF]

    face = labels == C_FACE
    if face.mean() < 0.005:
        face = np.isin(labels, [C_FACE, C_SKIN])
    face = ndimage.binary_fill_holes(ndimage.binary_opening(face, iterations=2))
    bb = f["face_bbox"] or f["head_bbox"] or [0, 0, W, H]
    eye_y = np.mean([e["center"][1] for e in eyes]) if eyes else (bb[1] + 0.4 * (bb[3] - bb[1]))
    chin_y = f["chin"][1] if f["chin"] else bb[3]
    fh = max(1, chin_y - eye_y)

    rows_w = face.sum(1)
    face_w = max(1, int(rows_w.max()))
    bottom = int(np.nonzero(rows_w)[0].max()) if rows_w.any() else H - 1
    bottom_w = int(rows_w[max(0, bottom - int(0.04 * fh)):bottom + 1].max()) if rows_w.any() else 0
    chin_occluded = bool(bottom >= H - 4 or bottom_w > 0.45 * face_w)
    if f["chin"]:
        cx, cy = int(f["chin"][0]), int(f["chin"][1])
        below = labels[cy + 2:min(H, cy + 2 + int(0.06 * fh)), max(0, cx - 12):min(W, cx + 12)]
        chin_occluded = chin_occluded or bool(below.size > 0 and np.mean(below == C_CLOTHES) > 0.3)
        if not chin_occluded:
            lm["chin"] = f["chin"]
    if K is not None and K[2, 2] >= 0.6:
        if on_face(K[2], r=10):
            lm["chin"], src["chin"] = K[2, :2].tolist(), "lm28"
            chin_y = float(K[2, 1])
            fh = max(1, chin_y - eye_y)
        else:
            dropped.append("chin")
            lm.pop("chin", None)

    band = np.zeros_like(face)
    y0, y1 = int(max(0, eye_y + 0.15 * fh)), int(min(H, chin_y + 0.05 * fh))
    x0, x1 = int(max(0, bb[0] - 0.1 * (bb[2] - bb[0]))), int(min(W, bb[2] + 0.1 * (bb[2] - bb[0])))
    band[y0:y1, x0:x1] = True
    edge = face & ~ndimage.binary_erosion(face, iterations=2) & band
    inner = np.zeros_like(face)
    inner[4:-4, 4:-4] = True
    r = max(4, int(0.12 * fh))
    closed = ndimage.distance_transform_edt(ndimage.distance_transform_edt(~face) <= r) > r
    notch = ndimage.binary_dilation(closed & ~face, iterations=3)
    rows = np.arange(H)[:, None]
    flat_cut = np.zeros_like(face)
    if chin_occluded:
        flat_cut[:] = rows >= bottom - int(0.06 * fh)
    near_clothes = ndimage.binary_dilation(labels == C_CLOTHES, iterations=3)
    skin_lab, n_skin = ndimage.label(labels == C_SKIN)
    hand = np.zeros_like(face)
    for k in range(1, n_skin + 1):
        ys_k = np.nonzero(skin_lab == k)[0]
        if len(ys_k) > 50 and ys_k.min() < eye_y + 0.35 * fh:
            hand |= skin_lab == k
    hand = ndimage.binary_dilation(hand, iterations=3)
    face_cut = bool(face[:4].any() or face[-4:].any() or face[:, :4].any() or face[:, -4:].any())
    m0p = ROOT / "outputs" / "m0" / f"{stem}.json"
    if m0p.exists():
        m0 = json.loads(m0p.read_text())
        cb, s0 = m0.get("crop_box"), m0.get("out_to_orig_scale")
        sw, sh = m0.get("stripped_size") or (None, None)
        if not sw and any(m0.get("letterbox_offset") or [0, 0]) and m0.get("source"):
            try:
                from crop_utils import strip_letterbox
                sw, sh = strip_letterbox(Image.open(ROOT / m0["source"]).convert("RGB"))[0].size
            except Exception:
                sw = None
        if not sw:
            sw, sh = m0.get("orig_size", (None, None))
        if cb and sw and s0:
            vx0, vy0 = int(max(0, -cb[0] * s0)), int(max(0, -cb[1] * s0))
            vx1, vy1 = int(min(W, (sw - cb[0]) * s0)), int(min(H, (sh - cb[1]) * s0))
            frame = np.zeros_like(face)
            if vy0 > 0:
                frame[:vy0 + 4] = True
            if vy1 < H:
                frame[vy1 - 4:] = True
            if vx0 > 0:
                frame[:, :vx0 + 4] = True
            if vx1 < W:
                frame[:, vx1 - 4:] = True
            inner &= ~frame
            face_cut = face_cut or bool((face & frame).any())
    keep = edge & inner & ~notch & ~flat_cut & ~near_clothes & ~hand
    diag = {"jaw_edge_px": int(edge.sum()), "jaw_kept_px": int(keep.sum()), "chin_occluded": chin_occluded, "face_cut": face_cut,
            "jaw_dropped_px": {"frame": int((edge & ~inner).sum()), "notch": int((edge & inner & notch).sum()),
                               "flat_cut": int((edge & inner & flat_cut).sum()), "clothes": int((edge & inner & near_clothes).sum()),
                               "hand": int((edge & inner & hand).sum())}}
    ys, xs = np.nonzero(keep)
    pts = np.stack([xs, ys], 1).astype(np.float32)
    if len(pts) > 400:
        pts = pts[np.random.default_rng(0).choice(len(pts), 400, replace=False)]
    if contour28:
        pts = np.concatenate([pts, np.repeat(np.asarray(contour28, np.float32), 5, axis=0)])
    diag["landmarks28"] = {k: v for k, v in src.items()}
    diag["landmarks28_dropped"] = dropped
    diag["contour28_points"] = len(contour28)

    rgb = np.asarray(Image.open(M1 / f"{stem}_rgba.png").convert("RGB"))
    blobs = eye_blobs(labels, eyes, fh)
    tblobs = blobs
    p19 = M1 / f"{stem}_parse19.png"
    if EYE_SOURCE == "eye19" and p19.exists():
        lab19 = np.asarray(Image.open(p19).resize(labels.shape[::-1], Image.NEAREST))
        tblobs = eye_blobs(np.where(np.isin(lab19, [4, 5]), C_EYE, 0).astype(labels.dtype), eyes, fh)
    if EYE_SOURCE == "opening":
        tblobs = []
        for b in blobs:
            if b is None:
                tblobs.append(None)
                continue
            op = opening_mask(rgb, b["mask"])
            ok = b["ok"] and op.sum() >= 0.3 * b["mask"].sum()
            tblobs.append({"bbox": b["bbox"], "boundary": boundary_points(op), "mask": op, "ok": bool(ok)} if op.sum() >= 30 else None)
    eye_t = {}
    if len(eyes) == 2 and EYE_LEVEL:
        for side, b in zip((-1, 1), tblobs):
            if b and b["ok"]:
                bpts = b["boundary"]
                if EYE_SCALE != 1.0:
                    bpts = bpts.mean(0) + (bpts - bpts.mean(0)) * EYE_SCALE
                eye_t[side] = torch.tensor(bpts.astype(np.float32))
    spec = symmetric_spec([measure_iris(rgb, b["mask"]) for b in blobs if b])

    normals = None
    suffix, flat_rec = normals_suffix_for(stem)
    if flat_rec is not None:
        diag["flatness"] = {"shaded_frac": flat_rec["shaded_frac"], "tau": FLAT_TAU, "flat": bool(flat_rec["shaded_frac"] < FLAT_TAU)}
    npath = M1 / f"{stem}{suffix}.npy"
    if npath.exists():
        nm = np.load(npath).astype(np.float32)
        fm = np.asarray(Image.open(M1 / f"{stem}_face_mask.png").convert("L")) > 127
        m = nm[fm].mean(0) if fm.any() else np.array([0.0, 0.0, 1.0])
        m = m / max(1e-6, np.linalg.norm(m))
        spread = float(np.linalg.norm(nm[fm] - nm[fm].mean(0), axis=1).mean()) if fm.any() else 0.0
        normals = {"map": torch.tensor(nm).permute(2, 0, 1).contiguous(), "mask": torch.tensor(fm, dtype=torch.float32)[None],
                   "yaw": math.atan2(m[0], max(1e-6, m[2])), "pitch": math.atan2(-m[1], max(1e-6, m[2])), "size": (H, W),
                   "weight": 1.0 if suffix == "_normals_toon" else float(np.clip((spread - 0.06) / 0.2, 0.0, 1.0))}
        diag["normals"] = True
        diag["normal_source"] = suffix.strip("_")
        diag["apparent_yaw_deg"] = round(math.degrees(normals["yaw"]), 1)
        diag["apparent_pitch_deg"] = round(math.degrees(normals["pitch"]), 1)
        diag["normal_spread"] = round(spread, 3)
        diag["normal_weight"] = round(normals["weight"], 2)
    else:
        diag["normals"] = False
    if TOON_FALLBACK and suffix == "_normals" and (normals is None or normals["weight"] < 0.1):
        tpath = M1 / f"{stem}_normals_toon.npy"
        if tpath.exists():
            nm = np.load(tpath).astype(np.float32)
            fm = np.asarray(Image.open(M1 / f"{stem}_face_mask.png").convert("L")) > 127
            m = nm[fm].mean(0) if fm.any() else np.array([0.0, 0.0, 1.0])
            m = m / max(1e-6, np.linalg.norm(m))
            normals = {"map": torch.tensor(nm).permute(2, 0, 1).contiguous(), "mask": torch.tensor(fm, dtype=torch.float32)[None],
                       "yaw": math.atan2(m[0], max(1e-6, m[2])), "pitch": math.atan2(-m[1], max(1e-6, m[2])), "size": (H, W),
                       "weight": TOON_FALLBACK_W, "dense": 0.0}
            diag.update({"normals": True, "normal_source": "toon-fallback", "apparent_yaw_deg": round(math.degrees(normals["yaw"]), 1),
                         "apparent_pitch_deg": round(math.degrees(normals["pitch"]), 1), "normal_weight": TOON_FALLBACK_W})

    m2pose = None
    mpath = ROOT / "outputs" / "m2" / "pose" / f"{stem}.json"
    if mpath.exists():
        mj = json.loads(mpath.read_text())
        m2pose = {"yaw": math.radians(float(np.clip(mj["yaw_deg"], -30, 30))), "conf": float(mj["confidence"])}
        diag["m2_yaw_deg"], diag["m2_conf"] = mj["yaw_deg"], mj["confidence"]
    if MARKS:
        mk = vc.load_marks(stem, nc=(MARKS == "marks_nc"), frame="crop")
        P = mk["points"]
        for k in ("eye_xneg", "eye_xpos", "eye_any"):
            lm.pop(k, None)
        lm["nose"], lm["chin"] = P["nose_tip_center"].tolist(), P["chin_bottom_center"].tolist()
        lm["mouth"] = P["lower_lip_center"].tolist()
        lm["mouth_xneg"], lm["mouth_xpos"] = P["mouth_corner_L"].tolist(), P["mouth_corner_R"].tolist()
        src.update({"eyes": "marks", "nose": "marks", "chin": "marks", "mouth": "marks", "mouth_corners": "marks"})
        eye_t = {s: torch.tensor(vc.densify(mk["opening"][s], step=2.0, closed=True).astype(np.float32)) for s in (-1, 1)}
        eye_y = float(np.mean([P[n][1] for n in ("eye_outer_L", "eye_inner_L", "eye_outer_R", "eye_inner_R")]))
        chin_y = float(P["chin_bottom_center"][1])
        MARK_T[stem] = {"vlm": {n: P[n].tolist() for n in ("eye_outer_L", "eye_inner_L", "eye_outer_R", "eye_inner_R", "nose_base_center")},
                        "outline": {n: P[n].tolist() for n in vc.OUTLINE if n != "chin_bottom_center"}}
        if CRANIUM:
            hm = np.asarray(Image.open(M1 / f"{stem}_head_mask.png").convert("L")) > 127
            y_cut = min(P["face_temple_L"][1], P["face_temple_R"][1])
            hb = hm & ~ndimage.binary_erosion(hm)
            ys_c, xs_c = np.nonzero(hb)
            keep_c = ys_c < y_cut
            cpts = np.stack([xs_c[keep_c], ys_c[keep_c]], 1).astype(np.float32)
            if len(cpts) > 400:
                cpts = cpts[np.random.default_rng(0).choice(len(cpts), 400, replace=False)]
            d_raw = json.loads((vc.CF / ("marks_anime_nc" if MARKS == "marks_nc" else "marks_anime") / f"{vc.aid(stem)}_marks.json").read_text())
            crown_y = float(vc.to_crop(stem, [0.0, d_raw["scalp_top_y"]])[1])
            top_row = np.nonzero(hm.any(1))[0].min()
            crown_x = float(np.nonzero(hm[top_row])[0].mean())
            MARK_T[stem]["cranium"] = {"pts": cpts.tolist(), "crown": [crown_x, crown_y], "y_cut": float(y_cut)}
        diag["marks"] = MARKS
        diag["landmarks28"] = {k: v for k, v in src.items()}
    side = side_targets(stem, eye_y, chin_y)
    diag["side_views"] = sorted(int(v) for v in side["views"]) if side else []
    lines = line_art.drawn_lines(stem, max(1.0, chin_y - eye_y)) if LINE_W > 0 else None
    if lines is not None:
        lines["dt_t"] = torch.tensor(lines["dt"])
        diag["line_pixels"] = int(lines["mask"].sum())
    return f, lm, torch.tensor(pts), (eye_y, chin_y), eye_t, spec, diag, normals, m2pose, side, lines


def chamfer(a, b, trim=0.8):
    """Trimmed symmetric chamfer distance between 2D point sets (robust to hair / hands on the contour)."""
    if len(a) == 0 or len(b) == 0:
        return torch.tensor(0.0)
    d = torch.cdist(a, b)
    ab, ba = d.min(1).values, d.min(0).values
    ka, kb = max(1, int(trim * len(ab))), max(1, int(trim * len(ba)))
    return 0.5 * (torch.topk(ab, ka, largest=False).values.mean() + torch.topk(ba, kb, largest=False).values.mean())


def fit(stem, tpl, iters=(250, 300, 300, 200), yaw0=None, pitch0=None):
    """Run one fit of the template to the stem's targets (pose, rig level, joint level and eye level in turn);
    `yaw0` / `pitch0` override the initial yaw / pitch (radians) for the multi-start in fit_best. Returns
    (result, vertices, projections, targets); the first three are None with fewer than three constraints.
    """
    f, lm_t, jaw_t, (eye_y_px, chin_y_px), eye_t, spec, diag, normals, m2pose, side_t, lines = targets(stem)
    edges = line_art.template_edges(tpl) if lines is not None else None
    V0 = tpl["V"]
    lm_i = tpl["lm"]
    n_constraints = len([k for k in lm_t if k not in ("mouth_xneg", "mouth_xpos")]) + (1 if len(jaw_t) >= 50 else 0) + (1 if len(eye_t) == 2 else 0)
    if n_constraints < 3:
        return None, None, None, (lm_t, jaw_t.numpy(), eye_t)
    w_n = normals["weight"] if normals is not None else 0.0
    w_dense = normals.get("dense", w_n) if normals is not None else 0.0
    w_m = (1.0 - w_n) * (m2pose["conf"] if m2pose is not None else 0.0)
    w_pose = w_n + w_m
    yaw_c = ((w_n * normals["yaw"] if normals is not None else 0.0) + (w_m * m2pose["yaw"] if m2pose is not None else 0.0)) / max(w_pose, 1e-6)
    pitch_c = normals["pitch"] if normals is not None else 0.0
    prior_c = YAW_PRIOR if (len(jaw_t) >= 150 and RELAX_POSE_PRIOR) else YAW_PRIOR_STRONG
    diag["prior_yaw_deg"], diag["prior_pitch_deg"], diag["prior_weight"] = round(math.degrees(yaw_c), 1), round(math.degrees(pitch_c), 1), round(w_pose, 2)
    turn = float(np.clip((abs(math.degrees(yaw_c)) - 10.0) / 20.0, 0.0, 1.0)) if w_pose > 0.3 else 0.0
    diag["turn_reg"] = round(turn, 2)

    face_h_tpl = tpl["eye_y"] - tpl["chin_y"]
    face_h_px = float(chin_y_px - eye_y_px) if chin_y_px > eye_y_px else 300.0
    scale0 = face_h_px / face_h_tpl
    chin_t = lm_t.get("chin", [512, 700])
    pose = {"roll": torch.tensor(math.radians(-(f["pose_deg"]["roll"] or 0.0))),
            "yaw": torch.tensor(float(yaw0) if yaw0 is not None else w_pose * yaw_c),
            "pitch": torch.tensor(float(pitch0) if pitch0 is not None else w_n * pitch_c),
            "scale": torch.tensor(float(scale0)),
            "tx": torch.tensor(float(chin_t[0] - tpl["lm_xyz"][lm_i["chin"], 0] * scale0)),
            "ty": torch.tensor(float(chin_t[1] + tpl["lm_xyz"][lm_i["chin"], 1] * scale0))}
    shape = {n: torch.tensor(0.0) for n in SHAPE_NAMES}
    eye = {n: torch.tensor(0.0) for n in EYE_NAMES}
    pca = {f"pc{j + 1}": torch.tensor(float(RIG["c0"][j])) for j in range(RIG["k"])} if RIG is not None else {}
    for d in (pose, shape, eye, pca):
        for k in d:
            d[k].requires_grad_(True)

    weights = {"eye_xneg": 1.0, "eye_xpos": 1.0, "eye_any": 0.5, "nose": 1.0, "chin": 1.0,
               "mouth": 0.5 if diag.get("landmarks28", {}).get("mouth") == "lm28" else 0.25,
               "mouth_xneg": 1.0, "mouth_xpos": 1.0}
    mk_t = MARK_T.get(stem) if MARKS else None
    vlm, vlm_t, outline_t = {}, {}, {}
    if mk_t is not None:
        weights["mouth"] = 1.0
        feats = vc.template_features(V0.numpy(), {s: idx.numpy() for s, idx in tpl["rims"].items()})
        for n, xy_t in mk_t["vlm"].items():
            vlm[n] = feats[n]
            vlm_t[n] = torch.tensor(xy_t, dtype=torch.float32)
            weights[n] = MARK_W["nose_base"] if n == "nose_base_center" else MARK_W["corner"]
        outline_t = {n: torch.tensor(xy_t, dtype=torch.float32) for n, xy_t in mk_t["outline"].items()}
    vis_v = tpl["skin_v"].clone()
    if mk_t is not None:
        vis_v[torch.tensor(cap_rows(), dtype=torch.long)] = False
    cran_t = None
    if mk_t is not None and "cranium" in mk_t:
        cran_t = {"pts": torch.tensor(mk_t["cranium"]["pts"], dtype=torch.float32), "crown": torch.tensor(mk_t["cranium"]["crown"])}
    prior_boost = 1.0 + float("nose" not in lm_t) + float("mouth" not in lm_t)
    if diag.get("face_cut"):
        prior_boost += 2.0
    w_contour = 0.3 if diag.get("face_cut") else 1.0
    L0 = tpl["lm_xyz"]

    def rim_pts(xy, side):
        """Projected socket rim of a side, densified along its boundary edges."""
        idx, e = tpl["rims"][side], tpl["rim_edges"][side]
        a, b = xy[e[:, 0]], xy[e[:, 1]]
        return torch.cat([xy[idx], 0.5 * (a + b), 0.25 * a + 0.75 * b, 0.75 * a + 0.25 * b])

    def geometry(stage):
        """Vertices and landmark points at a stage: 1 pose, 2 rig level (pose + the population's
        principal directions), 3 joint level (the joints), 4 eye level; coarse to fine, each level
        starts from the one before it.
        """
        Vb, Lb = V0, L0
        if stage >= 2 and pca:
            D = torch.einsum("k,kvc->vc", torch.stack(list(pca.values())) - RIG["c0"], RIG["U"])
            Vb = V0 + D
            Lb = L0 + D[RIG["lm_nn"]].mean(1)
        V = deform(Vb, shape, tpl) if stage >= 3 else Vb
        Lp = deform(Lb, shape, tpl) if stage >= 3 else Lb
        if stage >= 4:
            centres = {s: V[idx].mean(0) for s, idx in tpl["rims"].items()}
            V, Lp = deform_eyes(V, eye, centres, tpl), deform_eyes(Lp, eye, centres, tpl)
        return V, Lp

    band_edges = torch.linspace(tpl["chin_y"], tpl["eye_y"], 26)

    def silhouette_pts(V, xy):
        """Projected silhouette of the lower face under the current pose: per canonical y-band between chin and
        eye line, the front / side skin vertices with the extreme projected x (selection detached, positions
        differentiable). With fewer than 10 candidate vertices the template's jaw ring is returned.
        """
        cand = tpl["skin_v"] & (V[:, 2] > -0.15) & (V[:, 1] >= band_edges[0]) & (V[:, 1] < band_edges[-1])
        idx = torch.nonzero(cand)[:, 0]
        if len(idx) < 10:
            return xy[tpl["jaw"]]
        band = torch.bucketize(V[idx, 1].detach(), band_edges)
        px = xy[idx, 0].detach()
        sel = []
        for b in range(1, len(band_edges)):
            m = band == b
            if m.any():
                ids = idx[m]
                sel.append(ids[torch.argmin(px[m])])
                sel.append(ids[torch.argmax(px[m])])
        return xy[torch.stack(sel)]

    band_edges_o = torch.linspace(tpl["chin_y"], tpl["eye_y"] + 0.12, 33)

    def outline_polylines(V, xy):
        """The model's outline per side as a polyline: per canonical y-band from the chin to above the temples,
        the front / side skin vertex with the extreme projected x (selection detached, positions
        differentiable), ordered by band; side -1 = image-left.
        """
        cand = vis_v & (V[:, 2] > -0.15) & (V[:, 1] >= band_edges_o[0]) & (V[:, 1] < band_edges_o[-1])
        idx = torch.nonzero(cand)[:, 0]
        band = torch.bucketize(V[idx, 1].detach(), band_edges_o)
        px = xy[idx, 0].detach()
        left, right = [], []
        for b in range(1, len(band_edges_o)):
            m = band == b
            if m.any():
                ids = idx[m]
                left.append(ids[torch.argmin(px[m])])
                right.append(ids[torch.argmax(px[m])])
        return {-1: xy[torch.stack(left)], 1: xy[torch.stack(right)]}

    def point_to_poly(p, P):
        a, b = P[:-1], P[1:]
        ab = b - a
        t = (((p - a) * ab).sum(1) / (ab * ab).sum(1).clamp_min(1e-9)).clamp(0, 1)
        return ((a + t[:, None] * ab - p).norm(dim=1)).min()

    band_edges_c = torch.linspace(tpl["eye_y"] + 0.06, tpl["top_y"] + 0.05, 21)

    def cranium_pts(V, xy):
        """The model's cranium outline in the image: per canonical y-band above the temples the visible skin
        vertex (no cap) with the extreme projected x on each side (any depth: the cranium's widest point is
        behind the face), and the crown = the vertex with the smallest projected y.
        """
        cand = vis_v & (V[:, 1] >= band_edges_c[0])
        idx = torch.nonzero(cand)[:, 0]
        band = torch.bucketize(V[idx, 1].detach(), band_edges_c)
        px = xy[idx, 0].detach()
        sel = []
        for b in range(1, len(band_edges_c) + 1):
            m = band == b
            if m.any():
                ids = idx[m]
                sel += [ids[torch.argmin(px[m])], ids[torch.argmax(px[m])]]
        crown = idx[torch.argmin(xy[idx, 1].detach())]
        return xy[torch.stack(sel)], xy[crown]

    def cranium_term(V, xy):
        if cran_t is None:
            return torch.tensor(0.0)
        pts, crown = cranium_pts(V, xy)
        return chamfer(pts, cran_t["pts"], trim=0.9) ** 2 + (crown[1] - cran_t["crown"][1]) ** 2

    def outline_term(V, xy):
        if not outline_t:
            return torch.tensor(0.0)
        polys = outline_polylines(V, xy)
        ds = [point_to_poly(t, polys[-1 if n.endswith("_L") else 1]) ** 2 for n, t in outline_t.items()]
        return torch.stack(ds).mean()

    def normal_term(xy):
        """Mean 1 - cos between the rotated template normals of the front-facing skin vertices and the predicted
        normals sampled at their projections, weighted by the face mask (0 outside the face).
        """
        if normals is None:
            return torch.tensor(0.0), None
        Rm = rotation(pose["roll"], pose["yaw"], pose["pitch"])
        n_cam = tpl["N"] @ Rm.T
        front = (n_cam[:, 2].detach() > 0.3) & tpl["skin_v"]
        if int(front.sum()) < 10:
            return torch.tensor(0.0), None
        Hn, Wn = normals["size"]
        p = xy[front]
        grid = torch.stack([p[:, 0] / Wn * 2 - 1, p[:, 1] / Hn * 2 - 1], 1)[None, None]
        s = Fn.grid_sample(normals["map"][None], grid, align_corners=False)[0, :, 0].T
        w = Fn.grid_sample(normals["mask"][None], grid, align_corners=False)[0, 0, 0].detach()
        s = s / s.norm(dim=1, keepdim=True).clamp_min(1e-6)
        cos = (s * n_cam[front]).sum(1)
        return ((1 - cos) * w).sum() / w.sum().clamp_min(1.0), (cos.detach(), w)

    def side_term(V, return_profile=False):
        """Mean squared difference between the model's profile and the side views' profiles, both
        centred: per target row, the largest camera-space depth where a skin edge crosses the row
        (crop px). The pose is detached; a drawn side view is compared with the upright head, its
        socket rims on the drawing's eye row.
        """
        pose_d = {k: v.detach() for k, v in pose.items()}
        if side_t.get("drawn"):
            rim_y = torch.cat([V[tpl["rims"][-1], 1], V[tpl["rims"][1], 1]]).mean().detach()
            pose_d = {"roll": torch.tensor(0.0), "yaw": torch.tensor(0.0), "pitch": torch.tensor(0.0), "scale": pose_d["scale"],
                      "tx": pose_d["tx"], "ty": side_t["eye_row"] + rim_y * pose_d["scale"]}
        xy_d, Vc = project(V, pose_d)
        z = Vc[:, 2] * pose_d["scale"]
        y = xy_d[:, 1]
        E = tpl["skin_edges"]
        ya, yb, za, zb = y[E[:, 0]], y[E[:, 1]], z[E[:, 0]], z[E[:, 1]]
        r = side_t["rows"][:, None]
        cross = ((ya - r) * (yb - r) <= 0) & ((ya - yb).abs() > 1e-6)
        t = ((r - ya) / (yb - ya + 1e-9)).clamp(0, 1)
        zc = torch.where(cross, za + t * (zb - za), torch.full_like(t, -1e9))
        prof, _ = zc.max(1)
        ok = cross.any(1)
        L, n = 0.0, 0
        for v in side_t["views"].values():
            valid = ok & v["valid"]
            if int(valid.sum()) < SIDE_ROWS // 2:
                continue
            p = prof[valid] - prof[valid].mean()
            d = v["depth"][valid] - v["depth"][valid].mean()
            L = L + ((p - d) ** 2).mean()
            n += 1
        L = L / n if n else torch.zeros(())
        return (L, prof.detach()) if return_profile else L

    def line_term(xy, Vc):
        if edges is None:
            return torch.tensor(0.0)
        pts, _ = line_art.model_lines(xy, Vc, edges)
        return line_art.line_loss(pts, lines["dt_t"])

    def losses(stage):
        V, Lp = geometry(stage)
        xy, Vc = project(V, pose)
        lxy, _ = project(Lp, pose)
        L_line = line_term(xy, Vc) if stage >= 2 else torch.tensor(0.0)
        L_lm, n = 0.0, 0
        for name, tgt in lm_t.items():
            if name == "eye_any":
                cand = torch.stack([lxy[lm_i["eye_xneg"]], lxy[lm_i["eye_xpos"]]])
                d = (cand - torch.tensor(tgt)).norm(dim=1).min()
            elif name == "nose":
                diff = lxy[lm_i[name]] - torch.tensor(tgt)
                ny_w = NOSE_Y_W_SHAPE if stage >= 2 else NOSE_Y_W
                d = torch.sqrt(diff[0] ** 2 + (ny_w * diff[1]) ** 2 + 1e-6)
            elif name == "mouth" and mk_t is not None:
                d = (xy[list(vc.TPL_MOUTH_MID)].mean(0) - torch.tensor(tgt)).norm()
            else:
                d = (lxy[lm_i[name]] - torch.tensor(tgt)).norm()
            if name == "mouth" and weights["mouth"] < 0.5:
                d = torch.clamp(d, max=0.12 * face_h_px)
            L_lm = L_lm + weights[name] * d ** 2
            n += 1
        for name, vi in vlm.items():
            L_lm = L_lm + weights[name] * ((xy[vi] - vlm_t[name]) ** 2).sum()
            n += 1
        L_lm = L_lm / max(1, n)
        if outline_t:
            L_lm = L_lm + MARK_W["outline"] * outline_term(V, xy)
        if cran_t is not None:
            L_lm = L_lm + MARK_W["cranium"] * (0.3 if stage == 1 else 1.0) * cranium_term(V, xy)
        L_jaw = chamfer(silhouette_pts(V, xy), jaw_t) ** 2
        L_eye = torch.tensor(0.0)
        if stage >= 4 and eye_t:
            L_eye = sum(chamfer(rim_pts(xy, s), t) ** 2 for s, t in eye_t.items()) / len(eye_t)
        L_n, _ = normal_term(xy)
        L_pose = (w_pose * NORMAL_PRIOR * (pose["yaw"] - yaw_c) ** 2 + (1 - w_pose) * prior_c * pose["yaw"] ** 2
                  + w_n * NORMAL_PRIOR * (pose["pitch"] - pitch_c) ** 2 + (1 - w_n) * prior_c * pose["pitch"] ** 2)
        depth_lock = 0.5 if side_t is None else SIDE_DEPTH_LOCK
        L_reg = ((shape["depth"] ** 2 + sum(shape[n] ** 2 for n in joint_level.DEPTH_LOCKED)) * depth_lock
                 + shape["forehead"] ** 2 * 0.05 + shape["width"] ** 2 * WIDTH_L2
                 + sum(v ** 2 for v in shape.values()) * SHAPE_L2 * (1 + 20 * turn)) * (scale0 ** 2) + L_pose * (scale0 ** 2)
        if stage >= 4:
            L_reg = L_reg + sum(v ** 2 for v in eye.values()) * (scale0 ** 2) * 0.002
        if PRIOR is not None and stage >= 2:
            dlt = template_measurements(V, Lp, tpl, lm_i) - PRIOR["mean"]
            L_reg = L_reg + SHAPE_PRIOR_W * prior_boost * (1 + 4 * turn) * (0.05 * face_h_px) ** 2 * (dlt @ PRIOR["inv"] @ dlt)
        if DEPTH is not None and stage >= 2:
            s_depth, _, _ = DEPTH.score(V)
            L_reg = L_reg + DEPTH_PRIOR_W * (0.05 * face_h_px) ** 2 * (torch.sqrt(1 + torch.relu(s_depth - DEPTH_PRIOR_S0)) - 1)
        if pca and stage >= 2:
            L_reg = L_reg + RIG_L2 * (1 + 4 * turn) * (0.05 * face_h_px) ** 2 * sum(v ** 2 for v in pca.values())
        w_jaw = (0.3 if stage == 1 else 1.0) * w_contour
        L_side = side_term(V) if (side_t is not None and stage >= 2) else torch.zeros(())
        return L_lm + w_jaw * L_jaw + L_eye + LINE_W * L_line + NORMAL_W * w_dense * (scale0 ** 2) * L_n + SIDE_W * L_side + L_reg, L_lm, L_jaw, L_eye, L_side

    def groups(level, f=1.0):
        """Parameter groups per level: "pose" (stage 1: pose, scale, translation, head width), "rig"
        (stage 2: pose + the rig coefficients), "joint" (stage 3: pose + the joint parameters; the rig
        frozen). f scales the learning rates.
        """
        g = [{"params": [pose["roll"], pose["yaw"], pose["pitch"]], "lr": 0.02 * f},
             {"params": [pose["scale"]], "lr": 2.0 * f},
             {"params": [pose["tx"], pose["ty"]], "lr": 3.0 * f}]
        if level == "joint":
            g.append({"params": list(shape.values()), "lr": 0.01 * f})
        elif level == "rig":
            g.append({"params": list(pca.values()), "lr": 0.05 * f})
        else:
            g.append({"params": [shape["width"]], "lr": 0.01 * f})
        return g

    opt1 = torch.optim.Adam(groups("pose"))
    for it in range(iters[0]):
        if it == iters[0] // 2:
            for g in opt1.param_groups:
                g["lr"] *= 0.3
        opt1.zero_grad()
        L, _, _, _, _ = losses(1)
        L.backward()
        opt1.step()
    if pca:
        opt_r = torch.optim.Adam(groups("rig", 0.5))
        for it in range(iters[1]):
            if it == iters[1] // 2:
                for g in opt_r.param_groups:
                    g["lr"] *= 0.3
            opt_r.zero_grad()
            L, _, _, _, _ = losses(2)
            L.backward()
            opt_r.step()
            with torch.no_grad():
                for v in pca.values():
                    v.clamp_(-RIG_CLAMP, RIG_CLAMP)
    opt2 = torch.optim.Adam(groups("joint", 0.5))
    for it in range(iters[2]):
        if it == iters[2] // 2:
            for g in opt2.param_groups:
                g["lr"] *= 0.3
        opt2.zero_grad()
        L, L_lm, L_jaw, _, _ = losses(3)
        L.backward()
        opt2.step()
        with torch.no_grad():
            for n in SHAPE_NAMES:
                shape[n].clamp_(*SHAPE_CLAMP.get(n, (-0.35, 0.35)))
    if DEBUG_STAGES:
        print(f"  inputs: lm {sorted(lm_t)} jaw {len(jaw_t)} eye_t {sorted(eye_t)} rows {eye_y_px:.1f}/{chin_y_px:.1f} w_n {w_n} w_pose {w_pose:.3f} "
              f"yaw_c {yaw_c:.4f} pitch_c {pitch_c:.4f} prior_c {prior_c} scale0 {scale0:.2f} boost {prior_boost} w_contour {w_contour} weights {weights}", flush=True)
        print(f"  after stage 3: pose {[round(float(pose[k]), 4) for k in ('roll', 'yaw', 'pitch', 'scale', 'tx', 'ty')]} shape {[round(float(v), 4) for v in shape.values()]} rig {[round(float(v), 2) for v in pca.values()]}", flush=True)
    if eye_t:
        opt3 = torch.optim.Adam([{"params": [eye["eye_w"], eye["eye_h"]], "lr": 0.01},
                                 {"params": [eye["eye_tilt"]] + ([pose["yaw"]] if EYE_YAW else []), "lr": 0.01}])
        for it in range(iters[3]):
            if it == iters[3] // 2:
                for g in opt3.param_groups:
                    g["lr"] *= 0.3
            opt3.zero_grad()
            L, _, _, L_eye, _ = losses(4)
            L.backward()
            opt3.step()
            with torch.no_grad():
                eye["eye_w"].clamp_(-0.4, 0.6)
                eye["eye_h"].clamp_(-0.4, 0.6)
                eye["eye_tilt"].clamp_(-0.5, 0.5)
                pose["yaw"].clamp_(-1.0, 1.0)

    for d in (pose, shape, eye, pca):
        for k in d:
            d[k] = d[k].detach()
    with torch.no_grad():
        V, Lp = geometry(4)
        xy, _ = project(V, pose)
        lxy, _ = project(Lp, pose)
        lm_err = {}
        for name, tgt in lm_t.items():
            if name == "eye_any":
                cand = torch.stack([lxy[lm_i["eye_xneg"]], lxy[lm_i["eye_xpos"]]])
                lm_err[name] = float((cand - torch.tensor(tgt)).norm(dim=1).min())
            elif name == "mouth" and mk_t is not None:
                lm_err[name] = float((xy[list(vc.TPL_MOUTH_MID)].mean(0) - torch.tensor(tgt)).norm())
            else:
                lm_err[name] = float((lxy[lm_i[name]] - torch.tensor(tgt)).norm())
        mark_err = None
        if mk_t is not None:
            mark_err = {n: round(float((xy[vi] - vlm_t[n]).norm()), 2) for n, vi in vlm.items()}
            polys_f = outline_polylines(V, xy)
            mark_err.update({n: round(float(point_to_poly(t, polys_f[-1 if n.endswith("_L") else 1])), 2) for n, t in outline_t.items()})
            if cran_t is not None:
                cp, cr = cranium_pts(V, xy)
                mark_err["cranium_chamfer"] = round(float(chamfer(cp, cran_t["pts"], trim=0.9)), 2)
                mark_err["crown_dy"] = round(float(cr[1] - cran_t["crown"][1]), 2)
        sil_xy = silhouette_pts(V, xy)
        line_info = {"line_px": None, "line_cover": None, "line_edges": 0}
        if edges is not None:
            _, Vc_f = project(V, pose)
            pts_f, _ = line_art.model_lines(xy, Vc_f, edges)
            line_info = line_art.judge(pts_f.numpy(), lines)
        jaw_err = float(chamfer(sil_xy, jaw_t))
        eye_err = float(np.mean([float(chamfer(rim_pts(xy, s), t)) for s, t in eye_t.items()])) if eye_t else None
        _, nres = normal_term(xy)
        normal_err = None
        if nres is not None:
            cos, w = nres
            normal_err = float(math.degrees(math.acos(float(np.clip((cos * w).sum() / w.sum().clamp_min(1.0), -1, 1)))))
        _, L_lm_f, L_jaw_f, L_eye_f, L_side_f = losses(4)
        data_loss = float(L_lm_f + L_jaw_f + L_eye_f)
        side_info = None
        if side_t is not None:
            side_info = {"w": SIDE_W, "views": sorted(int(v) for v in side_t["views"]), "rows": SIDE_ROWS, "top": SIDE_TOP,
                         "rms_px": round(float(torch.sqrt(L_side_f)), 2),
                         "rms_face_h": round(float(torch.sqrt(L_side_f)) / max(1.0, float(chin_y_px - eye_y_px)), 4)}
        prior_info = None
        if PRIOR is not None:
            m = template_measurements(V, Lp, tpl, lm_i)
            dlt = m - PRIOR["mean"]
            prior_info = {"mahalanobis2": round(float(dlt @ PRIOR["inv"] @ dlt), 2), "boost": prior_boost,
                          "measurements": {n: round(float(v), 4) for n, v in zip(PRIOR["names"], m)},
                          "z": {n: round(float(d) / s, 2) for n, d, s in zip(PRIOR["names"], dlt, PRIOR["std"])}}
    result = {"stem": stem,
              "pose_deg": {"roll": round(-math.degrees(float(pose["roll"])), 1),
                           "yaw": round(math.degrees(float(pose["yaw"])), 1),
                           "pitch": round(math.degrees(float(pose["pitch"])), 1)},
              "scale_px_per_unit": round(float(pose["scale"]), 1),
              "translation_px": [round(float(pose["tx"]), 1), round(float(pose["ty"]), 1)],
              "shape": {n: round(float(shape[n]), 4) for n in SHAPE_NAMES},
              "rig": {n: round(float(v), 3) for n, v in pca.items()},
              "rig_norm_sigma": round(float(torch.sqrt(sum(v ** 2 for v in pca.values()))), 2) if pca else None,
              "rig_k": RIG["k"] if RIG is not None else 0,
              "eye": {"w": round(float(eye["eye_w"]), 4), "h": round(float(eye["eye_h"]), 4),
                      "tilt_deg": round(math.degrees(float(eye["eye_tilt"])), 1), "fitted_sides": sorted(eye_t)},
              "iris": spec,
              "landmark_error_px": {k: round(v, 1) for k, v in lm_err.items()},
              "landmark_error_mean_px": round(float(np.mean(list(lm_err.values()))), 1) if lm_err else None,
              "landmark_error_core_px": round(float(np.mean([v for k, v in lm_err.items() if k not in MOUTH_KEYS])), 1)
              if any(k not in MOUTH_KEYS for k in lm_err) else None,
              "mouth_error_px": round(float(np.mean([v for k, v in lm_err.items() if k in MOUTH_KEYS])), 1)
              if any(k in MOUTH_KEYS for k in lm_err) else None,
              "jaw_chamfer_px": round(jaw_err, 1),
              "marks": MARKS, "mark_error_crop_px": mark_err,
              "line_px": line_info["line_px"], "line_cover": line_info["line_cover"], "line_edges": line_info["line_edges"],
              "eye_rim_chamfer_px": round(eye_err, 1) if eye_err is not None else None,
              "normal_residual_deg": round(normal_err, 1) if normal_err is not None else None,
              "face_height_px": round(float(chin_y_px - eye_y_px), 1),
              "data_loss": round(data_loss, 1),
              "side_profile": side_info,
              "shape_prior": prior_info,
              "start_yaw_deg": round(math.degrees(float(yaw0)), 1) if yaw0 is not None else round(math.degrees(w_pose * yaw_c), 1),
              "evidence": {**diag, "jaw_points": int(len(jaw_t)), "eye_openings": len(eye_t), "pose_prior": prior_c}}
    result["landmarks_canonical"] = {n: [round(float(v), 4) for v in Lp[i]] for n, i in lm_i.items()}
    with torch.no_grad():
        result["depth_prior_score"] = round(float(DEPTH.score(V)[0]), 2) if DEPTH is not None else None
        result["depth_prior_w"] = DEPTH_PRIOR_W if DEPTH is not None else 0.0
    return result, V.detach().numpy(), (xy.detach().numpy(), lxy.detach().numpy(), sil_xy.detach().numpy()), (lm_t, jaw_t.numpy(), eye_t)


def fit_best(stem, tpl, spread_deg=15.0):
    """Multi-start against the bas-relief sign ambiguity: when neither the normals (weight < 0.5) nor a
    28-point nose landmark pins the orientation, the fit is repeated from the prior yaw +/-
    `spread_deg` and the start with the lowest data loss (landmarks + silhouette + eye openings, no
    priors) wins. Returns (best fit, starts).
    """
    best = fit(stem, tpl)
    res = best[0]
    if res is None or res["evidence"].get("normal_weight", 0.0) >= 0.5 or res["evidence"].get("landmarks28", {}).get("nose") == "lm28":
        return best, 1
    yaw_c, pitch_c = math.radians(res["evidence"]["prior_yaw_deg"]), math.radians(res["evidence"].get("prior_pitch_deg", 0.0))
    starts = 1
    for dy in (spread_deg, -spread_deg):
        cand = fit(stem, tpl, yaw0=yaw_c + math.radians(dy), pitch0=pitch_c)
        starts += 1
        if cand[0] is not None and cand[0]["data_loss"] < best[0]["data_loss"]:
            best = cand
    return best, starts


def save_outputs(stem, tpl, result, V, proj, tgt):
    xy, lxy, sil_xy = proj
    lm_t, jaw_t, eye_t = tgt
    out = OUT / stem
    out.mkdir(parents=True, exist_ok=True)
    rims = {s: idx.numpy() for s, idx in tpl["rims"].items()}
    boxes = eye_boxes(V, rims)
    Vd, Fd, Pd = subdivide_parts(V, tpl["F"], tpl["part"], {1: 2})
    colors = paint(Vd, Fd, Pd, boxes, result["iris"])
    mesh = trimesh.Trimesh(Vd, Fd, face_colors=colors, process=False)
    mesh.export(out / "canonical.glb")
    lm_names = list(result["landmarks_canonical"])
    np.savez(out / "canonical.npz", vertices=V.astype(np.float32), faces=tpl["F"], part=tpl["part"],
             display_vertices=Vd.astype(np.float32), display_faces=Fd, display_part=Pd, display_colors=colors,
             landmark_names=np.array(lm_names), landmark_xyz=np.array([result["landmarks_canonical"][n] for n in lm_names], np.float32))
    (out / "params.json").write_text(json.dumps(result, indent=2))
    np.save(out / "jaw_targets.npy", np.asarray(jaw_t, np.float32))

    rgba = Image.open(M1 / f"{stem}_rgba.png").convert("RGBA")
    img = Image.new("RGB", rgba.size, (128, 128, 128))
    img.paste(rgba, (0, 0), rgba)
    d = ImageDraw.Draw(img)
    for x, y in jaw_t:
        d.point((x, y), fill=(255, 80, 80))
    for t in eye_t.values():
        for x, y in t.numpy():
            d.point((x, y), fill=(255, 80, 255))
    for x, y in sil_xy:
        d.ellipse([x - 3, y - 3, x + 3, y + 3], fill=(80, 140, 255))
    for idx in rims.values():
        for x, y in xy[idx]:
            d.ellipse([x - 2, y - 2, x + 2, y + 2], fill=(80, 230, 255))
    for name, (x, y) in lm_t.items():
        d.ellipse([x - 9, y - 9, x + 9, y + 9], outline=(255, 60, 60), width=3)
    for name, i in tpl["lm"].items():
        x, y = lxy[i]
        d.ellipse([x - 6, y - 6, x + 6, y + 6], fill=(60, 120, 255), outline=(255, 255, 255))
    font = ImageFont.load_default(size=26)
    p = result["pose_deg"]
    d.rectangle([8, 8, 900, 52], fill=(0, 0, 0))
    eye_txt = f"   eye {result['eye_rim_chamfer_px']} px" if result["eye_rim_chamfer_px"] is not None else ""
    d.text((16, 12), f"pose roll {p['roll']:+.0f} yaw {p['yaw']:+.0f} pitch {p['pitch']:+.0f}   lm err {result['landmark_error_mean_px']} px   jaw {result['jaw_chamfer_px']} px{eye_txt}", fill=(255, 255, 255), font=font)
    img.save(out / "overlay.jpg", quality=88)

    m = normalise(mesh)
    views = [("-z", "front"), ((-0.7, -0.15, -0.7), "3/4"), ("+x", "side")]
    S = 360
    sheet = Image.new("RGB", (4 * (S + 8), S + 30), (246, 245, 241))
    dd = ImageDraw.Draw(sheet)
    for k, (v, label) in enumerate(views):
        fwd, up = VIEWS[v] if isinstance(v, str) else (v, (0, 1, 0))
        sheet.paste(render(m, fwd, up, size=S, face_colors=colors, smooth=True, ss=2)[0], (k * (S + 8), 0))
        dd.text((k * (S + 8) + 6, S + 6), f"canonical {label}", fill=(50, 50, 50), font=font)
    R = rotation(torch.tensor(math.radians(-p["roll"])), torch.tensor(math.radians(p["yaw"])),
                 torch.tensor(math.radians(p["pitch"]))).numpy()
    posed = trimesh.Trimesh(m.vertices @ R.T, m.faces, process=False)
    sheet.paste(render(posed, *VIEWS["-z"], size=S, face_colors=colors, smooth=True, ss=2)[0], (3 * (S + 8), 0))
    dd.text((3 * (S + 8) + 6, S + 6), "fitted pose (as in the image)", fill=(50, 50, 50), font=font)
    sheet.save(out / "canonical_views.jpg", quality=88)

    S2 = 720
    img_f = render(m, *VIEWS["-z"], size=S2, face_colors=colors, smooth=True, ss=2)[0]
    sc, cen = 1.0 / max(mesh.extents), mesh.bounding_box.centroid
    x0, x1 = (min(b[0] - b[2] for b in boxes.values()) - cen[0]) * sc, (max(b[0] + b[2] for b in boxes.values()) - cen[0]) * sc
    y0, y1 = (min(b[1] - b[3] for b in boxes.values()) - cen[1]) * sc, (max(b[1] + b[3] for b in boxes.values()) - cen[1]) * sc
    mx, my = 0.12 * (x1 - x0), 0.6 * (y1 - y0)
    px = lambda x, y: ((x * 0.9 + 0.5) * S2, (0.5 - y * 0.9) * S2)   # noqa: E731
    (cx0, cy1), (cx1, cy0) = px(x0 - mx, y0 - my), px(x1 + mx, y1 + my)
    img_f.crop((int(cx0), int(cy0), int(cx1), int(cy1))).save(out / "eyes_front.jpg", quality=92)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stems", nargs="*", help="M1 stems (default: all); with stems given, summary.json is merged, not replaced")
    ap.add_argument("--out", default=str(OUT), help="output directory (default outputs/m3)")
    ap.add_argument("--yaw-prior", type=float, default=YAW_PRIOR, help="weight of the zero-centred yaw / pitch prior (x scale^2)")
    ap.add_argument("--shape-prior-w", type=float, default=SHAPE_PRIOR_W, help="weight of the population shape prior (0 = off)")
    ap.add_argument("--measure-template", action="store_true", help="print the undeformed template's six measurements and exit")
    ap.add_argument("--depth-prior-w", type=float, default=DEPTH_PRIOR_W, help="weight of the VRoid depth-given-frontal prior (0 = off)")
    ap.add_argument("--normal-w", type=float, default=NORMAL_W, help="weight of the dense predicted-normal term (0 = off; the pose prior from the "
                                                                     "normals stays)")
    ap.add_argument("--normals", choices=["marigold", "toon", "auto"], default="toon",
                    help="pose cue: toon = toon_normals.py (default), marigold = seeded Marigold, auto = the flatness detector picks per image")
    ap.add_argument("--normals-suffix", default=None, help="use outputs/m1/<stem><suffix>.npy as the Marigold-type normal source")
    ap.add_argument("--flat-tau", type=float, default=FLAT_TAU, help="with --normals auto: shaded fraction below which the face counts as flat")
    ap.add_argument("--eye-source", choices=["blob7", "eye19", "opening"], default=EYE_SOURCE,
                    help="eye-opening target: 7-class eye blob, 19-class eye classes, or the sclera + iris opening")
    ap.add_argument("--eye-scale", type=float, default=EYE_SCALE, help="scale of the eye-opening target about its centre (drawn eye -> socket; 1 = "
                                                                       "as drawn)")
    ap.add_argument("--eye-level", dest="eye_level", action="store_true", default=EYE_LEVEL,
                    help="fit the socket opening (size / tilt) to the drawn eye outline (default: on)")
    ap.add_argument("--no-eye-level", dest="eye_level", action="store_false", help="keep the sockets at the prior / template size (eye level off)")
    ap.add_argument("--eye-fixed-yaw", dest="eye_yaw", action="store_false", default=EYE_YAW, help="the eye level fits the sockets only and leaves "
                                                                                                   "the yaw as the joint level found it")
    ap.add_argument("--relax-pose-prior", action="store_true", help="use the weak yaw / pitch prior when the contour is long (default: the strong "
                                                                    "prior)")
    ap.add_argument("--toon-fallback", action="store_true", help="use the toon estimator's apparent pose where Marigold sees no relief")
    ap.add_argument("--rig-k", type=int, default=RIG_K, help="number of principal directions of the VRoid Hub population in the rig level (0 = off)")
    ap.add_argument("--line-w", type=float, default=LINE_W, help="weight of the line-art term (model lines to the drawn lines, px^2; 0 = off)")
    ap.add_argument("--rig-l2", type=float, default=RIG_L2, help="pull of the rig coefficients toward the population mean (x (0.05 face height)^2 "
                                                                 "per sigma^2)")
    ap.add_argument("--pca-k", type=int, default=PCA_K, help="number of VRoid PCA components to load (0 = off); the fit itself uses the rig level "
                                                             "(--rig-k)")
    ap.add_argument("--pca-l2", type=float, default=PCA_L2, help="weak L2 on the PCA coefficients (x (0.05 face height)^2)")
    ap.add_argument("--pca-only", action="store_true", help="replace the hand-made shape parameters by the PCA coefficients")
    ap.add_argument("--side-w", type=float, default=SIDE_W, help="weight of the profile term from the side views (0 = off)")
    ap.add_argument("--side-top", type=float, default=SIDE_TOP, help="top of the profile band in face heights above the eye line (negative = below)")
    ap.add_argument("--side-bottom", type=float, default=SIDE_BOTTOM, help="bottom of the profile band as a fraction of the way from the eye line "
                                                                           "to the chin")
    ap.add_argument("--side-dir", default=str(SIDE_DIR), help="directory of the side views (<stem>/mv.json, view_+090.png, view_-090.png)")
    ap.add_argument("--side-depth-lock", type=float, default=SIDE_DEPTH_LOCK, help="L2 lock on the depth parameters while a side view is fitted "
                                                                                   "(0.5 = the lock without side views)")
    ap.add_argument("--width-l2", type=float, default=WIDTH_L2, help="L2 anchor on the global cranium width (against width / eye_gap null-space "
                                                                     "drift under hair occlusion)")
    ap.add_argument("--marks", choices=["marks", "marks_nc"], default=None, help="use the hand-annotated marks in place of the automatic features "
                                                                                 "(marks_nc: the set without the double-eyelid line)")
    ap.add_argument("--mark-outline-w", type=float, default=MARK_W["outline"], help="weight of the marked outline points")
    ap.add_argument("--width-free", action="store_true", help="drop the head-width anchor (WIDTH_L2 = 0): the cranium is observed in a bald drawing")
    ap.add_argument("--cranium", action="store_true", help="with --marks: also fit the drawn cranium outline above the temples and the marked crown")
    ap.add_argument("--cranium-w", type=float, default=MARK_W["cranium"])
    args = ap.parse_args()
    MARKS = args.marks
    MARK_W["outline"] = args.mark_outline_w
    CRANIUM, MARK_W["cranium"] = args.cranium, args.cranium_w
    SIDE_W, SIDE_TOP, SIDE_BOTTOM, SIDE_DIR, SIDE_DEPTH_LOCK = args.side_w, args.side_top, args.side_bottom, Path(args.side_dir), args.side_depth_lock
    WIDTH_L2 = 0.0 if args.width_free else args.width_l2
    EYE_SOURCE, EYE_SCALE, EYE_LEVEL = args.eye_source, args.eye_scale, args.eye_level
    EYE_YAW, RELAX_POSE_PRIOR = args.eye_yaw, args.relax_pose_prior
    TOON_FALLBACK = args.toon_fallback
    PCA_K, PCA_L2, PCA_ONLY = args.pca_k, args.pca_l2, args.pca_only
    RIG_K, RIG_L2, LINE_W = args.rig_k, args.rig_l2, args.line_w
    if RIG_K > 0 and RIG_PATH.exists():
        RIG = load_rig(load_template(), RIG_K)
        print(f"rig level: {RIG['k']} VRoid Hub principal directions ({RIG['n_heads']} heads), L2 {RIG_L2}", flush=True)
    OUT, YAW_PRIOR, SHAPE_PRIOR_W, DEPTH_PRIOR_W, NORMAL_W = Path(args.out), args.yaw_prior, args.shape_prior_w, args.depth_prior_w, args.normal_w
    NORMALS_SUFFIX = "_normals_toon" if args.normals == "toon" else "_normals"
    NORMALS_MODE, FLAT_TAU = args.normals, args.flat_tau
    if args.normals_suffix:
        NORMALS_SUFFIX, NORMALS_MODE = args.normals_suffix, "suffix"
    if DEPTH_PRIOR_W > 0 and DEPTH_PRIOR_PATH.exists():
        DEPTH = TorchDepthPrior(DEPTH_PRIOR_PATH)
    tpl = load_template()
    if PCA_K > 0 and PCA_PATH.exists():
        PCA = load_pca(tpl, PCA_K)
    if args.measure_template:
        m = template_measurements(tpl["V"], tpl["lm_xyz"], tpl, tpl["lm"])
        names = ["iod_w", "h_w", "eyew_w", "eyeh_eyew", "tilt_deg", "jaw_w"]
        out = {n: round(float(v), 4) for n, v in zip(names, m)}
        (ROOT / "outputs" / "prior").mkdir(parents=True, exist_ok=True)
        (ROOT / "outputs" / "prior" / "template_measurements.json").write_text(json.dumps(out, indent=1))
        print("template:", out)
        sys.exit(0)
    PRIOR = load_prior() if SHAPE_PRIOR_W > 0 else None
    print("shape prior:", "on" if PRIOR is not None else "off", "| depth prior:", f"w {DEPTH_PRIOR_W}" if DEPTH is not None else "off", flush=True)
    stems = args.stems or sorted(p.stem for p in M1.glob("IMG_*.json") if re.fullmatch(r"IMG_\d+", p.stem))
    rows = []
    for s in stems:
        (res, V, xy, tgt), n_starts = fit_best(s, tpl)
        if res is None:
            print(f"{s}: skipped - insufficient features (landmarks {sorted(tgt[0])}, jaw points {len(tgt[1])})", flush=True)
            rows.append({"stem": s, "fit_valid": False, "landmark_error_mean_px": None, "jaw_chamfer_px": None,
                         "eye_rim_chamfer_px": None, "face_height_px": None,
                         "pose_deg": {"roll": None, "yaw": None, "pitch": None}, "shape": {}, "eye": {}, "iris": {}})
            continue
        res["fit_valid"] = True
        res["starts"] = n_starts
        save_outputs(s, tpl, res, V, xy, tgt)
        rows.append(res)
        p, e, ir, ev = res["pose_deg"], res["eye"], res["iris"], res["evidence"]
        print(f"{s}: lm err {res['landmark_error_mean_px']} px, jaw {res['jaw_chamfer_px']} px, eye {res['eye_rim_chamfer_px']} px, line {res['line_px']} px (cover {res['line_cover']}), "
              f"pose {p['roll']:+.0f}/{p['yaw']:+.0f}/{p['pitch']:+.0f} (starts {n_starts}, from {res['start_yaw_deg']:+.0f}, prior {ev['prior_yaw_deg']:+.0f} w {ev['prior_weight']:.2f}, "
              f"lm28 {','.join(sorted(ev.get('landmarks28', {}))) or 'none'}) "
              f"[contour {ev['jaw_kept_px']}/{ev['jaw_edge_px']} px{' dropped by ' + str(ev['jaw_dropped_px']) if ev['jaw_kept_px'] == 0 else ''}, chin {'occluded' if ev['chin_occluded'] else 'ok'}, prior {ev['pose_prior']}, "
              f"normals {'yaw %+.0f pitch %+.0f w %.2f, residual %s deg' % (ev['apparent_yaw_deg'], ev['apparent_pitch_deg'], ev['normal_weight'], res['normal_residual_deg']) if ev.get('normals') else 'none'}], shape " +
              " ".join(f"{k}={v:+.2f}" for k, v in res["shape"].items()) + (f", rig {res['rig_norm_sigma']}σ (K {res['rig_k']})" if res.get("rig_k") else "") +
              f", eye w={e['w']:+.2f} h={e['h']:+.2f} tilt={e['tilt_deg']:+.0f}, iris {ir['iris_fx']:.2f}x{ir['iris_fy']:.2f} rgb {ir['iris_rgb']}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    summary = OUT / "summary.json"
    if args.stems and summary.exists():
        old = {r["stem"]: r for r in json.loads(summary.read_text())}
        old.update({r["stem"]: r for r in rows})
        rows = [old[s] for s in sorted(old)]
    summary.write_text(json.dumps(rows, indent=2))
