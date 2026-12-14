"""Line-art evidence: the drawing's lines against the lines the fitted head would draw.

The drawing's dark strokes inside the face region (plus the region's own boundary) become a distance
transform, capped at CAP_FRAC of the face height; every active model edge (occluding contours and
boundary edges) projects into the picture and pays the squared distance to the nearest drawn line,
differentiably through the projection. The judge reports the mean line distance and the share of drawn
line pixels within reach of a model line.
Usage: python module2_vroid_fitter/line_art.py <stem> [--m3-dir outputs/m3]
Writes: outputs/figures/lines_<stem>.jpg
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as Fn
from PIL import Image, ImageDraw
from scipy import ndimage
sys.path[:0] = [str(Path(__file__).resolve().parents[1] / _d) for _d in ("module1_perception", "module2_vroid_fitter", "module3_vroid_rig", "module4_skin_bake", "evaluation") if str(Path(__file__).resolve().parents[1] / _d) not in sys.path]

ROOT = Path(__file__).resolve().parents[1]
M0, M1 = ROOT / "outputs" / "m0", ROOT / "outputs" / "m1"
FACE19 = (1, 2, 3, 4, 5, 6, 10, 11, 12, 13)
EYES19 = (4, 5)
STROKE_DEPTH = 0.15
STROKE_MAX_Y = 0.65
CAP_FRAC = 0.06
COVER_FRAC = 0.02


def drawn_lines(stem, face_h):
    """The drawing's line mask inside the face, its capped distance transform (float32 [H,W] px) and the dilated
    face region. Returns None when the parse is missing.
    """
    p19p = M1 / f"{stem}_parse19.png"
    if not p19p.exists():
        return None
    rgba = np.asarray(Image.open(M0 / f"{stem}.png").convert("RGBA"), np.float32) / 255.0
    rgb = rgba[..., :3] * rgba[..., 3:] + (1 - rgba[..., 3:])
    Y = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    p19 = np.asarray(Image.open(p19p))
    region = np.isin(p19, FACE19)
    region = ndimage.binary_fill_holes(ndimage.binary_opening(region, iterations=2))
    region_d = ndimage.binary_dilation(region, iterations=7)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    blackhat = cv2.morphologyEx((Y * 255).astype(np.uint8), cv2.MORPH_BLACKHAT, k).astype(np.float32) / 255.0
    strokes = (blackhat > STROKE_DEPTH) & (Y < STROKE_MAX_Y)
    eyes = np.isin(p19, EYES19)
    eye_inner = ndimage.binary_erosion(eyes, iterations=3)
    boundary = region & ~ndimage.binary_erosion(region, iterations=2)
    mask = (strokes & region_d & ~eye_inner) | boundary
    cap = CAP_FRAC * float(face_h)
    dt = np.minimum(ndimage.distance_transform_edt(~mask), cap).astype(np.float32)
    return {"mask": mask, "dt": dt, "region": region_d, "cap": cap, "face_h": float(face_h)}


def template_edges(tpl):
    """Edges of the skin part with their one or two faces (-1 for a boundary edge), as torch tensors; `rim` flags
    the socket-rim boundary edges (both vertices on a rim loop) when the template carries its rims.
    """
    F, part = np.asarray(tpl["F"]), np.asarray(tpl["part"])
    rim_v = set()
    for r in (tpl.get("rims") or {}).values():
        rim_v.update(int(i) for i in np.asarray(r).ravel())
    keep = part == 0
    Fk = F[keep]
    E = np.concatenate([Fk[:, [0, 1]], Fk[:, [1, 2]], Fk[:, [2, 0]]])
    fid = np.tile(np.arange(len(Fk)), 3)
    Es = np.sort(E, 1)
    uq, inv = np.unique(Es, axis=0, return_inverse=True)
    EF = -np.ones((len(uq), 2), np.int64)
    for e, f in zip(inv.ravel(), fid):
        EF[e, 0 if EF[e, 0] < 0 else 1] = f
    rim = np.array([a in rim_v and b in rim_v for a, b in uq], bool)
    return {"E": torch.tensor(uq, dtype=torch.long), "EF": torch.tensor(EF, dtype=torch.long), "F": torch.tensor(Fk, dtype=torch.long),
            "rim": torch.tensor(rim)}


def model_lines(xy, Vc, edges, skip_rims=True):
    """Projected midpoints of the active edges: boundary edges of a front-facing face and occluding contours (one
    face front-facing, the other back-facing), under the current pose (camera space Vc, image xy).
    """
    F, E, EF = edges["F"], edges["E"], edges["EF"]
    a, b, c = Vc[F[:, 0]], Vc[F[:, 1]], Vc[F[:, 2]]
    nz = (b - a)[:, 0] * (c - a)[:, 1] - (b - a)[:, 1] * (c - a)[:, 0]
    front = nz > 0
    f0, f1 = EF[:, 0], EF[:, 1].clamp(min=0)
    is_boundary = EF[:, 1] < 0
    active = torch.where(is_boundary, front[f0], front[f0] != front[f1])
    if skip_rims and "rim" in edges:
        active = active & ~edges["rim"].to(active.device)
    mid = 0.5 * (xy[E[:, 0]] + xy[E[:, 1]])
    return mid[active], active


def sample_dt(points, dt_t):
    """Bilinear lookup of the distance transform at image points (x, y), differentiable in the points."""
    H, W = dt_t.shape
    grid = torch.stack([points[:, 0] / W * 2 - 1, points[:, 1] / H * 2 - 1], 1)[None, None]
    return Fn.grid_sample(dt_t[None, None], grid, align_corners=False, padding_mode="border")[0, 0, 0]


def line_loss(points, dt_t):
    """Mean squared distance (px2) of the model lines to the nearest drawn line (capped by the transform)."""
    if len(points) == 0:
        return torch.tensor(0.0)
    d = sample_dt(points, dt_t)
    return (d ** 2).mean()


def judge(points_np, lines):
    """Return line_px (mean distance of the model lines to the drawn ones), line_cover (share of drawn line
    pixels within COVER_FRAC of the face height of a model line) and line_edges (the number of model line
    points inside the face region).
    """
    if lines is None or len(points_np) == 0:
        return {"line_px": None, "line_cover": None, "line_edges": int(len(points_np))}
    H, W = lines["dt"].shape
    xi = np.clip(np.round(points_np[:, 0]).astype(int), 0, W - 1)
    yi = np.clip(np.round(points_np[:, 1]).astype(int), 0, H - 1)
    inside = lines["region"][yi, xi]
    d = lines["dt"][yi, xi]
    model_mask = np.zeros((H, W), bool)
    model_mask[yi, xi] = True
    dt_model = ndimage.distance_transform_edt(~model_mask)
    cover = float((dt_model[lines["mask"]] <= COVER_FRAC * lines["face_h"]).mean()) if lines["mask"].any() else None
    return {"line_px": round(float(d[inside].mean()), 2) if inside.any() else None,
            "line_cover": round(cover, 3) if cover is not None else None, "line_edges": int(inside.sum())}


def figure(stem, lines, panels, out):
    """Save a sheet to `out`: drawing | drawn line mask | for each (label, points): the
    model's lines over the drawing.
    """
    rgba = Image.open(M0 / f"{stem}.png").convert("RGBA")
    base = Image.new("RGB", rgba.size, (255, 255, 255)); base.paste(rgba, (0, 0), rgba)
    W, H = base.size
    tiles = [("drawing", base)]
    m = Image.fromarray(np.where(lines["mask"], 40, 255).astype(np.uint8)).convert("RGB")
    reg = Image.new("RGB", base.size, (255, 255, 255))
    reg.paste(Image.new("RGB", base.size, (215, 235, 215)), (0, 0), Image.fromarray((lines["region"] * 255).astype(np.uint8)))
    m = Image.blend(reg, m, 0.7)
    tiles.append(("drawn lines (inside the face, + its outline)", m))
    for label, pts in panels:
        im = base.copy()
        d = ImageDraw.Draw(im)
        for x, y in pts:
            d.ellipse([x - 1.5, y - 1.5, x + 1.5, y + 1.5], fill=(230, 40, 40))
        tiles.append((label, im))
    S = 448
    sheet = Image.new("RGB", (len(tiles) * (S + 8) - 8, S + 28), "white")
    dd = ImageDraw.Draw(sheet)
    for i, (label, im) in enumerate(tiles):
        sheet.paste(im.resize((S, S), Image.LANCZOS), (i * (S + 8), 24))
        dd.text((i * (S + 8) + 4, 6), label, fill=(30, 30, 30))
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out, quality=92)


def main():
    sys.path[:0] = [str(Path(__file__).resolve().parents[1] / _d) for _d in ("module1_perception", "module2_vroid_fitter", "module3_vroid_rig", "module4_skin_bake", "evaluation") if str(Path(__file__).resolve().parents[1] / _d) not in sys.path]
    from m3_fit_face import load_template, project
    from m4_eyes import pose_tensors
    ap = argparse.ArgumentParser()
    ap.add_argument("stems", nargs="+")
    ap.add_argument("--m3-dir", default=str(ROOT / "outputs" / "m3"))
    a = ap.parse_args()
    tpl = load_template()
    edges = template_edges(tpl)
    for stem in a.stems:
        d = Path(a.m3_dir) / stem
        params = json.loads((d / "params.json").read_text())
        pose = pose_tensors(params)
        lines = drawn_lines(stem, params.get("face_height_px") or 300.0)
        panels, numbers = [], {}
        for label, path in (("template (fitted pose)", None), ("joint level", d / "canonical.npz"), ("vertex level", d / "refined.npz")):
            V = tpl["V"] if path is None else torch.tensor(np.load(path)["vertices"])
            xy, Vc = project(V, pose)
            pts, _ = model_lines(xy, Vc, edges)
            panels.append((label, pts.numpy()))
            numbers[label] = judge(pts.numpy(), lines)
        figure(stem, lines, panels, ROOT / "outputs" / "figures" / f"lines_{stem}.jpg")
        print(stem, {k: v for k, v in numbers.items()})


if __name__ == "__main__":
    main()
