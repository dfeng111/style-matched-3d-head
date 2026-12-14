"""Vertex level of the fit: per-vertex refinement of a fitted head following SOAP's recipe (SIGGRAPH 2025).

Starts from the rig / joint / eye-level fit (canonical.npz + params.json, pose frozen) and optimises smooth
per-vertex offsets on the skin (Large-Steps parameterisation) against the silhouette, the drawn eye outlines,
the line art and a drawn side view, under the VRoid depth prior and regularisers. --marks: the hand-annotated
lid lines as eye targets, plus a marks term.
Writes: <m3>/<stem>/refined.{npz,glb}, refine.{jpg,json}; several stems -> <m3>/vertex_summary.json
Usage: python module2_vroid_fitter/vroidfit_m3_vertex.py <stem> [<stem> ...] | --all [--marks marks|marks_nc]
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import nvdiffrast.torch as dr
import torch
import torch.nn.functional as Fn
import trimesh
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / _d) for _d in ("module1_perception", "module2_vroid_fitter", "module3_vroid_rig", "module4_skin_bake", "evaluation") if str(Path(__file__).resolve().parents[1] / _d) not in sys.path]
import vroidfit_common as vc  # noqa: E402
from m3_eyes import boundary_points, eye_blobs, eye_boxes, opening_mask, paint  # noqa: E402
from render_mesh import VIEWS, loop_subdivide, normalise, render, subdivide_parts  # noqa: E402
from vroid_prior import OUT_NPZ as DEPTH_PRIOR_PATH, TorchDepthPrior  # noqa: E402
import line_art  # noqa: E402
import m3_fit_face as mf  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
M1, M3 = ROOT / "outputs" / "m1", ROOT / "outputs" / "m3"
TPL = ROOT / "outputs" / "template" / "head.npz"
C_HAIR = 1
dev = "cuda"
ANCHORS = ("nose", "chin", "forehead")
DEPTH_S0 = 2.0
EYE_GATE_IOU = 0.05
EYE_GATE_COVER = 0.6
MARKS = None
CRANIUM = False
EYE_REG_FLOOR = 0.0

def rotation(roll, yaw, pitch):
    """Rotation matrix Rz(roll) @ Ry(yaw) @ Rx(pitch), angles in radians; same convention as m3_fit_face.rotation
    (fitter yaw/pitch, canonical roll).
    """
    cr, sr, cy, sy, cp, sp = math.cos(roll), math.sin(roll), math.cos(yaw), math.sin(yaw), math.cos(pitch), math.sin(pitch)
    Rz = np.array([[cr, -sr, 0], [sr, cr, 0], [0, 0, 1.0]])
    Ry = np.array([[cy, 0, sy], [0, 1.0, 0], [-sy, 0, cy]])
    Rx = np.array([[1.0, 0, 0], [0, cp, -sp], [0, sp, cp]])
    return Rz @ Ry @ Rx


def vertex_normals(V, F):
    fn = torch.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]], dim=1)
    n = torch.zeros_like(V)
    for k in range(3):
        n = n.index_add(0, F[:, k], fn)
    return Fn.normalize(n, dim=1)


def uniform_laplacian(n_v, F):
    """Dense uniform graph Laplacian (L = D - A) of a mesh with n_v vertices."""
    A = torch.zeros(n_v, n_v)
    for a, b in ((0, 1), (1, 2), (2, 0)):
        A[F[:, a], F[:, b]] = 1.0
        A[F[:, b], F[:, a]] = 1.0
    return torch.diag(A.sum(1)) - A


def tri_angles(P, Fs):
    """Return the cosines of the three interior angles of every triangle [T,3] and the angle sum at
    every vertex [N] (2 pi minus it is the discrete Gaussian curvature); compared with the
    template's they regularise the vertex level.
    """
    cos, ang_sum = [], torch.zeros(len(P), device=P.device)
    for k in range(3):
        i, j, o = Fs[:, k], Fs[:, (k + 1) % 3], Fs[:, (k + 2) % 3]
        a, b = Fn.normalize(P[j] - P[i], dim=1), Fn.normalize(P[o] - P[i], dim=1)
        c = (a * b).sum(1).clamp(-1 + 1e-6, 1 - 1e-6)
        cos.append(c)
        ang_sum = ang_sum.index_add(0, i, torch.acos(c))
    return torch.stack(cos, 1), ang_sum


def cot_laplacian(V, F):
    """Dense clamped cotangent Laplacian: w_ij = (cot a + cot b) / 2 over the two triangles at edge ij, negative
    (obtuse) weights clamped to 0 so L is symmetric positive semi-definite, and the weights normalised to a
    mean of 1 so lambda has the same scale as with the uniform Laplacian.
    """
    V = V.double()
    n = len(V)
    W = torch.zeros(n, n, dtype=torch.float64, device=V.device)
    for k in range(3):
        i, j, o = F[:, k], F[:, (k + 1) % 3], F[:, (k + 2) % 3]
        a, b = V[i] - V[o], V[j] - V[o]
        cot = (a * b).sum(1) / torch.cross(a, b, dim=1).norm(dim=1).clamp_min(1e-12)
        W.index_put_((i, j), 0.5 * cot, accumulate=True)
        W.index_put_((j, i), 0.5 * cot, accumulate=True)
    W = W.clamp_min(0)
    W = W / W[W > 0].mean()
    return (torch.diag(W.sum(1)) - W).float()


def mirror_pairs(V, skin_idx):
    """For each skin vertex, the skin vertex nearest to its mirror image (x -> -x)."""
    P = V[skin_idx]
    M = P * torch.tensor([-1.0, 1.0, 1.0], device=P.device)
    d = torch.cdist(M, P)
    return d.argmin(1)


def subdivision_operator(n_v, F_np, part_np):
    """One Loop step as a linear map: V_fine = S @ V (S from loop_subdivide on the identity; the
    parts are disjoint meshes, so one call on the whole head equals per-part subdivision).
    Returns (S, F_fine, part_fine).
    """
    S, F2 = loop_subdivide(np.eye(n_v), F_np)
    return S.astype(np.float32), F2, np.tile(part_np, 4)


def load_case(stem):
    d = np.load(M3 / stem / "canonical.npz", allow_pickle=True)
    p = json.loads((M3 / stem / "params.json").read_text())
    t = np.load(TPL, allow_pickle=True)
    V = torch.tensor(d["vertices"], dtype=torch.float32, device=dev)
    F = torch.tensor(d["faces"], dtype=torch.long, device=dev)
    part = torch.tensor(d["part"], device=dev)
    skin_v = torch.zeros(len(V), dtype=torch.bool, device=dev)
    skin_v[torch.unique(F[part == 0])] = True
    rims = {-1: t["eye_rim_xneg"], 1: t["eye_rim_xpos"]}
    pose = p["pose_deg"]
    R = torch.tensor(rotation(math.radians(-pose["roll"]), math.radians(pose["yaw"]), math.radians(pose["pitch"])), dtype=torch.float32, device=dev)
    cam = {"R": R, "scale": float(p["scale_px_per_unit"]), "tx": float(p["translation_px"][0]), "ty": float(p["translation_px"][1])}
    landmarks = {}
    if "landmark_names" in d.files:
        landmarks = {str(n): np.asarray(x, np.float32) for n, x in zip(d["landmark_names"], d["landmark_xyz"])}
    return V, F, part, skin_v, rims, cam, p, landmarks


NORMAL_SOURCE = "auto"


def load_targets(stem, size):
    """Load a stem's targets at `size`: the face region (the neck removed), the hair, eye, clothes and neck
    masks, the eye row, and the predicted normal map with the most relief (Marigold or MoGe-2, or the toon
    estimator's map) with its weight.
    """
    face = np.asarray(Image.open(M1 / f"{stem}_face_mask.png").convert("L").resize((size, size), Image.NEAREST)) > 127
    parts = np.asarray(Image.open(M1 / f"{stem}_parts.png").resize((size, size), Image.NEAREST))
    hair = parts == C_HAIR
    eyes_px = parts == 2
    clothes = parts == 6
    neck = np.zeros_like(face)
    p19 = M1 / f"{stem}_parse19.png"
    if p19.exists():
        lab = np.asarray(Image.open(p19).resize((size, size), Image.NEAREST))
        neck = np.isin(lab, [14, 15, 16])
        face = face & ~neck
    f = json.loads((M1 / f"{stem}.json").read_text())
    s = size / f["size"][0]
    eyes = f["eyes"]
    eye_y = np.mean([e["center"][1] for e in eyes]) * s if eyes else size * 0.45
    maps = []
    sources = [("marigold", M1 / f"{stem}_normals.npy"), ("moge", ROOT / "outputs" / "exp_normals" / f"{stem}_moge.npy")]
    if NORMAL_SOURCE == "toon":
        sources = [("toon", M1 / f"{stem}_normals_toon.npy")]
    for name, path in sources:
        if path.exists():
            n = np.load(path).astype(np.float32)
            n = np.stack([np.asarray(Image.fromarray(n[..., k]).resize((size, size), Image.BILINEAR)) for k in range(3)], -1)
            n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-6)
            fm = face & (np.abs(n).sum(-1) > 0)
            spread = float(np.linalg.norm(n[fm] - n[fm].mean(0), axis=1).mean()) if fm.any() else 0.0
            maps.append((spread, name, n))
    maps.sort(key=lambda m: -m[0])
    spread, nname, nmap = maps[0] if maps else (0.0, "none", np.zeros((size, size, 3), np.float32))
    w_n = float(np.clip((spread - 0.06) / 0.2, 0, 1))
    if nname == "toon":
        w_n = 1.0
    return {"face": torch.tensor(face, device=dev), "hair": torch.tensor(hair, device=dev), "eyes": torch.tensor(eyes_px, device=dev),
            "clothes": torch.tensor(clothes, device=dev), "neck": torch.tensor(neck, device=dev), "eye_y": eye_y,
            "normals": torch.tensor(nmap, device=dev), "normal_source": nname, "normal_spread": spread, "w_n": w_n}


class Renderer:
    def __init__(self, size, cam, full_size):
        self.ctx = dr.RasterizeCudaContext()
        self.size, self.cam, self.k = size, cam, size / full_size

    def clip(self, Vc):
        """Camera-space vertices -> clip space of the fitter's orthographic camera (x right, y down in pixels)."""
        s = self.cam["scale"] * self.k
        x = (Vc[:, 0] * s + self.cam["tx"] * self.k) / self.size * 2 - 1
        y = (-Vc[:, 1] * s + self.cam["ty"] * self.k) / self.size * 2 - 1
        z = -Vc[:, 2] / (Vc[:, 2].abs().max().detach() + 1.0)
        return torch.stack([x, y, z, torch.ones_like(x)], 1)[None]

    def __call__(self, V, F, attr):
        Vc = V @ self.cam["R"].T
        pos = self.clip(Vc)
        tri = F.int()
        rast, _ = dr.rasterize(self.ctx, pos, tri, resolution=[self.size, self.size])
        img, _ = dr.interpolate(attr[None], rast, tri)
        cov = torch.clamp(rast[..., 3:4], 0, 1)
        cov = dr.antialias(cov, rast, pos, tri)
        return img[0], cov[0, ..., 0], rast[0, ..., 3] > 0


def eye_targets(stem, size, full, sock_centers=None):
    """The drawn eye outlines as vertex-level targets: per side (-1 = xneg, 1 = xpos) the boundary of the
    sclera + iris opening in pixels at `size`, or with --marks the hand-annotated lid lines.
    `sock_centers` ({-1: xy, 1: xy} at `size`) assigns the detected eyes to the sockets; an eye under hair
    (> 35 % of its box) is left out.
    """
    if MARKS:
        mk = vc.load_marks(stem, nc=(MARKS == "marks_nc"), frame="crop")
        k = size / full
        out = {}
        for side in (-1, 1):
            poly = mk["opening"][side] * k
            out[side] = {"pts": torch.tensor(vc.densify(poly, step=1.0, closed=True), dtype=torch.float32, device=dev),
                         "mask": vc.poly_mask(poly, (size, size))}
        return out
    f = json.loads((M1 / f"{stem}.json").read_text())
    eyes = sorted(f["eyes"], key=lambda e: e["center"][0])
    if len(eyes) == 0 or (len(eyes) == 1 and not sock_centers):
        return {}
    labels = np.asarray(Image.open(M1 / f"{stem}_parts.png"))
    rgba = Image.open(M1 / f"{stem}_rgba.png").convert("RGBA")
    img = Image.new("RGB", rgba.size, (255, 255, 255))
    img.paste(rgba, (0, 0), rgba)
    rgb = np.asarray(img)
    face_h = max(1.0, f["chin"][1] - f["forehead"][1]) if f.get("chin") and f.get("forehead") else 200.0
    hair = labels == C_HAIR
    out = {}
    k = size / full
    blobs = eye_blobs(labels, eyes, face_h)
    if len(eyes) == 1:
        ec = np.asarray(eyes[0]["center"], dtype=np.float32) * k
        best_side = min((-1, 1), key=lambda s: float(np.linalg.norm(sock_centers[s] - ec)))
        pairs = [(best_side, eyes[0], blobs[0])]
    elif sock_centers is not None:
        ec0 = np.asarray(eyes[0]["center"], dtype=np.float32) * k
        ec1 = np.asarray(eyes[1]["center"], dtype=np.float32) * k
        c00 = float(np.linalg.norm(sock_centers[-1] - ec0) + np.linalg.norm(sock_centers[1] - ec1))
        c01 = float(np.linalg.norm(sock_centers[-1] - ec1) + np.linalg.norm(sock_centers[1] - ec0))
        pairs = [(-1, eyes[0], blobs[0]), (1, eyes[1], blobs[1])] if c00 <= c01 else [(-1, eyes[1], blobs[1]), (1, eyes[0], blobs[0])]
    else:
        pairs = list(zip((-1, 1), eyes, blobs))
    for side, e, b in pairs:
        if b is None or not b["ok"]:
            continue
        x0, y0, x1, y1 = [int(v) for v in e["box"]]
        if y1 > y0 and x1 > x0 and hair[y0:y1, x0:x1].mean() > 0.35:
            continue
        op = opening_mask(rgb, b["mask"])
        if op.sum() < 30:
            continue
        op_s = np.asarray(Image.fromarray(op.astype(np.uint8) * 255).resize((size, size), Image.NEAREST)) > 127
        out[side] = {"pts": torch.tensor(boundary_points(op) * k, dtype=torch.float32, device=dev), "mask": op_s}
    return out


def hole_iou(rim_px, mask, size):
    """Return (IoU, coverage) between the filled projected socket rim (convex hull, at `size`) and a drawn
    opening mask; coverage = the share of the drawn opening that lies within the socket's neighbourhood (the
    hole dilated by 60 % of its own size).
    """
    from scipy.spatial import ConvexHull
    pts = rim_px.detach().cpu().numpy()
    if len(pts) < 3 or mask.sum() == 0:
        return 0.0, 0.0
    hull = pts[ConvexHull(pts).vertices]
    pm = Image.new("L", (size, size), 0)
    ImageDraw.Draw(pm).polygon([tuple(p) for p in hull], fill=255)
    hole = np.asarray(pm) > 0
    iou = float((hole & mask).sum() / max(1, (hole | mask).sum()))
    r = int(max(2, 0.6 * max(pts[:, 0].ptp(), pts[:, 1].ptp())))
    near = ndimage.binary_dilation(hole, iterations=r)
    return iou, float((near & mask).sum() / mask.sum())


def refine(stem, iters=300, lam=30.0, size=512, lr=2e-3, max_disp=0.05, w_depth=0.02, w_anchor=50.0,
           laplacian="cot", subdiv=True, verbose=True, lam_sil=4.0, lam_nrm=0.0, lam_eye=1.0, lam_conf=50.0, lam_curv=50.0, lam_line=1.0,
           lam_side=1.0, lam_marks=1.0):
    V0, F, part, skin_v, rims, cam, params, landmarks = load_case(stem)
    T = load_targets(stem, size)
    full = json.loads((M1 / f"{stem}.json").read_text())["size"][0]
    rend = Renderer(size, cam, full)
    k_px = size / full
    face_h_px = float(params.get("face_height_px") or 300.0) * k_px

    def proj_px(Vs):
        """Pixels at `size` of vertices Vs under the fitter's camera (the renderer's mapping, before clip)."""
        Vc = Vs @ cam["R"].T
        s = cam["scale"] * k_px
        return torch.stack([Vc[:, 0] * s + cam["tx"] * k_px, -Vc[:, 1] * s + cam["ty"] * k_px], 1)

    sock_centers = {s: proj_px(V0[torch.tensor(np.asarray(rims[s]), dtype=torch.long, device=dev)]).mean(0).detach().cpu().numpy()
                    for s in (-1, 1)}
    eye_raw = eye_targets(stem, size, full, sock_centers=sock_centers) if lam_eye > 0 else {}
    rim_t = {s: torch.tensor(np.asarray(rims[s]), dtype=torch.long, device=dev) for s in eye_raw}
    eye_gate = {}
    for s in eye_raw:
        iou, cov = hole_iou(proj_px(V0[rim_t[s]]), eye_raw[s]["mask"], size)
        eye_gate[s] = {"iou": round(iou, 3), "coverage": round(cov, 3)}
    eye_t = {s: eye_raw[s]["pts"] for s in eye_raw if eye_gate[s]["coverage"] >= EYE_GATE_COVER and eye_gate[s]["iou"] >= EYE_GATE_IOU}
    eye_unit = 0.05 * face_h_px

    def eye_term(V):
        """Symmetric chamfer between each socket rim's projection and the drawn opening's outline, in units of 5
        % of the face height (each distance capped at 3 units, so a stray target cannot pull without limit),
        averaged over the sides that have a target.
        """
        if not eye_t:
            return torch.tensor(0.0, device=dev)
        tot = 0.0
        for s, tgt in eye_t.items():
            d = torch.cdist(proj_px(V[rim_t[s]]), tgt)
            tot = tot + 0.5 * (d.min(1).values.clamp(max=3 * eye_unit).mean() + d.min(0).values.clamp(max=3 * eye_unit).mean())
        return tot / len(eye_t) / eye_unit

    mark_vlm, mark_ol, seam_t, mouth_c_t = {}, {}, None, None
    if MARKS and lam_marks > 0:
        tz = np.load(TPL, allow_pickle=True)
        Vt = tz["vertices"]
        lmn = [str(n) for n in tz["landmark_names"]]
        seam = vc.mouth_seam(Vt, tz["faces"], tz["face_part"], tz["landmark_xyz"][lmn.index("mouth")])
        feats = vc.template_features(Vt, {s: np.asarray(r) for s, r in rims.items()}, seam)
        mk = vc.load_marks(stem, nc=(MARKS == "marks_nc"), frame="crop")
        P = {n: torch.tensor(p * k_px, dtype=torch.float32, device=dev) for n, p in mk["points"].items()}
        chin_i = int(np.argmin(np.where((np.abs(Vt[:, 0]) < 0.012) & (Vt[:, 2] > 0.1), Vt[:, 1], np.inf)))
        feats["chin_bottom_center"] = chin_i
        for n in ("eye_outer_L", "eye_inner_L", "eye_outer_R", "eye_inner_R", "nose_tip_center", "nose_base_center",
                  "mouth_corner_L", "mouth_corner_R", "chin_bottom_center"):
            mark_vlm[n] = (feats[n], P[n], 0.5 if n == "nose_base_center" else 1.0)
        seam_t = torch.tensor(seam, dtype=torch.long, device=dev)
        mouth_c_t = P["lower_lip_center"]
        mark_ol = {n: P[n] for n in vc.OUTLINE if n != "chin_bottom_center"}
        rim_all_c = torch.cat([torch.tensor(np.asarray(rims[s_]), dtype=torch.long, device=dev) for s_ in rims])
        eye_y_c = float(V0[rim_all_c, 1].mean())
        chin_y_c = float(V0[chin_i, 1])
        ol_edges = torch.linspace(chin_y_c, eye_y_c + 0.12, 33, device=dev)

    def outline_polys(Vx):
        P2 = proj_px(Vx)
        cand = skin_v & (Vx[:, 2] > -0.15) & (Vx[:, 1] >= ol_edges[0]) & (Vx[:, 1] < ol_edges[-1])
        idx = torch.nonzero(cand)[:, 0]
        band = torch.bucketize(Vx[idx, 1].detach(), ol_edges)
        px = P2[idx, 0].detach()
        left, right = [], []
        for b in range(1, len(ol_edges)):
            m = band == b
            if m.any():
                ids = idx[m]
                left.append(ids[torch.argmin(px[m])])
                right.append(ids[torch.argmax(px[m])])
        return {-1: P2[torch.stack(left)], 1: P2[torch.stack(right)]}

    def pt_poly(p, Pl):
        a, b = Pl[:-1], Pl[1:]
        ab = b - a
        t = (((p - a) * ab).sum(1) / (ab * ab).sum(1).clamp_min(1e-9)).clamp(0, 1)
        return (a + t[:, None] * ab - p).norm(dim=1).min()

    def marks_term(Vx, report=False):
        if not mark_vlm:
            return (torch.tensor(0.0, device=dev), {}) if report else torch.tensor(0.0, device=dev)
        P2 = proj_px(Vx)
        terms, errs = [], {}
        for n, (vi, t, w) in mark_vlm.items():
            d = (P2[vi] - t).norm()
            terms.append(w * d ** 2)
            errs[n] = float(d) / k_px
        d = (P2[list(vc.TPL_MOUTH_MID)].mean(0) - mouth_c_t).norm()
        terms.append(d ** 2)
        errs["lower_lip_center"] = float(d) / k_px
        polys = outline_polys(Vx)
        for n, t in mark_ol.items():
            d = pt_poly(t, polys[-1 if n.endswith("_L") else 1])
            terms.append(d ** 2)
            errs[n] = float(d) / k_px
        L = torch.stack(terms).mean() / eye_unit ** 2
        return (L, errs) if report else L
    skin_idx = torch.nonzero(skin_v)[:, 0]
    n_s = len(skin_idx)
    remap = -torch.ones(len(V0), dtype=torch.long, device=dev)
    remap[skin_idx] = torch.arange(n_s, device=dev)
    Fs = remap[F[part == 0]]
    cos0, def0 = tri_angles(V0[skin_idx], Fs)
    side_t = None
    if lam_side > 0:
        mf.SIDE_W = max(mf.SIDE_W, 1.0)
        mvp = mf.SIDE_DIR / stem / "mv.json"
        if mvp.exists():
            mv = json.loads(mvp.read_text())
            if "front" in mv:
                side_t = mf.side_targets(stem, mv["front"]["eye_y"], mv["front"]["chin_y"])
    if side_t is not None:
        w_depth = min(w_depth, 0.005)
        side_rows = side_t["rows"].to(dev)
        side_views = [(v["depth"].to(dev), v["valid"].to(dev)) for v in side_t["views"].values()]
        Es = torch.tensor(np.unique(np.sort(np.concatenate([F[part == 0][:, [0, 1]].cpu().numpy(), F[part == 0][:, [1, 2]].cpu().numpy(),
                                                            F[part == 0][:, [2, 0]].cpu().numpy()]), 1), axis=0), dtype=torch.long, device=dev)
        rim_all = torch.cat([torch.tensor(np.asarray(rims[sd]), dtype=torch.long, device=dev) for sd in rims])
        s_full = float(cam["scale"])
        eye_row = float(side_t["eye_row"])

    def side_term(Vx):
        if side_t is None:
            return torch.tensor(0.0, device=dev)
        ty = eye_row + Vx[rim_all, 1].mean().detach() * s_full
        y = -Vx[:, 1] * s_full + ty
        z = Vx[:, 2] * s_full
        ya, yb, za, zb = y[Es[:, 0]], y[Es[:, 1]], z[Es[:, 0]], z[Es[:, 1]]
        r = side_rows[:, None]
        cross = ((ya - r) * (yb - r) <= 0) & ((ya - yb).abs() > 1e-6)
        t = ((r - ya) / (yb - ya + 1e-9)).clamp(0, 1)
        zc = torch.where(cross, za + t * (zb - za), torch.full_like(t, -1e9))
        prof, _ = zc.max(1)
        ok = cross.any(1)
        L, n = 0.0, 0
        for d_t, valid in side_views:
            v = ok & valid
            if int(v.sum()) < 8:
                continue
            pm, dm = prof[v] - prof[v].mean(), d_t[v] - d_t[v].mean()
            L = L + ((pm - dm) ** 2).mean()
            n += 1
        return (L / n if n else torch.tensor(0.0, device=dev)) / (0.05 * face_h_full) ** 2
    w_reg = torch.ones(n_s, device=dev)
    for sd, ridx in rims.items():
        ri = torch.tensor(np.asarray(ridx), dtype=torch.long, device=dev)
        c_s = V0[ri].mean(0)
        r_s = (V0[ri] - c_s).norm(dim=1).mean()
        d_s = (V0[skin_idx] - c_s).norm(dim=1)
        w_reg = w_reg * torch.clamp((d_s - 1.6 * r_s) / (0.8 * r_s), 0, 1)
    if EYE_REG_FLOOR > 0:
        free = torch.zeros(len(V0), dtype=torch.bool, device=dev)
        for ridx in rims.values():
            free[torch.tensor(np.asarray(ridx), dtype=torch.long, device=dev)] = True
        Fg = F[part == 0]
        ring = (free[Fg].any(1))
        free[torch.unique(Fg[ring])] = True
        w_reg = EYE_REG_FLOOR + (1 - EYE_REG_FLOOR) * w_reg
        w_reg[free[skin_idx]] = 0.0
    w_tri = w_reg[Fs].mean(1)
    face_h_full = float(params.get("face_height_px") or 300.0)
    lines = line_art.drawn_lines(stem, face_h_full) if lam_line > 0 else None
    if lines is not None:
        e_np = line_art.template_edges({"F": F.cpu().numpy(), "part": part.cpu().numpy(), "rims": {k: np.asarray(v) for k, v in rims.items()}})
        edges = {k: v.to(dev) for k, v in e_np.items()}
        dt_t = torch.tensor(lines["dt"], device=dev)

    def line_pts(Vx):
        return line_art.model_lines(proj_px(Vx) / k_px, Vx @ cam["R"].T, edges)[0]

    def line_term(Vx):
        if lines is None:
            return torch.tensor(0.0, device=dev)
        pts = line_pts(Vx)
        if len(pts) == 0:
            return torch.tensor(0.0, device=dev)
        return line_art.line_loss(pts, dt_t) / (0.05 * face_h_full) ** 2
    L = cot_laplacian(V0[skin_idx], Fs) if laplacian == "cot" else uniform_laplacian(n_s, Fs.cpu()).to(dev)
    M = torch.linalg.inv(torch.eye(n_s, device=dev) + lam * L)
    other = torch.nonzero(~skin_v)[:, 0]
    near = torch.cdist(V0[other], V0[skin_idx]).argmin(1)
    mirror = mirror_pairs(V0, skin_idx)
    flip = torch.tensor([-1.0, 1.0, 1.0], device=dev)
    cap_face = np.zeros(len(F), bool)
    if MARKS:
        capr = np.unique(np.load(vc.OUT / "template_full.npz", allow_pickle=True)["cap_l2g"])
        cap_face = np.isin(F.cpu().numpy(), capr).all(1)
    if subdiv:
        S_np, F_fine_np, _ = subdivision_operator(len(V0), F.cpu().numpy(), part.cpu().numpy())
        S = torch.tensor(S_np, device=dev)
        F_r = torch.tensor(F_fine_np[~np.tile(cap_face, 4)], dtype=torch.long, device=dev)
        lift = lambda X: S @ X                                        # noqa: E731
    else:
        F_r = F[torch.tensor(~cap_face, device=dev)]
        lift = lambda X: X                                            # noqa: E731
    depth = TorchDepthPrior(DEPTH_PRIOR_PATH, device=dev) if w_depth > 0 and DEPTH_PRIOR_PATH.exists() else None
    anchor_idx = []
    for name in ANCHORS:
        if name in landmarks:
            p = torch.tensor(landmarks[name], device=dev)
            anchor_idx.append(int(((V0[skin_idx] - p) ** 2).sum(1).argmin()))
    anchor_idx = torch.tensor(anchor_idx, dtype=torch.long, device=dev)

    face = T["face"]
    ys = torch.arange(size, device=dev)[:, None].expand(size, size)

    def dil(m, k):
        return Fn.max_pool2d(m[None, None].float(), k, 1, k // 2)[0, 0] > 0

    edge = face & ~(Fn.max_pool2d((~face)[None, None].float(), 3, 1, 1)[0, 0] == 0)
    ok = edge & ~dil(T["hair"], 19) & ~dil(T["clothes"], 19) & ~dil(T["neck"], 9) & (ys > T["eye_y"] - 0.05 * size)
    jp = M3 / stem / "jaw_targets.npy"
    if jp.exists():
        jt = np.load(jp) * k_px
        jaw_keep = torch.zeros_like(face)
        xs_i, ys_i = np.clip(np.round(jt[:, 0]).astype(int), 0, size - 1), np.clip(np.round(jt[:, 1]).astype(int), 0, size - 1)
        jaw_keep[ys_i, xs_i] = True
        ok |= edge & dil(jaw_keep, 9) & (ys > T["eye_y"] - 0.05 * size)
    if "chin" in landmarks:
        pc = cam["R"] @ torch.tensor(landmarks["chin"], device=dev)
        chin_px = float(-pc[1] * cam["scale"] + cam["ty"]) * size / full
        ok &= ys < chin_px + 0.04 * size
    cran_region = None
    if MARKS and CRANIUM:
        mkc = vc.load_marks(stem, frame="crop")
        y_cut = min(mkc["points"]["face_temple_L"][1], mkc["points"]["face_temple_R"][1]) * k_px
        hm = torch.tensor(np.asarray(Image.open(M1 / f"{stem}_head_mask.png").convert("L").resize((size, size), Image.NEAREST)) > 127, device=dev)
        hb = hm & ~(Fn.max_pool2d((~hm)[None, None].float(), 3, 1, 1)[0, 0] == 0)
        ok |= hb & (ys < y_cut)
        cran_region = hm & (ys < y_cut)
    ok[:4], ok[-4:], ok[:, :4], ok[:, -4:] = False, False, False, False
    dist = ndimage.distance_transform_edt(~ok.cpu().numpy())
    w_sil = torch.tensor(np.exp(-(dist / 12.0) ** 2), dtype=torch.float32, device=dev)
    target_cov = face.float() if cran_region is None else (face | cran_region).float()
    nmask = face & ~dil(T["hair"], 35) & ~dil(T["eyes"], 13) & (ys > T["eye_y"])
    w_nrm = nmask[None, None].float()
    for _ in range(2):
        w_nrm = Fn.avg_pool2d(w_nrm, 31, 1, 15, count_include_pad=False)
    w_nrm = w_nrm[0, 0] * nmask.float()
    if "chin" in landmarks:
        chin_y = float(landmarks["chin"][1])
    else:
        chin_y = -0.5 - params["shape"]["jaw"] * 0.379
    face_flag = (skin_v & (V0[:, 1] > chin_y - 0.01)).float()

    def assemble(u):
        delta_s = M @ u
        delta = torch.zeros_like(V0)
        delta[skin_idx] = delta_s
        delta[other] = delta_s[near]
        return V0 + delta, delta_s, delta

    def render_head(V):
        Vr = lift(V)
        N = vertex_normals(Vr, F_r)
        attr = torch.cat([N @ cam["R"].T, lift(face_flag[:, None])], 1)
        img, cov, hit = rend(Vr, F_r, attr)
        return img[..., :3], img[..., 3], cov, hit

    u = torch.zeros(n_s, 3, device=dev, requires_grad=True)
    opt = torch.optim.Adam([u], lr=lr)
    hist = []
    for it in range(iters):
        if it == iters // 2:
            for g in opt.param_groups:
                g["lr"] *= 0.3
        V, delta_s, _ = assemble(u)
        n_img, skin_img, cov, hit = render_head(V)
        cov_skin = cov * (skin_img > 0.5).float()
        L_sil = ((cov_skin - target_cov).abs() * w_sil).sum() / w_sil.sum().clamp_min(1)
        m = (hit & (skin_img > 0.5)).float() * w_nrm
        nr = Fn.normalize(n_img, dim=-1)
        L_nrm = ((1 - (nr * T["normals"]).sum(-1)) * m).sum() / m.sum().clamp_min(1)
        L_mag = (delta_s ** 2).sum(1).mean()
        L_sym = ((delta_s - delta_s[mirror] * flip) ** 2).sum(1).mean()
        d_now = delta_s.norm(dim=1)
        L_far = (torch.relu(d_now - max_disp) ** 2).mean()
        L_anc = (delta_s[anchor_idx, :2] ** 2).sum(1).mean() if len(anchor_idx) else torch.tensor(0.0, device=dev)
        if depth is not None:
            s_depth, _, _ = depth.score(V)
            L_dep = torch.sqrt(1 + torch.relu(s_depth - DEPTH_S0)) - 1
        else:
            s_depth, L_dep = torch.tensor(0.0), torch.tensor(0.0, device=dev)
        L_eye = eye_term(V)
        cosA, defA = tri_angles(V[skin_idx], Fs)
        L_conf = (((cosA - cos0) ** 2).mean(1) * w_tri).sum() / w_tri.sum().clamp_min(1)
        L_curv = (((defA - def0) ** 2) * w_reg).sum() / w_reg.sum().clamp_min(1)
        L_line = line_term(V)
        L_side = side_term(V)
        L_marks = marks_term(V)
        loss = (lam_sil * L_sil + lam_nrm * T["w_n"] * L_nrm + 20.0 * L_mag + 20.0 * L_sym + 2000.0 * L_far
                + w_depth * L_dep + w_anchor * L_anc + lam_eye * L_eye + lam_conf * L_conf + lam_curv * L_curv + lam_line * L_line + lam_side * L_side
                + lam_marks * L_marks)
        opt.zero_grad()
        loss.backward()
        opt.step()
        d_now = d_now.detach()
        if it % 50 == 0 or it == iters - 1:
            hist.append({"it": it, "sil": round(float(L_sil), 4), "nrm": round(float(L_nrm), 4), "mag": round(float(L_mag), 5),
                         "sym": round(float(L_sym), 5), "depth_score": round(float(s_depth), 2), "anchor": round(float(L_anc), 6)})
            if verbose:
                print(f"  it {it:3d}  sil {float(L_sil):.4f}  nrm {float(L_nrm):.4f}  eye {float(L_eye):.4f}  depth {float(s_depth):7.2f}  "
                      f"|d| mean {float(d_now.mean()):.4f} max {float(d_now.max()):.4f}", flush=True)

    with torch.no_grad():
        V, delta_s, delta = assemble(u)
        ok_np = ok.cpu().numpy()

        def evaluate(Vx):
            """Return the contour error (mean distance in full-resolution px from the observable face-contour
            pixels to the rendered skin boundary), the normal residual (mean angle in deg to the predicted
            normals in the mask), the rendered skin mask and the depth score of the coarse head.
            """
            n_img, skin_img, cov, hit = render_head(Vx)
            skin_b = skin_img > 0.5
            cov_np = (hit & skin_b).cpu().numpy()
            if ok_np.any() and cov_np.any():
                rim = cov_np & ~ndimage.binary_erosion(cov_np)
                dist_to_rim = ndimage.distance_transform_edt(~rim)
                contour_err = float(dist_to_rim[ok_np].mean() * full / size)
            else:
                contour_err = None
            m = (hit & skin_b).float() * w_nrm
            nr = Fn.normalize(n_img, dim=-1)
            cosm = float((((nr * T["normals"]).sum(-1)) * m).sum() / m.sum().clamp_min(1))
            s_d = float(depth.score(Vx)[0]) if depth is not None else None
            return contour_err, math.degrees(math.acos(max(-1.0, min(1.0, cosm)))), (hit & skin_b), s_d
        c0, ang0, cov0, s0 = evaluate(V0)
        c1, ang1, cov1, s1 = evaluate(V)
    out = M3 / stem
    np.savez(out / "refined.npz", vertices=V.cpu().numpy().astype(np.float32), faces=F.cpu().numpy(), part=part.cpu().numpy(),
             offsets=delta.cpu().numpy().astype(np.float32))
    with torch.no_grad():
        px_unit = 0.05 * face_h_px / k_px
        eye_px = {"before": round(float(eye_term(V0)) * px_unit, 1), "after": round(float(eye_term(V)) * px_unit, 1)} if eye_t else None
    info = {"stem": stem, "iters": iters, "lam": lam, "laplacian": laplacian, "subdiv": subdiv, "w_depth": w_depth, "w_anchor": w_anchor,
            "w_sil": lam_sil, "w_nrm": lam_nrm, "w_eye": lam_eye, "eye_chamfer_px": eye_px, "eye_sides": sorted(eye_t), "eye_gate_iou": eye_gate,
            "w_conf": lam_conf, "w_curv": lam_curv, "w_line": lam_line, "w_side": lam_side, "marks": MARKS, "w_marks": lam_marks,
            "marks_px": ({"before": {n: round(v, 2) for n, v in marks_term(V0, True)[1].items()},
                          "after": {n: round(v, 2) for n, v in marks_term(V, True)[1].items()}} if mark_vlm else None),
            "side_rms_px": ({"before": round(float(torch.sqrt(side_term(V0))) * 0.05 * face_h_full, 2),
                             "after": round(float(torch.sqrt(side_term(V))) * 0.05 * face_h_full, 2)} if side_t is not None else None),
            "line_px": ({"before": line_art.judge(line_pts(V0).detach().cpu().numpy(), lines)["line_px"],
                         "after": line_art.judge(line_pts(V).detach().cpu().numpy(), lines)["line_px"]} if lines is not None else None),
            "conf": {"after": round(float(L_conf), 6)}, "curv": {"after": round(float(L_curv), 6)},
            "normal_source": T["normal_source"], "normal_spread": round(T["normal_spread"], 3), "normal_weight": T["w_n"],
            "contour_px": {"before": round(c0, 1) if c0 is not None else None, "after": round(c1, 1) if c1 is not None else None},
            "contour_pixels": int(ok_np.sum()),
            "normal_residual_deg": {"before": round(ang0, 1), "after": round(ang1, 1)},
            "depth_score": {"before": round(s0, 2) if s0 is not None else None, "after": round(s1, 2) if s1 is not None else None},
            "anchor_disp_xy": round(float(delta_s[anchor_idx, :2].norm(dim=1).mean()), 4) if len(anchor_idx) else None,
            "offset_mean": round(float(delta_s.norm(dim=1).mean()), 4), "offset_max": round(float(delta_s.norm(dim=1).max()), 4), "history": hist}
    (out / "refine.json").write_text(json.dumps(info, indent=1))
    save_figure(stem, V0.cpu().numpy(), V.cpu().numpy(), F.cpu().numpy(), part.cpu().numpy(), rims, params, cov0.cpu().numpy(), cov1.cpu().numpy(), face.cpu().numpy(), size, info, ok_np)
    return info


def save_figure(stem, V0, V1, F, part, rims, params, cov0, cov1, face, size, info, ok=None):
    """Write refine.jpg (the portrait with the skin silhouette before (blue) / after (red) over the face region,
    then canonical front and three-quarter renders before and after) and refined.glb with the painted parts.
    """
    font = ImageFont.load_default(size=20)
    rgba = Image.open(M1 / f"{stem}_rgba.png").convert("RGBA")
    img = Image.new("RGB", rgba.size, (128, 128, 128))
    img.paste(rgba, (0, 0), rgba)
    img = img.resize((size, size), Image.LANCZOS)
    ov = np.asarray(img).astype(np.float32)
    ov[face] = ov[face] * 0.6 + np.array([60, 200, 60]) * 0.4
    def edge(m):
        return m & ~np.pad(m[1:-1, 1:-1] & m[:-2, 1:-1] & m[2:, 1:-1] & m[1:-1, :-2] & m[1:-1, 2:], 1)
    ov[edge(cov0)] = [80, 140, 255]
    ov[edge(cov1)] = [255, 70, 70]
    if ok is not None:
        ov[ndimage.binary_dilation(ok, iterations=2)] = [255, 230, 0]
    ov = Image.fromarray(ov.astype(np.uint8))
    S = size
    boxes = eye_boxes(V1, rims)
    panels = [ov]
    for Vx in (V0, V1):
        Vd, Fd, Pd = subdivide_parts(Vx, F, part, {1: 2})
        cols = paint(Vd, Fd, Pd, boxes, params["iris"])
        m = normalise(trimesh.Trimesh(Vd, Fd, process=False))
        panels.append(render(m, *VIEWS["-z"], size=S, face_colors=cols, smooth=True, ss=2)[0])
        panels.append(render(m, (-0.7, -0.15, -0.7), (0, 1, 0), size=S, face_colors=cols, smooth=True, ss=2)[0])
        if Vx is V1:
            trimesh.Trimesh(Vd, Fd, face_colors=cols, process=False).export(M3 / stem / "refined.glb")
    sheet = Image.new("RGB", (5 * (S + 8), S + 34), (246, 245, 241))
    d = ImageDraw.Draw(sheet)
    labels = ["silhouette: blue before, red after", "before · front", "before · 3/4", "after · front", "after · 3/4"]
    for k, (pnl, lab) in enumerate(zip(panels, labels)):
        sheet.paste(pnl, (k * (S + 8), 0))
        d.text((k * (S + 8) + 4, S + 8), lab, fill=(40, 40, 40), font=font)
    c0, c1 = info["contour_px"]["before"], info["contour_px"]["after"]
    ctxt = f"contour {c0:.1f} -> {c1:.1f} px" if c0 is not None else "no observable contour"
    ds = info.get("depth_score", {})
    dtxt = f"   depth score {ds['before']:.1f} -> {ds['after']:.1f}" if ds.get("before") is not None else ""
    d.text((S + 12 + 2 * (S + 8), S + 8), f"{ctxt}   normals {info['normal_residual_deg']['before']:.0f} -> {info['normal_residual_deg']['after']:.0f} deg "
           f"({info['normal_source']}, w {info['normal_weight']:.2f}){dtxt}", fill=(40, 40, 40), font=font)
    sheet.save(M3 / stem / "refine.jpg", quality=90)


def summarise(infos):
    """Means over the stems for the log and vertex_summary.json."""
    def mean(key, sub):
        vals = [i[key][sub] for i in infos if i[key][sub] is not None]
        return round(float(np.mean(vals)), 2) if vals else None
    def median(key, sub):
        vals = [i[key][sub] for i in infos if i[key][sub] is not None]
        return round(float(np.median(vals)), 2) if vals else None
    return {"n": len(infos), "n_with_contour": sum(1 for i in infos if i["contour_px"]["before"] is not None),
            "contour_px": {"before": mean("contour_px", "before"), "after": mean("contour_px", "after")},
            "normal_residual_deg": {"before": mean("normal_residual_deg", "before"), "after": mean("normal_residual_deg", "after")},
            "depth_score_median": {"before": median("depth_score", "before"), "after": median("depth_score", "after")},
            "depth_score_max": {"before": max((i["depth_score"]["before"] or 0) for i in infos), "after": max((i["depth_score"]["after"] or 0) for i in infos)},
            "offset_mean": round(float(np.mean([i["offset_mean"] for i in infos])), 4),
            "offset_max": round(float(np.max([i["offset_max"] for i in infos])), 4)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stems", nargs="*")
    ap.add_argument("--all", action="store_true", help="every stem with a fit in the m3 directory")
    ap.add_argument("--m3-dir", type=Path, default=M3)
    ap.add_argument("--iters", type=int, default=300)
    ap.add_argument("--lam", type=float, default=30.0)
    ap.add_argument("--w-depth", type=float, default=0.02)
    ap.add_argument("--w-anchor", type=float, default=50.0)
    ap.add_argument("--laplacian", choices=["cot", "uniform"], default="cot")
    ap.add_argument("--no-subdiv", dest="subdiv", action="store_false")
    ap.add_argument("--normals", choices=["auto", "toon"], default="auto", help="predicted-normal source: auto (Marigold / MoGe-2 by relief) or "
                                                                                "toon (the estimator of toon_normals.py)")
    ap.add_argument("--w-sil", type=float, default=4.0, help="silhouette weight (0 = off, for ablations)")
    ap.add_argument("--w-eye", type=float, default=1.0, help="weight of the drawn eye outline on the socket rims (0 = off)")
    ap.add_argument("--w-conf", type=float, default=50.0, help="weight of the angle-preservation regulariser against the template (0 = off)")
    ap.add_argument("--w-curv", type=float, default=50.0, help="weight of the angle-deficit (Gaussian curvature) regulariser against the template "
                                                               "(0 = off)")
    ap.add_argument("--w-line", type=float, default=1.0, help="weight of the line-art term on the coarse skin edges (0 = off)")
    ap.add_argument("--w-side", type=float, default=1.0, help="weight of the drawn side view's profile term on the coarse skin edges (0 = off; "
                                                              "needs outputs/side/<stem>)")
    ap.add_argument("--marks", choices=["marks", "marks_nc"], default=None, help="use the hand-marked eye openings as eye targets and add the marks "
                                                                                 "term (mark set: marks or marks_nc)")
    ap.add_argument("--w-marks", type=float, default=1.0, help="weight of the marks term (with --marks)")
    ap.add_argument("--cranium", action="store_true", help="with --marks: the drawn cranium outline joins the silhouette term")
    ap.add_argument("--eye-reg-floor", type=float, default=0.0, help="fraction of the angle / curvature penalty kept near the sockets (rim vertices "
                                                                     "and their 1-ring stay free)")
    ap.add_argument("--w-nrm", type=float, default=0.0,
                    help="predicted-normal weight before the relief factor (0 = off)")
    args = ap.parse_args()
    M3 = args.m3_dir
    MARKS = args.marks
    CRANIUM = args.cranium
    EYE_REG_FLOOR = args.eye_reg_floor
    NORMAL_SOURCE = args.normals
    stems = args.stems or (sorted(p.parent.name for p in M3.glob("*/canonical.npz") if (p.parent / "params.json").exists()) if args.all else [])
    if not stems:
        sys.exit("give stems or --all")
    infos = []
    for s in stems:
        info = refine(s, iters=args.iters, lam=args.lam, w_depth=args.w_depth, w_anchor=args.w_anchor,
                      laplacian=args.laplacian, subdiv=args.subdiv, verbose=len(stems) <= 3, lam_sil=args.w_sil, lam_nrm=args.w_nrm, lam_eye=args.w_eye,
                      lam_conf=args.w_conf, lam_curv=args.w_curv, lam_line=args.w_line, lam_side=args.w_side, lam_marks=args.w_marks)
        infos.append(info)
        c, ds = info["contour_px"], info["depth_score"]
        lp = info.get("line_px") or {}
        sp = info.get("side_rms_px") or {}
        print(f"{s}: contour {c['before']} -> {c['after']} px ({info['contour_pixels']} contour px), line {lp.get('before')} -> {lp.get('after')} px, side {sp.get('before')} -> {sp.get('after')} px, normals {info['normal_residual_deg']['before']:.1f} -> {info['normal_residual_deg']['after']:.1f} deg, "
              f"depth score {ds['before']} -> {ds['after']}, offset mean {info['offset_mean']} max {info['offset_max']} (normals: {info['normal_source']}, w {info['normal_weight']:.2f})", flush=True)
    if len(infos) > 1:
        summary = summarise(infos)
        summary["settings"] = {"iters": args.iters, "lam": args.lam, "w_depth": args.w_depth, "w_anchor": args.w_anchor, "laplacian": args.laplacian,
                               "subdiv": args.subdiv, "w_sil": args.w_sil, "w_nrm": args.w_nrm, "w_eye": args.w_eye}
        summary["stems"] = {i["stem"]: {k: i[k] for k in ("contour_px", "normal_residual_deg", "depth_score", "offset_mean", "offset_max", "normal_source", "normal_weight")} for i in infos}
        (M3 / "vertex_summary.json").write_text(json.dumps(summary, indent=1))
        print("summary:", json.dumps({k: v for k, v in summary.items() if k != "stems"}))
