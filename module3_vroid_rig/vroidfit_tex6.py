"""Bake the 4096 x 4096 skin atlas of an assembled head from the cleaned drawing.

VRoid's islands are repacked by xatlas with four front-projection patches (each eye's line work, the nose
mark, the mouth line); texels the drawing's camera sees take the drawing, the rest is mirrored or filled. With
--route b the skin under a VRoid line layer takes the local skin colour.

Usage: python module3_vroid_rig/vroidfit_tex6.py --asm-dir <tag>/asm --m3-dir <tag>/m3 --out <dir>
       [--route a|b --layers <dir>] <stem>
Writes <out>/<stem>/: atlas.png, atlas_nose1.png (nose mark removed), atlas_nose3.png (cleaned wedge),
    atlas_uv.npz, atlas_source.png, patches.json, texture.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import trimesh
import xatlas
from PIL import Image
from scipy import ndimage

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / _d) for _d in ("module1_perception", "module2_vroid_fitter", "module3_vroid_rig", "module4_skin_bake", "evaluation") if str(Path(__file__).resolve().parents[1] / _d) not in sys.path]
import vroidfit_common as vc  # noqa: E402
import vroidfit_lines as vl  # noqa: E402
from vroidfit_tex_util import (corner_mesh, raster_uv, depth_map, ALLOW, SHINE_DRAWN, SHINE_TEXEL, INK,  # noqa: E402
                               INK_NEAR_EYE, pose_tensors, project_np)

RES = 4096
DENSITY = {"face": 2.0, "skull": 1.0, "ear": 2.0, "neck": 1.0, "mouth": 1.0, "eye_L": 3.0, "eye_R": 3.0, "lid": 0.5}
PATCH_DENSITY = 4.5
PATCH_GROW_MM = 3.0
MOUTH_PATCH_DENSITY = PATCH_DENSITY
NORMALS_SKIP_CAVITY = False
LID_UNSEEN_SKIN = None
PATCH_SKIN_NZ = None
PATCH_SKIN_KEEP_PX = 4
MARGIN = 24
CAVITY_FRONT = False
EDGE_HALO = False
EDGE_HALO_PX = 10
EDGE_HALO_LUM = 0.015
SKIN_CLEAN_LID = False
SKIN_CLEAN = False
SLIT_COLOUR = "skin"
PACK_PADDING = 32
MM_PER_CROP_PX = 0.40
MOUTH_TEX = 512


def mm_per_texel(V, F, uvf, res, h_mm):
    """Per face: the texel's footprint on the surface along its coarse direction (largest singular
    value of the map texel -> mm).
    """
    P = V[F] * h_mm
    T = uvf * res
    e1, e2 = P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]
    t1, t2 = T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]
    Tm = np.stack([t1, t2], 2)
    Pm = np.stack([e1, e2], 2)
    det = Tm[:, 0, 0] * Tm[:, 1, 1] - Tm[:, 0, 1] * Tm[:, 1, 0]
    ok = np.abs(det) > 1e-9
    out = np.full(len(F), np.nan)
    inv = np.zeros_like(Tm)
    inv[ok, 0, 0], inv[ok, 1, 1] = Tm[ok, 1, 1] / det[ok], Tm[ok, 0, 0] / det[ok]
    inv[ok, 0, 1], inv[ok, 1, 0] = -Tm[ok, 0, 1] / det[ok], -Tm[ok, 1, 0] / det[ok]
    J = np.einsum("fij,fjk->fik", Pm, inv)
    out[ok] = np.linalg.svd(J[ok], compute_uv=False)[:, 0]
    return out


def project(V, pose):
    xy, Vc = project_np(V.astype(np.float32), pose)
    return xy.astype(np.float64), Vc.astype(np.float64)


def select_patches(V, F, pname, pose, C, lid_band=None):
    """Face triangles of each patch: any corner projecting into the window's ink (or, for the nose, its
    mark) grown by PATCH_GROW_MM, facing the drawing's camera (normal z > 0.15); holes in a selection
    (faces enclosed by it) are added, and for the eyes the camera-facing faces of lid_band in the
    window. Returns (patches, xy).
    """
    xy, Vc = project(V, pose)
    fn = np.cross(Vc[F[:, 1]] - Vc[F[:, 0]], Vc[F[:, 2]] - Vc[F[:, 0]])
    nz = fn[:, 2] / np.maximum(np.linalg.norm(fn, axis=1), 1e-12)
    face = np.nonzero(pname == "face")[0]
    H, W = C["H"], C["W"]
    grow = int(round(PATCH_GROW_MM / MM_PER_CROP_PX))
    out = {}
    ink = (C["ink_a"] > 0.15) & ~ndimage.zoom(C["outline"], vl.U, order=0).astype(bool)
    for name, (x0, y0, x1, y1) in C["rec"]["windows"].items():
        m = np.zeros((H, W), bool)
        if name == "nose":
            sl = C["nose"]["slice"]
            mk = np.zeros((H * vl.U, W * vl.U), bool)
            mk[sl] = C["nose"]["mark"]
            src = mk
        else:
            src = np.zeros_like(ink)
            src[y0 * vl.U:y1 * vl.U, x0 * vl.U:x1 * vl.U] = ink[y0 * vl.U:y1 * vl.U, x0 * vl.U:x1 * vl.U]
        m = vl.down(src.astype(float), vl.U) > 0.02
        m = ndimage.binary_dilation(m, iterations=grow)
        xi = np.clip(np.round(xy[F[face]][..., 0]).astype(int), 0, W - 1)
        yi = np.clip(np.round(xy[F[face]][..., 1]).astype(int), 0, H - 1)
        sel = face[m[yi, xi].any(1) & (nz[face] > 0.15)]
        sel_set = np.zeros(len(F), bool)
        sel_set[sel] = True
        fa = face
        E = {}
        for fi in fa:
            for a_, b_ in ((0, 1), (1, 2), (2, 0)):
                e = tuple(sorted((F[fi, a_], F[fi, b_])))
                E.setdefault(e, []).append(fi)
        adj = {fi: [] for fi in fa}
        for fs in E.values():
            for i in fs:
                for j in fs:
                    if i != j:
                        adj[i].append(j)
        outside = set()
        seeds = [fi for fi in fa if not sel_set[fi] and np.linalg.norm(xy[F[fi]].mean(0) - 0.5 * np.array([x0 + x1, y0 + y1])) > 0.9 * max(x1 - x0, y1 - y0)]
        stack = list(seeds)
        outside.update(seeds)
        while stack:
            f0 = stack.pop()
            for g in adj[f0]:
                if g not in outside and not sel_set[g]:
                    outside.add(g)
                    stack.append(g)
        holes = [fi for fi in fa if not sel_set[fi] and fi not in outside]
        sel = np.union1d(sel, np.array(holes, int))
        if name.startswith("eye") and lid_band is not None and len(lid_band):
            c = xy[F[lid_band]].mean(1)
            inwin = (c[:, 0] >= x0) & (c[:, 0] <= x1) & (c[:, 1] >= y0) & (c[:, 1] <= y1)
            sel = np.union1d(sel, lid_band[inwin & (nz[lid_band] > 0.0)])
        out[name] = sel
    taken = np.zeros(len(F), bool)
    for name in ("eye_L", "eye_R", "nose", "mouth"):
        s = out[name][~taken[out[name]]]
        taken[s] = True
        out[name] = s
    return out, xy


def pack6(V, F, uvf, pname, patches, xy):
    """Pack VRoid's islands and the patches into one atlas with xatlas (the patches' input UVs are their
    drawing-plane projection in crop px). Returns (per-face UVs, per-face part names, chart count).
    """
    uvi = uvf.astype(np.float64).copy()
    names = pname.astype(object).copy()
    for name, fs in patches.items():
        if len(fs) == 0:
            continue
        P = xy[F[fs]] / 1024.0
        P[..., 1] = 1.0 - P[..., 1]
        uvi[fs] = P
        names[fs] = "patch_" + name
    names = names.astype(str)
    Vc_, Fc, uvc, rows = corner_mesh(V, F, uvi, names)
    scale = np.ones(len(Vc_))
    for n, k in list(DENSITY.items()) + [("patch_" + p, MOUTH_PATCH_DENSITY if p == "mouth" else PATCH_DENSITY) for p in patches]:
        verts = np.unique(Fc[names == n])
        scale[verts] = k
    atlas = xatlas.Atlas()
    atlas.add_mesh((Vc_ * scale[:, None]).astype(np.float32), Fc.astype(np.uint32), uvs=uvc.astype(np.float32))
    co = xatlas.ChartOptions()
    co.use_input_mesh_uvs = True
    po = xatlas.PackOptions()
    po.resolution = RES
    po.padding = PACK_PADDING
    po.bilinear = True
    atlas.generate(co, po)
    vmap, idx, uva = atlas[0]
    Fa = idx.reshape(-1, 3)
    rows_a = rows[vmap]
    assert np.array_equal(rows_a[Fa], F), "xatlas changed the face order"
    return uva[Fa], names, atlas.chart_count


def mouth_neutral_texels(stems_tags, part_id=3):
    """Mask of the VRoid mouth-texture texels seen through the neutral slit (front, +/-20 and +/-40 deg yaw,
    +/-20 deg pitch) on the given heads, dilated by 2 texels.
    """
    import vroidfit_render as vr
    texels = np.zeros((MOUTH_TEX, MOUTH_TEX), bool)
    for tag, stem in stems_tags:
        z = np.load(vc.OUT / tag / "asm" / stem / "asm.npz")
        V0, F0, part = z["V"].astype(np.float64), z["F"], z["part"]
        uvo = z["uv_faces"].astype(np.float64)
        V2, F2, P2, uv2 = vr.subdivide_skin(V0, F0, part, uvo)
        N2 = vr.vertex_normals(V2, F2)
        mc = V0[np.unique(F0[part == part_id])].mean(0)
        for yaw, pitch in ((0, 0), (-40, 0), (40, 0), (0, 20), (0, -20), (-20, 0), (20, 0)):
            R, pos = vr.look(float(yaw), dist=1.2, target=tuple(mc), elev_deg=float(pitch))
            r = vr.rasterise(V2, F2, N2, 900, R, pos, attrs=uv2)
            hit = r["hit"]
            pid = np.full(hit.shape, -1)
            pid[hit] = P2[r["fid"][hit]]
            uv = r["attr"][pid == part_id]
            tx = np.clip((uv[:, 0] % 1.0) * (MOUTH_TEX - 1), 0, MOUTH_TEX - 1).round().astype(int)
            ty = np.clip((1 - uv[:, 1] % 1.0) * (MOUTH_TEX - 1), 0, MOUTH_TEX - 1).round().astype(int)
            texels[ty, tx] = True
    return ndimage.binary_dilation(texels, iterations=2)


CHUNK = 1_000_000
SKIN = ("face", "skull", "ear", "neck")


def box2(a):
    """2 x 2 block sum (halves the resolution)."""
    h, w = a.shape[0] // 2, a.shape[1] // 2
    return a[:2 * h, :2 * w].reshape(h, 2, w, 2, *a.shape[2:]).sum((1, 3))


def bilin2(img2, ys, xs):
    """Bilinear lookup of a half-resolution image at the full-resolution texel centres (ys, xs integer arrays)."""
    fy = (ys + 0.5) / 2.0 - 0.5
    fx = (xs + 0.5) / 2.0 - 0.5
    if img2.ndim == 2:
        return ndimage.map_coordinates(img2, [fy, fx], order=1, mode="nearest")
    return np.stack([ndimage.map_coordinates(img2[..., c], [fy, fx], order=1, mode="nearest") for c in range(img2.shape[2])], 1)


def pad_islands(img, hit, rounds=24):
    """Grow every island into the empty texels around it, `rounds` texels, nearest colour (8-neighbour steps)."""
    img = img.copy()
    have = hit.copy()
    H_, W_ = have.shape
    for _ in range(rounds):
        new = np.zeros_like(have)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy == 0 and dx == 0:
                    continue
                src_ = np.zeros_like(have)
                src_[max(dy, 0):H_ + min(dy, 0), max(dx, 0):W_ + min(dx, 0)] = have[max(-dy, 0):H_ + min(-dy, 0), max(-dx, 0):W_ + min(-dx, 0)]
                take = src_ & ~have & ~new
                if take.any():
                    ys, xs = np.nonzero(take)
                    img[ys, xs] = img[ys - dy, xs - dx]
                    new |= take
        have |= new
    return img


def run(stem, asm_dir, m3_dir, out_dir, route="a", layers_dir=None, mouth_tags=None, brow=False):
    """Bake the skin atlas of one head, texel by texel in chunks: seen texels take the drawing (else its
    mirror image), the unseen rest a fill on a half-resolution grid (mesh fill for the skin, UV-space
    fill elsewhere), the mouth cavity the texture from mouth_source. Writes the atlas files to
    out_dir/stem; returns the record.
    """
    z = np.load(Path(asm_dir) / stem / "asm.npz", allow_pickle=True)
    V, F, part, uvf, pname = z["V"].astype(np.float64), z["F"], z["part"], z["uv_faces"].astype(np.float64), z["part_name"].astype(str)
    params = json.loads((Path(m3_dir) / stem / "params.json").read_text())
    pose = pose_tensors(params)
    C = vl.clean_drawing(stem, need=("img", "ink_a", "skin") if route == "b" else ("img", "ink_a"))
    H, W = C["H"], C["W"]
    mouth_img, mouth_rec = mouth_source(mouth_tags or [("final5", stem), ("final5_sym", stem)], C, geo=(V, F, part, uvf, pose))
    lid_band = None
    if "tube_rows" in z.files:
        lvl = np.full(len(V), np.inf)
        lvl[z["tube_rows"]] = z["tube_level"]
        lvl[np.unique(z["tube_rim"])] = 0.0
        lid_band = np.nonzero((pname == "lid") & (lvl[F].max(1) <= 1.0))[0]
    patches, xy_all = select_patches(V, F, pname, pose, C, lid_band)
    uv_faces, names_f, nchart = pack6(V, F, uvf, pname, patches, xy_all)
    h_mm = 243.2
    dens = mm_per_texel(V, F, uv_faces, RES, h_mm)
    fid, bary = raster_uv(uv_faces.astype(np.float64), RES)
    hidx = np.flatnonzero(fid.ravel() >= 0).astype(np.int32)
    fidh = fid.ravel()[hidx].astype(np.int32)
    baryh = bary.reshape(-1, 3)[hidx]
    hit = (fid >= 0)
    del fid, bary
    pn_u, pc_face = np.unique(pname, return_inverse=True)
    pc_face = pc_face.astype(np.int8)
    code = {n: i for i, n in enumerate(pn_u)}
    pc_t = pc_face[fidh]
    patch_face = np.char.startswith(names_f, "patch_")
    fn_ = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    vn = np.zeros_like(V)
    for k in range(3):
        np.add.at(vn, F[:, k], fn_)
    if NORMALS_SKIP_CAVITY:
        cav_f = pname == "mouth"
        vn_s = np.zeros_like(V)
        for k in range(3):
            np.add.at(vn_s, F[~cav_f][:, k], fn_[~cav_f])
        has = np.linalg.norm(vn_s, axis=1) > 0
        vn[has] = vn_s[has]
    vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-12)
    rgba = np.asarray(Image.open(vc.M0 / f"{stem}.png").convert("RGBA"), np.float32) / 255.0
    alpha = rgba[..., 3]
    p19 = np.asarray(Image.open(vc.M1 / f"{stem}_parse19.png"))
    open_m = C["open"]
    xy_v, Vcam = project_np(V.astype(np.float32), pose)
    D = depth_map(xy_v, Vcam[:, 2], F[part != 3], (H, W))
    lum_img = rgba[..., :3] @ vl.LW.astype(np.float32)
    skin_lum = float(np.median(lum_img[(p19 == 1) & (alpha > 0.5)]))
    mk = vc.load_marks(stem, frame="crop")
    eye_row = float(np.mean([mk["points"][n][1] for n in ("eye_outer_L", "eye_inner_L", "eye_outer_R", "eye_inner_R")]))
    face_h_c = float(mk["points"]["chin_bottom_center"][1]) - eye_row
    rows_c = np.arange(H)[:, None]
    shine = ndimage.binary_dilation((lum_img > skin_lum + SHINE_DRAWN / 255.0) & (rows_c < eye_row - 0.3 * face_h_c) & (alpha > 0.5), iterations=5)
    line_old = ndimage.binary_dilation(lum_img < 0.62 * skin_lum, iterations=1)
    in_win = np.zeros((H, W), bool)
    for (x0, y0, x1, y1) in C["rec"]["windows"].values():
        in_win[y0:y1, x0:x1] = True
    edge_halo = None
    if EDGE_HALO:
        reg = [np.isin(p19, vl.FACE_CLASSES) & (alpha > 0.5), (p19 == 14) & (alpha > 0.5)]
        near_edge = np.zeros((H, W), bool)
        for r_ in reg:
            near_edge |= r_ & (ndimage.distance_transform_edt(r_) <= EDGE_HALO_PX)
        edge_halo = near_edge & (lum_img > skin_lum + EDGE_HALO_LUM)
    gate = {}
    for n, allow in ALLOW.items():
        g = np.isin(p19, allow) & (alpha > 0.5)
        g = ndimage.binary_erosion(g, iterations=2 if n == "ear" else 3)
        if n in ("face", "skull", "neck", "mouth"):
            g &= (~line_old | in_win) & ~C["outline"]
        if n in ("face", "skull"):
            g &= ~shine
        if EDGE_HALO and n in ("face", "skull", "neck"):
            g &= ~edge_halo
        gate[n] = g & ~open_m
    gate_patch = (alpha > 0.5) & ~C["outline"]
    openU = (np.repeat(np.repeat(ndimage.binary_dilation(open_m, iterations=2), vl.U, 0), vl.U, 1)
             if route == "b" else None)
    gate["lid"] = gate_patch
    NZ_MIN = {"face": 0.45, "skull": 0.45, "neck": 0.45, "mouth": 0.25, "ear": 0.12, "eye_L": 0.0, "eye_R": 0.0, "lid": 0.0}
    nzmin_c = np.array([NZ_MIN.get(n, 0.25) for n in pn_u])
    eye_c = np.array([n.startswith("eye") for n in pn_u])
    nose_win = {k_: vl.nose_window(C, k_) for k_ in (1, 2, 3)} if C["nose"] else {}
    cover = layer_cover(stem, layers_dir, pose, H, W) if route == "b" else None
    skin_crops = []
    if route == "b":
        for wn in ("eye_L", "eye_R"):
            x0_, y0_, x1_, y1_ = C["rec"]["windows"][wn]
            skin_crops.append((C["skin"][y0_ * vl.U:y1_ * vl.U, x0_ * vl.U:x1_ * vl.U].copy(), y0_ * vl.U, x0_ * vl.U))
        C["skin"] = None
    brow_src = None
    if brow:
        import vroidfit_brows as vbr
        brow_src = vbr.brow_source(stem)

    plain_c = None
    if PATCH_SKIN_NZ is not None:
        Hc_, Wc_ = open_m.shape
        inkc_ = C["ink_a"][:Hc_ * vl.U, :Wc_ * vl.U].reshape(Hc_, vl.U, Wc_, vl.U).max((1, 3)) > 0.1
        keep_ = ndimage.binary_dilation(inkc_ | open_m, iterations=PATCH_SKIN_KEEP_PX)
        win_ = np.zeros_like(open_m)
        for wn_ in ("eye_L", "eye_R"):
            x0_, y0_, x1_, y1_ = C["rec"]["windows"][wn_]
            win_[y0_:y1_, x0_:x1_] = True
        plain_c = win_ & ~keep_
        skin_pc_ = np.array([code[n] for n in ("face", "skull") if n in code])

    def sample(P, N, pc, patch):
        xy, Pc = project_np(P.astype(np.float32), pose)
        _, Pn = project_np((P + N).astype(np.float32), pose)
        nz = Pn[:, 2] - Pc[:, 2]
        x, y = np.round(xy[:, 0]).astype(int), np.round(xy[:, 1]).astype(int)
        ok = (x >= 0) & (x < W) & (y >= 0) & (y < H)
        xi, yi = np.clip(x, 0, W - 1), np.clip(y, 0, H - 1)
        nzmin = nzmin_c[pc].copy()
        nzmin[patch] = 0.0
        if plain_c is not None and patch.any():
            pl_ = patch & np.isin(pc, skin_pc_) & plain_c[yi, xi]
            nzmin[pl_] = PATCH_SKIN_NZ
        ok &= nz > nzmin
        ok &= Pc[:, 2] >= D[yi, xi] - 0.006
        ok &= alpha[yi, xi] > 0.5
        good = np.zeros(len(P), bool)
        for n, g in gate.items():
            if n in code:
                m = pc == code[n]
                good[m] = g[yi[m], xi[m]]
        eye = eye_c[pc]
        good[eye] = gate_patch[yi[eye], xi[eye]]
        if patch.any():
            good[patch] = gate_patch[yi[patch], xi[patch]]
        ok &= good
        opn = patch & open_m[yi, xi]
        fx = (xy[:, 0] + 0.5) * vl.U - 0.5
        fy = (xy[:, 1] + 0.5) * vl.U - 0.5
        col = np.stack([ndimage.map_coordinates(C["img"][..., c], [fy, fx], order=1, mode="nearest") for c in range(3)], 1) * np.float32(255.0)
        ink = ndimage.map_coordinates(C["ink_a"], [fy, fx], order=1, mode="constant")
        nose_cols, in_nose = {}, np.zeros(len(P), bool)
        if nose_win:
            wa, (r0, c0) = nose_win[2]
            in_nose = (fy >= r0) & (fy <= r0 + wa.shape[0] - 1) & (fx >= c0) & (fx <= c0 + wa.shape[1] - 1)
            for k_, (wa, (r0, c0)) in nose_win.items():
                nose_cols[k_] = np.stack([ndimage.map_coordinates(wa[..., c], [fy[in_nose] - r0, fx[in_nose] - c0], order=1, mode="nearest")
                                          for c in range(3)], 1) * np.float32(255.0)
            col[in_nose] = nose_cols[2]
        if cover is not None:
            cx = np.clip(np.round(fx).astype(int), 0, W * vl.U - 1)
            cy = np.clip(np.round(fy).astype(int), 0, H * vl.U - 1)
            if SKIN_CLEAN:
                inside = open_m[np.clip(np.round(xy[:, 1]).astype(int), 0, H - 1), np.clip(np.round(xy[:, 0]).astype(int), 0, W - 1)]
                cv = cover[cy, cx] & ~((eye | (pc == code.get("lid", -99))) & inside)
                if SKIN_CLEAN_LID:
                    cv = cover[cy, cx] & ~(eye & inside)
            else:
                cv = cover[cy, cx] & ~eye & ~openU[cy, cx]
            for sk_, r0_, c0_ in skin_crops:
                inw = cv & (fy >= r0_) & (fy <= r0_ + sk_.shape[0] - 1) & (fx >= c0_) & (fx <= c0_ + sk_.shape[1] - 1)
                if inw.any():
                    col[inw] = np.stack([ndimage.map_coordinates(sk_[..., c], [fy[inw] - r0_, fx[inw] - c0_], order=1, mode="nearest")
                                         for c in range(3)], 1) * np.float32(255.0)
        brow_c = None
        if brow_src is not None:
            ab, cb = vbr.sample(brow_src, fy, fx)
            sel_b = ab > 0.01
            brow_c = (sel_b, ab[sel_b][:, None] * cb[sel_b] * 255.0 + (1 - ab[sel_b][:, None]) * col[sel_b])
        return ok, col, in_nose, nose_cols, ink, brow_c, opn

    def chunk_points(i0, i1):
        f = fidh[i0:i1]
        b = baryh[i0:i1].astype(np.float64)
        P = (b[:, :, None] * V[F[f]]).sum(1)
        N = (b[:, :, None] * vn[F[f]]).sum(1)
        N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)
        return f, b, P, N

    atlas8 = np.zeros((RES, RES, 3), np.uint8)
    src_t = np.zeros(len(hidx), np.int8)
    ink_t = np.zeros(len(hidx), bool)
    open_t = np.zeros(len(hidx), bool)
    nose_store = {1: [], 3: []}
    brow_store = []
    for i0 in range(0, len(hidx), CHUNK):
        i1 = min(i0 + CHUNK, len(hidx))
        f, b, P, N = chunk_points(i0, i1)
        pc, pa = pc_t[i0:i1], patch_face[f]
        ok, col, in_nose, nose_cols, ink, brow_c, opn = sample(P, N, pc, pa)
        open_t[i0:i1] = ok & opn
        rest = ~ok
        okm, colm, _, _, _, _, _ = sample(P[rest] * np.array([-1.0, 1, 1]), N[rest] * np.array([-1.0, 1, 1]), pc[rest], pa[rest])
        no_mir = eye_c[pc[rest]] | pa[rest] | (pc[rest] == code.get("lid", -99))
        okm &= ~no_mir
        mir = np.zeros(len(ok), bool)
        mir[np.nonzero(rest)[0][okm]] = True
        col[mir] = colm[okm]
        s_ = np.where(ok, 1, np.where(mir, 2, 0)).astype(np.int8)
        src_t[i0:i1] = s_
        ink_t[i0:i1] = (ink > 0.15) & ok & ~eye_c[pc]
        kn = s_ > 0
        atlas8.reshape(-1, 3)[hidx[i0:i1][kn]] = np.clip(col[kn], 0, 255).astype(np.uint8)
        if brow_c is not None:
            sb = brow_c[0] & ok & np.isin(pc, [code[n] for n in ("face", "skull") if n in code])
            if sb.any():
                brow_store.append((hidx[i0:i1][sb], np.clip(brow_c[1][sb[brow_c[0]]], 0, 255).astype(np.uint8)))
        sel = in_nose & ok
        if sel.any():
            gidx = hidx[i0:i1][sel]
            for k_ in (1, 3):
                nose_store[k_].append((gidx, np.clip(nose_cols[k_][sel[in_nose]], 0, 255).astype(np.uint8)))
    margin_idx, margin_col = [], []
    margin_nose = {1: [], 3: []}
    for name, fs in patches.items():
        fs = np.asarray(fs, int)
        if len(fs) == 0:
            continue
        Xp = np.stack([xy_all[F[fs]][..., 0].ravel() / 1024.0, 1.0 - xy_all[F[fs]][..., 1].ravel() / 1024.0,
                       np.ones(3 * len(fs))], 1)
        Mk, *_ = np.linalg.lstsq(Xp, uv_faces[fs].reshape(-1, 2), rcond=None)
        A2inv = np.linalg.inv(Mk[:2])
        T = uv_faces[fs].reshape(-1, 2) * RES
        bx0, bx1 = int(T[:, 0].min()) - MARGIN - 2, int(T[:, 0].max()) + MARGIN + 2
        by0, by1 = int(RES - T[:, 1].max()) - MARGIN - 2, int(RES - T[:, 1].min()) + MARGIN + 2
        bx0, by0, bx1, by1 = max(bx0, 0), max(by0, 0), min(bx1, RES), min(by1, RES)
        own = np.zeros((by1 - by0, bx1 - bx0), bool)
        th = hidx[np.isin(fidh, fs)]
        ty_, tx_ = np.divmod(th, RES)
        own[ty_ - by0, tx_ - bx0] = True
        dist = ndimage.distance_transform_edt(~own)
        cand = (dist > 0) & (dist <= MARGIN) & ~hit[by0:by1, bx0:bx1]
        my, mx = np.nonzero(cand)
        gy, gx = my + by0, mx + bx0
        uvm = np.stack([(gx + 0.5) / RES, 1.0 - (gy + 0.5) / RES], 1)
        q = (uvm - Mk[2]) @ A2inv
        cx_, cy_ = q[:, 0] * 1024.0, (1.0 - q[:, 1]) * 1024.0
        xi_, yi_ = np.clip(np.round(cx_).astype(int), 0, W - 1), np.clip(np.round(cy_).astype(int), 0, H - 1)
        okg = gate_patch[yi_, xi_]
        gy, gx, cx_, cy_ = gy[okg], gx[okg], cx_[okg], cy_[okg]
        fx, fy = (cx_ + 0.5) * vl.U - 0.5, (cy_ + 0.5) * vl.U - 0.5
        col = np.stack([ndimage.map_coordinates(C["img"][..., c], [fy, fx], order=1, mode="nearest") for c in range(3)], 1) * 255.0
        gidx = gy * RES + gx
        if nose_win:
            wa, (r0, c0) = nose_win[2]
            inn = (fy >= r0) & (fy <= r0 + wa.shape[0] - 1) & (fx >= c0) & (fx <= c0 + wa.shape[1] - 1)
            for k_, (wa, (r0, c0)) in nose_win.items():
                cn = np.stack([ndimage.map_coordinates(wa[..., c], [fy[inn] - r0, fx[inn] - c0], order=1, mode="nearest")
                               for c in range(3)], 1) * 255.0
                if k_ == 2:
                    col[inn] = cn
                else:
                    margin_nose[k_].append((gidx[inn], np.clip(cn, 0, 255).astype(np.uint8)))
        if cover is not None:
            ccx = np.clip(np.round(fx).astype(int), 0, W * vl.U - 1)
            ccy = np.clip(np.round(fy).astype(int), 0, H * vl.U - 1)
            cv = cover[ccy, ccx] if SKIN_CLEAN else cover[ccy, ccx] & ~openU[ccy, ccx]
            for sk_, r0_, c0_ in skin_crops:
                inw = cv & (fy >= r0_) & (fy <= r0_ + sk_.shape[0] - 1) & (fx >= c0_) & (fx <= c0_ + sk_.shape[1] - 1)
                if inw.any():
                    col[inw] = np.stack([ndimage.map_coordinates(sk_[..., c], [fy[inw] - r0_, fx[inw] - c0_], order=1, mode="nearest")
                                         for c in range(3)], 1) * 255.0
        margin_idx.append(gidx)
        margin_col.append(np.clip(col, 0, 255).astype(np.uint8))
    margin_idx = np.concatenate(margin_idx) if margin_idx else np.zeros(0, np.int64)
    margin_col = np.concatenate(margin_col) if margin_col else np.zeros((0, 3), np.uint8)
    C["img"] = C["skin"] = None
    pcf = pc_t
    is_face = pcf == code["face"]
    face_known = np.nonzero(is_face & (src_t > 0))[0]
    samp = face_known[::7]
    colf = atlas8.reshape(-1, 3)[hidx[samp]].astype(np.float64)
    lumf = colf @ vl.LW
    lo, hi = np.percentile(lumf, [30, 90])
    skin_tone = np.median(colf[(lumf >= lo) & (lumf <= hi)], 0)
    med_all = float(np.median(lumf))
    med_mid = float(np.median(lumf[(lumf >= lo) & (lumf <= hi)]))
    eye_y_c = float(np.mean([V[r, 1].mean() for r in (np.load(vc.TPL)["eye_rim_xneg"], np.load(vc.TPL)["eye_rim_xpos"])]))
    skin_codes = np.array([code[n] for n in SKIN if n in code])
    acc = np.zeros((len(V), 3))
    wsum = np.zeros(len(V))
    spec_n = 0
    for i0 in range(0, len(hidx), CHUNK):
        i1 = min(i0 + CHUNK, len(hidx))
        f, b, P, _ = chunk_points(i0, i1)
        pc = pcf[i0:i1]
        kn = src_t[i0:i1] > 0
        col = atlas8.reshape(-1, 3)[hidx[i0:i1]].astype(np.float64)
        lum = col @ vl.LW
        fsk = np.isin(pc, [code[n] for n in ("face", "skull") if n in code])
        spec = fsk & kn & (P[:, 1] > eye_y_c + 0.12) & (lum > med_all + SHINE_TEXEL)
        src_t[i0:i1][spec] = 0
        spec_n += int(spec.sum())
        kn &= ~spec
        skin = np.isin(pc, skin_codes)
        inkm = kn & skin & (lum < INK * med_mid)
        use = kn & skin & ~inkm & ~open_t[i0:i1]
        for k in range(3):
            np.add.at(acc, F[f[use], k], b[use, k][:, None] * col[use])
            np.add.at(wsum, F[f[use], k], b[use, k])
    skinF = F[np.isin(pname, SKIN)]
    sv = np.unique(skinF)
    fixed = sv[wsum[sv] >= 20.0 * 4]
    Cv = np.zeros((len(V), 3))
    Cv[fixed] = acc[fixed] / wsum[fixed][:, None]
    free = np.setdiff1d(sv, fixed)
    if len(free):
        import scipy.sparse as sp
        from scipy.sparse.linalg import spsolve
        E = np.unique(np.sort(np.concatenate([skinF[:, [0, 1]], skinF[:, [1, 2]], skinF[:, [2, 0]]]), 1), axis=0)
        A = sp.coo_matrix((np.ones(2 * len(E)), (np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]])), shape=(len(V), len(V))).tocsr()
        deg = np.asarray(A.sum(1)).ravel()
        Lap = (sp.diags(deg) - A).tocsr()
        Luu = Lap[free][:, free] + sp.identity(len(free)) * 1e-6
        rhs = -(Lap[free][:, fixed] @ Cv[fixed])
        Cv[free] = np.stack([spsolve(Luu.tocsc(), rhs[:, c]) for c in range(3)], 1)
        lone = free[np.linalg.norm(Cv[free], axis=1) < 1.0]
        Cv[lone] = skin_tone
    known4 = np.zeros((RES, RES), np.float32)
    known4.reshape(-1)[hidx[src_t > 0]] = 1.0
    part4 = np.full((RES, RES), -1, np.int8)
    part4.reshape(-1)[hidx] = pcf
    K2 = box2(known4)
    A2 = np.stack([box2(atlas8[..., c].astype(np.float32) * known4) for c in range(3)], -1)
    del known4
    part2 = np.full((RES // 2, RES // 2), -1, np.int8)
    p4 = part4[::2, ::2], part4[1::2, ::2], part4[::2, 1::2], part4[1::2, 1::2]
    for q in p4:
        part2 = np.where(q >= 0, q, part2)
    near2 = np.zeros((RES // 2, RES // 2, 3), np.float32)
    f2 = np.ones((RES // 2, RES // 2), np.float32)
    fill2 = np.zeros((RES // 2, RES // 2, 3), np.float32)
    for n, cidx in code.items():
        mask = part2 == cidx
        if not mask.any():
            continue
        yy, xx = np.nonzero(mask)
        pad_ = 32 if n in SKIN else 64
        y0, y1, x0, x1 = max(yy.min() - pad_, 0), min(yy.max() + pad_ + 1, RES // 2), max(xx.min() - pad_, 0), min(xx.max() + pad_ + 1, RES // 2)
        M = mask[y0:y1, x0:x1]
        K = K2[y0:y1, x0:x1] * M
        Asum = A2[y0:y1, x0:x1] * M[..., None]
        Acol = Asum / np.maximum(K, 1e-6)[..., None]
        Kb = (K > 0).astype(np.float32)
        if n in SKIN:
            if Kb.sum() > 0:
                c = np.stack([ndimage.gaussian_filter(Acol[..., k] * Kb, 3) for k in range(3)], -1)
                w = ndimage.gaussian_filter(Kb, 3)
                near = np.where((w > 0.02)[..., None], c / np.maximum(w, 1e-9)[..., None], np.nan)
                dist = ndimage.distance_transform_edt(Kb == 0)
                ff = np.clip(dist / 10.0, 0, 1)
            else:
                near = np.full(Acol.shape, np.nan, np.float32)
                ff = np.ones(Kb.shape, np.float32)
            nanm = np.isnan(near[..., 0])
            if nanm.any() and (~nanm).any():
                _, (jy, jx) = ndimage.distance_transform_edt(nanm, return_indices=True)
                near = near[jy, jx]
            sub = near2[y0:y1, x0:x1]
            sub[M] = np.nan_to_num(near[M], nan=0.0)
            subf = f2[y0:y1, x0:x1]
            subf[M] = np.where(nanm[M], 1.0, ff[M])
            continue
        tone = skin_tone
        if n.startswith("eye"):
            tone = np.array([235.0, 235.0, 240.0])
            if Kb.sum():
                E_ = Acol[Kb > 0]
                l_ = E_ @ vl.LW
                m_ = (l_ >= np.percentile(l_, 70)) & (l_ <= np.percentile(l_, 97)) & ((E_.max(1) - E_.min(1)) < 40)
                if m_.sum() > 20:
                    tone = np.median(E_[m_], 0)
        elif n == "mouth":
            tone = np.array([150.0, 95.0, 95.0])
        elif n == "lid":
            tone = 0.75 * skin_tone
            if LID_UNSEEN_SKIN is not None:
                tone = LID_UNSEEN_SKIN * skin_tone
                sub = fill2[y0:y1, x0:x1]
                sub[M] = tone
                continue
        elif n not in SKIN and Kb.sum():
            tone = np.median(Acol[Kb > 0], 0)
        if Kb.sum() < 13:
            sub = fill2[y0:y1, x0:x1]
            sub[M] = tone
            continue
        filled = np.zeros_like(Acol)
        have = np.zeros(Kb.shape, bool)
        for sg in (1, 2, 4, 8, 16, 32):
            c = np.stack([ndimage.gaussian_filter(Acol[..., k] * Kb, sg) for k in range(3)], -1)
            w = ndimage.gaussian_filter(Kb, sg)
            new = (w > 0.02) & ~have
            filled[new] = c[new] / w[new][:, None]
            have |= new
        filled[~have] = tone
        dist = ndimage.distance_transform_edt(Kb == 0)
        fade = np.clip(dist / 40.0, 0, 1)[..., None]
        blend = (1 - fade) * filled + fade * tone
        sub = fill2[y0:y1, x0:x1]
        sub[M] = blend[M]
    skin2 = np.isin(part2, [code[n] for n in SKIN if n in code])
    other2 = (part2 >= 0) & ~skin2
    if skin2.any() and (~skin2).any():
        _, (ey, ex) = ndimage.distance_transform_edt(~skin2, return_indices=True)
        near2 = np.where(skin2[..., None], near2, near2[ey, ex])
        f2 = np.where(skin2, f2, f2[ey, ex])
        del ey, ex
    if other2.any() and (~other2).any():
        _, (ey, ex) = ndimage.distance_transform_edt(~other2, return_indices=True)
        fill2 = np.where(other2[..., None], fill2, fill2[ey, ex])
        del ey, ex
    del K2, A2, part2
    mcode = code.get("mouth", -99)
    for i0 in range(0, len(hidx), CHUNK):
        i1 = min(i0 + CHUNK, len(hidx))
        g = hidx[i0:i1]
        pc = pcf[i0:i1]
        un = src_t[i0:i1] == 0
        ys, xs = np.divmod(g, RES)
        skin = np.isin(pc, skin_codes)
        out = np.zeros((i1 - i0, 3))
        su = un & skin
        if su.any():
            f, b, _, _ = chunk_points(i0, i1)
            vf = (b[su][:, :, None] * Cv[F[f[su]]]).sum(1)
            nr = bilin2(near2, ys[su], xs[su])
            ff = bilin2(f2, ys[su], xs[su])[:, None]
            out[su] = (1 - ff) * nr + ff * vf
        ou = un & ~skin
        if ou.any():
            out[ou] = bilin2(fill2, ys[ou], xs[ou])
        mm = pc == mcode
        if mm.any():
            f, b, _, _ = chunk_points(i0, i1)
            uv_o = (b[mm][:, :, None] * uvf[f[mm]]).sum(1)
            tx = np.clip((uv_o[:, 0] % 1.0) * (MOUTH_TEX - 1), 0, MOUTH_TEX - 1).round().astype(int)
            ty = np.clip((1 - (uv_o[:, 1] % 1.0)) * (MOUTH_TEX - 1), 0, MOUTH_TEX - 1).round().astype(int)
            out[mm] = mouth_img[ty, tx]
        wr = un | mm
        atlas8.reshape(-1, 3)[g[wr]] = np.clip(out[wr], 0, 255).astype(np.uint8)
    del near2, f2, fill2, part4
    d = Path(out_dir) / stem
    d.mkdir(parents=True, exist_ok=True)
    atlas8.reshape(-1, 3)[margin_idx] = margin_col
    hit_m = hit.copy()
    hit_m.reshape(-1)[margin_idx] = True
    for k_ in (2, 1, 3):
        img_k = atlas8 if k_ == 2 else atlas8.copy()
        if k_ != 2:
            for gidx, cols8 in nose_store[k_] + margin_nose[k_]:
                img_k.reshape(-1, 3)[gidx] = cols8
        Image.fromarray(pad_islands(img_k, hit_m)).save(d / ("atlas.png" if k_ == 2 else f"atlas_nose{k_}.png"))
        if k_ != 2:
            del img_k
    if brow_src is not None:
        img_b = atlas8.copy()
        for gidx, cols8 in brow_store:
            img_b.reshape(-1, 3)[gidx] = cols8
        Image.fromarray(pad_islands(img_b, hit_m)).save(d / "atlas_brow.png")
        del img_b
    src_img = np.zeros((RES, RES, 3), np.uint8)
    src_full = np.where(src_t == 0, 3, src_t).astype(np.int64)
    src_img.reshape(-1, 3)[hidx] = np.array([[0, 0, 0], [40, 200, 60], [60, 120, 255], [230, 60, 60]], np.uint8)[src_full]
    Image.fromarray(src_img).save(d / "atlas_source.png")
    del src_img
    np.savez(d / "atlas_uv.npz", uv_faces=uv_faces.astype(np.float32))
    dens_t = dens[fidh]
    prec = {"res": RES, "charts": int(nchart), "patch_density_weight": PATCH_DENSITY, "route": route,
            "patches": {n: {"faces": int(len(fs)),
                            "mm_per_texel_coarse": {"median": round(float(np.nanmedian(dens[fs])), 3), "p95": round(float(np.nanpercentile(dens[fs], 95)), 3),
                                                    "max": round(float(np.nanmax(dens[fs])), 3)} if len(fs) else None}
                        for n, fs in patches.items()},
            "patch_texels_over_drawn_opening": int(open_t.sum()),
            "inked_texels": {"count": int(ink_t.sum()), "mm_per_texel_coarse_p50": round(float(np.nanmedian(dens_t[ink_t])), 3),
                             "p95": round(float(np.nanpercentile(dens_t[ink_t], 95)), 3), "max": round(float(np.nanmax(dens_t[ink_t])), 3)},
            "face_all": {"median": round(float(np.nanmedian(dens[pname == "face"])), 3), "p95": round(float(np.nanpercentile(dens[pname == "face"], 95)), 3)},
            "seen": round(float((src_t == 1).mean()), 3), "mirrored": round(float((src_t == 2).mean()), 3),
            "skin_tone": [round(float(v), 1) for v in skin_tone], "delit_scalp_texels": spec_n,
            "lines": C["rec"], "mouth": mouth_rec,
            "brow": (dict(brow_src["rec"], texels=int(sum(len(g_) for g_, _ in brow_store))) if brow_src is not None else None)}
    if SKIN_CLEAN:
        prec["skin_clean"] = "the layers' cover (where the standing eye sheets carry the ink) in the clean skin colour on every part"
    if EDGE_HALO:
        prec["edge_halo"] = {"refused_drawing_px": int(edge_halo.sum()), "within_px_of_the_face_or_neck_edge": EDGE_HALO_PX,
                             "brighter_than_skin_by": EDGE_HALO_LUM}
    (d / "patches.json").write_text(json.dumps({n: [int(v) for v in fs] for n, fs in patches.items()}))
    (d / "texture.json").write_text(json.dumps(prec, indent=1))
    print(stem, json.dumps({k_: prec[k_] for k_ in ("patches", "inked_texels", "face_all")}), flush=True)
    return prec


def vroid_texture(prim):
    """The base-colour texture of a primitive of VRoid's Face mesh, read straight from the glb (no full load)."""
    import io
    from vroidfit_morphs import read_glb, VRM
    g, b = read_glb(VRM)
    mesh = next(m for m in g["meshes"] if m.get("name") == "Face.baked")
    mat = g["materials"][mesh["primitives"][prim]["material"]]
    im = g["images"][g["textures"][mat["pbrMetallicRoughness"]["baseColorTexture"]["index"]]["source"]]
    bv = g["bufferViews"][im["bufferView"]]
    o = bv.get("byteOffset", 0)
    return np.asarray(Image.open(io.BytesIO(b[o:o + bv["byteLength"]])).convert("RGB"), np.float64)


def mouth_source(stems_tags, C, geo=None):
    """VRoid's FaceMouth texture, its texels seen through the neutral slit painted as --slit says: the
    local skin colour, the drawn mouth line's colour, or unpainted. With --slit line and
    --cavity-front the cavity's front takes the drawing at its front projection (geo = (V, F, part,
    uv_faces, pose)); returns (image, record).
    """
    mouth_img = vroid_texture(0)
    assert mouth_img.shape[0] == MOUTH_TEX
    if SLIT_COLOUR == "none":
        return mouth_img, {"slit": "none: VRoid's own cavity texture, unpainted (the slit closed in geometry)"}
    seen = mouth_neutral_texels(stems_tags)
    x0, y0, x1, y1 = C["rec"]["windows"]["mouth"]
    sl = (slice(y0 * vl.U, y1 * vl.U), slice(x0 * vl.U, x1 * vl.U))
    a = C["ink_a"][sl]
    img = C["img"][sl]
    if (a > 0.5).sum() > 10:
        cols = img[a > 0.5].reshape(-1, 3)
        l_ = cols @ vl.LW
        line_col = np.median(cols[l_ <= np.percentile(l_, 25)], 0) * 255.0
    else:
        line_col = np.array([90.0, 50.0, 50.0])
    skin_m = a < 0.05
    slit_col = np.median(img[skin_m].reshape(-1, 3), 0) * 255.0 if skin_m.sum() > 10 else line_col
    if SLIT_COLOUR == "line":
        slit_col = line_col
    mouth_img[seen] = slit_col
    if SLIT_COLOUR == "line" and geo is not None and CAVITY_FRONT:
        from vroidfit_mouth_slit import slit_loop
        Vg, Fg, partg, uvg, poseg = geo
        mf = np.nonzero(partg == 3)[0]
        fid, bary = raster_uv(uvg[mf] % 1.0, MOUTH_TEX)
        ys, xs = np.nonzero(fid >= 0)
        P3 = (bary[ys, xs].astype(np.float64)[:, :, None] * Vg[Fg[mf[fid[ys, xs]]]]).sum(1)
        xy, Vc = project_np(P3, poseg)
        _, Vcl = project_np(Vg[slit_loop(Fg, partg)], poseg)
        wx0, wy0, wx1, wy1 = C["rec"]["windows"]["mouth"]
        sel = ((Vc[:, 2] >= Vcl[:, 2].min() - 4.0 / 243.2) & (xy[:, 0] >= wx0 - 2) & (xy[:, 0] <= wx1 + 2)
               & (xy[:, 1] >= wy0 - 2) & (xy[:, 1] <= wy1 + 2))
        ys, xs, xy = ys[sel], xs[sel], xy[sel]
        fx, fy = (xy[:, 0] + 0.5) * vl.U - 0.5, (xy[:, 1] + 0.5) * vl.U - 0.5
        mouth_img[ys, xs] = np.stack([ndimage.map_coordinates(C["img"][..., c], [fy, fx], order=1, mode="nearest")
                                      for c in range(3)], 1) * 255.0
    rec = {"neutral_slit_texels": int(seen.sum()), "line_rgb": [round(float(v), 1) for v in line_col],
           "slit_rgb": [round(float(v), 1) for v in slit_col], "slit": "the local skin colour"}
    if SLIT_COLOUR == "line":
        rec["slit"] = "the drawn line's colour"
        if CAVITY_FRONT:
            rec["slit"] += "; the cavity's front (4 mm behind the slit, in the mouth window) the drawing at its front projection"
    if NORMALS_SKIP_CAVITY:
        rec["texel_normals"] = "vertex normals without the mouth cavity's faces (--normals-skip-cavity)"
    if MOUTH_PATCH_DENSITY != PATCH_DENSITY:
        rec["mouth_patch_density_weight"] = MOUTH_PATCH_DENSITY
    return mouth_img, rec


def layer_cover(stem, layers_dir, pose, H, W):
    """Boolean mask of where the VRoid line layers (rest, non-symmetrized) cover the drawing: their triangles
    rasterised in the crop frame at U x (module3_vroid_rig/vroidfit_layers.py writes layers.npz). With
    --skin-clean the layer script's own layer_cover.npy: only where the standing sheets carry the ink.
    """
    if SKIN_CLEAN:
        bits = np.load(Path(layers_dir) / stem / "layer_cover.npy")
        return np.unpackbits(bits)[:H * vl.U * W * vl.U].reshape(H * vl.U, W * vl.U).astype(bool)
    L = np.load(Path(layers_dir) / stem / "layers.npz")
    from PIL import ImageDraw
    cov = np.zeros((H * vl.U, W * vl.U), bool)
    for nm in ("eyeline", "eyelash"):
        V_, F_ = L[f"{nm}_V"].astype(np.float64), L[f"{nm}_F"]
        xy, Vc = project_np(V_.astype(np.float32), pose)
        fn = np.cross(Vc[F_[:, 1]] - Vc[F_[:, 0]], Vc[F_[:, 2]] - Vc[F_[:, 0]])
        nz = fn[:, 2] / np.maximum(np.linalg.norm(fn, axis=1), 1e-12)
        im = Image.new("L", (W * vl.U, H * vl.U), 0)
        dr = ImageDraw.Draw(im)
        P = (xy + 0.5) * vl.U - 0.5
        for f in F_[np.abs(nz) > 0.05]:
            dr.polygon([tuple(P[i]) for i in f], fill=255)
        cov |= ndimage.binary_erosion(np.asarray(im) > 0, iterations=vl.U)
    return cov


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stems", nargs="*", default=["AN_A01"])
    ap.add_argument("--asm-dir", required=True)
    ap.add_argument("--m3-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--route", default="a", choices=("a", "b"))
    ap.add_argument("--layers", default=None, help="route b: directory with <stem>/layers.npz (with --skin-clean: <stem>/layer_cover.npy)")
    ap.add_argument("--brow", action="store_true", help="also write atlas_brow.png: the atlas with the brows painted in (route a)")
    ap.add_argument("--slit", default="skin", choices=("skin", "line", "none"),
                    help="mouth texels seen through the neutral slit: skin = local skin colour, line = the drawn line's colour, none = unpainted")
    ap.add_argument("--mouth-tags", default="final5,final5_sym",
                    help="tags whose neutral slits decide which mouth texels are seen (comma list)")
    ap.add_argument("--normals-skip-cavity", action="store_true",
                    help="compute the texels' normals without the mouth cavity's faces")
    ap.add_argument("--mouth-patch-density", type=float, default=PATCH_DENSITY,
                    help="the mouth patch's packing weight (default: the weight of the other patches)")
    ap.add_argument("--cavity-front", action="store_true",
                    help="with --slit line: the cavity's front (within 4 mm behind the slit) takes the drawing at its front projection")
    ap.add_argument("--lid-unseen-skin", type=float, default=None, help="the lid lining's unseen texels take F x the skin tone (default: filled "
                                                                        "from the seen texels)")
    ap.add_argument("--patch-skin-nz", type=float, default=None, help="minimum normal z for plain skin in the eye patches to take the drawing "
                                                                      "(default: 0, any camera-facing texel)")
    ap.add_argument("--skin-clean-lid", action="store_true", help="with --skin-clean: the lid lining inside the drawn openings also takes the clean "
                                                                  "skin colour where covered")
    ap.add_argument("--skin-clean", action="store_true",
                    help="route b: where the standing sheets carry the ink (layer_cover.npy) every part takes the clean skin colour")
    ap.add_argument("--edge-halo", action="store_true",
                    help="refuse the drawn outline's pale inner halo: pixels near the face / neck edge that are brighter than the skin")
    args = ap.parse_args()
    global SLIT_COLOUR, NORMALS_SKIP_CAVITY, MOUTH_PATCH_DENSITY, CAVITY_FRONT, SKIN_CLEAN, EDGE_HALO, SKIN_CLEAN_LID
    SKIN_CLEAN_LID = args.skin_clean_lid
    global PATCH_SKIN_NZ, LID_UNSEEN_SKIN
    LID_UNSEEN_SKIN = args.lid_unseen_skin
    PATCH_SKIN_NZ = args.patch_skin_nz
    CAVITY_FRONT = args.cavity_front
    SKIN_CLEAN = args.skin_clean
    EDGE_HALO = args.edge_halo
    SLIT_COLOUR = args.slit
    NORMALS_SKIP_CAVITY = args.normals_skip_cavity
    MOUTH_PATCH_DENSITY = args.mouth_patch_density
    for s in args.stems:
        stem = vc.stem_of(s)
        run(stem, args.asm_dir, args.m3_dir, args.out, route=args.route, layers_dir=args.layers, brow=args.brow,
            mouth_tags=[(t, stem) for t in args.mouth_tags.split(",") if t])


if __name__ == "__main__":
    main()
