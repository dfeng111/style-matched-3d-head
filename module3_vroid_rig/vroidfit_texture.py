"""vroidfit: one UV texture for the assembled head (face, skull, ears, neck, mouth, eyeballs) from the drawing.

Every part keeps VRoid's own UV islands (the eyeballs their front projection), repacked by xatlas into one
2048 x 2048 atlas. Each texel is seen (its surface point, projected through the fitted pose, is visible in the
drawing on a pixel of its own kind), mirrored (from its mirror point, x -> -x) or filled within its part; the
drawn scalp highlight is replaced by the fill.

Writes <out>/<stem>/: atlas.png, atlas_source.png, atlas_uv.npz, head_textured.glb, texture.json
Usage: python module3_vroid_rig/vroidfit_texture.py --asm-dir <asm> --m3-dir <m3> --out <tex> <stem>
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
from m4_eyes import pose_tensors, project_np  # noqa: E402

RES = 2048
SHINE_DRAWN, SHINE_TEXEL = 12, 20
INK, INK_NEAR_EYE = 0.8, 0.2
DENSITY = {"face": 2.0, "skull": 1.0, "ear": 2.0, "neck": 1.0, "mouth": 1.0, "eye_L": 3.0, "eye_R": 3.0, "lid": 0.5}
SKIN19 = (1, 2, 3, 10, 11, 12, 13, 17)
ALLOW = {"face": SKIN19 + (4, 5), "skull": SKIN19, "ear": (1, 7, 8), "neck": (1, 14), "mouth": (11, 12, 13, 1)}


def corner_mesh(V, F, uvf, names):
    """Split vertices along UV seams: one vertex per (row, uv) pair. Returns positions, faces, uvs
    and each split vertex's row of V.
    """
    key = np.concatenate([F.reshape(-1, 1).astype(np.float64), np.round(uvf.reshape(-1, 2) * 1e6)], 1)
    uq, inv = np.unique(key, axis=0, return_inverse=True)
    rows = uq[:, 0].astype(np.int64)
    uv = uq[:, 1:] / 1e6
    return V[rows], inv.reshape(F.shape), uv.astype(np.float32), rows


def pack(Vc, Fc, uvc, fname):
    """xatlas repack of the input UV islands into one atlas; per-part texel density (DENSITY) by scaling the
    positions. Returns (vmap, faces, uvs).
    """
    scale = np.ones(len(Vc))
    for n, k in DENSITY.items():
        verts = np.unique(Fc[fname == n])
        scale[verts] = k
    atlas = xatlas.Atlas()
    atlas.add_mesh((Vc * scale[:, None]).astype(np.float32), Fc.astype(np.uint32), uvs=uvc.astype(np.float32))
    co = xatlas.ChartOptions()
    co.use_input_mesh_uvs = True
    po = xatlas.PackOptions()
    po.resolution = RES
    po.padding = 4
    po.bilinear = True
    atlas.generate(co, po)
    vmap, idx, uv = atlas[0]
    return vmap, idx.reshape(-1, 3), uv


def raster_uv(uv_faces, res):
    """For every texel: the face id and barycentrics (CPU, per-triangle bounding boxes)."""
    fid = np.full((res, res), -1, np.int64)
    bary = np.zeros((res, res, 3), np.float32)
    P = uv_faces * res
    P[..., 1] = res - P[..., 1]
    for i, tri in enumerate(P):
        (xa, ya), (xb, yb), (xc, yc) = tri
        area = (xb - xa) * (yc - ya) - (yb - ya) * (xc - xa)
        if abs(area) < 1e-12:
            continue
        x0, x1 = max(int(np.floor(min(xa, xb, xc))) - 1, 0), min(int(np.ceil(max(xa, xb, xc))) + 1, res - 1)
        y0, y1 = max(int(np.floor(min(ya, yb, yc))) - 1, 0), min(int(np.ceil(max(ya, yb, yc))) + 1, res - 1)
        X, Y = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5)
        wa = ((xb - X) * (yc - Y) - (yb - Y) * (xc - X)) / area
        wb = ((X - xa) * (yc - ya) - (Y - ya) * (xc - xa)) / area
        wc = 1 - wa - wb
        inside = (wa >= -0.02) & (wb >= -0.02) & (wc >= -0.02)
        sub = fid[y0:y1 + 1, x0:x1 + 1]
        upd = inside & (sub < 0)
        sub[upd] = i
        bary[y0:y1 + 1, x0:x1 + 1][upd] = np.stack([wa[upd], wb[upd], wc[upd]], 1)
    return fid, bary


def depth_map(xy, z, F, size):
    """Front-most camera-space z (toward the viewer) per crop pixel."""
    D = np.full(size, -np.inf)
    for f in F:
        (xa, ya), (xb, yb), (xc, yc) = xy[f]
        area = (xb - xa) * (yc - ya) - (yb - ya) * (xc - xa)
        if abs(area) < 1e-9:
            continue
        x0, x1 = max(int(np.floor(min(xa, xb, xc))), 0), min(int(np.ceil(max(xa, xb, xc))), size[1] - 1)
        y0, y1 = max(int(np.floor(min(ya, yb, yc))), 0), min(int(np.ceil(max(ya, yb, yc))), size[0] - 1)
        if x1 < x0 or y1 < y0:
            continue
        X, Y = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5)
        wa = ((xb - X) * (yc - Y) - (yb - Y) * (xc - X)) / area
        wb = ((X - xa) * (yc - ya) - (Y - ya) * (xc - xa)) / area
        wc = 1 - wa - wb
        ins = (wa >= 0) & (wb >= 0) & (wc >= 0)
        zz = wa * z[f[0]] + wb * z[f[1]] + wc * z[f[2]]
        sub = D[y0:y1 + 1, x0:x1 + 1]
        upd = ins & (zz > sub)
        sub[upd] = zz[upd]
    return D


def push_pull(img, w, levels=9):
    """Fill unknown texels (w = 0) from known ones by a pyramid push-pull (normalised convolution)."""
    pyr = [(img * w[..., None], w.astype(np.float64))]
    for _ in range(levels):
        c, ww = pyr[-1]
        h, wd = c.shape[0] // 2 * 2, c.shape[1] // 2 * 2
        c2 = c[:h, :wd].reshape(h // 2, 2, wd // 2, 2, 3).sum((1, 3))
        w2 = ww[:h, :wd].reshape(h // 2, 2, wd // 2, 2).sum((1, 3))
        pyr.append((c2, w2))
    c, ww = pyr[-1]
    out = c / np.maximum(ww, 1e-9)[..., None]
    for c, ww in pyr[-2::-1]:
        up = np.repeat(np.repeat(out, 2, 0), 2, 1)
        up = np.pad(up, ((0, c.shape[0] - up.shape[0]), (0, c.shape[1] - up.shape[1]), (0, 0)), mode="edge")
        known = ww > 0
        cur = np.where(known[..., None], c / np.maximum(ww, 1e-9)[..., None], up)
        out = cur
    return out


def run(stem, asm_dir, m3_dir, out_dir, uv_from=None, eyes_into=None):
    """Bake one stem's texture atlas from the drawing and write it with its glbs and texture.json
    to out_dir/<stem>. uv_from: reuse that tex dir's atlas_uv.npz (no repack); eyes_into:
    write only the eyeballs' texels (and their own gutter) into that tex dir's atlas.png,
    every other pixel kept byte for byte.
    """
    z = np.load(Path(asm_dir) / stem / "asm.npz", allow_pickle=True)
    V, F, part, uvf, pname = z["V"].astype(np.float64), z["F"], z["part"], z["uv_faces"], z["part_name"].astype(str)
    params = json.loads((Path(m3_dir) / stem / "params.json").read_text())
    pose = pose_tensors(params)
    if uv_from:
        uv_faces = np.load(Path(uv_from) / stem / "atlas_uv.npz")["uv_faces"].astype(np.float64)
        _, Fa, uva, rows_a = corner_mesh(V, F, uv_faces, pname)
    else:
        Vc_, Fc, uvc, rows = corner_mesh(V, F, uvf, pname)
        vmap, Fa, uva = pack(Vc_, Fc, uvc, pname)
        rows_a = rows[vmap]
        uv_faces = uva[Fa]
        assert np.array_equal(rows_a[Fa], F), "xatlas changed the face order"
    fid, bary = raster_uv(uv_faces.astype(np.float64), RES)
    hit = fid >= 0
    Fh = F[fid[hit]]
    Pt = (bary[hit][:, :, None] * V[Fh]).sum(1)
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    vn = np.zeros_like(V)
    for k in range(3):
        np.add.at(vn, F[:, k], fn)
    vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-12)
    Nt = (bary[hit][:, :, None] * vn[Fh]).sum(1)
    Nt /= np.maximum(np.linalg.norm(Nt, axis=1, keepdims=True), 1e-12)
    names_t = pname[fid[hit]]
    rgba = np.asarray(Image.open(vc.M0 / f"{stem}.png").convert("RGBA"), np.float32)
    rgb, alpha = rgba[..., :3], rgba[..., 3] / 255.0
    H, W = alpha.shape
    p19 = np.asarray(Image.open(vc.M1 / f"{stem}_parse19.png"))
    mk = vc.load_marks(stem, frame="crop")
    open_m = vc.poly_mask(mk["opening"][-1], (H, W)) | vc.poly_mask(mk["opening"][1], (H, W))
    xy_v, Vcam = project_np(V.astype(np.float32), pose)
    D = depth_map(xy_v, Vcam[:, 2], F[part != 3], (H, W))

    lum_img = rgb @ np.array([0.299, 0.587, 0.114])
    skin_lum = float(np.median(lum_img[(p19 == 1) & (alpha > 0.5)]))
    line = ndimage.binary_dilation(lum_img < 0.62 * skin_lum, iterations=1)
    eyezone = ndimage.binary_dilation(np.isin(p19, (2, 3, 4, 5)), iterations=6)
    Pm = mk["points"]
    eye_row = float(np.mean([Pm[n][1] for n in ("eye_outer_L", "eye_inner_L", "eye_outer_R", "eye_inner_R")]))
    face_h_c = float(Pm["chin_bottom_center"][1]) - eye_row
    rows_c = np.arange(H)[:, None]
    shine = ndimage.binary_dilation((lum_img > skin_lum + SHINE_DRAWN) & (rows_c < eye_row - 0.3 * face_h_c) & (alpha > 0.5), iterations=5)
    gate = {}
    for n, allow in ALLOW.items():
        g = np.isin(p19, allow) & (alpha > 0.5)
        g = ndimage.binary_erosion(g, iterations=2 if n == "ear" else 3)
        if n in ("face", "skull", "neck", "mouth"):
            g &= ~line | eyezone
        if n in ("face", "skull"):
            g &= ~shine
        gate[n] = g & ~open_m
    NZ_MIN = {"face": 0.45, "skull": 0.45, "neck": 0.45, "mouth": 0.25, "ear": 0.12, "eye_L": 0.12, "eye_R": 0.12}

    def sample(P, N, names):
        xy, Pc = project_np(P.astype(np.float32), pose)
        _, Pn = project_np((P + N).astype(np.float32), pose)
        nz = Pn[:, 2] - Pc[:, 2]
        x, y = np.round(xy[:, 0]).astype(int), np.round(xy[:, 1]).astype(int)
        inb = (x >= 0) & (x < W) & (y >= 0) & (y < H)
        ok = inb.copy()
        xi, yi = np.clip(x, 0, W - 1), np.clip(y, 0, H - 1)
        ok &= nz > np.array([NZ_MIN.get(n, 0.25) for n in names])
        ok &= Pc[:, 2] >= D[yi, xi] - 0.006
        ok &= alpha[yi, xi] > 0.5
        in_open = open_m[yi, xi]
        eye = np.char.startswith(names, "eye")
        good = np.zeros(len(P), bool)
        for n in ALLOW:
            m = names == n
            good[m] = gate[n][yi[m], xi[m]]
        good[eye] = in_open[eye]
        ok &= good
        col = np.zeros((len(P), 3), np.float32)
        col[ok] = rgb[yi[ok], xi[ok]]
        return ok, col

    seen, col = sample(Pt, Nt, names_t)
    mirror_ok, mcol = sample(Pt * np.array([-1.0, 1, 1]), Nt * np.array([-1.0, 1, 1]), names_t)
    mir = ~seen & mirror_ok
    src = np.zeros(len(Pt), np.int64)
    src[seen], src[mir] = 1, 2
    col[mir] = mcol[mir]
    lum = col @ np.array([0.299, 0.587, 0.114])
    fs = (names_t == "face") & (src > 0)
    lo, hi = np.percentile(lum[fs], [30, 90])
    skin_tone = np.median(col[fs & (lum >= lo) & (lum <= hi)], 0)
    eye_y_c = float(np.mean([V[r, 1].mean() for r in (np.load(vc.TPL)["eye_rim_xneg"], np.load(vc.TPL)["eye_rim_xpos"])]))
    spec = np.isin(names_t, ["face", "skull"]) & (src > 0) & (Pt[:, 1] > eye_y_c + 0.12) & (lum > np.median(lum[fs]) + SHINE_TEXEL)
    src[spec] = 0
    delit = int(spec.sum())
    SKIN = ("face", "skull", "ear", "neck")
    known_t = src > 0
    rim_c = np.array([V[r].mean(0) for r in (np.load(vc.TPL)["eye_rim_xneg"], np.load(vc.TPL)["eye_rim_xpos"])])
    near_eye = np.linalg.norm(Pt[:, None, :] - rim_c[None], axis=2).min(1) < INK_NEAR_EYE
    ink = known_t & np.isin(names_t, SKIN) & near_eye & (lum < INK * float(np.median(lum[fs & (lum >= lo) & (lum <= hi)])))
    acc = np.zeros((len(V), 3))
    wsum = np.zeros(len(V))
    kt = np.nonzero(known_t & np.isin(names_t, SKIN) & ~ink)[0]
    for k in range(3):
        np.add.at(acc, Fh[kt, k], bary[hit][kt, k][:, None] * col[kt])
        np.add.at(wsum, Fh[kt, k], bary[hit][kt, k])
    skinF = F[np.isin(pname, SKIN)]
    sv = np.unique(skinF)
    fixed = sv[wsum[sv] >= 20.0]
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
    vert_fill = (bary[hit][:, :, None] * Cv[Fh]).sum(1)
    atlas = np.zeros((RES, RES, 3))
    known_img = np.zeros((RES, RES))
    ys_h, xs_h = np.nonzero(hit)
    atlas[ys_h, xs_h] = col
    known_img[ys_h, xs_h] = (src > 0)
    vfill_img = np.zeros_like(atlas)
    vfill_img[ys_h, xs_h] = vert_fill
    out_img = np.zeros_like(atlas)
    for n in np.unique(names_t):
        if n in SKIN:
            m_t = names_t == n
            mask = np.zeros((RES, RES), bool)
            mask[ys_h[m_t], xs_h[m_t]] = True
            kn = known_img * mask
            yy, xx = np.nonzero(mask)
            y0, y1, x0, x1 = max(yy.min() - 32, 0), min(yy.max() + 33, RES), max(xx.min() - 32, 0), min(xx.max() + 33, RES)
            A_, K, M = atlas[y0:y1, x0:x1], kn[y0:y1, x0:x1], mask[y0:y1, x0:x1]
            VF = vfill_img[y0:y1, x0:x1]
            if K.sum() > 0:
                c = np.stack([ndimage.gaussian_filter(A_[..., k] * K, 3) for k in range(3)], -1)
                w = ndimage.gaussian_filter(K, 3)
                near = np.where((w > 0.02)[..., None], c / np.maximum(w, 1e-9)[..., None], VF)
                dist = ndimage.distance_transform_edt(K == 0)
                f = np.clip(dist / 10.0, 0, 1)[..., None]
                blend = np.where((K > 0)[..., None], A_, (1 - f) * near + f * VF)
            else:
                blend = VF
            sub = out_img[y0:y1, x0:x1]
            sub[M] = blend[M]
            continue
        m_t = names_t == n
        mask = np.zeros((RES, RES), bool)
        mask[ys_h[m_t], xs_h[m_t]] = True
        kn = known_img * mask
        tone = skin_tone if n in ("face", "skull", "neck", "ear", "mouth") else (np.median(atlas[kn > 0], 0) if kn.sum() else skin_tone)
        if n.startswith("eye"):
            tone = np.array([235.0, 235.0, 240.0])
            if kn.sum():
                E_ = atlas[kn > 0]
                l_ = E_ @ np.array([0.299, 0.587, 0.114])
                m_ = (l_ >= np.percentile(l_, 70)) & (l_ <= np.percentile(l_, 97)) & ((E_.max(1) - E_.min(1)) < 40)
                if m_.sum() > 20:
                    tone = np.median(E_[m_], 0)
        if n == "mouth":
            tone = np.array([150.0, 95.0, 95.0])
        if n == "lid":
            tone = 0.75 * skin_tone
        if kn.sum() < 50:
            out_img[mask] = tone
            continue
        yy, xx = np.nonzero(mask)
        y0, y1, x0, x1 = max(yy.min() - 64, 0), min(yy.max() + 65, RES), max(xx.min() - 64, 0), min(xx.max() + 65, RES)
        A, K, M = atlas[y0:y1, x0:x1], kn[y0:y1, x0:x1], mask[y0:y1, x0:x1]
        filled = np.zeros_like(A)
        have = np.zeros(K.shape, bool)
        for sg in (2, 4, 8, 16, 32):
            c = np.stack([ndimage.gaussian_filter(A[..., k] * K, sg) for k in range(3)], -1)
            w = ndimage.gaussian_filter(K, sg)
            new = (w > 0.02) & ~have
            filled[new] = c[new] / w[new][:, None]
            have |= new
        filled[~have] = tone
        dist = ndimage.distance_transform_edt(K == 0)
        fade = np.clip(dist / 40.0, 0, 1)[..., None]
        blend = np.where((K > 0)[..., None], A, (1 - fade) * filled + fade * tone)
        sub = out_img[y0:y1, x0:x1]
        sub[M] = blend[M]
    try:
        G = trimesh.load(str(vc.ROOT / "third_party" / "vroid_base_female" / "Base_Female.vrm"), file_type="glb", force="scene", process=False).geometry
        mouth_img = np.asarray(G["Face.baked"].visual.material.baseColorTexture.convert("RGB"), np.float64)
        mt = names_t == "mouth"
        if mt.any():
            uv_o = (bary[hit][mt][:, :, None] * uvf[fid[hit][mt]]).sum(1)
            th_, tw_ = mouth_img.shape[:2]
            tx = np.clip((uv_o[:, 0] % 1.0) * (tw_ - 1), 0, tw_ - 1).round().astype(int)
            ty = np.clip((1 - (uv_o[:, 1] % 1.0)) * (th_ - 1), 0, th_ - 1).round().astype(int)
            out_img[ys_h[mt], xs_h[mt]] = mouth_img[ty, tx]
    except Exception as exc:
        print("mouth texture skipped:", exc)
    src_full = src.copy()
    src_full[src_full == 0] = 3
    img = out_img.copy()
    dist_p, (iy, ix) = ndimage.distance_transform_edt(~hit, return_indices=True)
    pad = ~hit & (dist_p <= 8)
    img[pad] = out_img[iy[pad], ix[pad]]
    d = Path(out_dir) / stem
    d.mkdir(parents=True, exist_ok=True)
    vis = np.zeros((RES, RES, 3), np.uint8)
    vis[ys_h, xs_h] = np.array([[0, 0, 0], [40, 200, 60], [60, 120, 255], [230, 60, 60]])[src_full]
    eyes_rec = None
    if eyes_into:
        own = np.zeros((RES, RES), bool)
        eye_t = np.char.startswith(names_t, "eye")
        own[ys_h[eye_t], xs_h[eye_t]] = True
        new = own | (pad & own[iy, ix])
        base = np.asarray(Image.open(Path(eyes_into) / stem / "atlas.png").convert("RGB"))
        mine = np.clip(img, 0, 255).astype(np.uint8)
        eyes_rec = {"from": str(Path(eyes_into) / stem / "atlas.png"), "pixels_replaced": int(new.sum()),
                    "pixels_changed": int((np.any(mine != base, 2) & new).sum()),
                    "full_rebake_differs_outside_eyes": int((np.any(mine != base, 2) & ~new).sum())}
        img = np.where(new[..., None], mine, base).astype(np.float64)
        vis = np.where(new[..., None], vis, np.asarray(Image.open(Path(eyes_into) / stem / "atlas_source.png").convert("RGB")))
    Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).save(d / "atlas.png")
    Image.fromarray(vis.astype(np.uint8)).save(d / "atlas_source.png")
    np.savez(d / "atlas_uv.npz", uv_faces=uv_faces.astype(np.float32))
    from vroidfit_render import subdivide_skin, vertex_normals
    bowl = "eye_surface" in z.files
    if bowl:
        import vroidfit_bowl as vb
    vis_t = trimesh.visual.TextureVisuals(uv=uva, image=Image.open(d / "atlas.png"))
    mt = trimesh.Trimesh(V[rows_a], Fa, visual=vis_t, process=False)
    if bowl:
        mt.vertex_normals = vb.eye_normals(vertex_normals(V, F), V, F, pname)[rows_a]
    mt.export(d / "head_textured.glb")
    V2, F2, _, uv2 = subdivide_skin(V, F, part, uv_faces.astype(np.float64))
    key = np.concatenate([F2.reshape(-1, 1).astype(np.float64), np.round(uv2.reshape(-1, 2) * 1e6)], 1)
    uq, inv = np.unique(key, axis=0, return_inverse=True)
    vis_s = trimesh.visual.TextureVisuals(uv=uq[:, 1:] / 1e6, image=Image.open(d / "atlas.png"))
    ms = trimesh.Trimesh(V2[uq[:, 0].astype(np.int64)], inv.reshape(F2.shape), visual=vis_s, process=False)
    if bowl:
        ms.vertex_normals = vb.eye_normals(vertex_normals(V2, F2), V, F, pname)[uq[:, 0].astype(np.int64)]
    ms.export(d / "head_textured_smooth.glb")
    rec = {"stem": stem, "atlas": RES, "texels": int(hit.sum()), "utilization": round(float(hit.mean()), 3),
           "seen": round(float((src == 1).mean()), 3), "mirrored": round(float((src == 2).mean()), 3),
           "filled": round(float((src == 0).mean()), 3), "delit_scalp_texels": delit,
           "per_part_seen": {n: round(float((src[names_t == n] == 1).mean()), 3) for n in np.unique(names_t)}}
    if uv_from:
        rec["uv_from"] = str(Path(uv_from) / stem / "atlas_uv.npz")
    if eyes_rec:
        rec["eyes_only"] = eyes_rec
    (d / "texture.json").write_text(json.dumps(rec, indent=1))
    print(json.dumps(rec), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stems", nargs="*", default=["AN_A01"])
    ap.add_argument("--asm-dir", required=True)
    ap.add_argument("--m3-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--uv-from", default=None, help="a tex dir whose atlas_uv.npz is reused (no repack)")
    ap.add_argument("--eyes-into", default=None, help="a tex dir whose atlas.png keeps every pixel but the eyeballs' own")
    args = ap.parse_args()
    for s in args.stems:
        run(vc.stem_of(s), args.asm_dir, args.m3_dir, args.out, uv_from=args.uv_from, eyes_into=args.eyes_into)


if __name__ == "__main__":
    main()
