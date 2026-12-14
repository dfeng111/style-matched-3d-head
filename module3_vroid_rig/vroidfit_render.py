"""Grey-model and textured renders of the assembled heads: one camera and one light set for every head (front /
45 degrees / side), CPU only (numpy z-buffer with per-pixel interpolated normals, 3x supersampling).

The head is rendered in its canonical frame (upright, the fitted pose removed) by a long-lens camera with key,
fill and rim lights attached to it, Lambert + a little Blinn-Phong, on a grey background. The skin parts are
Loop-subdivided once on the welded topology.

Usage: python module3_vroid_rig/vroidfit_render.py --asm-dir <tag>/asm [--texture <dir>] [stems]
Writes <asm-dir>/<stem>/grey_<view>.png, or tex_<view>.png beside <dir>/<stem>/atlas.png + atlas_uv.npz.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / _d) for _d in ("module1_perception", "module2_vroid_fitter", "module3_vroid_rig", "module4_skin_bake", "evaluation") if str(Path(__file__).resolve().parents[1] / _d) not in sys.path]
import vroidfit_common as vc  # noqa: E402
from render_mesh import loop_subdivide  # noqa: E402

VIEWS = {"front": 0.0, "45": 45.0, "side": 90.0}
BG = np.array([240.0, 240.0, 240.0])


def vertex_normals(V, F):
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    n = np.zeros_like(V)
    for k in range(3):
        np.add.at(n, F[:, k], fn)
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


SUBDIV_PARTS = (0, 4, 5, 6)
CREASE_PART = 6


def loop_subdivide_crease(V, F, crease):
    """One Loop subdivision step (the rules of render_mesh.loop_subdivide) where the edges in `crease` (sorted
    pairs) are treated like boundary edges: midpoint odd vertices, 3/4 v + 1/8 (two sharp neighbours) for a
    vertex on exactly two sharp edges, corners (> 2) kept in place, a single sharp edge (a dart) smooth.
    """
    V, F = np.asarray(V, float), np.asarray(F)
    E = np.sort(F[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1)
    Eu, inv, cnt = np.unique(E, axis=0, return_inverse=True, return_counts=True)
    inv = inv.reshape(len(F), 3)
    sharp = cnt == 1
    if len(crease):
        key = Eu[:, 0].astype(np.int64) * (len(V) + 1) + Eu[:, 1]
        ck = np.sort(np.asarray(crease), 1)
        sharp |= np.isin(key, ck[:, 0].astype(np.int64) * (len(V) + 1) + ck[:, 1])
    opp = np.zeros((len(Eu), V.shape[1]))
    np.add.at(opp, inv.ravel(), V[F[:, [2, 0, 1]].ravel()])
    ends = V[Eu[:, 0]] + V[Eu[:, 1]]
    V_edge = np.where(sharp[:, None], 0.5 * ends, 0.375 * ends + 0.125 * opp)
    n = np.bincount(Eu.ravel(), minlength=len(V))
    nb = np.zeros_like(V)
    np.add.at(nb, Eu[:, 0], V[Eu[:, 1]])
    np.add.at(nb, Eu[:, 1], V[Eu[:, 0]])
    beta = np.where(n == 3, 3.0 / 16.0, 3.0 / (8.0 * np.maximum(n, 1)))
    V_in = (1 - n * beta)[:, None] * V + beta[:, None] * nb
    se = Eu[sharp]
    bn = np.zeros_like(V)
    np.add.at(bn, se[:, 0], V[se[:, 1]])
    np.add.at(bn, se[:, 1], V[se[:, 0]])
    scount = np.bincount(se.ravel(), minlength=len(V))
    V_even = np.where((scount == 2)[:, None], 0.75 * V + 0.125 * bn, np.where((scount > 2)[:, None], V, V_in))
    e = inv + len(V)
    F2 = np.concatenate([np.stack([F[:, 0], e[:, 0], e[:, 2]], 1), np.stack([F[:, 1], e[:, 1], e[:, 0]], 1),
                         np.stack([F[:, 2], e[:, 2], e[:, 1]], 1), np.stack([e[:, 0], e[:, 1], e[:, 2]], 1)])
    return np.concatenate([V_even, V_edge]), F2


def subdivide_skin(V, F, part, uvf=None):
    """Loop-subdivide the skin parts (ids 0, 4, 5, 6: face / skull, ear, neck and lid sleeve, on welded rows)
    once, the eye rims kept sharp; the mouth and the eyeballs stay. Returns V2, F2, part2 (and per-corner
    UVs, linearly split, when given).
    """
    skin = np.isin(part, SUBDIV_PARTS)
    Fs = F[skin]
    used, inv = np.unique(Fs, return_inverse=True)
    Fl = inv.reshape(Fs.shape)
    ps = part[skin]
    crease = np.zeros((0, 2), np.int64)
    if (ps == CREASE_PART).any() and (ps != CREASE_PART).any():
        def edges(Fx):
            return np.unique(np.sort(np.concatenate([Fx[:, [0, 1]], Fx[:, [1, 2]], Fx[:, [2, 0]]]), 1), axis=0)
        ea, eb = edges(Fl[ps == CREASE_PART]), edges(Fl[ps != CREASE_PART])
        ka = ea[:, 0] * (len(used) + 1) + ea[:, 1]
        kb = eb[:, 0] * (len(used) + 1) + eb[:, 1]
        crease = ea[np.isin(ka, kb)]
    Vs, Fs2 = loop_subdivide_crease(V[used], Fl, crease)
    off = len(V)
    V2 = np.concatenate([V, Vs])
    F_out = [F[~skin], Fs2 + off]
    P_out = [part[~skin], np.tile(part[skin], 4)]
    if uvf is None:
        return V2, np.concatenate(F_out), np.concatenate(P_out), None
    a, b, c = uvf[skin][:, 0], uvf[skin][:, 1], uvf[skin][:, 2]
    ab, bc, ca = 0.5 * (a + b), 0.5 * (b + c), 0.5 * (c + a)
    ch = np.concatenate([np.stack([a, ab, ca], 1), np.stack([b, bc, ab], 1), np.stack([c, ca, bc], 1), np.stack([ab, bc, ca], 1)])
    return V2, np.concatenate(F_out), np.concatenate(P_out), np.concatenate([uvf[~skin], ch])


def look(yaw_deg, dist=9.33, target=(0.0, -0.18, 0.0), elev_deg=0.0):
    """Camera rotation (rows: right, up, back) and position; the head turns its face toward image-left by yaw."""
    t = math.radians(yaw_deg)
    e = math.radians(elev_deg)
    pos = np.array(target) + dist * np.array([math.sin(t) * math.cos(e), math.sin(e), math.cos(t) * math.cos(e)])
    back = (pos - np.array(target)) / np.linalg.norm(pos - np.array(target))
    right = np.cross([0.0, 1.0, 0.0], back)
    right /= np.linalg.norm(right)
    up = np.cross(back, right)
    return np.stack([right, up, back]), pos


def rasterise(V, F, N, size, R, pos, fov_deg=10.0, attrs=None):
    """Perspective z-buffer: per pixel the front-most face, its barycentrics, the interpolated normal and any
    extra per-corner attributes (attrs: (F, 3, k)).
    """
    Vc = (V - pos) @ R.T
    f = 0.5 * size / math.tan(math.radians(fov_deg) / 2)
    zc = -Vc[:, 2]
    x = Vc[:, 0] / zc * f + size / 2
    y = size / 2 - Vc[:, 1] / zc * f
    zbuf = np.full((size, size), np.inf)
    fid = np.full((size, size), -1, np.int64)
    bary = np.zeros((size, size, 3))
    for i, (a, b, c) in enumerate(F):
        xa, xb, xc, ya, yb, yc = x[a], x[b], x[c], y[a], y[b], y[c]
        area = (xb - xa) * (yc - ya) - (yb - ya) * (xc - xa)
        if abs(area) < 1e-12:
            continue
        x0, x1 = max(int(math.floor(min(xa, xb, xc))), 0), min(int(math.ceil(max(xa, xb, xc))), size - 1)
        y0, y1 = max(int(math.floor(min(ya, yb, yc))), 0), min(int(math.ceil(max(ya, yb, yc))), size - 1)
        if x1 < x0 or y1 < y0:
            continue
        X, Y = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5)
        wa = ((xb - X) * (yc - Y) - (yb - Y) * (xc - X)) / area
        wb = ((X - xa) * (yc - ya) - (Y - ya) * (xc - xa)) / area
        wc = 1.0 - wa - wb
        inside = (wa >= -1e-7) & (wb >= -1e-7) & (wc >= -1e-7)
        if not inside.any():
            continue
        iz = wa / zc[a] + wb / zc[b] + wc / zc[c]
        z = 1.0 / np.maximum(iz, 1e-9)
        sub = zbuf[y0:y1 + 1, x0:x1 + 1]
        upd = inside & (z < sub)
        if not upd.any():
            continue
        sub[upd] = z[upd]
        fid[y0:y1 + 1, x0:x1 + 1][upd] = i
        pa, pb, pc = wa / zc[a] * z, wb / zc[b] * z, wc / zc[c] * z
        bt = bary[y0:y1 + 1, x0:x1 + 1]
        bt[upd] = np.stack([pa[upd], pb[upd], pc[upd]], 1)
    hit = fid >= 0
    nrm = np.zeros((size, size, 3))
    fh, bh = fid[hit], bary[hit]
    nrm[hit] = (bh[:, :, None] * N[F[fh]]).sum(1)
    nrm[hit] /= np.maximum(np.linalg.norm(nrm[hit], axis=1, keepdims=True), 1e-9)
    out = {"hit": hit, "normal_world": nrm, "fid": fid, "bary": bary, "depth": zbuf}
    if attrs is not None:
        at = np.zeros((size, size, attrs.shape[2]))
        at[hit] = (bh[:, :, None] * attrs[fh]).sum(1)
        out["attr"] = at
    return out


def shade(r, R, base_rgb, spec=0.08):
    """Shade a rasterised view with key / fill / rim lights that move with the camera (so every view of
    every head gets the same lighting).
    """
    hit = r["hit"]
    n_cam = r["normal_world"] @ R.T
    n_cam = np.where(n_cam[..., 2:3] < 0, -n_cam, n_cam)
    lights = [(np.array([-0.55, 0.6, 0.6]), 0.78), (np.array([0.7, 0.1, 0.45]), 0.28), (np.array([0.0, 0.5, -0.8]), 0.18)]
    col = np.zeros(hit.shape + (3,))
    lum = np.full(hit.shape, 0.30)
    sp = np.zeros(hit.shape)
    view = np.array([0.0, 0.0, 1.0])
    for d, k in lights:
        d = d / np.linalg.norm(d)
        lum += k * np.clip(n_cam @ d, 0, None)
        h = (d + view) / np.linalg.norm(d + view)
        sp += k * np.clip(n_cam @ h, 0, None) ** 40
    col[:] = BG
    c = base_rgb * lum[..., None] + 255.0 * spec * sp[..., None]
    col[hit] = c[hit]
    return np.clip(col, 0, 255)


def sample_tex(T, uv, bilinear=False):
    """Texture lookup at per-pixel UVs (v up): nearest texel (the default) or bilinear."""
    th, tw = T.shape[:2]
    x = np.clip(uv[..., 0] * (tw - 1), 0, tw - 1)
    y = np.clip((1 - uv[..., 1]) * (th - 1), 0, th - 1)
    if not bilinear:
        return T[y.round().astype(int), x.round().astype(int)]
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    x1, y1 = np.minimum(x0 + 1, tw - 1), np.minimum(y0 + 1, th - 1)
    fx, fy = (x - x0)[..., None], (y - y0)[..., None]
    return (T[y0, x0] * (1 - fx) * (1 - fy) + T[y0, x1] * fx * (1 - fy) + T[y1, x0] * (1 - fx) * fy + T[y1, x1] * fx * fy)


def render_mesh(V, F, part, size=768, ss=3, texture=None, uvf=None, grey=(200, 200, 200), eye_grey=(225, 225, 225), layers=None,
                normals=None, bilinear=False):
    N = vertex_normals(V, F) if normals is None else normals
    imgs = {}
    for name, yaw in VIEWS.items():
        R, pos = look(yaw)
        attrs = uvf if texture is not None else None
        r = rasterise(V, F, N, size * ss, R, pos, attrs=attrs)
        base = np.zeros((size * ss, size * ss, 3))
        base[:] = grey
        hit = r["hit"]
        pid = np.full(hit.shape, -1)
        pid[hit] = part[r["fid"][hit]]
        base[pid == 1] = eye_grey
        base[pid == 3] = (120, 90, 90)
        if texture is not None:
            T = np.asarray(texture, np.float64)
            tex = sample_tex(T, r["attr"], bilinear)[..., :3]
            base[hit] = tex[hit]
        for lay in layers or []:
            rl = rasterise(lay["V"], lay["F"], lay["N"] if lay.get("N") is not None else vertex_normals(lay["V"], lay["F"]),
                           size * ss, R, pos, attrs=lay["uvf"])
            T = np.asarray(lay["tex"], np.float64)
            px = sample_tex(T, rl["attr"], bilinear)
            if lay.get("blend"):
                m = rl["hit"] & (~hit | (rl["depth"] < r["depth"] - 1e-6))
                a_ = (px[..., 3:4] / 255.0)
                base[m] = (a_ * px[..., :3] + (1 - a_) * base)[m]
                continue
            m = rl["hit"] & (~hit | (rl["depth"] < r["depth"] - 1e-6)) & (px[..., 3] >= 128)
            base[m] = px[..., :3][m]
            r["normal_world"][m] = rl["normal_world"][m]
            r["hit"] = r["hit"] | m
        img = shade(r, R, base, spec=0.06 if texture is None else 0.03)
        imgs[name] = Image.fromarray(img.astype(np.uint8)).resize((size, size), Image.LANCZOS)
    return imgs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stems", nargs="*", default=[vc.stem_of(a) for a in vc.IDS])
    ap.add_argument("--asm-dir", required=True)
    ap.add_argument("--size", type=int, default=768)
    ap.add_argument("--texture", default=None, help="render the textured head from this directory's <stem>/atlas.png + atlas_uv.npz")
    ap.add_argument("--no-subdiv", action="store_true")
    ap.add_argument("--morph", default=None, help="name[:weight] of a morph in morphs.npz or of a gaze morph (LookLeft / LookRight / LookUp / "
                                                  "LookDown, needs --iris)")
    ap.add_argument("--iris", action="store_true", help="with --texture: render the sclera-only atlas + the sliding iris shells "
                                                        "(module3_vroid_rig/vroidfit_gaze.py)")
    args = ap.parse_args()
    for stem in args.stems:
        stem = vc.stem_of(stem)
        d = Path(args.asm_dir) / stem
        z = np.load(d / "asm.npz", allow_pickle=True)
        V, F, part = z["V"].astype(np.float64), z["F"], z["part"]
        suffix, gaze_name, gaze_w = "", None, 0.0
        if args.morph:
            name, _, w = args.morph.partition(":")
            if name.startswith("Look"):
                gaze_name, gaze_w = name, float(w or 1.0)
            else:
                V = V + float(w or 1.0) * np.load(d / "morphs.npz")[name].astype(np.float64)
            suffix = f"_{name}"
        tex, uvf, layers = None, None, None
        if args.texture:
            tz = np.load(Path(args.texture) / stem / "atlas_uv.npz")
            uvf = tz["uv_faces"].astype(np.float64)
            tex = Image.open(Path(args.texture) / stem / ("atlas_sclera.png" if args.iris else "atlas.png")).convert("RGB")
            if args.iris:
                gz = np.load(Path(args.texture) / stem / "gaze.npz")
                Vl = gz["V"].astype(np.float64) + (gaze_w * gz[gaze_name].astype(np.float64) if gaze_name else 0.0)
                layers = [{"V": Vl, "F": gz["F"], "uvf": gz["uv"][gz["F"]].astype(np.float64),
                           "tex": np.asarray(Image.open(Path(args.texture) / stem / "iris.png").convert("RGBA"))}]
                suffix = "_iris" + suffix
        normals = None
        if "eye_surface" in z.files:
            import vroidfit_bowl as vb
            Vc_, Fc_, pn_ = z["V"].astype(np.float64), F.copy(), z["part_name"]
            for lay in layers or []:
                lay["N"] = vb.shell_normals(lay["V"], Vc_, Fc_, pn_)
        if not args.no_subdiv:
            V, F, part, uvf = subdivide_skin(V, F, part, uvf)
        if "eye_surface" in z.files:
            normals = vb.eye_normals(vertex_normals(V, F), Vc_, Fc_, pn_)
        imgs = render_mesh(V, F, part, size=args.size, texture=tex, uvf=uvf, layers=layers, normals=normals)
        tag = "tex" if tex is not None else "grey"
        out_dir = Path(args.texture) / stem if tex is not None else d
        for name, im in imgs.items():
            im.save(out_dir / f"{tag}_{name}{suffix}.png")
        print(stem, "saved", [str(out_dir / f"{tag}_{n}{suffix}.png") for n in imgs], flush=True)


if __name__ == "__main__":
    main()
