"""Carry VRoid's face morph targets (blink, the A/I/U/E/O mouth shapes, expressions)
onto a fitted, assembled head.

The template's rows are VRoid's Face vertices, so each has VRoid's offset, carried through the local
deformation: offset_fit = A_i offset_tpl with A_i the row's 3x3 moving-least-squares map template -> fitted
(per-vertex deformation transfer, Sumner & Popovic 2004). The lid motion is replayed on the fitted opening,
the lash band carried rigidly and the lid skin kept in front of the eyeballs.

Usage: python module3_vroid_rig/vroidfit_morphs.py --asm-dir <tag>/asm <stem> [--targets blink,a,joy]
Writes <asm-dir>/<stem>/morphs.npz (per target: offsets on the assembled rows).
"""
import argparse
import json
import struct
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / _d) for _d in ("module1_perception", "module2_vroid_fitter", "module3_vroid_rig", "module4_skin_bake", "evaluation") if str(Path(__file__).resolve().parents[1] / _d) not in sys.path]
import vroidfit_common as vc  # noqa: E402

VRM = vc.ROOT / "third_party" / "vroid_base_female" / "Base_Female.vrm"
PRESETS = {"blink": 13, "blink_r": 14, "blink_l": 15, "a": 37, "i": 38, "u": 39, "e": 40, "o": 41,
           "angry": 1, "fun": 2, "joy": 3, "sorrow": 4, "surprised": 5}
CTYPE = {5126: np.float32, 5125: np.uint32, 5123: np.uint16, 5121: np.uint8}
NCOMP = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}


def read_glb(path):
    with open(path, "rb") as fh:
        fh.read(12)
        n, _ = struct.unpack("<II", fh.read(8))
        gltf = json.loads(fh.read(n))
        n2, _ = struct.unpack("<II", fh.read(8))
        binc = fh.read(n2)
    return gltf, binc


def accessor(gltf, binc, i):
    a = gltf["accessors"][i]
    dt, nc, cnt = CTYPE[a["componentType"]], NCOMP[a["type"]], a["count"]
    if "bufferView" in a:
        bv = gltf["bufferViews"][a["bufferView"]]
        off = bv.get("byteOffset", 0) + a.get("byteOffset", 0)
        stride = bv.get("byteStride", 0)
        if stride and stride != np.dtype(dt).itemsize * nc:
            raw = np.frombuffer(binc, np.uint8, count=stride * cnt, offset=off).reshape(cnt, stride)
            out = raw[:, :np.dtype(dt).itemsize * nc].copy().view(dt).reshape(cnt, nc)
        else:
            out = np.frombuffer(binc, dt, count=cnt * nc, offset=off).reshape(cnt, nc).copy()
    else:
        out = np.zeros((cnt, nc), dt)
    if "sparse" in a:
        sp = a["sparse"]
        ib, vb = sp["indices"], sp["values"]
        bvi, bvv = gltf["bufferViews"][ib["bufferView"]], gltf["bufferViews"][vb["bufferView"]]
        idx = np.frombuffer(binc, CTYPE[ib["componentType"]], count=sp["count"], offset=bvi.get("byteOffset", 0) + ib.get("byteOffset", 0))
        val = np.frombuffer(binc, dt, count=sp["count"] * nc, offset=bvv.get("byteOffset", 0) + vb.get("byteOffset", 0)).reshape(-1, nc)
        out = out.astype(np.float64) if dt == np.float32 else out
        out[idx.astype(np.int64)] = val
    return out.astype(np.float64)


def vroid_offsets(names):
    """Per VRoid Face vertex: position and the offsets of the named targets (VRM 0.x frame, metres)."""
    gltf, binc = read_glb(VRM)
    mesh = next(m for m in gltf["meshes"] if m.get("name") == "Face.baked")
    prim = mesh["primitives"][7]
    P = accessor(gltf, binc, prim["attributes"]["POSITION"])
    offs = {n: accessor(gltf, binc, prim["targets"][PRESETS[n]]["POSITION"]) for n in names}
    return P, offs


def local_maps(T, Fv, E, N_T, N_F):
    """Per row the 3x3 map taking the template 1-ring (edges + normal) to the fitted one (least squares)."""
    n = len(T)
    nb = [[] for _ in range(n)]
    for a, b in E:
        nb[a].append(b)
        nb[b].append(a)
    A = np.tile(np.eye(3), (n, 1, 1))
    for i in range(n):
        if len(nb[i]) < 2:
            continue
        Et = T[nb[i]] - T[i]
        Ef = Fv[nb[i]] - Fv[i]
        L = np.linalg.norm(Et, axis=1).mean()
        Et = np.vstack([Et, N_T[i] * L])
        Ef = np.vstack([Ef, N_F[i] * np.linalg.norm(Ef[:-0 or None], axis=1).mean()])
        M = Et.T @ Et + 1e-9 * np.eye(3)
        A[i] = (Ef.T @ Et) @ np.linalg.inv(M)
    return A


def mls_maps(T, Fv, rows, radius=0.07):
    """Per row the 3x3 linear map of the deformation template -> fitted, by weighted least squares over every
    template row within `radius` (Gaussian weights, sigma = radius / 2): a moving-least-squares deformation
    gradient, smooth by construction.
    """
    tree = cKDTree(T)
    A = np.tile(np.eye(3), (len(T), 1, 1))
    sig = radius / 2
    for i in rows:
        nb = np.array(tree.query_ball_point(T[i], radius))
        if len(nb) < 6:
            continue
        w = np.exp(-(np.linalg.norm(T[nb] - T[i], axis=1) / sig) ** 2)
        Pt = T[nb] - (w[:, None] * T[nb]).sum(0) / w.sum()
        Qf = Fv[nb] - (w[:, None] * Fv[nb]).sum(0) / w.sum()
        M = (Pt * w[:, None]).T @ Pt + 1e-9 * np.eye(3)
        A[i] = ((Qf * w[:, None]).T @ Pt) @ np.linalg.inv(M)
    return A


def socket_axes(V, loop, outer, inner):
    """2D frame of a socket: origin at the outer corner, u along the corner axis (0 at the outer, 1 at the inner
    corner, in units of the corner distance), v up within the socket plane (canonical y-ish), n out of the
    face. Returns (origin, u, v, n, corner distance).
    """
    c = V[loop].mean(0)
    X = V[loop] - c
    _, vec = np.linalg.eigh(X.T @ X)
    n = vec[:, 0] if vec[2, 0] > 0 else -vec[:, 0]
    a = V[inner] - V[outer]
    a = a - n * (a @ n)
    L = np.linalg.norm(a)
    u = a / L
    v = np.cross(n, u)
    if v[1] < 0:
        v = -v
    return V[outer], u, v, n, L


def lid_chains(loop, outer, inner):
    """Split an ordered rim loop at the two corner vertices into its two chains (both include the corners)."""
    loop = list(loop)
    io, ii = loop.index(outer), loop.index(inner)
    n = len(loop)
    a = [loop[(io + k) % n] for k in range(((ii - io) % n) + 1)]
    b = [loop[(ii + k) % n] for k in range(((io - ii) % n) + 1)]
    return np.array(a), np.array(b)


def lid_retarget(Vt, D_t, Vf, D_f, rims_edges, feats, side_rows_skin, sigma_r=0.45):
    """Replay VRoid's lid motion on the fitted opening: each rim vertex goes to the fraction of the
    fitted opening's height (0 = lower lid, 1 = upper lid) that the template's morphed lid reaches
    in its neutral opening. Returns the correction, spread over the lid skin around the rim
    (Gaussian, sigma_r x the socket radius).
    """
    corr = np.zeros_like(D_f)
    for side, edges in rims_edges.items():
        k = "L" if side == -1 else "R"
        outer, inner = feats[f"eye_outer_{k}"], feats[f"eye_inner_{k}"]
        loop = vc.ordered_loop(None, edges)
        ch_a, ch_b = lid_chains(loop, outer, inner)
        o_t, u_t, v_t, n_t, L_t = socket_axes(Vt, loop, outer, inner)
        o_f, u_f, v_f, n_f, L_f = socket_axes(Vf, loop, outer, inner)
        a_up = float(((Vt[ch_a] - o_t) @ v_t).mean()) > float(((Vt[ch_b] - o_t) @ v_t).mean())
        up_t, lo_t = (ch_a, ch_b) if a_up else (ch_b, ch_a)

        def lines(V, o, u, v, L):
            ut = lambda idx: ((V[idx] - o) @ u) / L                          # noqa: E731
            vt = lambda idx: (V[idx] - o) @ v                                 # noqa: E731
            su, sl = np.argsort(ut(up_t)), np.argsort(ut(lo_t))
            fu = lambda t: np.interp(t, ut(up_t)[su], vt(up_t)[su])         # noqa: E731
            fl = lambda t: np.interp(t, ut(lo_t)[sl], vt(lo_t)[sl])         # noqa: E731
            return ut, vt, fu, fl
        ut_t, vt_t, fu_t, fl_t = lines(Vt, o_t, u_t, v_t, L_t)
        ut_f, vt_f, fu_f, fl_f = lines(Vf, o_f, u_f, v_f, L_f)
        rim = np.unique(np.concatenate([ch_a, ch_b]))
        for r in rim:
            if r in (outer, inner):
                continue
            t0 = float(((Vt[r] + D_t[r] - o_t) @ u_t) / L_t)
            h_t = fu_t(t0) - fl_t(t0)
            if h_t < 1e-6:
                continue
            frac = ((Vt[r] + D_t[r] - o_t) @ v_t - fl_t(t0)) / h_t
            tf = float(((Vf[r] + D_f[r] - o_f) @ u_f) / L_f)
            target_v = fl_f(tf) + frac * (fu_f(tf) - fl_f(tf))
            now_v = (Vf[r] + D_f[r] - o_f) @ v_f
            corr[r] = (target_v - now_v) * v_f
        rad = 0.5 * np.linalg.norm(Vt[outer] - Vt[inner])
        near = side_rows_skin[(np.linalg.norm(Vt[side_rows_skin] - Vt[rim].mean(0), axis=1) < 1.6 * rad)]
        near = np.setdiff1d(near, rim)
        if len(near):
            dd = np.linalg.norm(Vt[near][:, None] - Vt[rim][None], axis=2)
            w = np.exp(-(dd / (sigma_r * rad)) ** 2)
            spread = (w @ corr[rim]) / np.maximum(w.sum(1, keepdims=True), 1e-9)
            fade = np.clip(1 - (dd.min(1) - 0.0) / (1.2 * rad), 0, 1)[:, None]
            corr[near] = spread * fade
    return corr


def rigid_lash_band(Vt, D, rims_edges, F_skin, weights=(1.0, 1.0, 0.5)):
    """Carry the drawn lash band with the lid: ring k of skin vertices around each socket rim takes weights[k-1]
    of the rim's displacement, Gaussian-averaged around the vertex (1 = carried rigidly), so the band keeps
    its width when a lid closes. Returns the adjusted offsets.
    """
    out = D.copy()
    for edges in rims_edges.values():
        rim = np.unique(np.asarray(edges))
        tree = cKDTree(Vt[rim])
        done = np.zeros(len(D), bool)
        done[rim] = True
        front = done.copy()
        for w in weights:
            touch = front[F_skin].any(1)
            ring = np.unique(F_skin[touch])
            ring = ring[~done[ring]]
            if len(ring) == 0:
                break
            dd = np.linalg.norm(Vt[ring][:, None] - Vt[rim][None], axis=2)
            g = np.exp(-(dd / 0.012) ** 2)
            g /= np.maximum(g.sum(1, keepdims=True), 1e-12)
            out[ring] = (1 - w) * out[ring] + w * (g @ out[rim])
            done[ring] = True
            front = np.zeros(len(D), bool)
            front[ring] = True
    return out


def lids_over_balls(Vf, D, rims_edges, rows_skin, clearance=0.004, margin=0.006):
    """Keep the morphed lid skin in front of the eyeballs, which do not morph: each ball is rebuilt
    as the assembly builds it (vroidfit_assemble.eyeball) and a morphed skin vertex over the
    ball's footprint that lies behind the ball's surface + `clearance` is moved out along the
    socket normal. Returns the adjusted offsets.
    """
    import vroidfit_assemble as va
    out = D.copy()
    for side, edges in rims_edges.items():
        loop = vc.ordered_loop(None, edges)
        c, u, v, n, loc = va.socket_frame(Vf, loop)
        a0, b0 = 0.5 * (loc[:, 0].max() + loc[:, 0].min()), 0.5 * (loc[:, 1].max() + loc[:, 1].min())
        hw, hh = 0.5 * (loc[:, 0].max() - loc[:, 0].min()), 0.5 * (loc[:, 1].max() - loc[:, 1].min())
        ax, ay, az = 1.15 * hw, 1.2 * hh, 0.45 * hw
        cap = az * np.sqrt(np.clip(1 - ((loc[:, 0] - a0) / ax) ** 2 - ((loc[:, 1] - b0) / ay) ** 2, 0, None))
        cz = float(np.min(loc[:, 2] - margin - cap))
        near = rows_skin[np.linalg.norm(Vf[rows_skin] - c, axis=1) < 2.0 * max(ax, ay)]
        P = Vf[near] + out[near] - c
        a, b, h = P @ u, P @ v, P @ n
        q = 1 - ((a - a0) / ax) ** 2 - ((b - b0) / ay) ** 2
        inside = q > 0
        h_ball = cz + az * np.sqrt(np.clip(q, 0, None))
        push = inside & (h < h_ball + clearance)
        out[near[push]] += ((h_ball + clearance - h)[push])[:, None] * n
    return out


def smooth_field(D, E, mask, rounds=6, lam=0.5):
    """Laplacian smoothing of an offset field on the rows in `mask` (the other rows keep their
    values and act as neighbours).
    """
    n = len(D)
    deg = np.bincount(E.ravel(), minlength=n).astype(np.float64)
    for _ in range(rounds):
        S = np.zeros_like(D)
        np.add.at(S, E[:, 0], D[E[:, 1]])
        np.add.at(S, E[:, 1], D[E[:, 0]])
        avg = S / np.maximum(deg, 1)[:, None]
        D = np.where(mask[:, None] & (deg > 0)[:, None], D + lam * (avg - D), D)
    return D


def vertex_normals(V, F):
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    vn = np.zeros_like(V)
    for k in range(3):
        np.add.at(vn, F[:, k], fn)
    return vn / np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-12)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stems", nargs="*", default=["AN_A01"])
    ap.add_argument("--asm-dir", default=str(vc.OUT / "final" / "asm"))
    ap.add_argument("--targets", default="blink,a,joy")
    args = ap.parse_args()
    names = args.targets.split(",")
    T = np.load(vc.OUT / "template_full.npz", allow_pickle=True)
    Vt = T["V"].astype(np.float64)
    H, centre = float(T["H_m"]), T["centre"]
    flip = np.array([-1.0, 1.0, -1.0])
    P, offs = vroid_offsets(names)
    Pn = (P * flip - centre) / H
    rows = np.unique(np.concatenate([T[f"{p}_l2g"] for p in ("face", "ear", "mouth")]))
    d, j = cKDTree(Pn).query(Vt[rows])
    ok = d < 1e-5
    print(f"rows matched to VRoid Face vertices: {ok.sum()} of {len(rows)} (max {d[ok].max():.1e})")
    for stem in args.stems:
        stem = vc.stem_of(stem)
        z = np.load(Path(args.asm_dir) / stem / "asm.npz", allow_pickle=True)
        V, F, part = z["V"].astype(np.float64), z["F"], z["part"]
        nrow = len(Vt)
        Ft = F[(F < nrow).all(1)]
        E = np.unique(np.sort(np.concatenate([Ft[:, [0, 1]], Ft[:, [1, 2]], Ft[:, [2, 0]]]), 1), axis=0)
        A = mls_maps(Vt, V[:nrow], rows[ok])
        tz = np.load(vc.TPL, allow_pickle=True)
        rims_edges = {-1: np.asarray(tz["eye_rim_edges_xneg"]), 1: np.asarray(tz["eye_rim_edges_xpos"])}
        feats = vc.template_features(Vt[:len(tz["vertices"])], {-1: tz["eye_rim_xneg"], 1: tz["eye_rim_xpos"]})
        face_rows = np.unique(T["face_l2g"])
        out = {}
        for n in names:
            D_t = np.zeros((nrow, 3))
            D_t[rows[ok]] = offs[n][j[ok]] * flip / H
            D_f = np.einsum("nij,nj->ni", A, D_t)
            D_f = D_f + lid_retarget(Vt, D_t, V[:nrow], D_f, rims_edges, feats, face_rows)
            D_f = rigid_lash_band(Vt, D_f, rims_edges, Ft[np.isin(Ft, face_rows).all(1)])
            D_f = lids_over_balls(V[:nrow], D_f, rims_edges, face_rows)
            D_full = np.zeros_like(V)
            D_full[:nrow] = D_f
            if "tube_rows" in z.files:
                follow = np.where(z["tube_level"] < 1.5, 1.0, 0.6)[:, None]
                D_full[z["tube_rows"]] = D_f[z["tube_rim"]] * follow
            out[n] = D_full.astype(np.float32)
            mag_t, mag_f = np.linalg.norm(D_t, axis=1), np.linalg.norm(D_f, axis=1)
            print(f"{stem} {n}: rows moved {int((mag_t > 1e-6).sum())}, max offset template {mag_t.max():.4f} -> fitted {mag_f.max():.4f} head heights")
        np.savez(Path(args.asm_dir) / stem / "morphs.npz", **out)


if __name__ == "__main__":
    main()
