"""The concave eye (bowl): the eyeball rows of an assembled head pushed back into
concave surfaces; no other row moves.

In the socket frame of the fitted rim every front-hemisphere vertex goes back along the socket normal n by
push(a, b) = D x bulge x phi(a, b): phi is the membrane of the fitted opening (-laplace(phi) = 1 inside the
rim polygon, 0 outside, max 1), bulge the convex ball's height at phi's maximum minus its mean along the rim.
Every eyeball row takes n as its normal.

Usage: python module3_vroid_rig/vroidfit_bowl.py --from <source tag> --tag <tag> [stems]
  -> outputs/vroidfit/<tag>/m3 (copied), <tag>/asm/<stem>/asm.npz (+ eye_surface = 'bowl'), asm.json, grey(_smooth).glb
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from matplotlib.path import Path as MPath
from matplotlib.tri import LinearTriInterpolator, Triangulation
from scipy.interpolate import RegularGridInterpolator
from scipy.sparse.linalg import spsolve

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / _d) for _d in ("module1_perception", "module2_vroid_fitter", "module3_vroid_rig", "module4_skin_bake", "evaluation") if str(Path(__file__).resolve().parents[1] / _d) not in sys.path]
import vroidfit_common as vc  # noqa: E402
import vroidfit_assemble as va  # noqa: E402

BOWL = {"D": 2.0, "cells": 200}
N_U, N_V = 48, 24


def rims():
    t = np.load(vc.TPL, allow_pickle=True)
    return {-1: np.asarray(t["eye_rim_edges_xneg"]), 1: np.asarray(t["eye_rim_edges_xpos"])}


def is_bowl(z):
    return "eye_surface" in z.files and str(z["eye_surface"]) == "bowl"


def eye_rows(F, pname, side):
    return np.unique(F[np.asarray(pname).astype(str) == ("eye_L" if side == -1 else "eye_R")])


def ball_frame(V, loop):
    """The ball's parameters as vroidfit_assemble.eyeball derives them from the fitted rim: the socket frame, the
    rim's centre and half sizes in it and the ball's semi-axes.
    """
    c, u, v, n, loc = va.socket_frame(V, loop)
    a0, b0 = 0.5 * (loc[:, 0].max() + loc[:, 0].min()), 0.5 * (loc[:, 1].max() + loc[:, 1].min())
    hw, hh = 0.5 * (loc[:, 0].max() - loc[:, 0].min()), 0.5 * (loc[:, 1].max() - loc[:, 1].min())
    ax, ay, az = 1.15 * hw, 1.2 * hh, 0.45 * hw
    return {"c": c, "u": u, "v": v, "n": n, "loc": loc, "a0": a0, "b0": b0, "hw": hw, "hh": hh, "ax": ax, "ay": ay, "az": az}


def poisson_phi(poly, cells=200):
    """Solve -laplace(phi) = 1 inside the polygon, phi = 0 outside (5-point stencil), scaled to max 1. Returns an
    interpolator phi(a, b) and the maximum's (a, b).
    """
    lo, hi = poly.min(0), poly.max(0)
    h = float((hi - lo).max()) / cells
    xs = np.arange(lo[0] - 3 * h, hi[0] + 3.5 * h, h)
    ys = np.arange(lo[1] - 3 * h, hi[1] + 3.5 * h, h)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    inside = MPath(poly).contains_points(np.stack([X.ravel(), Y.ravel()], 1)).reshape(X.shape)
    idx = -np.ones(X.shape, np.int64)
    idx[inside] = np.arange(int(inside.sum()))
    ii, jj = np.nonzero(inside)
    k = idx[ii, jj]
    rows, cols, vals = [k], [k], [np.full(len(k), 4.0)]
    for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        ni, nj = ii + di, jj + dj
        ok = inside[ni, nj]
        rows.append(k[ok])
        cols.append(idx[ni[ok], nj[ok]])
        vals.append(np.full(int(ok.sum()), -1.0))
    A = sp.csc_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(len(k), len(k)))
    phi = np.zeros(X.shape)
    phi[inside] = spsolve(A, np.full(len(k), h * h))
    phi /= phi.max()
    i0 = np.unravel_index(int(np.argmax(phi)), phi.shape)
    return RegularGridInterpolator((xs, ys), phi, bounds_error=False, fill_value=0.0), np.array([xs[i0[0]], ys[i0[1]]])


def ball_height(bf, a, b):
    q = 1 - ((a - bf["a0"]) / bf["ax"]) ** 2 - ((b - bf["b0"]) / bf["ay"]) ** 2
    return bf["cz"] + bf["az"] * np.sqrt(np.clip(q, 0, None))


def make_bowl(V, F, pname, D=None, cells=None):
    """Push the eyeball rows of an assembled head back into bowls (push = D x bulge x phi on each ball's front
    half). Returns a copy of V with the rows moved and a record per eye.
    """
    D = BOWL["D"] if D is None else D
    cells = BOWL["cells"] if cells is None else cells
    V = V.copy()
    rec = {}
    for side, loop_e in rims().items():
        loop = vc.ordered_loop(None, loop_e)
        bf = ball_frame(V, loop)
        rows = eye_rows(F, pname, side)
        assert len(rows) == 2 + (N_V - 1) * N_U, len(rows)
        X = V[rows] - bf["c"]
        A, B, H = X @ bf["u"], X @ bf["v"], X @ bf["n"]
        bf["cz"] = float(H[0]) + bf["az"]
        front = front_local(len(rows), with_equator=False)
        poly = bf["loc"][:, :2]
        phi_f, pmax = poisson_phi(poly, cells)
        seg = np.concatenate([poly[i] + np.outer(np.linspace(0, 1, 20, endpoint=False), poly[(i + 1) % len(poly)] - poly[i])
                              for i in range(len(poly))])
        h_edge = ball_height(bf, seg[:, 0], seg[:, 1])
        bulge = float(ball_height(bf, pmax[0:1], pmax[1:2])[0] - h_edge.mean())
        phi = np.where(front, phi_f(np.stack([A, B], 1)), 0.0)
        push = D * bulge * phi
        V[rows] = V[rows] - push[:, None] * bf["n"]
        Hn = H - push
        ring = lambda k: rows_local(k)                                                       # noqa: E731
        gap = min(float(np.min(Hn[ring(k)] - Hn[ring(N_V - 2 - k)])) for k in range(N_V // 2, N_V - 1))
        gap = min(gap, float(Hn[-1] - Hn[0]))
        rim_h = bf["loc"][:, 2]
        bottom_h = float(ball_height(bf, pmax[0:1], pmax[1:2])[0] - D * bulge)
        rec["L" if side == -1 else "R"] = {
            "D": D, "bulge": round(bulge, 5), "bulge_mm": round(bulge * 243.2, 2), "push_max": round(float(push.max()), 5),
            "push_max_mm": round(float(push.max()) * 243.2, 2), "rows_moved": int((push > 0).sum()),
            "bottom_ab": [round(float(x), 5) for x in pmax], "bottom_below_rim_mean_mm": round((float(rim_h.mean()) - bottom_h) * 243.2, 2),
            "rim_h_range_mm": [round(float(rim_h.min()) * 243.2, 2), round(float(rim_h.max()) * 243.2, 2)],
            "edge_below_rim_mm": round((float(rim_h.mean()) - float(h_edge.mean())) * 243.2, 2),
            "min_gap_to_back_half": round(gap, 5), "hw": round(float(bf["hw"]), 5), "hh": round(float(bf["hh"]), 5),
            "profile_falls_before_rim": profile_check(bf, phi_f, pmax, poly, D, bulge)}
    return V, rec


def rows_local(k):
    """Local indices (within one eyeball's 1106 rows) of ring k (0 = next to the back pole)."""
    return np.arange(1 + k * N_U, 1 + (k + 1) * N_U)


def front_local(n_rows, with_equator=True):
    """Mask of one eyeball's front-hemisphere rows by their place in the UV sphere (rings k >= 12 are in front of
    the centre plane, ring 11 is the equator, the last row the front pole), independent of how far the front
    is pushed; with_equator includes ring 11.
    """
    m = np.zeros(n_rows, bool)
    m[1 + (N_V // 2 - (1 if with_equator else 0)) * N_U:] = True
    return m


def profile_check(bf, phi_f, pmax, poly, D, bulge, n_rays=36, n_s=60):
    """Along rays from the bottom to the rim polygon: the largest drop (mm) of the bowl height before the rim (0
    = it rises all the way; a drop means a convex hump near the rim, e.g. in a pointed eye corner).
    """
    path = MPath(poly)
    worst = 0.0
    for t in np.linspace(0, 2 * np.pi, n_rays, endpoint=False):
        d = np.array([np.cos(t), np.sin(t)])
        s_max = 0.0
        for s in np.linspace(0, 3 * max(bf["hw"], bf["hh"]), 600):
            if not path.contains_point(pmax + s * d):
                break
            s_max = s
        s = np.linspace(0, s_max, n_s)
        P = pmax[None] + s[:, None] * d[None]
        h = ball_height(bf, P[:, 0], P[:, 1]) - D * bulge * phi_f(P)
        run_max = np.maximum.accumulate(h)
        worst = max(worst, float((run_max - h).max()))
    return round(worst * 243.2, 3)


def socket_normals(V, F, pname):
    """Per eye a pair (rows, n): the eyeball's rows and the socket's forward direction n for them."""
    out = []
    for side, loop_e in rims().items():
        loop = vc.ordered_loop(None, loop_e)
        n = va.socket_frame(V, loop)[3]
        out.append((eye_rows(F, pname, side), n))
    return out


def eye_normals(N, V_cage, F_cage, pname):
    """Replace the eyeball rows' normals in N (rows of the cage first, as vroidfit_render.subdivide_skin keeps
    them) by their socket's forward direction.
    """
    N = N.copy()
    for rows, n in socket_normals(V_cage, F_cage, pname):
        N[rows] = n
    return N


def shell_normals(Vs, V_cage, F_cage, pname):
    """The iris shells' normals: per vertex its side's socket direction (side by x
    sign, as the shells are built).
    """
    sn = {np.sign(np.mean(V_cage[r][:, 0])): n for r, n in socket_normals(V_cage, F_cage, pname)}
    return np.where((Vs[:, 0] < 0)[:, None], sn[-1.0], sn[1.0])


class EyeSurface:
    """The eye surface as built (convex ball or bowl): h(a, b) along the socket normal, linear on the mesh's own
    front-hemisphere triangles (equator included), in the frame of the fitted rim; vroidfit_gaze.Ball gives
    the same analytically for the convex ball.
    """

    def __init__(self, V, F, pname, side):
        loop = vc.ordered_loop(None, rims()[side])
        bf = ball_frame(V, loop)
        self.c, self.u, self.v, self.n = bf["c"], bf["u"], bf["v"], bf["n"]
        self.a0, self.b0, self.hw, self.hh, self.ax, self.ay, self.az = (bf[k] for k in ("a0", "b0", "hw", "hh", "ax", "ay", "az"))
        rows = eye_rows(F, pname, side)
        X = V[rows] - self.c
        A, B, H = X @ self.u, X @ self.v, X @ self.n
        self.cz = float(H[0]) + self.az
        fe = F[np.asarray(pname).astype(str) == ("eye_L" if side == -1 else "eye_R")]
        loc_of = -np.ones(int(rows.max()) + 1, np.int64)
        loc_of[rows] = np.arange(len(rows))
        fl = loc_of[fe]
        keep = front_local(len(rows), with_equator=True)[fl].all(1)
        used = np.unique(fl[keep])
        self.tri = Triangulation(A[used], B[used], triangles=np.searchsorted(used, fl[keep]))
        self.interp = LinearTriInterpolator(self.tri, H[used])

    def q(self, a, b):
        return 1 - ((a - self.a0) / self.ax) ** 2 - ((b - self.b0) / self.ay) ** 2

    def height(self, a, b):
        h = np.asarray(self.interp(np.asarray(a, float), np.asarray(b, float)).filled(np.nan))
        return np.where(np.isnan(h), self.cz, h)

    def point(self, a, b, off=0.0):
        h = self.height(a, b) + off
        return self.c + np.outer(a, self.u) + np.outer(b, self.v) + np.outer(h, self.n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stems", nargs="*", default=[vc.stem_of(a) for a in vc.IDS])
    ap.add_argument("--from", dest="src", default="final4")
    ap.add_argument("--tag", default="final5")
    ap.add_argument("--D", type=float, default=BOWL["D"])
    args = ap.parse_args()
    import trimesh
    from vroidfit_render import subdivide_skin, vertex_normals
    for stem in args.stems:
        stem = vc.stem_of(stem)
        s_asm, d_asm = vc.OUT / args.src / "asm" / stem, vc.OUT / args.tag / "asm" / stem
        s_m3, d_m3 = vc.OUT / args.src / "m3" / stem, vc.OUT / args.tag / "m3" / stem
        d_asm.mkdir(parents=True, exist_ok=True)
        d_m3.mkdir(parents=True, exist_ok=True)
        for f in ("params.json", "refined.npz"):
            shutil.copy2(s_m3 / f, d_m3 / f)
        z = np.load(s_asm / "asm.npz", allow_pickle=True)
        V0 = z["V"].astype(np.float64)
        V, brec = make_bowl(V0, z["F"], z["part_name"], D=args.D)
        moved = np.nonzero(np.abs(V - V0).max(1) > 0)[0]
        eye = np.unique(z["F"][z["part"] == 1])
        assert np.isin(moved, eye).all(), "a row outside the eyeballs moved"
        out = {k: z[k] for k in z.files if k != "V"}
        out["V"] = V.astype(np.float32)
        out["eye_surface"] = np.array("bowl")
        np.savez(d_asm / "asm.npz", **out)
        rec = json.loads((s_asm / "asm.json").read_text())
        rec["eye_bowl"] = {"from": f"{args.src}/asm/{stem}/asm.npz", "params": {"D": args.D, "cells": BOWL["cells"]},
                           "rows_moved": int(len(moved)), "per_eye": brec,
                           "about": "push = D x bulge x phi on the ball's front half; phi = the opening's membrane "
                                    "(-laplace = 1, 0 on the fitted rim polygon, max 1); normals: the socket's forward direction"}
        (d_asm / "asm.json").write_text(json.dumps(rec, indent=1))
        V32 = out["V"].astype(np.float64)
        keep = z["part"] != 3
        N = eye_normals(vertex_normals(V32, z["F"]), V32, z["F"], z["part_name"])
        used = np.unique(z["F"][keep])
        m2 = trimesh.Trimesh(V32[used], np.searchsorted(used, z["F"][keep]), process=False)
        m2.vertex_normals = N[used]
        m2.export(d_asm / "grey.glb")
        V2, F2, P2, _ = subdivide_skin(V32, z["F"], z["part"])
        N2 = eye_normals(vertex_normals(V2, F2), V32, z["F"], z["part_name"])
        k2 = P2 != 3
        used = np.unique(F2[k2])
        m3 = trimesh.Trimesh(V2[used], np.searchsorted(used, F2[k2]), process=False)
        m3.vertex_normals = N2[used]
        m3.export(d_asm / "grey_smooth.glb")
        print(stem, json.dumps(brec), flush=True)


if __name__ == "__main__":
    main()
