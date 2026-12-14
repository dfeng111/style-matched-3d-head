"""The whole-head template: VRoid's own skin parts welded into one skin, in the canonical frame of
outputs/template/head.npz, with every part's original UVs, for the assembly of the fitted heads.

Face, skull, ears and neck merged by distance (1e-5 m) form one skin whose only openings are
the neck's cut, the mouth slit and the two sockets; the mouth, the hair cap and the eye
surface are kept as parts of their own.

Writes outputs/vroidfit/template_full.npz: V (canonical positions: the rows of head.npz, then the unwelded ear
and neck vertices), rep (per row its representative: welded rows point to one row), part_names, and per part
<p>_l2g (local vertex -> row of V), <p>_faces, <p>_uv, <p>_tex.
"""
import sys
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
VRM = ROOT / "third_party" / "vroid_base_female" / "Base_Female.vrm"
TPL = ROOT / "outputs" / "template" / "head.npz"
OUT = ROOT / "outputs" / "vroidfit" / "template_full.npz"
PARTS = {"face": "Face.baked_7", "cap": "Body.baked_8", "skull": "Body.baked_3", "ear": "Face.baked_8",
         "neck": "Body.baked", "mouth": "Face.baked", "eyesurf": "Face.baked_6"}
NECK_Y, NECK_X = 1.295, 0.12
WELD_TOL = 1e-5


def used(g):
    g = g.copy()
    g.remove_unreferenced_vertices()
    return g


def main():
    G = trimesh.load(str(VRM), file_type="glb", force="scene", process=False).geometry
    t = np.load(TPL, allow_pickle=True)
    Vt = t["vertices"].astype(np.float64)
    flip = np.array([-1.0, 1.0, -1.0])
    skin = trimesh.util.concatenate([used(G[n]) for n in ("Face.baked_7", "Body.baked_8", "Body.baked_3")])
    skin.merge_vertices(merge_tex=True, merge_norm=True)
    skin.remove_unreferenced_vertices()
    head = trimesh.util.concatenate([skin, used(G["Face.baked_6"]), used(G["Face.baked"])])
    V = head.vertices * flip
    n_skin = len(skin.vertices)
    top_y = V[:, 1].max()
    front = (V[:, 2] > 0.3 * V[:, 2].max())
    front[n_skin:] = False
    mid = np.abs(V[:, 0]) < 0.012
    chin_y = V[int(np.argmin(np.where(front & mid, V[:, 1], np.inf))), 1]
    H = top_y - chin_y
    centre = np.array([0.5 * (V[:, 0].min() + V[:, 0].max()), chin_y + 0.5 * H, 0.5 * (V[:, 2].min() + V[:, 2].max())])
    norm = lambda P: (np.asarray(P, np.float64) * flip - centre) / H          # noqa: E731
    err = np.abs(norm(head.vertices) - Vt).max()
    print(f"normalisation reproduces head.npz to {err:.2e} (H = {H:.4f} m)")
    assert err < 1e-5
    tree = cKDTree(Vt)
    rows = [Vt]
    n_rows = len(Vt)
    out = {}
    tol = WELD_TOL / H
    for p, prim in PARTS.items():
        g = used(G[prim])
        if p == "neck":
            vf = g.vertices[g.faces]
            keep = (vf.min(1)[:, 1] > NECK_Y) & (np.abs(vf[:, :, 0]).max(1) < NECK_X)
            g = trimesh.Trimesh(g.vertices, g.faces[keep], visual=g.visual, process=False)
            uv = np.asarray(g.visual.uv)
            used_v = np.unique(g.faces)
            remap = -np.ones(len(g.vertices), np.int64)
            remap[used_v] = np.arange(len(used_v))
            P_loc, F_loc, UV_loc = norm(g.vertices[used_v]), remap[g.faces], uv[used_v]
        else:
            P_loc, F_loc, UV_loc = norm(g.vertices), np.asarray(g.faces), np.asarray(g.visual.uv)
        d, j = tree.query(P_loc)
        l2g = np.where(d < tol, j, -1)
        if p in ("face", "cap", "skull", "mouth", "eyesurf"):
            assert (l2g >= 0).all(), f"{p}: {(l2g < 0).sum()} vertices not in head.npz"
        else:
            V_now = np.concatenate(rows)
            tr = cKDTree(V_now)
            d2, j2 = tr.query(P_loc)
            l2g = np.where(d2 < tol, j2, -1)
            new = np.nonzero(l2g < 0)[0]
            uq, inv = np.unique(np.round(P_loc[new] / tol).astype(np.int64), axis=0, return_inverse=True)
            first = np.zeros(len(uq), np.int64)
            first[inv[::-1]] = new[::-1]
            l2g[new] = n_rows + inv.ravel()
            rows.append(P_loc[first])
            print(f"{p}: {len(P_loc)} local vertices, {len(P_loc) - len(new)} welded onto existing rows, {len(uq)} new rows")
            n_rows += len(uq)
        mat = getattr(g.visual, "material", None)
        out[f"{p}_l2g"], out[f"{p}_faces"], out[f"{p}_uv"] = l2g.astype(np.int64), F_loc.astype(np.int64), UV_loc.astype(np.float32)
        out[f"{p}_tex"] = np.array(getattr(mat, "name", ""))
    Vfull = np.concatenate(rows)
    rep = np.arange(len(Vfull))
    tr = cKDTree(Vfull)
    pairs = tr.query_pairs(tol, output_type="ndarray")
    skin_rows = np.zeros(len(Vfull), bool)
    for p in ("face", "skull", "ear", "neck"):
        skin_rows[out[f"{p}_l2g"]] = True
    pairs = pairs[skin_rows[pairs[:, 0]] & skin_rows[pairs[:, 1]]]
    for a, b in pairs:
        ra, rb = rep[a], rep[b]
        while rep[ra] != ra:
            ra = rep[ra]
        while rep[rb] != rb:
            rb = rep[rb]
        rep[max(ra, rb)] = min(ra, rb)
    for i in range(len(rep)):
        r = i
        while rep[r] != r:
            r = rep[r]
        rep[i] = r
    print(f"full template: {len(Vfull)} rows ({len(Vt)} from head.npz), {len(pairs)} welded pairs among the skin rows")
    Fw = np.concatenate([rep[out[f"{p}_l2g"][out[f"{p}_faces"]]] for p in ("face", "skull", "ear", "neck")])
    E = np.sort(np.concatenate([Fw[:, [0, 1]], Fw[:, [1, 2]], Fw[:, [2, 0]]]), 1)
    uq, cnt = np.unique(E, axis=0, return_counts=True)
    print(f"welded skin: {len(Fw)} faces, {int((cnt == 1).sum())} boundary edges, {int((cnt > 2).sum())} non-manifold edges")
    np.savez(OUT, V=Vfull.astype(np.float32), rep=rep, H_m=H, centre=centre, part_names=np.array(list(PARTS)),
             n_base=len(Vt), **out)
    print("saved", OUT)


if __name__ == "__main__":
    main()
