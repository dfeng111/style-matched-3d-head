#!/usr/bin/env python3
"""Extract the head of each downloaded VRoid model in the template's vertex order.

All VRoid Studio exports of the female base share the face mesh and its UV layout, so every template triangle
is found in a model by its UV coordinates and every template vertex is read through the triangle corners that
reference it; the spread of those corners is the check for a wrong match. Coordinates: VRM 0.x metres, rotated
to the canonical frame (face +z).
Reads: third_party/vroid_models/raw/*/*.vrm
Writes: third_party/vroid_models/heads/<id>.npz (vertices float32 [V,3], spread), heads/index.jsonl
Usage: python3 -I module2_vroid_fitter/vroid_extract_heads.py [--validate-template] [--delete-vrm]
"""
from __future__ import annotations

import argparse
import json
import struct
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / "outputs" / "template" / "head.npz"
BASE_VRM = ROOT / "third_party" / "vroid_base_female" / "Base_Female.vrm"
RAW_DEFAULT = ROOT / "third_party" / "vroid_models" / "raw"
HEADS_DEFAULT = ROOT / "third_party" / "vroid_models" / "heads"

PARTS = [
    ("face_skin", "Face", ("_Face_", "SKIN"), 1064),
    ("scalp", "Body", ("HairBack",), 394),
    ("back_head", "Body", ("_Body_", "SKIN"), 226),
    ("eye_surface", "Face", ("EyeHighlight",), 192),
    ("mouth", "Face", ("FaceMouth",), 496),
]
MALE_FACE_SKIN = 1072
FLIP = np.array([-1.0, 1.0, -1.0], np.float32)
UV_TOL = 0.02
CTYPE = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
NCOMP = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


class SkipModel(Exception):
    pass


def parse_glb(path: Path):
    """Return (gltf json, binary chunk) of a .glb / .vrm; stdlib + numpy only."""
    with open(path, "rb") as f:
        magic, _version, length = struct.unpack("<4sII", f.read(12))
        if magic != b"glTF":
            raise SkipModel("not a glTF binary")
        gltf, blob = None, None
        while f.tell() < length:
            clen, ctype = struct.unpack("<II", f.read(8))
            data = f.read(clen)
            if ctype == 0x4E4F534A:
                gltf = json.loads(data.decode("utf-8"))
            elif ctype == 0x004E4942:
                blob = data
    if gltf is None or blob is None:
        raise SkipModel("missing JSON or BIN chunk")
    return gltf, blob


def read_accessor(gltf: dict, blob: bytes, idx: int) -> np.ndarray:
    acc = gltf["accessors"][idx]
    bv = gltf["bufferViews"][acc["bufferView"]]
    if bv.get("buffer", 0) != 0:
        raise SkipModel("external buffer")
    dtype, nc = np.dtype(CTYPE[acc["componentType"]]), NCOMP[acc["type"]]
    count = acc["count"]
    start = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
    stride = bv.get("byteStride", 0)
    item = dtype.itemsize * nc
    if stride and stride != item:
        raw = np.frombuffer(blob, np.uint8, count=stride * (count - 1) + item, offset=start)
        rows = np.lib.stride_tricks.as_strided(raw, shape=(count, item), strides=(stride, 1))
        out = np.ascontiguousarray(rows).view(dtype).reshape(count, nc)
    else:
        out = np.frombuffer(blob, dtype, count=count * nc, offset=start).reshape(count, nc)
    return out


def primitive_table(gltf: dict):
    """One row per primitive: (mesh name, mesh index, primitive index, material name, triangles, primitive)."""
    rows = []
    mats = gltf.get("materials", [])
    for mi, mesh in enumerate(gltf.get("meshes", [])):
        for pi, p in enumerate(mesh.get("primitives", [])):
            if "indices" not in p:
                continue
            n_tri = gltf["accessors"][p["indices"]]["count"] // 3
            mat = mats[p["material"]]["name"] if "material" in p and p["material"] < len(mats) else ""
            rows.append((mesh.get("name", f"mesh{mi}"), mi, pi, mat, n_tri, p))
    return rows


def find_parts(gltf: dict):
    """Locate the five template primitives by mesh prefix, material role and triangle count."""
    rows = primitive_table(gltf)
    if any(r[0].startswith("Face") and r[4] == MALE_FACE_SKIN and "SKIN" in r[3] for r in rows):
        raise SkipModel("male face mesh")
    found = {}
    for role, prefix, subs, n_tri in PARTS:
        cands = [r for r in rows if r[0].startswith(prefix) and r[4] == n_tri]
        if len(cands) > 1:
            cands = [r for r in cands if all(s in r[3] for s in subs)] or cands
        if len(cands) > 1:
            cands = [max(cands, key=lambda r: r[2])]
        if not cands:
            if role == "scalp":
                found[role] = None
                continue
            raise SkipModel(f"no {role}")
        found[role] = cands[0]
    return found


def read_primitive(gltf: dict, blob: bytes, prim: dict):
    """Return (positions [T,3,3] raw frame, uv [T,3,2]) per triangle corner."""
    pos = read_accessor(gltf, blob, prim["attributes"]["POSITION"]).astype(np.float64)
    uv = read_accessor(gltf, blob, prim["attributes"]["TEXCOORD_0"]).astype(np.float64)
    tri = read_accessor(gltf, blob, prim["indices"]).astype(np.int64).reshape(-1, 3)
    return pos[tri], uv[tri]


def assign(D: np.ndarray) -> np.ndarray:
    """Bijective assignment minimising the summed cost (Hungarian via scipy; greedy fallback)."""
    try:
        from scipy.optimize import linear_sum_assignment
        rows, cols = linear_sum_assignment(D)
        perm = np.empty(len(D), np.int64)
        perm[rows] = cols
        return perm
    except ImportError:
        perm = np.full(len(D), -1, np.int64)
        taken = np.zeros(D.shape[1], bool)
        for flat in np.argsort(D, axis=None):
            r, c = divmod(int(flat), D.shape[1])
            if perm[r] < 0 and not taken[c]:
                perm[r], taken[c] = c, True
                if (perm >= 0).all():
                    break
        return perm


def match_triangles(ref_uv: np.ndarray, ref_x: np.ndarray, uv: np.ndarray, x: np.ndarray, tol: float = UV_TOL):
    """Match reference triangles to a model's by UV centroid (global one-to-one assignment; the triangle's side
    breaks ties between mirrored UV duplicates). Returns (perm [T] reference -> model triangle, rot [T,3]
    model corner per reference corner), or None when the sets do not correspond.
    """
    cr, cm = ref_uv.mean(1), uv.mean(1)
    T = len(cr)
    if len(cm) != T:
        return None
    _, inv, cnt = np.unique(np.round(cr, 5), axis=0, return_inverse=True, return_counts=True)
    dup_r = cnt[inv.ravel()] > 1
    d_rm = ((cm[:, None, :] - cr[None, :, :]) ** 2).sum(-1)
    near = d_rm.argmin(1)
    dup_m = dup_r[near] & (d_rm[np.arange(T), near] < tol ** 2)
    aug_r = np.concatenate([cr, np.where(dup_r, 0.5 * np.sign(ref_x), 0.0)[:, None]], 1)
    aug_m = np.concatenate([cm, np.where(dup_m, 0.5 * np.sign(x), 0.0)[:, None]], 1)
    D = ((aug_r[:, None, :] - aug_m[None, :, :]) ** 2).sum(-1)
    nn = D.argmin(1)
    if (D[np.arange(T), nn] >= tol ** 2).any():
        return None
    perm = nn if len(np.unique(nn)) == T else assign(D)
    if (D[np.arange(T), perm] >= tol ** 2).any():
        return None
    dc = ((ref_uv[:, :, None, :] - uv[perm][:, None, :, :]) ** 2).sum(-1)
    rot = dc.argmin(2)
    good = (np.sort(rot, 1) == np.arange(3)).all(1) & (dc.min(2) < tol ** 2).all(1)
    rot[~good] = np.arange(3)
    return perm, rot


def merged_triangles(P: np.ndarray) -> np.ndarray:
    """[T,3] triangle vertex ids after merging corners with identical positions (seam duplicates)."""
    _, inv = np.unique(np.round(P.reshape(-1, 3), 7), axis=0, return_inverse=True)
    return inv.reshape(-1, 3)


def match_by_walk(ref_uv: np.ndarray, ref_P: np.ndarray, uv: np.ndarray, P: np.ndarray, tol: float = UV_TOL,
                  why: list | None = None):
    """Correspondence through the mesh connectivity: triangles whose UV centroids coincide exactly are seeds; the
    rest are reached by walking across shared edges, which needs no UV at all. Returns (perm, rot) like
    match_triangles, or None on a connectivity conflict (diagnostics are appended to `why`).
    """
    T = len(ref_uv)

    def fail(msg: str):
        if why is not None:
            why.append(msg)
        return None

    if len(uv) != T:
        return fail("triangle count")
    Tr, Tm = merged_triangles(ref_P), merged_triangles(P)
    cr, cm = ref_uv.mean(1), uv.mean(1)
    ref_x, x = ref_P.mean(1)[:, 0], P.mean(1)[:, 0]
    _, inv, cnt = np.unique(np.round(cr, 5), axis=0, return_inverse=True, return_counts=True)
    dup_r = cnt[inv.ravel()] > 1
    D = ((cr[:, None, :] - cm[None, :, :]) ** 2).sum(-1)
    for t in np.where(dup_r)[0]:
        D[t, np.sign(x) != np.sign(ref_x[t])] = np.inf
    nn, back = D.argmin(1), D.argmin(0)
    seed = (D[np.arange(T), nn] < 1e-10) & (back[nn] == np.arange(T))
    perm = np.full(T, -1, np.int64)
    vmap: dict[int, int] = {}

    def bind(t: int, tm: int, corner_map) -> bool:
        """Record t -> tm with ref corner k -> model corner corner_map[k]; False on a conflict."""
        if perm[t] >= 0:
            return perm[t] == tm
        if (perm == tm).any():
            return False
        for k in range(3):
            a, b = int(Tr[t, k]), int(Tm[tm, corner_map[k]])
            if vmap.setdefault(a, b) != b:
                return False
        perm[t] = tm
        return True

    n_seed_conflict = 0
    for t in np.where(seed)[0]:
        dc = ((ref_uv[t][:, None, :] - uv[nn[t]][None, :, :]) ** 2).sum(-1)
        cm_ = dc.argmin(1)
        if sorted(cm_) == [0, 1, 2] and dc.min(1).max() < 1e-10:
            n_seed_conflict += int(not bind(int(t), int(nn[t]), cm_))
    if why is not None:
        why.append(f"seeds {int(seed.sum())}/{T}, seed conflicts {n_seed_conflict}, bound {int((perm >= 0).sum())}")
    def edge_map(Tri):
        em: dict[tuple[int, int], list[int]] = {}
        for i, tri in enumerate(Tri):
            for k in range(3):
                a, b = int(tri[k]), int(tri[(k + 1) % 3])
                em.setdefault((min(a, b), max(a, b)), []).append(i)
        return em
    er, em = edge_map(Tr), edge_map(Tm)
    queue = [int(t) for t in np.where(perm >= 0)[0]]
    while queue:
        t = queue.pop()
        for k in range(3):
            a, b = int(Tr[t, k]), int(Tr[t, (k + 1) % 3])
            if a not in vmap or b not in vmap:
                return fail(f"unmapped vertex on a matched triangle {t}")
            nbrs = [n for n in er[(min(a, b), max(a, b))] if n != t]
            if not nbrs:
                continue
            n = nbrs[0]
            if perm[n] >= 0:
                continue
            a2, b2 = vmap[a], vmap[b]
            cand = [m for m in em.get((min(a2, b2), max(a2, b2)), []) if not (perm == m).any()]
            if len(cand) != 1:
                return fail(f"edge of triangle {t} -> neighbour {n}: {len(cand)} free model neighbours "
                            f"(model edge has {len(em.get((min(a2, b2), max(a2, b2)), []))})")
            m = cand[0]
            tri_m = [int(v) for v in Tm[m]]
            cmap = []
            for v in Tr[n]:
                v = int(v)
                if v in vmap:
                    if vmap[v] not in tri_m:
                        return fail(f"triangle {n}: mapped vertex not on the model neighbour")
                    cmap.append(tri_m.index(vmap[v]))
                else:
                    cmap.append(-1)
            if cmap.count(-1) > 1:
                return fail(f"triangle {n}: two unmapped corners")
            if -1 in cmap:
                cmap[cmap.index(-1)] = ({0, 1, 2} - set(cmap)).pop()
            if not bind(n, m, cmap):
                return fail(f"triangle {n} -> {m}: binding conflict")
            queue.append(n)
    if (perm < 0).any():
        return fail(f"{int((perm < 0).sum())} triangles unreached")
    rot = np.zeros((T, 3), np.int64)
    for t in range(T):
        tri_m = [int(v) for v in Tm[perm[t]]]
        rot[t] = [tri_m.index(vmap[int(v)]) for v in Tr[t]]
    return perm, rot


def corners_by_vertex_uv(ref_uv: np.ndarray, ref_P: np.ndarray, uv: np.ndarray, P: np.ndarray,
                         tol: float = UV_TOL):
    """Vertex-level correspondence: every reference corner takes the position of the model vertex with
    the same UV (and the same side of the face for mirrored UV duplicates). Needs no triangle
    correspondence, so it survives edge flips (they change triangle centroids but not vertex UVs).
    Returns [T,3,3] positions or None.
    """
    ru = ref_uv.reshape(-1, 2)
    rs = np.sign(ref_P.reshape(-1, 3)[:, 0])
    mu = uv.reshape(-1, 2)
    mp = P.reshape(-1, 3)
    ms = np.sign(mp[:, 0])
    key = np.concatenate([np.round(mu, 6), ms[:, None]], 1)
    _, first = np.unique(key, axis=0, return_index=True)
    mu, mp, ms = mu[first], mp[first], ms[first]
    aug_r = np.concatenate([ru, 0.5 * rs[:, None]], 1)
    aug_m = np.concatenate([mu, 0.5 * ms[:, None]], 1)
    D = ((aug_r[:, None, :] - aug_m[None, :, :]) ** 2).sum(-1)
    nn = D.argmin(1)
    if (D[np.arange(len(ru)), nn] >= tol ** 2).any():
        return None
    return mp[nn].reshape(ref_P.shape)


def mesh_node_warning(gltf: dict) -> str | None:
    """Return a message when a Face / Body mesh sits on a node with a non-identity transform, else None (VRoid's
    skinned meshes sit on identity nodes and positions are taken raw).
    """
    for n in gltf.get("nodes", []):
        if "mesh" not in n:
            continue
        name = gltf["meshes"][n["mesh"]].get("name", "")
        if not (name.startswith("Face") or name.startswith("Body")):
            continue
        if "matrix" in n and not np.allclose(n["matrix"], np.eye(4).ravel(order="F"), atol=1e-6):
            return f"{name}: non-identity matrix"
        if any(abs(t) > 1e-6 for t in n.get("translation", [0, 0, 0])):
            return f"{name}: translation {n['translation']}"
        if not np.allclose(n.get("scale", [1, 1, 1]), 1, atol=1e-6):
            return f"{name}: scale {n['scale']}"
        if not np.allclose(n.get("rotation", [0, 0, 0, 1]), [0, 0, 0, 1], atol=1e-6):
            return f"{name}: rotation {n['rotation']}"
    return None


class Template:
    def __init__(self, path: Path = TEMPLATE, base_vrm: Path = BASE_VRM):
        d = np.load(path, allow_pickle=True)
        self.V = d["vertices"].astype(np.float32)
        self.F = d["faces"].astype(np.int64)
        self.part = d["face_part"]
        self.n_vert = len(self.V)
        expected = [n for *_, n in PARTS]
        if len(self.F) != sum(expected):
            raise SystemExit(f"template has {len(self.F)} faces, expected {sum(expected)} = {expected}")
        bounds = np.cumsum([0] + expected)
        for (a, b), pid, (role, *_) in zip(zip(bounds[:-1], bounds[1:]), [0, 0, 0, 1, 3], PARTS):
            if not (self.part[a:b] == pid).all():
                raise SystemExit(f"template face_part mismatch in {role}: the template was built in another order")
        self.counts = np.bincount(self.F.ravel(), minlength=self.n_vert).astype(np.float32)
        if (self.counts == 0).any():
            raise SystemExit("template has vertices referenced by no face")
        names = list(d["landmark_names"])
        self.chin_i = int(np.argmin(np.linalg.norm(self.V - d["landmark_xyz"][names.index("chin")], axis=1)))
        gltf, blob = parse_glb(base_vrm)
        parts = find_parts(gltf)
        self.ref = {}
        for role, *_ in PARTS:
            P, U = read_primitive(gltf, blob, parts[role][5])
            self.ref[role] = (U, P.mean(1)[:, 0], P)

    def corners(self, gltf: dict, blob: bytes):
        """Return [T, 3, 3] model corner positions in template face order (canonical frame, metres), NaN for a
        missing scalp, and the flags (triangle order unchanged, scalp missing).
        """
        parts = find_parts(gltf)
        out, order_same, scalp_missing = [], True, False
        for role, _, _, n_tri in PARTS:
            if parts[role] is None:
                out.append(np.full((n_tri, 3, 3), np.nan))
                scalp_missing = True
                continue
            P, U = read_primitive(gltf, blob, parts[role][5])
            ref_uv, ref_x, ref_P = self.ref[role]
            if len(U) == len(ref_uv) and np.abs(U - ref_uv).max() < 1e-6:
                out.append(P)
                continue
            order_same = False
            m = match_by_walk(ref_uv, ref_P, U, P)
            if m is not None:
                perm, rot = m
                out.append(np.take_along_axis(P[perm], rot[:, :, None], axis=1))
                continue
            C = corners_by_vertex_uv(ref_uv, ref_P, U, P)
            if C is None:
                raise SkipModel(f"UV match failed: {role}")
            out.append(C)
        return np.concatenate(out, 0).astype(np.float32) * FLIP, order_same, scalp_missing

    def vertices_from_corners(self, C: np.ndarray):
        """Average the corner positions of each template vertex (NaN corners ignored).
        Returns (V [n,3] with NaN where no corner is known, spread [n], valid [n]).
        """
        flat_idx = self.F.ravel()
        P = C.reshape(-1, 3)
        known = np.isfinite(P).all(1)
        acc = np.zeros((self.n_vert, 3), np.float64)
        cnt = np.zeros(self.n_vert, np.float64)
        np.add.at(acc, flat_idx[known], P[known])
        np.add.at(cnt, flat_idx[known], 1.0)
        valid = cnt > 0
        V = np.full((self.n_vert, 3), np.nan, np.float32)
        V[valid] = (acc[valid] / cnt[valid, None]).astype(np.float32)
        dev = np.zeros(len(P), np.float32)
        dev[known] = np.linalg.norm(P[known] - V[flat_idx[known]], axis=1)
        spread = np.zeros(self.n_vert, np.float32)
        np.maximum.at(spread, flat_idx, dev)
        return V, spread, valid

    def normalise_like_template(self, V: np.ndarray) -> np.ndarray:
        """The template's own normalisation: head height chin..top = 1, x/z bbox-centred, chin at y = -0.5."""
        top_y, chin_y = V[:, 1].max(), V[self.chin_i, 1]
        H = top_y - chin_y
        centre = np.array([0.5 * (V[:, 0].min() + V[:, 0].max()), chin_y + 0.5 * H,
                           0.5 * (V[:, 2].min() + V[:, 2].max())], np.float32)
        return (V - centre) / H


def extract_file(path: Path, tpl: Template):
    gltf, blob = parse_glb(path)
    warn = mesh_node_warning(gltf)
    C, order_same, scalp_missing = tpl.corners(gltf, blob)
    V, spread, valid = tpl.vertices_from_corners(C)
    ver = ((gltf.get("extensions") or {}).get("VRM") or {}).get("exporterVersion", "")
    return V, spread, valid, ver, warn, order_same, scalp_missing


def validate_template(tpl: Template) -> bool:
    V, spread, valid, ver, warn, same, _ = extract_file(BASE_VRM, tpl)
    if not valid.all():
        print("validation: some template vertices got no corner")
        return False
    Vn = tpl.normalise_like_template(V)
    err = np.linalg.norm(Vn - tpl.V, axis=1)
    print(f"Base_Female ({ver}): corner spread max {spread.max():.2e} m; triangle order unchanged: {same}; "
          f"vs head.npz after normalisation: max {err.max():.2e}, mean {err.mean():.2e} (template units)")
    if warn:
        print("  node warning:", warn)
    ok = err.max() < 1e-4 and same
    print("  template mapping", "OK" if ok else "FAILED")
    return ok


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", type=Path, default=RAW_DEFAULT)
    ap.add_argument("--out", type=Path, default=HEADS_DEFAULT)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--delete-vrm", action="store_true", help="remove the .vrm after a successful extraction")
    ap.add_argument("--validate-template", action="store_true")
    ap.add_argument("--max-spread", type=float, default=1e-4, help="largest corner disagreement in metres; a model above it is skipped")
    ap.add_argument("--redo", action="store_true", help="re-extract models already in the output")
    args = ap.parse_args()

    tpl = Template()
    if args.validate_template:
        return 0 if validate_template(tpl) else 1

    args.out.mkdir(parents=True, exist_ok=True)
    vrms = sorted(args.raw.glob("*/*.vrm"))
    if args.limit:
        vrms = vrms[: args.limit]
    done = set() if args.redo else {p.stem for p in args.out.glob("*.npz")}
    index = open(args.out / "index.jsonl", "a", encoding="utf-8")
    ok = skipped = present = reordered = no_scalp = 0
    reasons: dict[str, int] = {}
    heights, spreads = [], []
    t0 = time.time()
    for p in vrms:
        mid = p.stem
        if mid in done:
            present += 1
            continue
        try:
            V, spread, valid, ver, warn, same, scalp_missing = extract_file(p, tpl)
            if spread.max() > args.max_spread:
                raise SkipModel(f"corner spread {spread.max():.1e} m")
            if not np.isfinite(V[valid]).all():
                raise SkipModel("non-finite positions")
        except SkipModel as e:
            skipped += 1
            key = str(e)[:40]
            reasons[key] = reasons.get(key, 0) + 1
            index.write(json.dumps({"id": mid, "ok": False, "reason": str(e)}) + "\n")
            continue
        except (struct.error, KeyError, IndexError, ValueError, OSError) as e:
            skipped += 1
            key = f"{type(e).__name__}"
            reasons[key] = reasons.get(key, 0) + 1
            index.write(json.dumps({"id": mid, "ok": False, "reason": f"{type(e).__name__}: {e}"[:200]}) + "\n")
            continue
        H = float(np.nanmax(V[:, 1]) - V[tpl.chin_i, 1])
        rec = {"id": mid, "ok": True, "exporter": ver, "head_height_m": round(H, 4), "same_order": bool(same),
               "scalp_missing": bool(scalp_missing), "spread_max_m": float(spread.max()), "node_warning": warn}
        np.savez_compressed(args.out / f"{mid}.npz", vertices=V, valid=valid, spread=spread, exporter=ver,
                            head_height_m=H, scalp_missing=scalp_missing)
        index.write(json.dumps(rec) + "\n")
        index.flush()
        heights.append(H)
        spreads.append(float(spread.max()))
        ok += 1
        reordered += int(not same)
        no_scalp += int(scalp_missing)
        if args.delete_vrm:
            p.unlink()
    index.close()
    print(f"extracted {ok} ({reordered} needed the UV permutation, {no_scalp} without scalp), "
          f"already present {present}, skipped {skipped} of {len(vrms)} in {time.time() - t0:.0f} s")
    if heights:
        h = np.array(heights)
        print(f"head height (chin..top): median {np.median(h):.3f} m, range {h.min():.3f}..{h.max():.3f}; "
              f"corner spread max {max(spreads):.1e} m")
    for k, v in sorted(reasons.items(), key=lambda kv: -kv[1]):
        print(f"  skipped x{v}: {k}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
