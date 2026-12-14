"""Dependency-light mesh renderer (NumPy + PIL): painter's algorithm with flat Lambert shading, or a z-buffer
rasteriser with Gouraud shading and supersampling.

Renders candidate previews and silhouette masks without any OpenGL / CUDA rasteriser; orthographic camera
looking along `forward`, the mesh normalised to the unit cube first. Also holds Loop subdivision
(loop_subdivide, subdivide_parts), a ray-cast thickness profile (thickness_stats) and turntable frames.
"""
import numpy as np
import trimesh
from PIL import Image, ImageDraw

VIEWS = {
    "+z": ((0, 0, 1), (0, 1, 0)), "-z": ((0, 0, -1), (0, 1, 0)),
    "+x": ((1, 0, 0), (0, 1, 0)), "-x": ((-1, 0, 0), (0, 1, 0)),
    "+y": ((0, 1, 0), (0, 0, -1)), "-y": ((0, -1, 0), (0, 0, 1)),
}


def normalise(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    m = mesh.copy()
    m.apply_translation(-m.bounding_box.centroid)
    m.apply_scale(1.0 / max(m.extents))
    return m


def render(mesh: trimesh.Trimesh, forward, up, size=512, light=(0.3, 0.5, 1.0), bg=(128, 128, 128), face_colors=None,
           smooth=False, ss=1):
    """Return (RGB image, boolean silhouette mask). `forward` points from the camera into the scene;
    `face_colors` is an optional (F, 3) uint8 base colour per face. Painter's algorithm with flat
    shading by default; `smooth=True` or `ss > 1` use the z-buffer rasteriser (Gouraud shading with
    `smooth`, `ss` x supersampling).
    """
    f = np.asarray(forward, float); f /= np.linalg.norm(f)
    u = np.asarray(up, float); u = u - f * (u @ f); u /= np.linalg.norm(u)
    r = np.cross(f, u)
    R = np.stack([r, u, -f])
    v = mesh.vertices @ R.T
    faces = mesh.faces

    n = mesh.face_normals @ R.T
    l = np.asarray(light, float); l /= np.linalg.norm(l)
    shade = np.clip(n @ l, 0, 1) * 0.75 + 0.25
    back = n[:, 2] < 0
    base = None if face_colors is None else np.asarray(face_colors, float)
    margin = 0.05
    if smooth or ss > 1:
        vshade = np.clip((mesh.vertex_normals @ R.T) @ l, 0, 1) * 0.75 + 0.25 if smooth else None
        return _render_zbuffer(v, faces, shade, vshade, back, base, size, ss, bg, margin)

    tri = v[faces]
    depth = tri[:, :, 2].mean(axis=1)
    order = np.argsort(depth)
    xy = tri[:, :, :2]
    xy = (xy * (1 - 2 * margin) + 0.5) * size
    xy[:, :, 1] = size - xy[:, :, 1]

    img = Image.new("RGB", (size, size), bg)
    d = ImageDraw.Draw(img)
    for i in order:
        s = shade[i] * (0.5 if back[i] else 1.0)
        if base is None:
            g = int(255 * s)
            col = (g, g, g)
        else:
            col = tuple(int(c) for c in np.clip(base[i] * s, 0, 255))
        d.polygon([tuple(p) for p in xy[i]], fill=col)
    arr = np.asarray(img)
    mask = np.any(arr != np.array(bg, np.uint8), axis=2)
    return img, mask


def _render_zbuffer(v, faces, shade, vshade, back, base, size, ss, bg, margin):
    """Z-buffer rasteriser: barycentric coverage per face over its pixel bounding box, Gouraud shading when
    per-vertex shades are given, supersampled by `ss` and filtered down. Returns (image, hit mask).
    """
    S = size * ss
    xy = (v[:, :2] * (1 - 2 * margin) + 0.5) * S
    xy[:, 1] = S - xy[:, 1]
    z = v[:, 2]
    zbuf = np.full((S, S), -np.inf)
    img = np.empty((S, S, 3))
    img[:] = bg
    white = np.full(3, 255.0)
    for i, (a, b, c) in enumerate(faces):
        pa, pb, pc = xy[a], xy[b], xy[c]
        area = (pb[0] - pa[0]) * (pc[1] - pa[1]) - (pb[1] - pa[1]) * (pc[0] - pa[0])
        if abs(area) < 1e-12:
            continue
        x0, x1 = max(int(np.floor(min(pa[0], pb[0], pc[0]))), 0), min(int(np.ceil(max(pa[0], pb[0], pc[0]))), S - 1)
        y0, y1 = max(int(np.floor(min(pa[1], pb[1], pc[1]))), 0), min(int(np.ceil(max(pa[1], pb[1], pc[1]))), S - 1)
        if x1 < x0 or y1 < y0:
            continue
        X, Y = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5)
        wa = ((pb[0] - X) * (pc[1] - Y) - (pb[1] - Y) * (pc[0] - X)) / area
        wb = ((X - pa[0]) * (pc[1] - pa[1]) - (Y - pa[1]) * (pc[0] - pa[0])) / area
        wc = 1.0 - wa - wb
        zi = wa * z[a] + wb * z[b] + wc * z[c]
        sub = zbuf[y0:y1 + 1, x0:x1 + 1]
        upd = (wa >= -1e-6) & (wb >= -1e-6) & (wc >= -1e-6) & (zi > sub)
        if not upd.any():
            continue
        sub[upd] = zi[upd]
        sh = (wa * vshade[a] + wb * vshade[b] + wc * vshade[c]) if vshade is not None else np.full_like(zi, shade[i])
        if back[i]:
            sh = sh * 0.5
        col = white if base is None else base[i]
        tile = img[y0:y1 + 1, x0:x1 + 1]
        tile[upd] = col[None, :] * sh[upd][:, None]
    out = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))
    hit = np.isfinite(zbuf)
    if ss > 1:
        out = out.resize((size, size), Image.LANCZOS)
        hit = hit.reshape(size, ss, size, ss).mean(axis=(1, 3)) >= 0.5
    return out, hit


def render_views(mesh: trimesh.Trimesh, names=("+z", "-z", "+x", "-x", "+y", "-y"), size=512):
    m = normalise(mesh)
    return {n: render(m, *VIEWS[n], size=size) for n in names}


def loop_subdivide(V, F):
    """One Loop subdivision step with the standard boundary rules for open edges (ear holes, neck, the eye and
    mouth patches). Returns (V, F); the added vertices follow the original ones. V may have any number of
    columns (the identity matrix gives the subdivision operator).
    """
    V, F = np.asarray(V, float), np.asarray(F)
    E = np.sort(F[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1)
    Eu, inv, cnt = np.unique(E, axis=0, return_inverse=True, return_counts=True)
    inv = inv.reshape(len(F), 3)
    boundary = cnt == 1
    opp = np.zeros((len(Eu), V.shape[1]))
    np.add.at(opp, inv.ravel(), V[F[:, [2, 0, 1]].ravel()])
    ends = V[Eu[:, 0]] + V[Eu[:, 1]]
    V_edge = np.where(boundary[:, None], 0.5 * ends, 0.375 * ends + 0.125 * opp)
    n = np.bincount(Eu.ravel(), minlength=len(V))
    nb = np.zeros_like(V)
    np.add.at(nb, Eu[:, 0], V[Eu[:, 1]])
    np.add.at(nb, Eu[:, 1], V[Eu[:, 0]])
    beta = np.where(n == 3, 3.0 / 16.0, 3.0 / (8.0 * np.maximum(n, 1)))
    V_in = (1 - n * beta)[:, None] * V + beta[:, None] * nb
    be = Eu[boundary]
    bn = np.zeros_like(V)
    np.add.at(bn, be[:, 0], V[be[:, 1]])
    np.add.at(bn, be[:, 1], V[be[:, 0]])
    bcount = np.bincount(be.ravel(), minlength=len(V))
    V_b = np.where((bcount == 2)[:, None], 0.75 * V + 0.125 * bn, V)
    V_even = np.where((bcount > 0)[:, None], V_b, V_in)
    e = inv + len(V)
    F2 = np.concatenate([np.stack([F[:, 0], e[:, 0], e[:, 2]], 1), np.stack([F[:, 1], e[:, 1], e[:, 0]], 1),
                         np.stack([F[:, 2], e[:, 2], e[:, 1]], 1), np.stack([e[:, 0], e[:, 1], e[:, 2]], 1)])
    return np.concatenate([V_even, V_edge]), F2


def subdivide_parts(V, F, part, iterations=1):
    """Loop-subdivide each part separately (skin / eye surface / mouth are disjoint meshes) so the per-face part
    ids survive. `iterations`: one count for all parts or {part id: count}. Returns (V, F, part); vertex order
    of a part that is not subdivided is unchanged. For display / export; the fitter uses the base mesh.
    """
    Vs, Fs, Ps, off = [], [], [], 0
    for pid in np.unique(part):
        f = F[part == pid]
        used_idx, inv = np.unique(f, return_inverse=True)
        v2, f2 = V[used_idx], inv.reshape(f.shape)
        for _ in range(iterations.get(int(pid), 0) if isinstance(iterations, dict) else iterations):
            v2, f2 = loop_subdivide(v2, f2)
        Vs.append(v2)
        Fs.append(f2 + off)
        Ps.append(np.full(len(f2), pid, np.int64))
        off += len(v2)
    return np.concatenate(Vs), np.concatenate(Fs), np.concatenate(Ps)


def thickness_stats(mesh: trimesh.Trimesh, n: int = 24) -> dict:
    """Ray-cast thickness profile: an n x n grid of rays along -z through the normalised mesh's xy box;
    per ray, thickness = last hit - first hit in units of the mesh width. Returns hit_frac,
    thick_mean, thick_cv (coefficient of variation), solid_frac (material between paired enter / exit
    hits over the thickness) and mean_hits.
    """
    m = normalise(mesh)
    (x0, y0, _), (x1, y1, _) = m.bounds
    width = x1 - x0
    xs = np.linspace(x0, x1, n + 2)[1:-1]
    ys = np.linspace(y0, y1, n + 2)[1:-1]
    gx, gy = np.meshgrid(xs, ys)
    origins = np.stack([gx.ravel(), gy.ravel(), np.full(gx.size, 2.0)], axis=1)
    dirs = np.tile([0.0, 0.0, -1.0], (len(origins), 1))
    locs, idx_ray, _ = m.ray.intersects_location(origins, dirs, multiple_hits=True)
    thick = np.zeros(len(origins))
    inside = np.zeros(len(origins))
    hits = np.zeros(len(origins), int)
    for r in np.unique(idx_ray):
        z = np.unique(np.round(locs[idx_ray == r, 2], 4))
        thick[r] = (z.max() - z.min()) / width
        hits[r] = len(z)
        zz = z[::-1] if len(z) % 2 == 0 else z[::-1][:-1]
        inside[r] = float(np.sum(zz[0::2] - zz[1::2])) / width if len(zz) >= 2 else 0.0
    hit = thick > 1e-4
    t, s, h = thick[hit], inside[hit], hits[hit]
    if len(t) == 0:
        return {"hit_frac": 0.0, "thick_mean": 0.0, "thick_cv": 0.0, "solid_frac": 0.0, "mean_hits": 0.0}
    return {"hit_frac": round(float(hit.mean()), 3), "thick_mean": round(float(t.mean()), 3),
            "thick_cv": round(float(t.std() / t.mean()), 3) if t.mean() > 0 else 0.0,
            "solid_frac": round(float(s.sum() / t.sum()), 3) if t.sum() > 0 else 0.0,
            "mean_hits": round(float(h.mean()), 2)}


def turntable(mesh: trimesh.Trimesh, n_frames=24, size=384, axis_up=(0, 1, 0), start_forward=(0, 0, 1)):
    """Frames of the mesh with the camera rotating around `axis_up`, starting from `start_forward`."""
    m = normalise(mesh)
    up = np.asarray(axis_up, float)
    f0 = np.asarray(start_forward, float)
    frames = []
    for k in range(n_frames):
        a = 2 * np.pi * k / n_frames
        rot = trimesh.transformations.rotation_matrix(a, up)[:3, :3]
        frames.append(render(m, rot @ f0, up, size=size)[0])
    return frames
