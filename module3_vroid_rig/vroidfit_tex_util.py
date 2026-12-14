"""Light numpy-only helpers for the texture and layer scripts (module3_vroid_rig/vroidfit_tex6.py,
module3_vroid_rig/vroidfit_layers.py): the fitted pose's projection, and the UV rasteriser, depth map and
constants of module3_vroid_rig/vroidfit_texture.py.

Projection: the fitter's weak perspective, R = Rz(roll) Ry(yaw) Rx(pitch) with roll = -pose_deg.roll, yaw =
pose_deg.yaw, pitch = pose_deg.pitch (radians); Vc = V R^T; crop xy = (Vc.x s + tx, -Vc.y s + ty).
"""
import math

import numpy as np

SHINE_DRAWN, SHINE_TEXEL = 12, 20
INK, INK_NEAR_EYE = 0.8, 0.2
SKIN19 = (1, 2, 3, 10, 11, 12, 13, 17)
ALLOW = {"face": SKIN19 + (4, 5), "skull": SKIN19, "ear": (1, 7, 8), "neck": (1, 14), "mouth": (11, 12, 13, 1)}


def pose_tensors(params):
    pd = params["pose_deg"]
    roll, yaw, pitch = -math.radians(pd["roll"]), math.radians(pd["yaw"]), math.radians(pd["pitch"])
    cr, sr, cy, sy, cp, sp = math.cos(roll), math.sin(roll), math.cos(yaw), math.sin(yaw), math.cos(pitch), math.sin(pitch)
    Rz = np.array([[cr, -sr, 0], [sr, cr, 0], [0, 0, 1.0]])
    Ry = np.array([[cy, 0, sy], [0, 1.0, 0], [-sy, 0, cy]])
    Rx = np.array([[1.0, 0, 0], [0, cp, -sp], [0, sp, cp]])
    return {"R": Rz @ Ry @ Rx, "s": float(params["scale_px_per_unit"]), "tx": float(params["translation_px"][0]),
            "ty": float(params["translation_px"][1])}


def project_np(P, pose):
    Vc = np.asarray(P, np.float64) @ pose["R"].T
    xy = np.stack([Vc[:, 0] * pose["s"] + pose["tx"], -Vc[:, 1] * pose["s"] + pose["ty"]], 1)
    return xy, Vc


def corner_mesh(V, F, uvf, names):
    """Split vertices along UV seams: one vertex per (row, uv) pair. Returns positions, faces,
    uvs and each vertex's source row.
    """
    key = np.concatenate([F.reshape(-1, 1).astype(np.float64), np.round(uvf.reshape(-1, 2) * 1e6)], 1)
    uq, inv = np.unique(key, axis=0, return_inverse=True)
    rows = uq[:, 0].astype(np.int64)
    uv = uq[:, 1:] / 1e6
    return V[rows], inv.reshape(F.shape), uv.astype(np.float32), rows


def raster_uv(uv_faces, res):
    """For every texel of the res x res atlas: the face id (-1 where none) and the barycentrics
    (CPU, per-triangle bounding boxes).
    """
    fid = np.full((res, res), -1, np.int32)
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
    """Front-most camera-space z (toward the viewer) per crop pixel, -inf where no triangle covers it."""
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
