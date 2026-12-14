"""Module 4: 2048x2048 De-Lit Skin Albedo and Lash-Free Spherical Eyeball Baking.

Standalone algorithmic implementation of the four core operations used in Track A:
  1. order-2 spherical harmonics IRLS front de-lighting on spatially blurred surface normals;
  2. mesh-domain discrete Laplacian harmonic fill (L_ff u_f = -L_fk u_k) across occluded side-scalp, ears, and
     back of head (eliminating UV seam discontinuities);
  3. zero-dilation projected eyelid-rim inpainting + curved eyelid-margin color continuation with upper-socket
     ambient occlusion;
  4. lash-free, exposure-matched spherical eyeball texture synthesis with lower-to-upper iris completion.
"""

from __future__ import annotations

import cv2
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.ndimage import distance_transform_edt, gaussian_filter, grey_dilation, map_coordinates
from scipy.spatial import cKDTree


def smoothstep(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def bilinear_sample(img: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    x = np.clip(x, 0.0, w - 1.001)
    y = np.clip(y, 0.0, h - 1.001)
    x0 = np.floor(x).astype(np.int32)
    y0 = np.floor(y).astype(np.int32)
    fx = (x - x0)[..., None]
    fy = (y - y0)[..., None]
    a, b = img[y0, x0], img[y0, x0 + 1]
    c, d = img[y0 + 1, x0], img[y0 + 1, x0 + 1]
    return (a * (1.0 - fx) + b * fx) * (1.0 - fy) + (c * (1.0 - fx) + d * fx) * fy


def sh_basis_order2(normals: np.ndarray) -> np.ndarray:
    """Evaluate 9-band order-2 spherical harmonic basis on unit normals (N, 3)."""
    x, y, z = normals[:, 0], normals[:, 1], normals[:, 2]
    return np.stack(
        [
            np.ones_like(x),
            x,
            y,
            z,
            x * y,
            x * z,
            y * z,
            x * x - y * y,
            3.0 * z * z - 1.0,
        ],
        axis=1,
    )


def spatially_blur_normals(
    V: np.ndarray,
    F: np.ndarray,
    voxel_size: float = 0.5,
    sigma: float = 1.5,
) -> np.ndarray:
    """Blur area-weighted face normals on a 3D grid so SH de-lighting ignores fine pores/wrinkles."""
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    fc = V[F].mean(axis=1)
    lo = fc.min(axis=0) - 4.0 * sigma
    gi = np.floor((fc - lo) / voxel_size).astype(int)
    grid_shape = tuple(gi.max(axis=0) + int(np.ceil(4.0 * sigma / voxel_size)) + 2) + (3,)
    grid = np.zeros(grid_shape, dtype=np.float64)
    np.add.at(grid, (gi[:, 0], gi[:, 1], gi[:, 2]), fn)
    q = ((V - lo) / voxel_size - 0.5).T
    n_blur = np.stack(
        [map_coordinates(gaussian_filter(grid[..., k], sigma / voxel_size), q, order=1) for k in range(3)],
        axis=1,
    )
    return n_blur / np.maximum(np.linalg.norm(n_blur, axis=1, keepdims=True), 1e-12)


def fit_sh_delighting_irls(
    normals_cam: np.ndarray,
    rgb_samples: np.ndarray,
    n_iters: int = 6,
) -> tuple[np.ndarray, float]:
    """Robustly fit order-2 SH irradiance coefficients via Huber-style IRLS. Returns
    (coefficients (9, 3), residual scale).
    """
    B = sh_basis_order2(normals_cam)
    w = np.ones(len(B), dtype=np.float64)
    coef = np.zeros((9, 3), dtype=np.float64)
    scale = 1.0
    for _ in range(n_iters):
        coef = np.linalg.lstsq(B * w[:, None], rgb_samples * w[:, None], rcond=None)[0]
        res = np.abs(rgb_samples - B @ coef).mean(axis=1)
        scale = 1.4826 * float(np.median(res)) + 1e-6
        w = 1.0 / np.maximum(1.0, res / (2.0 * scale))
    return coef, scale


def mesh_laplacian_harmonic_fill(
    F: np.ndarray,
    n_verts: int,
    vertex_rgb: np.ndarray,
    known_mask: np.ndarray,
) -> np.ndarray:
    """Solve L_ff u_f = -L_fk u_k on the welded 3D mesh edge graph (zero UV seam jumps)."""
    edges = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]], axis=0)
    edges = np.concatenate([edges, edges[:, ::-1]], axis=0)
    adj = sp.coo_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1])), shape=(n_verts, n_verts)).tocsr()
    adj.data[:] = 1.0
    L = (sp.diags(np.asarray(adj.sum(axis=1)).ravel()) - adj).tocsr()

    free_idx = np.nonzero(~known_mask)[0]
    known_idx = np.nonzero(known_mask)[0]
    filled = vertex_rgb.copy()
    if len(free_idx) == 0 or len(known_idx) == 0:
        return filled

    solve = spla.factorized(L[free_idx][:, free_idx].tocsc())
    for ch in range(3):
        filled[free_idx, ch] = solve(-(L[free_idx][:, known_idx] @ vertex_rgb[known_idx, ch]))
    return filled


def continue_eyelid_margin_colors(
    P_tex: np.ndarray,
    w_tex: np.ndarray,
    col_tex: np.ndarray,
    fill_tex: np.ndarray,
    lid_pts_3d: np.ndarray,
    upper_lid_pts_3d: np.ndarray,
    in_eye_mask: np.ndarray,
    k_neighbors: int = 16,
) -> np.ndarray:
    """Propagate visible eyelid-rim color smoothly onto rolled inner-eyelid texels with upper-socket AO."""
    out = fill_tex.copy()
    d_lid, _ = cKDTree(lid_pts_3d).query(P_tex)
    need_fill = (d_lid < 0.45) & (w_tex < 0.995)
    lid_src = (d_lid < 0.55) & (w_tex > 0.85) & (~in_eye_mask)
    if not need_fill.any() or int(lid_src.sum()) < 32:
        return out

    src_idx = np.nonzero(lid_src)[0]
    dst_idx = np.nonzero(need_fill)[0]
    k_nn = min(k_neighbors, len(src_idx))
    _, nn_idx = cKDTree(P_tex[src_idx]).query(P_tex[dst_idx], k=k_nn)
    lid_col = col_tex[src_idx[nn_idx]].mean(axis=1)

    d_up, _ = cKDTree(upper_lid_pts_3d).query(P_tex[dst_idx])
    upper_ao = 1.0 - 0.14 * (1.0 - smoothstep((d_up - 0.18) / 0.14)) * (1.0 - w_tex[dst_idx])
    lid_col = lid_col * upper_ao[:, None]

    blend = (1.0 - smoothstep((d_lid[dst_idx] - 0.28) / 0.17))[:, None]
    out[dst_idx] = out[dst_idx] * (1.0 - blend) + lid_col * blend
    return out


def synthesize_lash_free_eyeball_canvas(
    portrait_rgb: np.ndarray,
    upper_lid_xy: np.ndarray,
    lower_lid_xy: np.ndarray,
) -> np.ndarray:
    """Build a lash-free, exposure-matched eyeball canvas for one eye: the upper boundary is pulled down to
    exclude the dark upper eyelashes, the sclera luminance is estimated from the portrait itself, and the
    upper iris arc occluded by lashes is completed by vertical mirroring of the clean lower iris.
    """
    h, w = portrait_rgb.shape[:2]
    gy, gx = np.mgrid[0:h, 0:w]
    loop = np.vstack([upper_lid_xy, lower_lid_xy[-2:0:-1]])

    m_full = np.zeros((h, w), np.uint8)
    cv2.fillPoly(m_full, [np.rint(loop).astype(np.int32).reshape(-1, 1, 2)], 1)

    eye_h = max(6.0, float(lower_lid_xy[:, 1].max() - upper_lid_xy[:, 1].min()))
    up_in = upper_lid_xy.copy()
    up_in[:, 1] += max(2.2, 0.14 * eye_h)
    m_clean = np.zeros((h, w), np.uint8)
    cv2.fillPoly(m_clean, [np.rint(np.vstack([up_in, lower_lid_xy[-2:0:-1]])).astype(np.int32).reshape(-1, 1, 2)], 1)
    m_clean = (m_clean > 0) & (m_full > 0)

    eye_px = portrait_rgb[m_clean]
    lum = eye_px.mean(axis=1)
    lo_p, hi_p = np.percentile(lum, [80, 95])
    scl_sel = (lum >= lo_p) & (lum <= max(hi_p, lo_p + 1e-4))
    raw_scl = np.median(eye_px[scl_sel], axis=0).astype(np.float32)
    scl_v = float(np.clip(raw_scl.mean(), 0.35, 0.85))
    neutral_scl = np.array([scl_v, scl_v * 0.99, scl_v * 0.985], dtype=np.float32)
    sclera_col = (0.45 * raw_scl + 0.55 * neutral_scl).astype(np.float32)

    ex_min, ex_max = float(loop[:, 0].min()), float(loop[:, 0].max())
    ex_w = ex_max - ex_min
    mid_x = (gx >= ex_min + 0.18 * ex_w) & (gx <= ex_max - 0.18 * ex_w)
    iris_thr = float(np.percentile(lum, 42))
    iris_m = m_clean & mid_x & (portrait_rgb.mean(axis=2) <= min(iris_thr, scl_v - 0.14))
    n_cc, lab_cc, st_cc, _ = cv2.connectedComponentsWithStats(iris_m.astype(np.uint8), 8)
    if n_cc > 1:
        iris_m = lab_cc == (1 + int(np.argmax(st_cc[1:, cv2.CC_STAT_AREA])))

    iy, ix = np.nonzero(iris_m)
    cy_eye = 0.5 * (float(upper_lid_xy[:, 1].min()) + float(lower_lid_xy[:, 1].max()))
    if len(ix) >= 15:
        x0_i, x1_i = np.percentile(ix, [3, 97])
        cx_i = 0.5 * (x0_i + x1_i)
        r_i = float(np.clip(0.51 * (x1_i - x0_i), 0.35 * eye_h, 0.58 * eye_h))
        y_bot = float(np.percentile(iy, 96))
        cy_i = float(np.clip(y_bot - r_i, cy_eye - 0.18 * eye_h, cy_eye + 0.12 * eye_h))
    else:
        cx_i = 0.5 * (ex_min + ex_max)
        cy_i = float(loop[:, 1].mean())
        r_i = 0.46 * eye_h

    rr = np.hypot(gx - cx_i, gy - cy_i)
    upper_ao = 1.0 - 0.24 * smoothstep((cy_eye - gy) / max(3.0, 0.45 * eye_h))
    sclera_bg = sclera_col[None, None, :] * upper_ao[..., None]

    w_vis = smoothstep(distance_transform_edt(m_clean) / 2.2)[..., None]
    canvas = (portrait_rgb * w_vis + sclera_bg * (1.0 - w_vis)).astype(np.float32)

    y_top_clean = np.full(w, h, dtype=np.float64)
    for col_x in range(max(0, int(cx_i - r_i - 4)), min(w, int(cx_i + r_i + 5))):
        ys = np.nonzero(m_clean[:, col_x])[0]
        if len(ys) > 0:
            y_top_clean[col_x] = float(ys[0])

    iris_layer = portrait_rgb.copy()
    top_occ = (rr <= r_i * 1.08) & (gy < y_top_clean[None, :] + 1.5) & (gy < cy_i)
    if top_occ.any():
        ty, tx = np.nonzero(top_occ)
        t_occ = smoothstep((y_top_clean[tx] + 1.5 - ty) / 2.5)[:, None]
        my = np.clip(2.0 * cy_i - ty, 0.0, h - 1.001)
        mx = np.clip(tx.astype(np.float64), 0.0, w - 1.001)
        iris_layer[ty, tx] = iris_layer[ty, tx] * (1.0 - t_occ) + (bilinear_sample(portrait_rgb, mx, my) * 0.88) * t_occ

    iris_w = (1.0 - smoothstep((rr - (r_i - 1.0)) / 1.8))[..., None]
    return np.clip(iris_layer * iris_w + canvas * (1.0 - iris_w), 0.0, 1.0).astype(np.float32)


def dilate_uv_gutter(atlas_rgb: np.ndarray, valid_mask: np.ndarray, radius_px: int = 8) -> np.ndarray:
    """Extend valid UV-island border colors outward to prevent dark seam bleeding during mipmapping."""
    atlas = atlas_rgb.copy()
    filled = valid_mask.copy()
    for _ in range(radius_px):
        grown = np.stack([grey_dilation(atlas[..., k] * filled, size=3) for k in range(3)], axis=-1)
        cnt = grey_dilation(filled.astype(np.float32), size=3)
        new_px = (~filled) & (cnt > 0)
        atlas[new_px] = grown[new_px]
        filled |= new_px
    return atlas
