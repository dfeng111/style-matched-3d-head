"""Module 1: consistency-gated dark-skin head-mask fallback.

When the color-threshold skin rule disagrees with the neural face parser (IoU < 0.80, as on dark or
shadowed skin tones), the plain-backdrop head silhouette is taken instead; the parser's mask is taken when
the backdrop segmentation is implausible.
"""

from __future__ import annotations

import cv2
import numpy as np


def compute_iou(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
    """Binary mask Intersection-over-Union."""
    a = np.asarray(mask_a, dtype=bool)
    b = np.asarray(mask_b, dtype=bool)
    return float((a & b).sum() / max(1, (a | b).sum()))


def backdrop_silhouette(
    img_rgb: np.ndarray,
    landmarks: dict[str, np.ndarray],
    eye_center: np.ndarray,
) -> tuple[np.ndarray, float, np.ndarray]:
    """Segment head + neck silhouette against a plain studio backdrop: background RGB from the top rows
    and side strips above the eye line, a foreground distance threshold adapted to the face-box
    contrast, capture-border rows cleared, the largest component kept, its holes filled. Returns
    (mask, threshold, background RGB).
    """
    a = np.asarray(img_rgb, dtype=np.float64)
    h, w, _ = a.shape
    ey = int(round(float(eye_center[1])))
    bg_samples = np.concatenate(
        [
            a[3:9].reshape(-1, 3),
            a[3:ey, :6].reshape(-1, 3),
            a[3:ey, -6:].reshape(-1, 3),
        ],
        axis=0,
    )
    bg_rgb = np.median(bg_samples, axis=0)
    dist = np.linalg.norm(a - bg_rgb, axis=2)

    xs = sorted([float(landmarks["eye_outer_L"][0]), float(landmarks["eye_outer_R"][0])])
    my = 0.5 * (float(landmarks["mouth_corner_L"][1]) + float(landmarks["mouth_corner_R"][1]))
    face_patch = dist[int(eye_center[1]) : int(my) + 1, int(xs[0]) : int(xs[1]) + 1]
    thr = max(25.0, 0.5 * float(np.median(face_patch))) if face_patch.size else 25.0

    mask = dist > thr
    mask[mask.mean(axis=1) > 0.80] = False
    top = mask[:3]
    top[top.mean(axis=1) > 0.40] = False

    mask_u8 = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n_cc, labels, stats, _ = cv2.connectedComponentsWithStats(mask_u8, 8)
    if n_cc <= 1:
        return np.zeros((h, w), dtype=bool), thr, bg_rgb

    largest = (labels == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))).astype(np.uint8)
    padded = np.pad(largest, 1)
    flood_buf = np.zeros((h + 4, w + 4), np.uint8)
    cv2.floodFill(padded, flood_buf, (0, 0), 1)
    filled = largest | (1 - padded[1:-1, 1:-1])
    return filled.astype(bool), thr, bg_rgb


def select_skin_mask(
    color_mask: np.ndarray,
    parser_mask: np.ndarray,
    silhouette_mask: np.ndarray,
    eye_interior: np.ndarray,
    mask_policy: str = "auto",
) -> tuple[np.ndarray, str, dict[str, float]]:
    """Choose between color rule, backdrop silhouette, and face parser via consistency gating; the eye interior
    is removed. Returns (mask, chosen source, stats).
    """
    iou_col_parser = compute_iou(color_mask, parser_mask)
    iou_sil_parser = compute_iou(silhouette_mask, parser_mask)
    area_ratio = float(silhouette_mask.sum()) / max(1.0, float(parser_mask.sum()))

    if mask_policy == "parser":
        chosen = "parser"
    elif iou_col_parser >= 0.80:
        chosen = "color_rule"
    elif iou_sil_parser >= 0.60 and area_ratio <= 1.60:
        chosen = "backdrop_silhouette"
    else:
        chosen = "parser"

    selected = {
        "color_rule": color_mask,
        "backdrop_silhouette": silhouette_mask,
        "parser": parser_mask,
    }[chosen] & (~np.asarray(eye_interior, dtype=bool))

    stats = {
        "iou_color_vs_parser": round(iou_col_parser, 4),
        "iou_backdrop_vs_parser": round(iou_sil_parser, 4),
        "silhouette_area_ratio": round(area_ratio, 4),
    }
    return selected.astype(bool), chosen, stats
