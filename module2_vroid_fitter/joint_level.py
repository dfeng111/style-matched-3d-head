"""The joint level of the fit as regional transforms.

Every region of the face is a joint: a centre, a smooth weight over the head (ramps and Gaussians in the
canonical frame, mirrored left / right) and a transform (anisotropic scale about the centre, translation, a
corner lift for the mouth) applied to each vertex in proportion to its weight; the joints' displacements add.
"""
from __future__ import annotations

import torch

NAMES = ["width", "depth", "jaw", "cheek", "chin_w", "forehead", "eye_gap",
         "jaw_w", "chin_pt", "mouth_w", "mouth_y", "mouth_curve", "nose_y", "nose_z", "chin_z"]
DEPTH_LOCKED = ("nose_z", "chin_z")


def weights(V, tpl):
    """The joints' weights at the points V [N,3] (analytic in the canonical frame)."""
    x, y, z = V[:, 0], V[:, 1], V[:, 2]
    eye_y, chin_y, top_y = tpl["eye_y"], tpl["chin_y"], tpl["top_y"]
    H = eye_y - chin_y
    w_low = torch.clamp((eye_y - y) / H, 0, 1)
    w_up = torch.clamp((y - eye_y) / (top_y - eye_y), 0, 1)
    my, ny = tpl["mouth_y"], tpl["nose_y"]
    return {"H": H, "w_low": w_low, "w_up": w_up,
            "cheek": 4 * w_low * (1 - w_low),
            "jaw_band": torch.exp(-((w_low - 0.78) / 0.16) ** 2),
            "chin_w": w_low ** 2,
            "chin_tip": torch.exp(-(x / 0.10) ** 2) * w_low ** 6,
            "eyes": torch.exp(-((y - eye_y) / 0.08) ** 2),
            "mouth": torch.exp(-((y - my) / 0.07) ** 2) * torch.exp(-(x / 0.16) ** 2),
            "mouth_curve": torch.clamp((x / tpl["mouth_hw"]) ** 2, max=1.5) * torch.exp(-((y - my) / 0.05) ** 2) * torch.exp(-(x / 0.12) ** 2),
            "nose": torch.exp(-((y - ny) / 0.08) ** 2) * torch.exp(-(x / 0.10) ** 2) * torch.clamp((z - 0.30) / 0.10, 0, 1)}


def apply(V, p, tpl):
    """V [N,3] canonical points, p: name -> 0-d tensor (missing names count as 0). Returns the deformed points."""
    g = lambda n: p[n] if n in p else torch.tensor(0.0)   # noqa: E731
    x, y, z = V[:, 0], V[:, 1], V[:, 2]
    w = weights(V, tpl)
    H, up = w["H"], tpl["top_y"] - tpl["eye_y"]
    dx = x * (g("width") + g("cheek") * w["cheek"] + g("chin_w") * w["chin_w"] + g("jaw_w") * w["jaw_band"]
              + g("eye_gap") * w["eyes"] + g("mouth_w") * w["mouth"])
    dy = (-g("jaw") * w["w_low"] * H
          + g("forehead") * w["w_up"] * up
          - g("chin_pt") * w["chin_tip"] * H
          + g("mouth_y") * w["mouth"] * H + g("mouth_curve") * w["mouth_curve"] * H
          + g("nose_y") * w["nose"] * H)
    dz = z * g("depth") + g("nose_z") * w["nose"] * H + g("chin_z") * w["chin_tip"] * H
    return torch.stack([x + dx, y + dy, z + dz], dim=1)
