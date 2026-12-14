"""Build the canonical bald head template from the CC0 VRoid base model (third_party/vroid_base_female).

The model is rotated to face +z (canonical frame: y up, face +z, image-right +x), centred and scaled to head
height 1. The head = skin parts (vertices first) + the eye surface and the mouth as passive parts with a
per-face part id (0 skin, 1 eye surface, 3 mouth); it carries 3D landmark points, a jaw ring and the socket
rims (the closed boundary loop of the face skin around each eye).

Output: outputs/template/head.npz (+ head.glb, template_preview.jpg).  Usage: python
  module2_vroid_fitter/m3_template.py
"""
import sys
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image, ImageDraw, ImageFont

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / _d) for _d in ("module1_perception", "module2_vroid_fitter", "module3_vroid_rig", "module4_skin_bake", "evaluation") if str(Path(__file__).resolve().parents[1] / _d) not in sys.path]
from m3_eyes import DEFAULT_SPEC, eye_boxes, paint  # noqa: E402
from render_mesh import VIEWS, normalise, render, subdivide_parts  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
VRM = ROOT / "third_party" / "vroid_base_female" / "Base_Female.vrm"
OUT = ROOT / "outputs" / "template"
SKIN_PARTS = ["Face.baked_7", "Body.baked_8", "Body.baked_3"]
EYE_PART, MOUTH_PART = "Face.baked_5", "Face.baked"
EXTRA_PARTS = [("Face.baked_6", 1), ("Face.baked", 3)]


def used(g: trimesh.Trimesh) -> trimesh.Trimesh:
    """Keep only the vertices a primitive actually references."""
    g = g.copy()
    g.remove_unreferenced_vertices()
    return g


def flip_to_plus_z(v: np.ndarray) -> np.ndarray:
    """Rotate 180 deg about y: VRM 0.x faces -z, the canonical frame faces +z."""
    return v * np.array([-1.0, 1.0, -1.0])


def main():
    scene = trimesh.load(str(VRM), file_type="glb", force="scene", process=False)
    G = scene.geometry

    skin = trimesh.util.concatenate([used(G[n]) for n in SKIN_PARTS])
    n_face_faces = len(used(G[SKIN_PARTS[0]]).faces)
    skin.merge_vertices(merge_tex=True, merge_norm=True)
    skin.remove_unreferenced_vertices()
    n_skin = len(skin.vertices)
    face_faces = skin.faces[:n_face_faces]
    is_face_skin = np.zeros(n_skin, bool)
    is_face_skin[np.unique(face_faces)] = True
    extras = [used(G[n]) for n, _ in EXTRA_PARTS]
    head = trimesh.util.concatenate([skin] + extras)
    head.vertices = flip_to_plus_z(head.vertices)
    face_part = np.concatenate([np.zeros(len(skin.faces), np.int64)] +
                               [np.full(len(g.faces), pid, np.int64) for g, (_, pid) in zip(extras, EXTRA_PARTS)])

    eyes = flip_to_plus_z(used(G[EYE_PART]).vertices)
    mouth_c = flip_to_plus_z(used(G[MOUTH_PART]).vertices).mean(0)
    eye_xneg = eyes[eyes[:, 0] < 0].mean(0)
    eye_xpos = eyes[eyes[:, 0] > 0].mean(0)

    V = head.vertices.copy()
    is_skin = np.zeros(len(V), bool)
    is_skin[:n_skin] = True
    top_y = V[:, 1].max()
    front = (V[:, 2] > 0.3 * V[:, 2].max()) & is_skin
    mid = np.abs(V[:, 0]) < 0.012
    chin_i = int(np.argmin(np.where(front & mid, V[:, 1], np.inf)))
    chin_y = V[chin_i, 1]
    eye_y = 0.5 * (eye_xneg[1] + eye_xpos[1])

    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    fe = np.sort(np.concatenate([face_faces[:, [0, 1]], face_faces[:, [1, 2]], face_faces[:, [2, 0]]]), axis=1)
    uniq, cnt = np.unique(fe, axis=0, return_counts=True)
    bedges = uniq[cnt == 1]
    bnd = np.unique(bedges)
    local = {v: i for i, v in enumerate(bnd)}
    rows = [local[a] for a, _ in bedges] + [local[b] for _, b in bedges]
    cols = [local[b] for _, b in bedges] + [local[a] for a, _ in bedges]
    n_loops, loop_of = connected_components(coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(bnd), len(bnd))))
    Hh = top_y - V[:n_skin, 1].min()
    rims, rim_edges = {}, {}
    for side, c0 in ((-1, eye_xneg), (1, eye_xpos)):
        dist = [np.linalg.norm(V[bnd[loop_of == k]] - c0, axis=1).mean() for k in range(n_loops)]
        k = int(np.argmin(dist))
        rims[side] = bnd[loop_of == k]
        rim_edges[side] = bedges[np.isin(bedges, rims[side]).all(1)]
        far = np.linalg.norm(V[rims[side]] - c0, axis=1).max()
        assert np.sign(V[rims[side], 0]).min() == side == np.sign(V[rims[side], 0]).max() and far < 0.18 * Hh, \
            f"socket loop on side {side}: {len(rims[side])} vertices, farthest {far / Hh:.3f} head heights"

    H = top_y - chin_y
    center = np.array([0.5 * (V[:, 0].min() + V[:, 0].max()), chin_y + 0.5 * H, 0.5 * (V[:, 2].min() + V[:, 2].max())])
    V = (V - center) / H
    for p in (eye_xneg, eye_xpos, mouth_c):
        p[:] = (p - center) / H
    top_y, chin_y, eye_y = (top_y - center[1]) / H, (chin_y - center[1]) / H, (eye_y - center[1]) / H
    head.vertices = V
    eye_r = {s: float(np.linalg.norm(V[idx, :2] - V[idx, :2].mean(0), axis=1).mean()) for s, idx in rims.items()}

    hair_y = eye_y + 0.45 * (top_y - eye_y)
    fore_candidates = np.where(np.abs(V[:, 0]) < 0.03)[0]
    forehead_i = int(fore_candidates[np.argmin(np.abs(V[fore_candidates, 1] - hair_y) - 0.5 * V[fore_candidates, 2])])
    nose_band = np.where(is_skin & (np.abs(V[:, 0]) < 0.02) & (V[:, 1] > mouth_c[1]) & (V[:, 1] < eye_y))[0]
    nose_i = int(nose_band[np.argmax(V[nose_band, 2])])
    landmarks = {"eye_xneg": eye_xneg, "eye_xpos": eye_xpos, "mouth": mouth_c, "nose": V[nose_i].copy(),
                 "chin": V[chin_i].copy(), "forehead": V[forehead_i].copy()}

    frontv = (V[:, 2] > 0.05) & is_skin
    frontv[:n_skin] &= is_face_skin
    bands = np.linspace(chin_y, eye_y, 26)
    jaw = []
    for lo, hi in zip(bands[:-1], bands[1:]):
        sel = np.where(frontv & (V[:, 1] >= lo) & (V[:, 1] < hi))[0]
        if len(sel) == 0:
            continue
        jaw.append(int(sel[np.argmin(V[sel, 0])]))
        jaw.append(int(sel[np.argmax(V[sel, 0])]))
    jaw = np.array(sorted(set(jaw)), dtype=np.int64)

    OUT.mkdir(parents=True, exist_ok=True)
    names = list(landmarks)
    np.savez(OUT / "head.npz", vertices=V.astype(np.float32), faces=head.faces.astype(np.int64),
             landmark_names=np.array(names), landmark_xyz=np.stack([landmarks[n] for n in names]).astype(np.float32),
             jaw_idx=jaw, eye_y=eye_y, chin_y=chin_y, top_y=top_y, face_part=face_part,
             eye_rim_xneg=rims[-1], eye_rim_xpos=rims[1], eye_rim_edges_xneg=rim_edges[-1], eye_rim_edges_xpos=rim_edges[1],
             eye_r_xneg=eye_r[-1], eye_r_xpos=eye_r[1])
    Vd, Fd, Pd = subdivide_parts(V, head.faces, face_part, {1: 2})
    colors = paint(Vd, Fd, Pd, eye_boxes(V, rims), DEFAULT_SPEC)
    head = trimesh.Trimesh(Vd, Fd, face_colors=colors, process=False)
    head.export(OUT / "head.glb")
    counts = {n: int((face_part == i).sum()) for i, n in ((0, "skin"), (1, "eye"), (3, "mouth"))}
    print(f"head: {len(V)} vertices ({n_skin} skin + eyes/mouth), {len(face_part)} faces {counts}; display copy {len(Fd)} faces")
    print(f"eye_y {eye_y:+.3f}  chin_y {chin_y:+.3f}  top_y {top_y:+.3f}  jaw ring {len(jaw)} vertices  "
          f"socket rims {len(rims[-1])} / {len(rims[1])} vertices, radius {eye_r[-1]:.3f} / {eye_r[1]:.3f}")
    print("landmarks:", {k: np.round(p, 3).tolist() for k, p in landmarks.items()})

    S, font = 420, ImageFont.load_default(size=20)
    m = normalise(head)
    sheet = Image.new("RGB", (3 * (S + 8), S + 30), (246, 245, 241))
    d = ImageDraw.Draw(sheet)
    for k, (fwd, label) in enumerate([(VIEWS["-z"], "front"), (((-0.7, -0.15, -0.7), (0, 1, 0)), "3/4"), (VIEWS["+x"], "side")]):
        img = render(m, *fwd, size=S, face_colors=colors, smooth=True, ss=2)[0]
        if label == "front":
            dd = ImageDraw.Draw(img)
            def px(p):
                return ((p[0] * 0.9 + 0.5) * S, (0.5 - p[1] * 0.9) * S)
            for i in jaw:
                x, y = px(m.vertices[i])
                dd.ellipse([x - 3, y - 3, x + 3, y + 3], fill=(80, 140, 255))
            for idx in rims.values():
                for i in idx:
                    x, y = px(m.vertices[i])
                    dd.ellipse([x - 2, y - 2, x + 2, y + 2], fill=(80, 230, 255))
            scale = 1.0 / max(head.extents)
            centre = head.bounding_box.centroid
            for name, p in landmarks.items():
                x, y = px((p - centre) * scale)
                dd.ellipse([x - 6, y - 6, x + 6, y + 6], fill=(255, 60, 60))
                dd.text((x + 8, y - 8), name, fill=(255, 60, 60), font=font)
        sheet.paste(img, (k * (S + 8), 0))
        d.text((k * (S + 8) + 6, S + 6), f"template {label}", fill=(50, 50, 50), font=font)
    sheet.save(OUT / "template_preview.jpg", quality=88)
    print("saved", OUT / "template_preview.jpg")


if __name__ == "__main__":
    main()
