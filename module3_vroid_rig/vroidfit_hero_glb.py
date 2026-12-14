"""Write the hero head's glb for large images: head_textured_smooth2.glb, the skin Loop-subdivided twice, next to
  head_textured_smooth.glb for each tag given.

Usage: python module3_vroid_rig/vroidfit_hero_glb.py [--stem <stem>] [--tags <tag> ...]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / _d) for _d in ("module1_perception", "module2_vroid_fitter", "module3_vroid_rig", "module4_skin_bake", "evaluation") if str(Path(__file__).resolve().parents[1] / _d) not in sys.path]
import vroidfit_common as vc  # noqa: E402
from vroidfit_render import subdivide_skin  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stem", default="AN_A01")
    ap.add_argument("--tags", nargs="*", default=["final2_f06", "final2_f06_sym"])
    args = ap.parse_args()
    for tag in args.tags:
        d = vc.OUT / tag / "tex" / args.stem
        z = np.load(vc.OUT / tag / "asm" / args.stem / "asm.npz")
        uvf = np.load(d / "atlas_uv.npz")["uv_faces"].astype(np.float64)
        V, F, P, uv = subdivide_skin(z["V"].astype(np.float64), z["F"], z["part"], uvf)
        V, F, P, uv = subdivide_skin(V, F, P, uv)
        key = np.concatenate([F.reshape(-1, 1).astype(np.float64), np.round(uv.reshape(-1, 2) * 1e6)], 1)
        uq, inv = np.unique(key, axis=0, return_inverse=True)
        vis = trimesh.visual.TextureVisuals(uv=uq[:, 1:] / 1e6, image=Image.open(d / "atlas.png"))
        m = trimesh.Trimesh(V[uq[:, 0].astype(np.int64)], inv.reshape(F.shape), visual=vis, process=False)
        if "eye_surface" in z.files:
            import vroidfit_bowl as vb
            from vroidfit_render import vertex_normals
            Vc = z["V"].astype(np.float64)
            m.vertex_normals = vb.eye_normals(vertex_normals(V, F), Vc, z["F"], z["part_name"])[uq[:, 0].astype(np.int64)]
        m.export(d / "head_textured_smooth2.glb")
        print(tag, args.stem, "triangles", len(F), flush=True)


if __name__ == "__main__":
    main()
