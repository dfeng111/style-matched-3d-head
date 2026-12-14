# `data/anime_benchmark/` — inputs of the five anime heads (A01–A05)

| Folder | Files | What they are |
|---|---|---|
| `refs_anime/` | `A01.png` … `A05.png` | The five bald input portraits (590 × 590 px) the anime track is fitted to. |
| `refs_anime/` | `A01_hair.png` … `A05_hair.png` | Display versions of the same characters with hair and eyebrows; `module3_vroid_rig/vroidfit_brows.py` reads the brow strokes from them. |
| `marks_anime/` | `A01_marks.json` … `A05_marks.json` | The mark files read with `--marks marks`: named 2D points (`points`), upper / lower eyelid lines of 60 points per eye (`eye_upper`, `eye_lower`), an optional double-eyelid line (`crease`) and `scalp_top_y`, all in pixels of the 590-px portrait. |
| `marks_anime_nc/` | `A01_marks.json` … `A05_marks.json` | The same marks with the double-eyelid line removed (`--marks marks_nc`); A01 and A02 are identical in both folders. |

The mark files are read by `module3_vroid_rig/vroidfit_common.py` (`load_marks`), `module2_vroid_fitter/vroidfit_m3_fit.py`,
`module2_vroid_fitter/vroidfit_m3_vertex.py` and `module3_vroid_rig/vroidfit_metrics.py`; the bald portraits by
`evaluation/prep_bald_inputs.py`.

Not bundled (see the main README): the VRoid base model, the 1,104-head shape space, network weights, and the
intermediate outputs under `outputs/` that the later stages read.
