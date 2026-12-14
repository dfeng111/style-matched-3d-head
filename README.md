# Style-Matched 3D Head Reconstruction from a Single Stylized Portrait

Course Final Project — MPCS Visual Computing (Simon Fraser University, Fall 2026)  
**Final Project Report:** [Final_Report.pdf](Final_Report.pdf)

![Overview](assets/teaser.jpg)

This repository contains our implementation for reconstructing clean, textured, animatable 3D heads from a single stylized 2D portrait across two art styles: **semi-realistic production topology (Track A)** and **watertight anime VRoid topology (Track B)**.

## System Overview

![System Overview](assets/system_overview.png)

Our pipeline centers on two design principles:
1. **Match mesh topology to art style** (curved 3D eyelids around spherical eyeballs for semi-real portraits vs. watertight VRoid topology with flat irises and floating 3D eye sheets for anime).
2. **Decouple skin albedo, eyeballs, and 3D eye layers** rather than naively projecting front-view pixels onto geometry.

## Repository Structure

| Directory | Module (Report Sec.) | Key Components |
|---|---|---|
| `module1_perception/` | **Module 1 (Sec. 3.2)** | Portrait preprocessing (`m0_preprocess.py`, `crop_utils.py`), 28-pt anime landmarks (`m1_landmarks.py`), 19-class BiSeNet & 7-class anime parsing (`m1_parse19.py`, `anime_face_seg.py`, `m1_features.py`), catchlight-free DP eyelid tracking v3 (`eye_dp.py`), and consistency-gated dark-skin fallback (`dark_skin_fallback.py`). |
| `module2_vroid_fitter/` | **Module 2 (Sec. 3.3)** | 1,104-head VRoid PCA shape space (`vroid_extract_heads.py`, `rig_space.py`), conditional depth prior (`vroid_prior.py`, `shape_prior.py`), 15 regional facial controls (`joint_level.py`), automatic 4-stage VRoid fitter + `nvdiffrast` vertex refinement (`m3_fit_face.py`, `m3_vertex.py` — used for the 50-GT ablation & 20-drawing benchmark), `--marks`-enabled 4-stage variant (`vroidfit_m3_fit.py`, `vroidfit_m3_vertex.py` — identical fitter with optional refined 2D eyelid/contour targets used for `A01`–`A05`), synthetic VRoid renderer (`render_vroid_portrait.py`), Toon Normal UNet (`toon_normals.py`, `m1_normals.py`), and optional side-sketch prototype (`side_view.py`). |
| `module3_vroid_rig/` | **Module 3 (Sec. 3.4)** | Watertight VRoid head welding, ears & Taubin smoothing (`vroidfit_assemble.py`, `vroidfit_ears.py`, `vroidfit_template_full.py`), bilateral symmetry (`vroidfit_symmetrize.py`), eye-bowl geometry & flat-iris optics (`vroidfit_bowl.py`, `vroidfit_eye7.py`), transparent 3D eyelash/eyeline/brow sheets (`vroidfit_layers7.py`, `vroidfit_layers.py`, `vroidfit_lines.py`, `vroidfit_brows.py`, `vroidfit_bandcover.py`, `vroidfit_closeline.py`, `vroidfit_rigidlash.py`, `vroidfit_mouth_slit.py`), UV/texture baking & GLB export (`vroidfit_tex6.py`, `vroidfit_texture.py`, `vroidfit_tex_util.py`, `vroidfit_render.py`, `vroidfit_hero_glb.py`), 17 transferred VRM expressions & pure-iris gaze (`vroidfit_morphs.py`, `vroidfit_gaze.py`), and QA metrics (`vroidfit_metrics.py`, `vroidfit_qa_handover.py`). |
| `module4_skin_bake/` | **Module 4 (Sec. 3.5)** | Track A (semi-real): 2048² order-2 SH de-lighting, mesh-domain discrete Laplacian harmonic fill, curved eyelid-margin color continuation, and lash-free exposure-matched spherical eyeball synthesis (`delit_skin_and_eyeballs.py`). The folder also holds the anime track's own skin-texture and eye helpers (`m4_skin.py`, `m4_eyes.py`, `m4_eye_geo.py`), which Modules 2–3 and `evaluation/eval_drawing.py` import. |
| `evaluation/` | **Evaluation (Sec. 4)** | 50 unseen VRoid 3D ground-truth ablation (`eval_gt.py`), 20 real anime drawing benchmark (`eval_drawing.py`), and fair bald-cutout baseline evaluation against Hunyuan3D-2 and TripoSG (`m2_candidates.py`, `prep_bald_inputs.py`, `run_bald_baselines.py`). |
| `data/anime_benchmark/` | **Inputs of A01–A05** | The five bald input portraits and their display versions with hair (`refs_anime/`), and the mark files read by `--marks` (`marks_anime/`, `marks_anime_nc/`); see [`data/anime_benchmark/README.md`](data/anime_benchmark/README.md). |

## Fair Prior-Work Comparison (Bald Cutouts `A01`–`A05`)

![Fair Prior-Work Comparison](assets/prior_work_bald.jpg)

Even when hair and background are cleanly removed before running Hunyuan3D-2 and TripoSG on `A01`–`A05`, generic image-to-3D generators still produce unstructured 40k-triangle meshes with blank concave eye dents or torn sockets and zero facial rigging, whereas our VRoid fitter produces sculpted eyelids (eye IoU `0.983–0.989`), clean UVs, and 17 working expressions on `A01`.

## Setup & External Dependencies

```bash
python -m venv .venv
# Activate environment, then install core Python dependencies:
pip install -r requirements.txt
```

Third-party model weights, datasets, and external repos are **not** bundled in this repository (see [LICENSE](LICENSE) for third-party notices):

| Component | Source / License / Notes |
|---|---|
| **VRoid Studio CC0 Base & VRM 1.0 Spec** | https://vrm.dev/en/ (CC0 / MIT) |
| **Anime 7-Class Face Segmentation (`anime_face_seg.py`)** | UNet architecture vendored from [`siyeong0/Anime-Face-Segmentation`](https://github.com/siyeong0/Anime-Face-Segmentation) (MIT); weights downloaded on demand from HuggingFace |
| **28-Point Anime Landmark Detector (`m1_landmarks.py`)** | [`hysts/anime-face-detector`](https://github.com/hysts/anime-face-detector) (HRNetV2, MIT; optional Python >= 3.12 env) |
| **19-Class BiSeNet Face Parser (`m1_parse19.py`)** | Yu et al., ECCV 2018; model code from [`zllrunning/face-parsing.PyTorch`](https://github.com/zllrunning/face-parsing.PyTorch) (MIT) |
| **Anime Portrait Preprocessing (`m0_preprocess.py`)** | [`deepghs/imgutils`](https://github.com/deepghs/imgutils) + ONNX Runtime |
| **PAniC-3D Evaluation Renders** | Chen et al., CVPR 2023 (https://github.com/ShuhongChen/panic3d-anime-reconstruction) |
| **nvdiffrast Differentiable Rasterizer** | Laine et al., TOG 2020 (https://github.com/NVlabs/nvdiffrast, optional CUDA install for Stage-4 refinement) |
| **Baselines (Hunyuan3D-2, TripoSG, Marigold)** | Official HuggingFace / GitHub repositories |
| **Semi-Real Base Clay Geometry (Track A)** | External pretrained fitting model (used with permission; weights not publicly hosted — Module 4 operates on its exported clay head mesh) |

## Quick Usage Examples

All scripts automatically add the five module directories to `sys.path`, so they can be run directly from the repository root:

```bash
# Build 1,104-head VRoid Rig PCA shape space (Module 2)
python module2_vroid_fitter/rig_space.py build --k 30

# Automatic 4-stage VRoid fitting + vertex refinement (50-GT & 20-drawing benchmarks)
python module2_vroid_fitter/m3_fit_face.py <portrait_id>
python module2_vroid_fitter/m3_vertex.py <portrait_id>

# A01-A05 VRoid fitting (same 4-stage fitter with optional --marks targets) + assembly
python module2_vroid_fitter/vroidfit_m3_fit.py A01 --marks
python module2_vroid_fitter/vroidfit_m3_vertex.py A01 --marks
python module3_vroid_rig/vroidfit_assemble.py A01

# Evaluate on 50 unseen VRoid 3D ground-truth renders
python evaluation/eval_gt.py

# Prepare bald A01-A05 cutouts and run fair baseline comparison
python evaluation/prep_bald_inputs.py
python evaluation/run_bald_baselines.py --model hunyuan3d2
python evaluation/run_bald_baselines.py --model triposg
```

## License

Original project code is released under the [MIT License](LICENSE). Third-party components retain their respective licenses as listed above and in [LICENSE](LICENSE).
