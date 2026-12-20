# Augenblick

A two-stage photogrammetry pipeline that makes 3D meshes from multi-view images. A Structure-from-Motion (SfM) method estimates the cameras and a sparse point cloud. These initialise a surface reconstruction method based on Gaussians, sparse voxels or a signed distance field (SDF).

The project evaluates how different SfM initialisations interact with each mesh extraction method. It compares the results with RealityScan (commercial) and Meshroom (open-source).

## Methods

| Stage | Method | Description |
|-------|--------|-------------|
| **Masking** | `rembg` | Learned matting (U²-Net / IS-Net / BiRefNet) on ONNX Runtime |
| | `threshold` | Classical Otsu / GrabCut, CPU-only |
| | `sam3` | SAM 3: a text prompt selects what to segment |
| **SfM** | `colmap` | Incremental SfM with masked SIFT features and bundle adjustment (BA) |
| | `glomap` | Global mapping on the same features and matches as `colmap` |
| | `vggt` | Feed-forward transformer. `--use_ba` adds VGGSfM tracking and BA |
| | `dvlt` | NVIDIA Deja View looping transformer: feed-forward, no BA |
| | `loopmap` | LoopMap: looped feed-forward transformer, no BA |
| | `gluemap` | GLUEMAP: global SfM over VGGT predictions, then BA |
| | `blast3r` | BLASt3R: dense multi-view matches, then one BA on the GPU |
| | `turntable` | Refines an existing scene with an exact turntable rig (fixed axis, constant step) |
| | `hull` | Gives an existing scene a new initial point cloud: a visual hull carved from the masks |
| **Reconstruction** | `sugar` | SuGaR: surface-regularised 3D Gaussians, Poisson meshing, UV texture |
| | `2dgs` | Flat 2D Gaussian disks, TSDF fusion |
| | `pgsr` | Planar Gaussians with multi-view losses, TSDF fusion |
| | `gw` | Gaussian Wrapping: oriented Gaussians, marching tetrahedra on pivots, texture refinement |
| | `geosvr` | GeoSVR: sparse-voxel octree with a Depth-Anything-V2 prior, TSDF fusion |
| | `milo` | MILo: Gaussians with a mesh in the training loop, TSDF or SDF extraction |
| | `neus2` | NeuS2: hash-grid SDF, marching cubes |
| | `meshroom` | AliceVision's dense stages on a shared SfM model |

## Installation

**Requirements:** Linux (tested on RHEL 9), Python 3.10 and an NVIDIA GPU. VGGT needs at least 80 GB of VRAM for large scenes. COLMAP and the reconstruction methods can run on 32–40 GB (tested on an A100 PCIe 40 GB).

```bash
git clone --recursive <repository-url> porto-photogrammetry
cd porto-photogrammetry
conda create --name augenblick python=3.10
conda activate augenblick
bash scripts/auto_setup.sh      # detects the GPU and runs the matching script below
```

| Script | GPU | Compute capability | CUDA module | PyTorch 2.9.1 wheel |
|--------|-----|----|------|-------|
| `setup_a100.sh` | A100 | 8.0 | 12.9.1 | cu129 |
| `setup_a40.sh` | A40 | 8.6 | 12.9.1 | cu129 |
| `setup_l40s.sh` | L40S / L40 / RTX 6000 Ada | 8.9 | 12.9.1 | cu129 |
| `setup_h100.sh` | H100 / H200 | 9.0 | 12.9.1 | cu129 |
| `setup_b200.sh` | B200 | 10.0 | 13.0.2 | cu130 |
| `setup_rtx_pro_6000.sh` | RTX Pro 6000 Blackwell | 12.0 | 12.9.1 | cu129 |

Set these variables to change what the scripts build:

- `BACKENDS="2dgs pgsr"` builds a subset. The default is `sugar 2dgs pgsr gw geosvr milo`. Add `neus2` to the list to build NeuS2.
- `SKIP_TETRA=1` skips the CGAL build, which `gw` and `milo` need.
- `SKIP_GLUEMAP=1` and `SKIP_BLAST3R=1` skip the builds that `sfm gluemap` and `sfm blast3r` need. Both were tested only on a B200.

Meshroom has its own installation: [meshroom-setup.md](meshroom-setup.md).

### Manual setup

For unsupported GPUs or debugging, run the steps yourself. `constraints/` pins numpy and the packages built against it, because their versions must match the torch wheel. Use `numpy2.txt` for torch 2.9.1 and `numpy1.txt` for torch 2.3.1.

```bash
export PIP_CONSTRAINT=$PWD/constraints/numpy2.txt
export TORCH_CUDA_ARCH_LIST=<compute capability>      # e.g. 8.0

# Adjust the index URL for your CUDA version
python -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu129
python -m pip install -r requirements.txt

# Local packages
python -m pip install -e src/libs/vggt -e src/libs/light_glue -e src/libs/pytorch3d --no-build-isolation
python -m pip install -e src/libs/sam3 -e src/libs/dvlt -e src/libs/loopmap --no-deps --no-build-isolation
python -m pip install git+https://github.com/NVlabs/nvdiffrast.git --no-build-isolation

# CUDA extensions
python -m pip install --no-build-isolation \
    src/libs/sugar/gaussian_splatting/submodules/{diff-gaussian-rasterization,simple-knn} \
    src/libs/2dgs/submodules/diff-surfel-rasterization \
    src/libs/pgsr/submodules/diff-plane-rasterization \
    src/libs/gaussian_wrapping/submodules/{diff-gaussian-rasterization-gw,diff-gaussian-rasterization-ms,fused-ssim,warp-patch-ncc} \
    src/libs/geosvr/cuda \
    src/libs/milo/submodules/{diff-gaussian-rasterization-radegs,diff-gaussian-rasterization_gof}

# Tetra-NeRF triangulation (gw, milo)
conda install -y cmake
conda install -y -c conda-forge gmp cgal
export CPATH=$CUDA_HOME/targets/x86_64-linux/include:$CPATH
(
  cd src/libs/gaussian_wrapping/submodules/tetra_triangulation
  cmake . -DCMAKE_POLICY_VERSION_MINIMUM=3.5 \
          -DCGAL_DIR=$CONDA_PREFIX/lib/cmake/CGAL \
          -DTorch_DIR=$(python -c "import torch, os; print(os.path.join(os.path.dirname(torch.__file__), 'share/cmake/Torch'))") \
          -DCMAKE_IGNORE_PATH="$ALICEVISION_ROOT;$ALICEVISION_ROOT/bin;$ALICEVISION_ROOT/lib"
  make
  python -m pip install -e . --no-build-isolation
)

# The augenblick CLI. Both flags are required, so that pip does not change the pinned numpy and torch.
python -m pip install -e . --no-deps --no-build-isolation
```

For NeuS2, copy the CMake step (8b) from `scripts/setup_common.sh`.

### Model weights

Weights download on first use. VGGT uses the torch hub cache (`$TORCH_HOME`). The other models below use the Hugging Face cache (`$HF_HOME`).

| Model | Source |
|-------|--------|
| VGGT | `facebook/VGGT-1B` (~4 GB) |
| DVLT | `nvidia/dvlt` (non-commercial) |
| SAM 3 | `facebook/sam3`. **Gated:** request access, then run `hf auth login` |
| GeoSVR depth prior | `depth-anything/Depth-Anything-V2-Large-hf` (1.3 GB, CC-BY-NC-4.0) |

## Usage

The stages exchange a COLMAP scene:

```
<scene>/
├── images/         # Source images
├── masks/          # Optional: <image stem>.png, white = foreground, same size as the image
└── sparse/0/       # cameras.bin, images.bin, points3D.bin (written by the SfM stage)
```

Use sharp images with consistent lighting, 60–80% overlap between adjacent views and at least 1024x768 pixels. JPG and PNG both work, but `augenblick mask` reads only JPG.

`augenblick {mask,sfm,recon} --list` prints the methods. `augenblick <stage> <method> --help` prints all flags.

### 0. Prepare the data

If images and masks (`<stem>.jpg.mask.png`) are mixed in one directory tree, separate them:

```bash
python pipeline/preparation/prepare_uf_dataset.py /path/to/raw/data --out /path/to/scene/ --mode copy
```

The script searches subdirectories and skips images without a mask, unless you pass `--include-unmatched`.

### 1. Make masks

Do this only if the scene has no `masks/`. This stage takes `--images` (a flat image folder) and makes a scene.

```bash
augenblick mask rembg --images /path/to/images/ --output /path/to/scene/
augenblick mask threshold --images /path/to/images/ --output /path/to/scene/ --mode otsu
augenblick mask sam3 --images /path/to/images/ --output /path/to/scene/ \
    --prompt "skeleton" --score_threshold 0.3
```

- `rembg` also runs on a CPU, but ~4x slower.
- `sam3` needs a GPU. It can exclude objects that a matting model cannot, such as scale bars. It merges all detections above `--score_threshold` into one mask. `--checkpoint_revision` or `--checkpoint_path` replaces the pinned weights.
- `--keep_largest` keeps the largest component. `--fill_holes` fills interior openings. Both are off by default.
- `--min_foreground` / `--max_foreground` reject masks outside these bounds. The stage does not write a rejected mask, and it deletes an existing mask for that image.
- `--only_missing` skips images that already have a mask, whatever settings made it. Use a new output directory when you change settings.

If an image fails, the run continues, but the CLI exits nonzero. Inspect the masks before reconstruction.

### 2. Run SfM

```bash
# VGGT with bundle adjustment
augenblick sfm vggt --scene /path/to/scene/ --output /output/vggt_ba/ \
    --use_ba --shared_camera --max_reproj_error 32 --max_query_pts 1048576 --query_frame_num 8

# Feed-forward only. --use_masks drops points outside the masks.
augenblick sfm vggt --scene /path/to/scene/ --output /output/vggt/ --conf_perc_thresh 25.0
augenblick sfm dvlt --scene /path/to/scene/ --output /output/dvlt/ --use_masks --inference_steps 12
augenblick sfm loopmap --scene /path/to/scene/ --output /output/loopmap/ --use_masks

# COLMAP or GLOMAP: if the scene has masks/, features come only from inside the masks
augenblick sfm colmap --scene /path/to/scene/ --output /output/colmap/
augenblick sfm glomap --scene /path/to/scene/ --output /output/glomap/

# Learned matches or poses, then bundle adjustment
augenblick sfm gluemap --scene /path/to/scene/ --output /output/gluemap/ --use_masks
augenblick sfm blast3r --scene /path/to/scene/ --output /output/blast3r/ --use_masks --keep_far_kpts

# Refine an existing SfM scene. Both commands use its masks/ automatically.
augenblick sfm turntable --scene /output/vggt_ba/ --output /output/turntable/
augenblick sfm hull --scene /output/colmap/ --output /output/hull/
```

- `glomap` uses `pycolmap.global_mapping` (verified with PyCOLMAP 4.1.1), not a separate executable. If PyCOLMAP lacks that API, the command fails before feature extraction. GPU acceleration depends on the PyCOLMAP build.
- `loopmap`, `gluemap` and `blast3r` with `--use_masks` leave out images that have no mask.
- `loopmap` needs access to the gated Hugging Face repository `facebook/loopmap`. Its licence limits the code, weights and outputs to non-commercial research.
- `hull` needs masks. It writes `sparse/0/points3D.ply` and keeps the cameras unchanged. Only `sugar`, `2dgs`, `gw` and `milo` read that file. The other backends ignore it.

### 3. Reconstruct the surface

`<sfm>` is an SfM output directory, such as `/output/vggt_ba/`.

```bash
augenblick recon sugar --scene <sfm> --output /output/sugar/ \
    --gs_iterations 20000 --iteration_to_load 7000 --regularization dn_consistency \
    --high_poly --refinement_time long --white_background
augenblick recon 2dgs   --scene <sfm> --output /output/2dgs/
augenblick recon pgsr   --scene <sfm> --output /output/pgsr/ --max_depth 10.0 --voxel_size 0.001
augenblick recon gw     --scene <sfm> --output /output/gw/ --max_gaussians 6000000 --n_pivots 2
augenblick recon geosvr --scene <sfm> --output /output/geosvr/
augenblick recon milo   --scene <sfm> --output /output/milo/
augenblick recon neus2  --scene <sfm> --output /output/neus2/
```

| Method | Final mesh under `<output>/` | Masks |
|--------|------|-------|
| `sugar` | `sugar/refined_mesh/<scene>/` (textured `.obj`) | optional |
| `2dgs` | `train/ours_<iter>/fuse_post.ply` | optional |
| `pgsr` | `mesh/tsdf_fusion_post.ply` | optional |
| `gw` | `mesh_ours_<n>pivots_post.ply`, and a `_texture_refined_<iter>` copy | optional, but `masks/` must be complete if it exists |
| `geosvr` | `mesh/tsdf/tsdf_fusion_post.ply` | required, unless `--lambda_mask 0` |
| `milo` | `mesh_regular_tsdf_res<mesh_res>_post.ply`, or `mesh_learnable_sdf.ply` with `--extract sdf` | required, unless `--lambda_mask 0` |
| `neus2` | `mesh/neus2_post.ply` | required |
| `meshroom` | `textured_mesh/texturedMesh.obj` | optional |

`neus2` accepts only pinhole cameras (`SIMPLE_PINHOLE` or `PINHOLE`). `SIMPLE_PINHOLE` is the default of `colmap`, `glomap` and `vggt`.

GeoSVR notes:

- `--tsdf fixed` (default) uses absolute `--voxel_size`, `--max_depth` and `--sdf_trunc_scale`, which depend on the scale of the SfM scene. `--tsdf auto` sizes the TSDF from the cameras and works at any scale.
- `--lambda_depthanythingv2 0` disables the depth prior.
- All decoded images stay in host memory. ~430 views of 24 MP peak at ~71 GB, so request 128 GB of RAM for such scenes.

`recon meshroom` needs `MESHROOM_ROOT`, `ALICEVISION_ROOT` and SfMData that matches the COLMAP model: see [docs/nvs-protocol.md](docs/nvs-protocol.md).

## Evaluation

### Novel views

`--eval` holds views out of training, then scores the reconstruction on them. Every backend except `sugar` supports it, with the same protocol.

```bash
augenblick recon 2dgs --scene <sfm> --output /output/2dgs_eval/ --eval -r 2 --skip_train_export

# Score a trained model again, for example after you change the masks
python -m augenblick.eval.nvs --scene <sfm> --output /output/2dgs_eval/
```

`--skip_train_export` (2DGS only) skips the training-view PNGs, which can take tens of GB. Meshing does not need them.

**Metrics.** Each run writes `<output>/nvs_metrics.json` with PSNR, SSIM, LPIPS and DISTS, per view and averaged.

- The masks limit scoring to the specimen. Otherwise the scores would mostly reward the black background. A view without a mask is scored on the full frame. A view with an empty mask is skipped.
- PSNR and SSIM average over mask pixels. LPIPS and DISTS use a crop to the mask's bounding box.
- Lower LPIPS and DISTS mean greater similarity to the photograph. DISTS measures structure and texture similarity. It does not prove human preference or geometric accuracy.
- If LPIPS or DISTS exhausts CUDA memory on a view, that metric retries on the CPU.
- On an offline node, cache the DISTS and torchvision VGG16 weights first, in the same environment.

**Split.** The first `--eval` run holds out every 8th registered image and writes `<scene>/split.json`. Every `--eval` run on that scene uses this file, and no run overwrites it. To use a different split, write the file first, with image stems as names:

```json
{"train": ["camera1_IMG_2669", "..."], "test": ["camera1_IMG_2677", "..."]}
```

**Comparing backends.** Pass the same `-r` (downscale factor) to every run, because resolution affects the metrics. The default, `-1`, caps the long side at 1600 px. For `geosvr` and `neus2`, `-r` sets only the training resolution. Also pass `--evaluation_resolution` with the same value. `gw --eval` trains without exposure compensation, because a held-out camera has no fitted exposure.

### Metric scale and geometry

Printed scale bars give a reconstruction an independent millimetre scale. The scaled mesh is then scored rigidly against a structured-light reference.

- [docs/scale-protocol.md](docs/scale-protocol.md): marker detection, scaling and scoring, from start to end (HiPerGator jobs: `scale_markers.sbatch`, `geometry_eval.sbatch`)
- [docs/eval-protocol.md](docs/eval-protocol.md): mesh scoring
- [docs/benchmark-trees.md](docs/benchmark-trees.md): reproducible runs over a collection with `workflow/Snakefile`, with the provenance of every result

## Meshroom baseline

Install Meshroom and set `MESHROOM_ROOT` ([meshroom-setup.md](meshroom-setup.md)). Then run:

```bash
python baseline/benchmark_meshroom.py /path/to/scene/ /output/meshroom/ --save_file /output/meshroom/graph.mg
```

The script reads `images/` and optional `masks/` from the scene, runs the `photogrammetry` pipeline (or `--pipeline turntable`) and prints the total runtime. `--from_sfm` uses the cameras of an existing COLMAP scene instead of Meshroom's own SfM.

## Project structure

```
src/augenblick/     The pipeline package and its CLI
src/libs/           Third-party methods (vendored, most with local patches) and submodules
pipeline/           Dataset preparation
baseline/           Meshroom benchmark
workflow/, tools/   Snakemake benchmark workflow
scripts/            Environment setup and the MorphoSource downloader
constraints/        numpy pins
hpg_slurm/          SLURM jobs for HiPerGator
pace_slurm/         SLURM jobs for PACE ICE
docs/               Evaluation, scale and benchmark protocols
tests/              Unit tests
.claude/            Detailed codebase documentation (CLAUDE.md, MEMORY/)
```

## License

The Augenblick code is under [CC BY-NC 4.0](LICENSE.txt). Third-party code in `src/libs/` and downloaded model weights keep their own licences. Several of them permit only non-commercial research or evaluation. Read the licence of each method before you use or redistribute it.

## Citations

```bibtex
@inproceedings{wang2025vggt,
  title={VGGT: Visual Geometry Grounded Transformer},
  author={Wang, Jianyuan and Chen, Minghao and Karaev, Nikita and Vedaldi, Andrea and Rupprecht, Christian and Novotny, David},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition},
  year={2025}
}

@article{guedon2023sugar,
  title={SuGaR: Surface-Aligned Gaussian Splatting for Efficient 3D Mesh Reconstruction and High-Quality Mesh Rendering},
  author={Gu{\'e}don, Antoine and Lepetit, Vincent},
  journal={CVPR},
  year={2024}
}

@inproceedings{Huang2DGS2024,
    title={2D Gaussian Splatting for Geometrically Accurate Radiance Fields},
    author={Huang, Binbin and Yu, Zehao and Chen, Anpei and Geiger, Andreas and Gao, Shenghua},
    publisher = {Association for Computing Machinery},
    booktitle = {SIGGRAPH 2024 Conference Papers},
    year      = {2024},
    doi       = {10.1145/3641519.3657428}
}

@article{chen2024pgsr,
  title={PGSR: Planar-based Gaussian Splatting for Efficient and High-Fidelity Surface Reconstruction},
  author={Chen, Danpeng and Li, Hai and Ye, Weicai and Wang, Yifan and Xie, Weijian and Zhai, Shangjin and Wang, Nan and Liu, Haomin and Bao, Hujun and Zhang, Guofeng},
  journal={arXiv preprint arXiv:2406.06521},
  year={2024}
}

@misc{gomez2026blobsspokeshighfidelitysurface,
      title={From Blobs to Spokes: High-Fidelity Surface Reconstruction via Oriented Gaussians}, 
      author={Diego Gomez and Antoine Guédon and Nissim Maruani and Bingchen Gong and Maks Ovsjanikov},
      year={2026},
      eprint={2604.07337},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2604.07337}, 
}

@article{li2025geosvr,
  title={GeoSVR: Taming Sparse Voxels for Geometrically Accurate Surface Reconstruction},
  author={Li, Jiahe and Zhang, Jiawei and Zhang, Youmin and Bai, Xiao and Zheng, Jin and Yu, Xiaohan and Gu, Lin},
  journal={Advances in Neural Information Processing Systems},
  year={2025}
}

@article{guedon2025milo,
  author       = {Gu{\'e}don, Antoine and Gomez, Diego and Maruani, Nissim and Gong, Bingchen and Drettakis, George and Ovsjanikov, Maks},
  title        = {MILo: Mesh-In-the-Loop Gaussian Splatting for Detailed and Efficient Surface Reconstruction},
  journal      = {ACM Transactions on Graphics},
  number       = {},
  volume       = {},
  month        = {},
  year         = {2025},
  url          = {https://anttwo.github.io/milo/}
}

@inproceedings{neus2,
    title={NeuS2: Fast Learning of Neural Implicit Surfaces for Multi-view Reconstruction}, 
    author={Wang, Yiming and Han, Qin and Habermann, Marc and Daniilidis, Kostas and Theobalt, Christian and Liu, Lingjie},
    year={2023},
    booktitle={Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)}
}

@article{burzio2026dejaview,
  title   = {D\'ej\`a View: Looping Transformers for Multi-View 3D Reconstruction},
  author  = {Burzio, Alessandro and Fischer, Tobias and Elflein, Sven and Zhou, Qunjie and de Lutio, Riccardo and Ren, Jiawei and Huang, Jiahui and Huang, Shengyu and Pollefeys, Marc and Leal-Taix{\'e}, Laura and Gojcic, Zan and Turki, Haithem},
  journal = {arXiv preprint arXiv:2605.30215},
  year    = {2026}
}

@misc{pan2026loopmap,
  title         = {Structure-from-Motion by Looping a Feedforward Transformer},
  author        = {Pan, Linfei and Rota Bul{\`o}, Samuel and Keetha, Nikhil and Zauss, Duncan and Zhang, Yuchen and Lopez-Antequera, Manuel and Hedman, Peter and Kontschieder, Peter and Sch{\"o}nberger, Johannes},
  year          = {2026},
  eprint        = {2612.10865},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV}
}

@inproceedings{pan2026gluemap,
    author={Pan, Linfei and Sch\"{o}nberger, Johannes Lutz and Pollefeys, Marc},
    title={Global Structure-from-Motion Meets Feedforward Reconstruction},
    booktitle={Conference on Computer Vision and Pattern Recognition (CVPR)},
    year={2026},
}

@inproceedings{leroy2025blast3r,
  title={BLASt3R: Bundle Adjustment of Any Image Set with Multi-View Matching and Monocular Priors},
  author={Leroy, Vincent and Weinzaepfel, Philippe and Zust, Lojze and Cabon, Yohann and Revaud, Jerome},
  booktitle={European Conference on Computer Vision (ECCV)},
  year={2026}
}

@misc{carion2025sam3segmentconcepts,
      title={SAM 3: Segment Anything with Concepts},
      author={Nicolas Carion and Laura Gustafson and Yuan-Ting Hu and Shoubhik Debnath and Ronghang Hu and Didac Suris and Chaitanya Ryali and Kalyan Vasudev Alwala and Haitham Khedr and Andrew Huang and Jie Lei and Tengyu Ma and Baishan Guo and Arpit Kalla and Markus Marks and Joseph Greer and Meng Wang and Peize Sun and Roman Rädle and Triantafyllos Afouras and Effrosyni Mavroudi and Katherine Xu and Tsung-Han Wu and Yu Zhou and Liliane Momeni and Rishi Hazra and Shuangrui Ding and Sagar Vaze and Francois Porcher and Feng Li and Siyuan Li and Aishwarya Kamath and Ho Kei Cheng and Piotr Dollár and Nikhila Ravi and Kate Saenko and Pengchuan Zhang and Christoph Feichtenhofer},
      year={2025},
      eprint={2511.16719},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2511.16719},
}

@inproceedings{schoenberger2016sfm,
    author={Sch\"{o}nberger, Johannes Lutz and Frahm, Jan-Michael},
    title={Structure-from-Motion Revisited},
    booktitle={Conference on Computer Vision and Pattern Recognition (CVPR)},
    year={2016},
}

@inproceedings{schoenberger2016mvs,
    author={Sch\"{o}nberger, Johannes Lutz and Zheng, Enliang and Pollefeys, Marc and Frahm, Jan-Michael},
    title={Pixelwise View Selection for Unstructured Multi-View Stereo},
    booktitle={European Conference on Computer Vision (ECCV)},
    year={2016},
}

@inproceedings{schoenberger2016vote,
    author={Sch\"{o}nberger, Johannes Lutz and Price, True and Sattler, Torsten and Frahm, Jan-Michael and Pollefeys, Marc},
    title={A Vote-and-Verify Strategy for Fast Spatial Verification in Image Retrieval},
    booktitle={Asian Conference on Computer Vision (ACCV)},
    year={2016},
}

@inproceedings{alicevision2021,
  title={{A}liceVision {M}eshroom: An open-source {3D} reconstruction pipeline},
  author={Carsten Griwodz and Simone Gasparini and Lilian Calvet and Pierre Gurdjos and Fabien Castan and Benoit Maujean and Gregoire De Lillo and Yann Lanthony},
  booktitle={Proceedings of the 12th ACM Multimedia Systems Conference - {MMSys '21}},
  doi = {10.1145/3458305.3478443},
  publisher = {ACM Press},
  year = {2021}
}
```

## Acknowledgements

This project was developed as part of a research project at Georgia Institute of Technology under the supervision of Dr. Arthur Porto. Original pipeline contributors: Clinton Kunhardt, James Hennessey, Xin Lin, Syed Fahad Rizvi, Ihor Vilkhovyi, and Om Kshatriya, with support provided by Charles Clark, Caleb Wheeler, Bree Shi, Riyam Zaman, and Anthony Abruzzini.

## Support

For questions or issues, contact: srizvi63@gatech.edu
