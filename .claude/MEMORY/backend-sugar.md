# `src/libs/sugar/` — SuGaR (Surface-Aligned Gaussians)

Extracts textured triangle meshes from 3DGS: it regularises Gaussians onto an implicit surface, then
binds them to an explicit mesh. It starts from a vanilla 3DGS checkpoint, which the wrapper trains first.

## Training pipeline

```bash
cd src/libs/sugar
python gaussian_splatting/train.py -s <scene_path> -m <model_output_path>   # vanilla 3DGS
python train.py -s <scene_path> -c <3dgs_checkpoint> -r dn_consistency -o <output_path>
```

1. **Coarse training** (`sugar_trainers/coarse_*.py`, density / SDF / DN-consistency): trains the 3DGS
   checkpoint with surface regularization. `dn_consistency` gives the best mesh quality.
2. **Coarse mesh extraction** (`sugar_extractors/coarse_mesh.py`): mesh at the surface level (0.3
   upstream, 0.1 in the wrapper), decimated to the target vertex count.
3. **Refined training** (`sugar_trainers/refine.py`): binds Gaussians to the mesh and refines with a
   normal-consistency loss.
4. **Textured mesh extraction** (`sugar_extractors/refined_mesh.py`): UV unwrap, texture bake, `.obj`.

Presets: `--low_poly` = 200k vertices, 6 Gaussians per triangle. `--high_poly` = 1M vertices, 1 per triangle.
`--refinement_time` short/medium/long = 2k/7k/15k iterations.

Wrapper facts:

- SuGaR takes booleans as `--flag True` **string pairs**, not switches.
- It names the `refined_mesh/` subdirectory after the *scene* path, not the output dir.

## Standalone extraction

```bash
python extract_mesh.py -s <scene> -c <3dgs_ckpt> -m <coarse_model_path> \
    [-l <surface_level>] [-d <decimation_target>]

python extract_refined_mesh_with_texture.py -s <scene> -c <3dgs_ckpt> \
    -m <refined_model_path> [--coarse_mesh_dir <dir>] [-o <output_dir>]
```

## Components

| Directory | Role |
|-----------|------|
| `gaussian_splatting/` | Embedded standard 3DGS (train, render, scene loading) |
| `gsplat_wrapper/` | Alternative rasterization backend using gsplat |
| `sugar_scene/` | `sugar_model.py`, `gs_model.py`, optimizers, densifiers |
| `sugar_utils/` | Mesh rasterization, losses, spherical harmonics, nvdiffrast utils |
| `configs/` | `metrics/scenes.json` only |

## Local patches (unmarked)

Mask support covers `gaussian_splatting/`, `sugar_scene/` and `sugar_trainers/` (`ab792b5`).
