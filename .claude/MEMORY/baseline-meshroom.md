# Meshroom (AliceVision) Baseline

There are two entry points:

- `baseline/benchmark_meshroom.py`: the standalone baseline described here.
- `augenblick recon meshroom`: the dense stages on a shared SfM. Under `--eval` it removes the held-out views,
  then renders them from the textured mesh. `--template` falls back to AliceVision's `photogrammetry.mg`. See
  `docs/nvs-protocol.md`.

```bash
python baseline/benchmark_meshroom.py <scene_dir> <output_dir> \
    [--pipeline photogrammetry|turntable] [--keep_cache] [--save_file <path.mg>] [--meshroom_root <path>]
```

The script finds `meshroom_batch` through `$MESHROOM_ROOT` or `--meshroom_root` and adds that root to
`PYTHONPATH`. It logs the total runtime and forces `.png` textures. Node parameters are flags: see `--help`.

- The first argument is the **scene** dir. The script reads `images/` and optional `masks/` under it, although
  its own usage text says `<input_images>`.
- Masks go to both `FeatureExtraction:masksFolder` and `PrepareDenseScene:masksFolders`.
- `--pipeline turntable` uses AliceVision's `photogrammetryObjectTurntable` without its segmentation nodes. It
  drops matches on the static background. It cannot combine with `--from_sfm`.

Install and env vars: `meshroom-setup.md` (repo root), including the `meshroom` conda env.

## From COLMAP SfM (`--from_sfm`)

```bash
python baseline/benchmark_meshroom.py <colmap_scene> <output_dir> --from_sfm [--sparse sparse/0]
```

1. `baseline/colmap_to_sfmdata.py` (pycolmap, `meshroom` env) writes `<output_dir>/sfm/colmap.sfm`.
2. `write_dense_graph()` removes CameraInit..StructureFromMotion from `photogrammetry.mg`.
3. `baseline/meshroom_run_graph.py` runs the graph, because `meshroom_batch` requires a CameraInit.

Output layout and pruning match native mode. Facts behind the converter:

- It writes **SfMData 1.2.12**.
- **One observation per view per landmark.** AliceVision keys observations by view. The converter
  keeps the COLMAP same-image duplicate with the lowest reprojection error (5,593 duplicates on
  UF_Mammals_1769_cranium).
- **Tracks are required.** DepthMap picks neighbours only from shared landmarks. DVLT and VGGT without
  BA are rejected before any GPU work.
- **Mask lookup tries `masks/<viewId>.png` before `<stem>.png`.** With numeric image names this can
  load another image's mask, so the converter fails on it. View paths stay unresolved so that the stem
  lookup matches symlinked images.
- `Texturing:correctEV=False`, because converted views carry no EXIF.
- **Output meshes have Y and Z negated** relative to the SfM frame, in native runs too. AliceVision's
  `Mesh::save` flips them (`mesh/Mesh.cpp:136-137`). Registered `eval.mesh` absorbs the flip. Apply
  `diag(1,-1,-1)` before you pair a Meshroom mesh with COLMAP cameras unregistered. Verified on
  UF_Mammals_1769_cranium: median sparse-point-to-mesh distance is 0.045% of the diagonal after the
  flip, 5.4% before.

## On a cluster

`meshroom_benchmark.sbatch` sources `meshroom_common.sh`, not `common.sh`, for three reasons:

- The frontend is one GPU-independent env.
- The AliceVision tarball bundles its own `libcudart`, which a CUDA module would shadow.
- The `ALICEVISION_*` vars live only in `~/.bashrc`.

Supported GPUs, the disk quota and the `%1` array width are in `pace_slurm/README.md`. The facts
behind them:

- **The binaries hold SASS `sm_50`-`sm_90` and no PTX, yet run above sm_90.** The release bundles
  `libnvrtc.so.12.1`, and DepthMap compiles kernels at run time. Verified on sm_120 (Blackwell).
- **DepthMap is host-bound, so a bigger GPU does not help.** `computeOnMultiGPUs.cpp` runs one OMP
  thread per GPU. `ALICEVISION_DEVICE_MAX_CONSTANT_CAMERA_PARAM_SETS` clamps batching to the same 64 KB
  constant memory on every card. Extra cores help only FeatureExtraction and Texturing.
- **Seconds per depth map does not rank GPUs.** Measured: A40 10.1, H200 12.9, and 6.1 for a `2g.48gb`
  MIG slice on a 96-core node. Compare only runs from the same node type.
- **`MeshroomCache` peaks at 50-80 GB per ~660-image scene**, mostly PrepareDenseScene EXRs and
  DepthMap tiles. `prune_cache()` keeps what `Texturing.py` declares (`texturedMesh.*`, `texture_*`)
  and cuts ~84 GB to ~400 MB. It never deletes a cache that holds no mesh.
