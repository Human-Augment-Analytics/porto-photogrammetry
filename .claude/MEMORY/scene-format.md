# Common Scene Format

```
<scene>/
├── images/           # required
├── masks/            # optional; contract in pipeline-masking.md
├── split.json        # optional; held-out views, see pipeline-evaluation.md
└── sparse/0/
    ├── cameras.bin, images.bin, points3D.bin
    └── points3D.ply  # optional; an init cloud (sfm hull) or a backend's cache of the .bin
```

- SfM outputs **symlink** `images/` and `masks/` to their input, so a scene breaks if its source moves.
- The Gaussian backends detect COLMAP format from the presence of `sparse/` (Blender scenes have
  `transforms_train.json`). They read it through `dataset_readers.py` → `colmap_loader.py`.
- **COLMAP needs masks named `<image_name>.png`** (`foo.jpg.png`), but ours are named after the stem.
  `Scene.link_colmap_masks()` builds a `masks_colmap/` symlink dir with COLMAP's names for any image suffix.
  It is idempotent, and warns about masks that match no image.

## Which init cloud each backend reads

| Backend | Source |
|---|---|
| 2DGS, SuGaR's 3DGS step, GW, MILo | `points3D.ply` if present, else converted from `points3D.bin` |
| PGSR | `points3D.bin`. Its `prepare()` links only `.bin`/`.txt` files (since `51bb6fe`) |
| GeoSVR, NeuS2 | `points3D.bin` |
| Meshroom | its own SfMData file |

- For a backend that does not read the `.ply`, a hull scene is the same as the
  SfM scene it came from.
- 2DGS, SuGaR and GW **write** `sparse/0/points3D.ply` into the input scene if it is absent.
  The other backends keep their caches in the output dir.
- A stale `.ply` beside an updated `.bin` wins silently.
