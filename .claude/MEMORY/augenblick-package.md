# The `augenblick` package

`src/augenblick/` is the pipeline and its CLI. Adding a method means writing one subclass.

## Install

The `pip` flags in the quick start are mandatory. `pyproject.toml` declares no `dependencies` on purpose. If
pip resolved them here, it could break the numpy/torch match
([environment-and-gpu.md](environment-and-gpu.md#numpy-generations)). Every env needs its own install because
the SLURM jobs call the bare `augenblick` script.

## CLI

`augenblick {mask,sfm,recon} --list` prints the registered methods.

The `STAGES` table in `cli/main.py` maps each stage to a `Stage(registry, kind, help, input_flag,
input_help)`. A new stage is one entry. `cls.build_input(args.input_dir)` turns the input flag's value
into a `Scene` or a `Path`, so `main()` has no stage branches.

Exit codes, which SLURM guards depend on:

| Condition | Code |
|---|---|
| `SceneError` (missing/empty `images/` or `sparse/0/`, COLMAP produced no model) | 2 |
| `MethodNotFound` / no method given | 2 |
| Unrecognised arguments without `accepts_passthrough` | 2 |
| `mask`: any image failed | 2 |
| `BackendError` | the backend subprocess's own return code |

## Architecture

```
core/     errors, Scene, config bridge, registry, process.run, StageTimer, Method ABC + mixins
masking/  base (MaskMethod, MaskResult, write/postprocess helpers) + one module per method
sfm/      base (SfMMethod, SceneRefiner, link_dir, drop_unsupported_frames, masks_by_stem)
          + one module per method
reconstruction/  base (ReconstructionMethod, SubprocessBackend, Stage, EvalParams,
          ResolutionParams) + one module per backend
eval/     scoring library + `python -m` mains, no registry
bench/    benchmark trees: `python -m augenblick.bench {links,audit,recon}`
cli/      main.py — the only place logging is configured
```

### `Method`, input mixins, and stage ABCs

`Method` (`core/method.py`) is `Generic[Input]`. It has `name`, `config_cls`,
`build_input(path) -> Input`, `validate(inp)` and `run(inp, output_dir) -> StageResult`. A mixin
supplies the input type:

- **`SceneInputMixin`** (`sfm`, `recon`): builds `Scene(path)`, validates with `require_images()`.
- **`ImagesInputMixin`** (`mask`): keeps the `Path`, checks that the dir holds a file with an accepted
  suffix. Owns `IMAGE_SUFFIXES`.

Stage ABCs:

- **`MaskMethod`** implements `run()` **once**: loop → `mask_for(path)` → postprocess → foreground-bounds
  check → `write_mask`.
- **`SfMMethod`** requires only `images/`. **`SceneRefiner`** (`turntable`, `hull`) also calls
  `require_reconstruction()`.
- **`ReconstructionMethod`** requires `images/` and `sparse/0/`, and adds `stages()` and `mesh_path()`.
- **`SubprocessBackend`** implements `run()` once for all backends: validate → write the split (`--eval`)
  → `prepare()` → run each `Stage` under a `StageTimer` → `finalize()` → write `stage_timings.json` →
  score held-out views. It refuses a symlinked output dir.

### Registry

`@register_sfm` / `@register_reconstruction` / `@register_mask` key on `cls.name`. Duplicates raise
`ValueError`. `get_method()` raises `MethodNotFound` **with the available names**, so a SLURM job with a bad
backend string explains itself.

Registration fires on import. Each stage's `__init__.py` therefore imports its modules with
`# noqa: F401`. Removing those imports silently empties the registry.

### Config ↔ argparse bridge

Each method declares a frozen dataclass. `add_dataclass_arguments` derives the parser from the field
types, and `config_from_namespace` builds the config back. Type annotations are therefore functional.

| Field type | Default | argparse |
|---|---|---|
| `bool` | `False` | `store_true` |
| `bool` | `True` | `BooleanOptionalAction` → `--no-<name>` |
| `int` / `float` / `str` / `Path` | any | `type=<t>` |
| `Optional[T]` | `None` | `type=T, default=None` |
| `Literal["a","b"]` | any | `choices=[...]` |
| `list[int]` | `default_factory` | `nargs="+"` |

`field(metadata=...)` keys: `help`, `cli_name` (renames a flag), `short` (adds a short form such as
`-r`). `dest` is always the field name, so both overrides still map back.

Each method also works as a library: `VGGTSfM(VGGTConfig(use_ba=True)).run(scene, out)`.

### Scene

`Scene(root)` owns the COLMAP layout: `images_dir`, `masks_dir`, `sparse_dir` (`sparse/0`),
`has_masks()`, `has_reconstruction()`, `require_images()`, `require_reconstruction()`.

- `has_reconstruction()` checks that the directory is **non-empty**. An empty `sparse/0/` means SfM
  failed. Each `recon.sbatch` has the same guard.

### Backend hooks

A backend expresses its quirks through these. The backend files say which quirks and why.

- `use_cwd` (default `True`): run stages from `backend_dir`. GW and Meshroom turn it off.
- `accepts_passthrough` (default `False`): forward unknown flags. Only GW turns it on, so typos fail elsewhere.
- `prepare()`: return a rewritten scene.
- `validate()`: refuse bad input before training. GeoSVR and MILo share `require_registered_masks`
  (`reconstruction/base.py`).
- `finalize()`: publish metadata after the stages succeed.

## Adding a new backend

1. Create `reconstruction/<name>.py` with a frozen `<Name>Config` dataclass: one field per upstream flag,
   with `metadata={"help": ...}`.
2. Subclass `SubprocessBackend` with `@register_reconstruction`. Set `name`, `config_cls`, `backend_dir`,
   `title`, and `use_cwd` if it must not run from its own directory.
3. Implement `stages()` (returns `[Stage(label, argv), ...]`) and `mesh_path()`.
4. Override `prepare()` only if the backend needs a rewritten scene.
5. Add it to the import line in `reconstruction/__init__.py`.
6. Add an argv fixture to `tests/test_recon_argv.py`.

It then appears in `--list` and `--help` with no CLI edit. For an SfM method, subclass `SfMMethod` (or
`SceneRefiner`) and implement `run()`.

## Adding a new masking method

1. Create `masking/<name>.py` with a frozen `<Name>Config(MaskCommonConfig)`, which supplies the shared
   flags.
2. Subclass `MaskMethod` with `@register_mask`. Set `name`, `title`, `config_cls`, and implement **only**
   `mask_for(image_path) -> bool ndarray [H, W]` at the source dimensions.
3. Keep heavy imports (`numpy`/`cv2`/`skimage`/`rembg`/`PIL`) function-local, so `augenblick mask --list`
   works on a login node.
4. Add it to the import line in `masking/__init__.py` and to the `MASK_REGISTRY` assertion in
   `tests/test_masking.py`.

## Testing

`pytest tests/` is CPU-only and runs on a login node. `pytest` is not in the pinned environment. It was
installed into the rtx6000 env, where it does not affect the pins.

- `test_recon_argv.py` matters most. Upstream scripts dictate the **argv handed to each backend**, and a
  wrong flag shows up only as a bad reconstruction hours later. It asserts the full list.
- `test_masking.py` uses a `_StubMask` and never runs `rembg` or `cv2.grabCut` on real data. Its most
  valuable check is that `write_mask` round-trips through the consumers'
  `Image.open(p).convert("L") > 127` reader.

## Port validation

Smoke run on `UF_birds_ivory2` (array index 2, 184 images + masks, `rtx6000`), as a timing baseline:

| Step | Job ID | Elapsed | Stages | Result |
|---|---|---|---|---|
| VGGT SfM | 40649294 | 2:02 | model load 9.3 s, inference 26.0 s, total 99.9 s | 184/184 images, 100,000 points |
| 2DGS, `--iterations 2000` | 40649370 | 12:01 | training 152.4 s, rendering + TSDF 560.9 s, total 713.3 s | mesh at `mesh_path()`, 263 MB |

`--iterations 2000` is a **smoke value**. Never quote that mesh as a result.

Also run through the package: PGSR and GW on all 76 dataset scenes (`colmap-{pgsr,gw}` under the HPG
`RESULT_ROOT`). GeoSVR, MILo and NeuS2 also ran (see their backend files). **SuGaR
has never been run through the package.**
