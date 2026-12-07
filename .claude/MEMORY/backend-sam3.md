# `src/libs/sam3/` — SAM 3 (concept-prompted segmentation)

Meta's text-prompted instance segmentation. Wrapper: `src/augenblick/masking/sam3.py`.

A prompt discriminates where a matting model cannot: `skeleton` isolates a specimen and leaves scale bars
out. Detections above the threshold are **unioned**, because one specimen often returns as several instances
(cranium, mandible).

## Checkpoint

It comes from the **gated** HF repo `facebook/sam3`. Run `hf auth login` first. The revision is pinned by
default.

- Fetch it in a batch job: a PACE login node OOM-kills the download.
- `du` is not a completion check, because `.incomplete` blobs count while `snapshots/` is empty.
- `prepare()` exits 2 when there is no CUDA device, or when the checkpoint is gated or missing from an
  offline cache (`GatedRepoError`, `LocalEntryNotFoundError`).

## Traps

- **bfloat16 autocast is mandatory and undocumented.** Without
  `torch.autocast(device_type, dtype=torch.bfloat16)` every image fails with `mat1 and mat2 must have the
  same dtype`.
- **Cast `scores` off bfloat16 before `.numpy()`**, or numpy raises `Got unsupported ScalarType BFloat16`.
  `masks` is bool and needs no cast.
- **`mask_for` trusts the vendored output shape**: bool `[N, 1, H, W]` at source dims. If an upstream sync
  changes it, every image fails. It does not give bad masks.
- **`build_sam3_image_model(device="cpu")` does not work.** `position_encoding.py` and `decoder.py` hardcode
  `device="cuda"`. Never build the model on a login node.

## Vendoring

**Trimmed** to image inference (284 files/11 MB → 31 `.py`/1.9 MB): tracking, video, training and eval are
removed. Full prune list: `.claude/PLANS/sam3-masking-method.md`.

- Main local patches: a `pkg_resources` shim onto `importlib.resources` (setuptools ≥ 81 dropped it), and two
  training-only branches that raise `NotImplementedError`.
- **Do not delete `perflib/fa3.py`.** It looks unused but is imported lazily on Hopper GPUs.
