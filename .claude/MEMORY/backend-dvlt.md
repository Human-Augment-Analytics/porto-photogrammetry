# `src/libs/dvlt/` — DVLT (NVIDIA Deja View looping transformer)

Feed-forward multi-view geometry. A DINOv2 patch embedding feeds an alternating-attention block that
loops K times (`inference_steps`), then per-frame ray and depth decoders. Poses are OpenCV
camera-to-world: invert them for COLMAP.

Wrapper: `src/augenblick/sfm/dvlt.py`. It reuses VGGT's COLMAP writer (`batch_np_matrix_to_pycolmap_wo_track`)
and pixel-grid helpers, so `src/libs/vggt` must be installed too. Weights load through `huggingface_hub`.

## Flag semantics

The output is a PINHOLE model with one camera per image.

- `--inference_steps` is the loop count K. Outside the evaluated 8–16 it warns and continues.
- `--img_size` is the long edge, then **centre-cropped** to multiples of 14 (VGGT pads to a square).
  `_to_original` maps cameras and points back per image, so VGGT's rescale helper does not apply.
- `--conf_perc_thresh` is a percentile over *valid* pixels (finite, not padding, and inside the mask with
  `--use_masks`), so masking does not shift the cutoff.
- `--use_masks` only drops points. `--mask_pose_fit` (requires `--use_masks`) also weights the pose fit.
- `--decode_chunk_size`: decoding all frames at once overflows CUDA 32-bit indexing at ~276 frames. Chunking
  does not change the output.

## Vendoring

**Trimmed to inference** (model + preprocessing). The training, eval, demo and
baseline code that its README describes is absent. The tree records no upstream commit.

Local patches:

| File | Change |
|---|---|
| `pyproject.toml` | `requires-python` `>=3.11` → `>=3.10`. Dependency list cut to what the trimmed code imports |
| `model/base.py` | inference-only, no `accelerate`: stdlib logging, `setup_test(device)`, `predict` without an accelerator. Train/save methods removed |
| `model/dvlt/model.py` | training losses removed (`loss` stays in the signature but must be unset). **`use_seg_mask_for_pose`** weights the pose fit by the segmentation mask, for `--mask_pose_fit` |
| `model_components/__init__.py` | `loss` sub-package imports removed |

## Licence

- Code: Apache-2.0 (third-party notices in `LICENSES/`, `THIRD_PARTY_LICENSES.md`).
- **Weights** (`nvidia/dvlt`): NVIDIA License, non-commercial research/evaluation only. They
  download at run time and are never committed.
