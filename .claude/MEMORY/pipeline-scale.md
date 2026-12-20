# Metric scale from scale bars (`augenblick.eval.scale`)

Recovers millimetres from coded targets on printed bars photographed with the specimen, because a COLMAP gauge
is arbitrary. Full protocol: `docs/scale-protocol.md`.

## Usage

```bash
python -m augenblick.eval.detect --images data/<scene>/images --output detections.json \
    [--toolkit $PGT_TOOLKIT]

python -m augenblick.eval.scale \
    --model results/<scene>/colmap/sparse/0 \
    --scene data/<scene> \
    --detections detections.json \
    --primary 1675 1419 [--check 1181 1949] \
    --known-length-mm 100 [--allow-unregistered] \
    [--apply-to <mesh.ply> [--output <mesh_mm.ply>]] \
    --json-out scale_result.json
```

| Mode | Behaviour | Exit 0 and mesh export when |
|---|---|---|
| **With `--check`** (two bars) | gated: verifies the scale against a bar the fit never touched | the scale passes every gate |
| **Without `--check`** (one bar) | best effort: median scale over short rigid spans, with dispersion and support, **no verdict** | any estimate exists |

Otherwise it exits 1 and `--apply-to` writes nothing. The default output is `<apply-to stem>_mm.ply`. The
exporter refuses to overwrite and rejects non-finite scales.

## Inputs and their traps

- **The COLMAP model.** Its camera fit must not have used the marker observations, or the held-out checks are
  not independent. The scale belongs to *that* model's gauge. The JSON records the model's file hashes: scale
  a mesh only with a result whose hashes match the model it was trained on.
- **The unmasked photographs.** Detection reads `images/`, because the bars must be visible.
- **`detections.json`**: per image, the code and OpenCV pixel centre of each target. `eval.detect` makes it
  with PGT-Toolkit (clone it, no PyPI release). Any circular-coded-target decoder works.
- **`--known-length-mm` is required.** Codes do not determine the printed length: the same codes appear on
  bars of different lengths (`docs/bar-codebook.json`).
- **The detector's code is not the label printed on the bar.** Verify the mapping and the length on a
  photograph once per capture. A wrong pairing gives silent garbage.
- **Pixel centres:** OpenCV's first is (0, 0), COLMAP's is (0.5, 0.5). `colmap_pixel()` adds the half pixel.
- **Unregistered images:** detections on them fail the run, unless `--allow-unregistered` drops and records
  them.
- **Optional `<scene>/capture_manifest.json`**: `{"image": ..., "position": ...}` entries give each
  photograph a turntable position. Rings then group by (camera body, lens, focal length, position), otherwise
  by camera hardware alone.
  - With fewer than two rings, the gated mode reports diagnostics but cannot accept a scale.
  - Rings shorter than one window are recorded and skipped, because a wrapped window would put the holdout in
    the training set.

## Windows, not one triangulation

On real captures, one static 3D position per marker over the full capture fails held-out reprojection by
several pixels. Short spans of consecutive views pass, with bar lengths that agree to a fraction of a percent.
The gated mode therefore estimates scale per **window**: every span of `window_size` consecutive views at a
fixed stride, wrapping around each ring. It reports all windows and selects none by outcome.

## Gates (`Gates`, fixed in advance and recorded in the output)

Per window (`WINDOW_SIZE = 24`, `WINDOW_STRIDE = 8`) and marker:

- ≥16 accepted observations, of which 8 evenly spaced are **withheld**.
- The rest triangulate with ≥8 inliers within 2 px, 60% consensus and 2° of ray separation.
- ≥60% of the withheld observations reproject within 2 px.

Across windows:

- ≥6 passing windows that span ≥2 rings and ≥3 offsets. Windows from one ring can share a view-dependent
  systematic error and still agree.
- Primary-bar length spread ≤0.5%.
- Check bar within 1% of nominal in every passing window and in the median.

Fix the primary/check roles in advance, and do not swap them after
you see the results.

## What acceptance does not establish

- The printed bars' dimensional accuracy (the length is nominal).
- The absence of a systematic camera error shared by both bars.
- The absence of a global surface bias in the mesh.

The passing-window range is a spread, not a standard error: overlapping windows share observations.

## Downstream

Score the scaled mesh with `eval.mesh --rigid`, so that size error stays in the residual. The **ratio of the
bar-derived scale to a similarity-fitted one measures the metric-scale error**.

`eval.metric_mesh` applies the scale after a lineage check: the camera centres in the run's `cameras.json` must
match the model's within **1e-5 of the camera spread**. Keep that tolerance relative. VGGT and DVLT write
quaternions that are not exactly unit, so pycolmap and the GW loader compute centres ~1e-7 apart. An absolute
1e-9 rejected every learned-SfM mesh. A different SfM run differs by 1e-3 or more.
