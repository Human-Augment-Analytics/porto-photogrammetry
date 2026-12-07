# Evaluation (`augenblick.eval`)

Two kinds of score, kept separate because on this data they disagree: novel-view metrics (`nvs` +
`metrics`) against held-out photographs, and geometric metrics (`mesh`) against a reference mesh.
Protocols: `docs/{eval,nvs}-protocol.md`.

Run `python -m augenblick.eval.<module>`:

| Module | Does |
|---|---|
| `nvs`, `mesh` | the two scorers, below |
| `scale`, `detect` | [pipeline-scale.md](pipeline-scale.md) |
| `split` | writes a split: `--model --rule holdout:n\|manual [--manual f] --out` |
| `metric_mesh` | exports a metric mesh after a camera lineage check |
| `meshroom`, `mesh_render` | the stages of `recon meshroom` |

## Held-out split (`eval/split.py`)

- Backends get `--eval` from `EvalParams` (`reconstruction/base.py`). SuGaR hardcodes `--eval False`.
  `--no-score` renders the held-out views without scoring them.
- The first `--eval` run writes `<scene>/split.json`. It holds out every 8th registered stem
  (`DEFAULT_HOLDOUT = 8`, the `llffhold` rule). An existing file is **reused, never overwritten**, so
  hand-written splits survive.
- The split is written *before* `prepare()`, so a copied scene carries it.
- Stems use the sorted order of the backends' COLMAP readers. Filesystem order would pair renders with the
  wrong photographs and still give plausible numbers.

## Novel-view metrics (`eval/nvs.py`, `eval/metrics.py`)

```bash
python -m augenblick.eval.nvs --scene <sfm> --output <model_dir> \
    [--iteration N] [--render-variant ours_N_suffix] [--canonical-images] \
    [--canonical-resolution -1] [--require-native-raster] [--require-masks] [--require-complete]
```

This rescores without retraining. It reads `<output>/test/ours_<iter>[_suffix]/{renders,gt}` (highest
iteration by default), or `test/mesh/` for Meshroom, and writes `<output>/nvs_metrics.json` with
`"metric_domain": "mask"`. If several variants share an iteration, it refuses to guess: pass
`--render-variant`.

- Formulas are transcribed from Inria 3DGS. PSNR is the per-channel average, not one PSNR over a global
  MSE. SSIM is 11x11 Gaussian, sigma 1.5. LPIPS is the pip `lpips` VGG backbone. **Absolute LPIPS is not
  comparable with published 3DGS numbers**, which normalise differently. DISTS is also reported.
- Masking differs per metric. PSNR is a weighted mean over mask pixels. SSIM averages the full-frame map
  over mask pixels. LPIPS and DISTS crop both images to the mask's bounding box.
- **Masking must stay a weighted mean.** Multiplying both images by the mask but keeping the background in
  the denominator scores it as a perfect match. That inflated PSNR by +6.5 to +12.0 dB, varying with mask
  fill. The invariance tests guard against it.
- An all-zero mask skips the view, because it would score as a perfect match.
- To compare backends, pass the **same `-r`**. Metrics use the rendered resolution.

## Geometric metrics (`eval/mesh.py`)

```bash
python -m augenblick.eval.mesh --ours <mesh.ply> --reference <ref.ply> \
    [--rigid] [-n 200000] [--seeds 0 1 2] [--absolute-tolerances 0.5 1.0] [--point-to-point] \
    [--no-align] [--initial-transforms f.json] [--scale-ours 1000] [--label L] [--json-out f.json]
```

Uses the Tanks and Temples (TnT) definition: bidirectional nearest-neighbour distances, precision and
recall within a tolerance, F-score as their harmonic mean. Accuracy and completeness are always separate. A
visual hull should score well on completeness and badly on accuracy, and a symmetric Chamfer hides that.

**Scorer**

- **`score_surface` (exact point-to-triangle) is the default and preferred.** It converges at 100k samples.
- `--point-to-point` is the TnT form, for comparison with published numbers. It is **biased low** by 0.0031
  to 0.0110 F@0.5% at 200k samples. The bias varies 3.5x across specimens, so it does not cancel.
- The arithmetic equals the official `get_f1_score_histo2` exactly on identical point sets (45
  comparisons). That check does not cover the transform, reference choice, diagonal, region or units.

**Samples and tolerances**

- `DEFAULT_SAMPLES = 200_000`, uniform over **surface area**. `--seeds` averages runs and reports
  `fscore_seed_spread@0.5pct`. Win/loss calls below that spread mean nothing. It can exceed a reported
  two-run retraining spread.
- `DEFAULT_TOLERANCES = (0.1%, 0.25%, 0.5%, 1%)` of the **reference** bounding-box diagonal. Tolerance must
  be well above sample spacing: at 200k, 0.25% is unsafe, 0.5% marginal, 1% comfortable.
- **A different reference silently redefines every relative tolerance.** A mount or support surface inflates
  the diagonal. Freeze and publish the per-specimen diagonal. To score several candidates against one
  reference, pass `diag` explicitly (API).

**Registration**

- `fit_transform` starts from the principal axes in all 24 proper rotations, at several outlier trims, because
  near-symmetric specimens have several ICP basins. It refines with trimmed ICP and keeps the lowest symmetric
  Chamfer.
- `--rigid` fixes scale at 1.0. Our COLMAP gauges are roughly 0.15-0.20x a millimetre reference, so an
  unscaled mesh scores **F = 0.000 at every tolerance**.
- Without `--rigid`, the similarity fit *solves for* scale. That is a valid shape-only protocol, but it
  forbids any metric-scale claim.
- The CLI refits on every call. To score many candidates of one specimen, fit once through the API and reuse
  the transform. They share the COLMAP frame, and refitting adds ICP local-minimum variance.

**Not handled:** observability (no DTU-style masks or TnT crop volume, so completeness against a
contact/structured-light reference is a lower bound), and defects in the reference (mounting material,
support surfaces, scanner holes).

## Tests

`tests/test_eval_*.py` assert closed-form answers and invariances, not values the code happens to produce.
Examples: background randomisation leaves masked PSNR bit-identical, concentric spheres give exactly `d`,
and a rigid fit *refuses* to absorb a 5% size error.
