# Repo Conventions

## `.claude/PLANS/`

Implementation specs for large refactors. They record the constraints, verification and reasoning that a
diff does not preserve. `MEMORY/` describes the tree as it *is*, `PLANS/` how it got there.

- Plans are historical. Where a plan contradicts the code, the code wins.
- Commit a plan when its work lands. Do not commit the plan of abandoned work.
- Do not update a landed plan, even when its paths go stale. Update the `MEMORY/` file instead.

## Code comment and docstring style

Comments are **one line, at most 20 words**. They state the *purpose* of the code below, never what
it does. Delete narrating comments (`# Create output directories` above a `mkdir`). Keep non-obvious
intent:

```python
# Masks end in .png too, so they must be claimed before the image test.
if '.mask.png' in file_name.lower():
```

Docstrings may run to several lines with `Args:` / `Returns:`. They state purpose concisely, without
behaviour walk-throughs or worked examples. `pipeline/preparation/prepare_uf_dataset.py` is the
reference for both rules.

## Repository layout

```
src/augenblick/ The pipeline package and its `augenblick` CLI
src/libs/       Third-party code: one dir per method, plus light_glue and pytorch3d
src/utils/      Standalone helpers (visual_util.py)
pipeline/       Data preparation only (preparation/)
baseline/       Meshroom wrapper
workflow/       Snakemake benchmark workflow
tools/          instantiate_tree.py: new benchmark tree from an existing one
scripts/        Environment setup and the MorphoSource downloader
constraints/    numpy-generation pip pins, selected by NUMPY_GENERATION
docs/           Protocols: evaluation, NVS, scale, benchmark trees
hpg_slurm/      HiPerGator job scripts
pace_slurm/     PACE ICE job scripts
tests/          Package unit tests
assets/         README result grids
data/, output/  Local scene data and run outputs (not for commit)
```

The first-generation `src/pipeline/` scripts (VGGT/SuGaR runners, NeuS2 and instant-ngp exporters)
were deleted in `ba6d228`. Recover them from git history if needed.

Untracked markdown and scratch directories in the repo root are personal working material. Keep them
out of commits.

## Commits and branches

Branches are `<author>/<topic>` (`ihor/turntable`) and land on `main` through PR merges. Commit
subjects are short and imperative.
