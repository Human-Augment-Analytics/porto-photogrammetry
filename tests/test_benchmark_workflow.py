"""Workflow configuration checks without submitting jobs."""
import json
import shutil
import subprocess
from pathlib import Path

import pytest


REPO = Path(__file__).resolve().parents[1]
SNAKEMAKE = shutil.which("snakemake")
pytestmark = pytest.mark.skipif(SNAKEMAKE is None, reason="Snakemake is not installed")


def dry_run(tmp_path, backend, mesh_paths=None):
    config = {"repo": str(REPO), "roster": {"keep": []}, "backends": [backend]}
    if mesh_paths is not None:
        config["mesh_paths"] = mesh_paths
    (tmp_path / "config.json").write_text(json.dumps(config))
    return subprocess.run(
        [SNAKEMAKE, "-s", str(REPO / "workflow/Snakefile"),
         "--config", f"tree={tmp_path}", "-n"],
        cwd=tmp_path, capture_output=True, text=True, timeout=30,
    )


@pytest.mark.parametrize("backend", ["geosvr", "milo", "typo"])
def test_unconfigured_backend_does_not_fall_back_to_a_2dgs_mesh(tmp_path, backend):
    result = dry_run(tmp_path, backend)
    assert result.returncode != 0
    output = result.stdout + result.stderr
    assert backend in output
    assert "Configure mesh_paths" in output
    assert "cameras.json" in output


def test_explicit_mesh_path_accepts_an_additional_backend(tmp_path):
    result = dry_run(tmp_path, "milo", {"milo": "mesh_regular_tsdf_res4096_post.ply"})
    assert result.returncode == 0, result.stdout + result.stderr


def armed_tree(tmp_path, arms=("colmap", "vggt_ba"), split=None):
    """A minimal SfM-arm tree: one specimen with inputs, a reference and a recipe."""
    specimen = "UF_Mammals_1_skull"
    for stage in ("images", "masks"):
        (tmp_path / "inputs" / stage / specimen).mkdir(parents=True)
    reference = tmp_path / "inputs" / "gt_artec" / specimen / "mesh.obj"
    reference.parent.mkdir(parents=True)
    reference.write_text("")
    (tmp_path / "recipes.json").write_text(json.dumps(
        {specimen: {"primary": ["1139", "1907"], "known_length_mm": 50.0}}))
    every = {"colmap": {"method": "colmap", "args": []},
             "vggt_ba": {"method": "vggt", "args": ["--use_ba"]}}
    config = {"repo": str(REPO), "roster": {"keep": [specimen]},
              "references": {specimen: "mesh.obj"}, "backends": ["gw"], "train": True,
              "split": split, "sfm_arms": {a: every[a] for a in arms},
              "gpu_resources": {"cpus": 16, "mem_mb": 96000,
                                "slurm_extra": "--partition=hpg-b200 --gpus=1"}}
    (tmp_path / "config.json").write_text(json.dumps(config))
    return specimen


def snakemake_dry(tmp_path, *targets):
    return subprocess.run(
        [SNAKEMAKE, "-s", str(REPO / "workflow/Snakefile"),
         "--config", f"tree={tmp_path}", "-n", "-p", *map(str, targets)],
        cwd=tmp_path, capture_output=True, text=True, timeout=60,
    )


def job_counts(output):
    """Parse Snakemake's job-stats table into {rule: count}."""
    counts, table = {}, False
    for line in output.splitlines():
        parts = line.split()
        if parts[:2] == ["job", "count"]:
            table = True
        elif table and not parts:
            break
        elif table and len(parts) == 2 and parts[1].isdigit() and parts[0] != "total":
            counts[parts[0]] = int(parts[1])
    return counts


def test_sfm_arms_plan_every_stage_once_per_arm(tmp_path):
    armed_tree(tmp_path)
    result = snakemake_dry(tmp_path)
    assert result.returncode == 0, result.stdout + result.stderr
    assert job_counts(result.stdout) == {
        "all": 1, "markers": 1, "sfm": 2, "scales": 2, "train": 2, "metric_mesh": 2,
        "geometry_similarity": 2, "geometry_rigid": 2}
    assert "sfm vggt" in result.stdout and "--use_ba" in result.stdout
    assert "/gw/vggt_ba/UF_Mammals_1_skull" in result.stdout
    assert "slurm_extra=--partition=hpg-b200 --gpus=1" in result.stdout
    assert "cpus_per_task=16" in result.stdout and "mem_mb=96000" in result.stdout


def test_similarity_score_does_not_wait_on_scale(tmp_path):
    specimen = armed_tree(tmp_path, arms=("colmap",))
    target = tmp_path / "eval/gw/colmap" / specimen / "similarity.stamp"
    result = snakemake_dry(tmp_path, target)
    assert result.returncode == 0, result.stdout + result.stderr
    counts = job_counts(result.stdout)
    assert counts.get("geometry_similarity") == 1
    assert "scales" not in counts and "markers" not in counts


def test_repo_can_be_overridden_on_the_command_line(tmp_path):
    specimen = armed_tree(tmp_path, arms=("colmap",))
    other = tmp_path / "other_checkout"
    target = tmp_path / "sfm/colmap" / specimen / "sfm.stamp"
    default = snakemake_dry(tmp_path, target)
    override = snakemake_dry(tmp_path, target, "--config", f"tree={tmp_path}", f"repo={other}")
    assert default.returncode == 0, default.stdout + default.stderr
    assert override.returncode == 0, override.stdout + override.stderr
    assert f"--repo {REPO}" in default.stdout
    assert f"--repo {other}" in override.stdout and f"--repo {REPO}" not in override.stdout


def test_sfm_arms_refuse_a_split(tmp_path):
    armed_tree(tmp_path, split="holdout:8")
    result = snakemake_dry(tmp_path)
    assert result.returncode != 0
    assert "does not support a split" in result.stdout + result.stderr
