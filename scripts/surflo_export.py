#!/usr/bin/env python
"""Run guided Surflo through its Python API and save what scripts/infer.py does not: cameras.

Same inference as `scripts/infer.py mode=guided` (same Hydra config, same image sampling), plus
  cameras.json   per-view world-to-camera matrices (VGGT and the refined ones the mesh was
                 extracted against), field of view, image size, and the selected image names
  points.npz     the guided cloud (points, normals, colours) in Surflo's frame
  run.json       timings and peak GPU memory
so `recon surflo` can mask-filter the mesh with the cameras it was extracted against.
Run inside the Surflo env, from any directory.

Usage: surflo_export.py --surflo-dir DIR --ckpt CKPT --images FOLDER --out OUT
           [--preset default] [--n-images 16] [--num-query-points 100000] [--seed 42]
Written against the upstream API at commit 02d67cd.
"""
import argparse, json, pickle, sys, time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--surflo-dir", required=True)
ap.add_argument("--ckpt", required=True)
ap.add_argument("--images", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--preset", default="default")
ap.add_argument("--n-images", type=int, default=16)
ap.add_argument("--num-query-points", type=int, default=100_000)
ap.add_argument("--seed", type=int, default=42)
a = ap.parse_args()
sys.path.insert(0, a.surflo_dir)

import numpy as np
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from surflo.api import SceneState, set_global_seeds
from surflo.data.image_folder import build_image_folder_batch, list_images_in_folder
from surflo.model.loader import load_model
from surflo.utils.guided_result import build_refined_cameras_from_guided_result

out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
if a.n_images <= 0:  # 0 means every image in the folder
    a.n_images = len(list_images_in_folder(a.images))
with initialize_config_dir(config_dir=str(Path(a.surflo_dir) / "configs"), version_base=None):
    cfg = compose(config_name="infer", overrides=[
        "mode=guided", f"guided={a.preset}", "mesh=default", f"ckpt={a.ckpt}",
        f"source.image_folder={a.images}", f"source.n_images={a.n_images}",
        f"num_query_points={a.num_query_points}", f"seed={a.seed}", f"output_dir={out}"])

if not torch.cuda.is_available():
    sys.exit("surflo_export: no CUDA GPU is visible (check CUDA_VISIBLE_DEVICES and the SLURM --gres "
             "request); Surflo needs a GPU.")
set_global_seeds(a.seed)
device = torch.device("cuda")
torch.cuda.reset_peak_memory_stats()
t0 = time.time()
try:
    model = load_model(cfg.model, ckpt_path=a.ckpt, device=device, use_ema=bool(cfg.get("use_ema", True)))
except (RuntimeError, OSError, EOFError, pickle.UnpicklingError) as e:
    sys.exit(f"surflo_export: could not load the checkpoint {a.ckpt}: {e}. "
             "Expected the released surflo_v0.pt; re-download it if the file is truncated.")
batch, selected = build_image_folder_batch(
    model, folder=a.images, n_images=a.n_images, sampling=str(cfg.source.get("sampling", "uniform")),
    seed=a.seed, target_size=int(cfg.source.get("target_size", 518)),
    cull_radius=cfg.source.get("cull_radius", None), device=device)
scene = SceneState(model, batch, scene_idx=0)
t_enc = time.time()

guided = OmegaConf.to_container(cfg.guided, resolve=True)
guided["num_query_points"] = int(cfg.num_query_points)
result = scene.reconstruct(mode="guided", config_block=guided, expert_cfg=cfg.expert)
torch.cuda.synchronize()
t_flow = time.time()

# The display cloud (opacity-filtered Gaussian centres), saved for inspection and later use.
def _np(x, n, fill):
    return x.detach().float().cpu().numpy() if x is not None else np.full((n, 3), fill, np.float32)
_pts = result["points"].detach().float().cpu().numpy()
np.savez(out / "points.npz", points=_pts, normals=_np(result.get("normals"), len(_pts), 0.0),
         colors=np.clip(_np(result.get("colors"), len(_pts), 0.5), 0.0, 1.0))

mesh = scene.extract_mesh(result, mesh_cfg=cfg.mesh, save_path=out / "mesh.ply")
torch.cuda.synchronize()
t_mesh = time.time()

# Cameras: VGGT's own, and the refined ones the mesh was extracted against (identical when the
# preset learns no pose correction). Camera.R is camera-to-world, Camera.T world-to-camera.
refined = build_refined_cameras_from_guided_result(
    batch=batch, scene_idx=0, guided_result=result, apply_camera_correction=True, data_device="cpu")
vggt_w2c = scene.extrinsics.detach().cpu().numpy()  # (N, 3, 4)
cams = []
for i, (path, cam) in enumerate(zip(selected, refined)):
    w2c = np.eye(4)
    w2c[:3, :3] = np.asarray(cam.R, dtype=np.float64).T
    w2c[:3, 3] = np.asarray(cam.T, dtype=np.float64).reshape(3)
    cams.append({"name": Path(path).name.split(".")[0], "w2c_refined": w2c.tolist(),
                 "w2c_vggt": vggt_w2c[i].tolist(), "fovx": float(cam.FoVx), "fovy": float(cam.FoVy),
                 "width": int(cam.image_width), "height": int(cam.image_height)})
(out / "cameras.json").write_text(json.dumps({"frame": "first VGGT camera, VGGT scale",
                                              "cameras": cams}, indent=1))
(out / "run.json").write_text(json.dumps({
    "preset": a.preset, "n_images": a.n_images, "num_query_points": a.num_query_points, "seed": a.seed,
    "load_and_encode_s": t_enc - t0, "flow_s": t_flow - t_enc, "mesh_s": t_mesh - t_flow,
    "peak_vram_mib": torch.cuda.max_memory_allocated() / 2**20,
    "mesh_verts": int(mesh.verts.shape[0]), "mesh_faces": int(mesh.faces.shape[0]),
    "gpu": torch.cuda.get_device_name(0)}, indent=1))
print("wrote", out / "mesh.ply", out / "cameras.json")
