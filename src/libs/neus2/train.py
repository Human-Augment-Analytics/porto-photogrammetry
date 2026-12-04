"""LOCAL PATCH (augenblick): first-party file, not upstream NeuS2.

Stage 2: train NeuS2 on prepare.py's transforms_train.json and save a snapshot. The loop
mirrors upstream scripts/run.py:207-216; scripts/ itself is not vendored.
"""
import argparse
import copy
import logging
import time
from pathlib import Path

import ngp_session
import scene_io
from augenblick.core.errors import SceneError

logger = logging.getLogger("neus2.train")
LOG_EVERY = 500


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[2])
    parser.add_argument("-m", "--model_path", type=Path, required=True, help="Output directory")
    parser.add_argument("--n_steps", type=int, default=30000, help="Training steps")
    parser.add_argument("--ek_loss_weight", type=float, default=0.01, help="Eikonal loss weight")
    parser.add_argument("--mask_loss_weight", type=float, default=0.0, help="Mask BCE loss weight")
    parser.add_argument("--log2_hashmap_size", type=int, default=22,
                        help="Hash-table entries per grid level, as a power of two")
    parser.add_argument("--n_levels", type=int, default=14, help="Hash-grid levels")
    parser.add_argument("--top_resolution", type=int, default=2048,
                        help="Finest level's resolution across the unit sphere's diameter")
    args = parser.parse_args(argv)
    args.model_path = args.model_path.resolve()
    return args


def network_config(n_steps: int, ek_loss_weight: float, mask_loss_weight: float,
                   log2_hashmap_size: int, n_levels: int, top_resolution: int) -> dict:
    """configs/nerf/dtu.json with this run's loss weights, step limit and hash grid.

    The snapshot stores the whole config, so extract_mesh.py and render.py rebuild this grid.

    Raises:
        SceneError: If the grid cannot be built: NGP derives the per-level scale as
            (top_resolution / base_resolution) ** (1 / (n_levels - 1)), which must exceed 1.
    """
    config = copy.deepcopy(scene_io.read_json(scene_io.NETWORK_CONFIG))
    base = config["encoding"]["base_resolution"]
    if log2_hashmap_size <= 0 or n_levels < 2 or top_resolution <= base:
        raise SceneError(f"hash grid needs log2_hashmap_size > 0, n_levels >= 2 and "
                         f"top_resolution > base_resolution {base}")
    config["encoding"].update({"log2_hashmap_size": log2_hashmap_size, "n_levels": n_levels,
                               "top_resolution": top_resolution})
    config["hyperparams"].update({"ek_loss_weight": ek_loss_weight,
                                  "mask_loss_weight": mask_loss_weight,
                                  "first_frame_max_training_step": n_steps})
    return config


def main(argv=None) -> None:
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s: %(message)s")
    if args.n_steps <= 0:
        raise SceneError("--n_steps must be positive")
    train_json = args.model_path / scene_io.SCENE_DIR / "transforms_train.json"
    if not train_json.is_file():
        raise SceneError(f"no {train_json}; run prepare.py first")
    network = args.model_path / scene_io.STAGE_DIR / "network.json"
    scene_io.write_json(network, network_config(
        args.n_steps, args.ek_loss_weight, args.mask_loss_weight,
        args.log2_hashmap_size, args.n_levels, args.top_resolution))

    testbed, _ = ngp_session.open_testbed()
    # A file path, never the directory: a directory loads every JSON in it as a frame.
    testbed.load_training_data(str(train_json))
    testbed.reload_network_from_file(str(network))
    testbed.shall_train = True
    logger.info(f"training {testbed.nerf.training.dataset.n_images} views for {args.n_steps} steps")

    start = time.monotonic()
    logged = 0
    while testbed.frame():
        step = testbed.training_step
        if step >= args.n_steps:
            break
        if step - logged >= LOG_EVERY:
            logged = step
            logger.info(f"step {step}: loss {testbed.loss:.5f} ek {testbed.ek_loss:.5f} "
                        f"mask {testbed.mask_loss:.5f} ({time.monotonic() - start:.0f}s)")
    logger.info(f"trained {testbed.training_step} steps in {time.monotonic() - start:.1f}s, "
                f"final loss {testbed.loss:.5f}")

    snapshot = scene_io.snapshot_path(args.model_path, args.n_steps)
    snapshot.parent.mkdir(parents=True, exist_ok=True)
    testbed.save_snapshot(str(snapshot), False)
    logger.info(f"saved {snapshot}")


if __name__ == "__main__":
    scene_io.cli(main)
