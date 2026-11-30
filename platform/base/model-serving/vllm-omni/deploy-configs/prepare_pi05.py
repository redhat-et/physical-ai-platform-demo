"""Validate trusted Omni π0.5 presets and stage the current LIBERO export."""

import argparse
import json
from pathlib import Path


def require_normalization(checkpoint: Path) -> None:
    preprocessor = checkpoint / "policy_preprocessor.json"
    steps = json.loads(preprocessor.read_text()).get("steps", []) if preprocessor.is_file() else []
    normalizer = next((s for s in steps if s.get("registry_name") == "normalizer_processor"), {})
    state_file = normalizer.get("state_file")
    if not state_file or Path(state_file).name != state_file or not (checkpoint / state_file).is_file():
        raise ValueError("DROID requires the checkpoint's LeRobot normalizer state file")

    from vllm_omni.diffusion.models.pi05.config import load_lerobot_norm_stats

    stats = load_lerobot_norm_stats(checkpoint) or {}
    if not {"state", "action"} <= stats.keys():
        raise ValueError("DROID requires both state and action normalization statistics")
    if any(stats[key].get("mode") != "quantile" for key in ("state", "action")):
        raise ValueError("DROID requires quantile normalization for state and action")


def resolve(checkpoint: Path, preset: Path) -> tuple[dict, dict, bool]:
    import yaml

    deploy = yaml.safe_load(preset.read_text())
    model = deploy["stages"][0]["model_config"]
    handshake = model["policy_server_config"]
    libero = preset.name == "pi05-libero.yaml"
    if not libero:
        require_normalization(checkpoint)

    config = json.loads((checkpoint / "config.json").read_text())
    if config["type"] != "pi05":
        raise ValueError("Expected a LeRobot-format π0.5 checkpoint")
    inputs = config["input_features"]
    cameras = [key for key, feature in inputs.items() if key.startswith("observation.images.")
               and feature.get("type") == "VISUAL"]
    state = inputs["observation.state"]["shape"][0]
    action = config["output_features"]["action"]["shape"][0]
    horizon = config["n_action_steps"]
    if (cameras != model["image_feature_keys"] or state != (8 if libero else 32)
            or action != handshake["action_dim"] or horizon != handshake["action_horizon"]):
        raise ValueError(f"Checkpoint camera/state/action contract does not match {preset.name}")

    if not libero:
        # DROID exports must already be usable without rewriting checkpoint files.
        from vllm_omni.diffusion.models.pi05.config import Pi05Config

        Pi05Config.from_pretrained(checkpoint)
        return config, deploy, False

    if not 0 < horizon <= config["chunk_size"]:
        raise ValueError("n_action_steps must be positive and at most chunk_size")
    slots = len(cameras) + config.get("empty_cameras", 0)
    # Omni validates config.json before applying the deploy YAML.
    config.update(chunk_size=horizon, empty_cameras=0)
    deploy["dtype"] = config["dtype"]
    model["max_cameras"] = slots
    handshake.update(image_resolution=config["image_resolution"], max_cameras=slots,
                     max_action_dim=config["max_action_dim"])
    return config, deploy, True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("preset", type=Path)
    parser.add_argument("--stage", type=Path)
    args = parser.parse_args()
    try:
        config, deploy, stage = resolve(args.checkpoint, args.preset)
        if stage:
            if args.stage is None:
                raise ValueError("LIBERO requires a staging directory")
            outputs = {"config.json": config, "omni-deploy.yaml": deploy}
            for name, data in outputs.items():
                (args.stage / name).write_text(json.dumps(data, indent=2) + "\n")
            for artifact in args.checkpoint.iterdir():
                if artifact.name not in outputs:
                    (args.stage / artifact.name).symlink_to(artifact.resolve(strict=True))
    except (OSError, TypeError, KeyError, ValueError) as error:
        parser.exit(2, f"π0.5 checkpoint preparation failed: {error}\n")


if __name__ == "__main__":
    main()
