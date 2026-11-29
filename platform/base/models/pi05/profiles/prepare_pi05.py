"""Stage a LeRobot π0.5 checkpoint and derive its vLLM-Omni deploy config."""

import argparse
import json
import os
from pathlib import Path


PROFILES = ("libero", "droid")
OVERRIDE_HANDSHAKE_FIELDS = {
    "action_space": str,
    "n_external_cameras": int,
    "needs_wrist_camera": bool,
    "needs_stereo_camera": bool,
}


def require_normalization(checkpoint: Path) -> None:
    preprocessor = checkpoint / "policy_preprocessor.json"
    steps = json.loads(preprocessor.read_text()).get("steps", []) if preprocessor.is_file() else []
    normalizer = next((s for s in steps if s.get("registry_name") == "normalizer_processor"), {})
    state_file = normalizer.get("state_file")
    if not state_file or Path(state_file).name != state_file or not (checkpoint / state_file).is_file():
        raise ValueError("This profile requires a LeRobot normalizer state file in the checkpoint")

    # Use the same reader as the serving pipeline to confirm both stats sets exist.
    from vllm_omni.diffusion.models.pi05.config import load_lerobot_norm_stats

    stats = load_lerobot_norm_stats(checkpoint) or {}
    if not {"state", "action"} <= stats.keys():
        raise ValueError("This profile requires both state and action normalization statistics")


def client_settings(profile: dict, overrides: dict, cameras: list[str]) -> tuple[dict, dict]:
    if not isinstance(overrides, dict) or overrides.keys() - (OVERRIDE_HANDSHAKE_FIELDS.keys() | {"image_key_map"}):
        raise ValueError("PI05_PROFILE_OVERRIDE must contain only client camera/handshake settings")
    handshake = dict(profile["handshake"])
    for key, value in overrides.items():
        if key == "image_key_map":
            continue
        if type(value) is not OVERRIDE_HANDSHAKE_FIELDS[key]:
            raise ValueError(f"Invalid type for {key}")
        if key == "action_space" and not value.strip():
            raise ValueError("action_space cannot be empty")
        if key == "n_external_cameras" and not 0 <= value <= len(cameras):
            raise ValueError("n_external_cameras is outside the checkpoint camera count")
        handshake[key] = value
    aliases = overrides.get("image_key_map", {})
    if not isinstance(aliases, dict) or any(not key or value not in cameras for key, value in aliases.items()):
        raise ValueError("image_key_map must map client keys to checkpoint camera keys")
    if any(key in cameras and key != value for key, value in aliases.items()):
        raise ValueError("image_key_map cannot redirect a canonical camera key")
    return handshake, aliases


def stage(checkpoint: Path, target: Path, profile_name: str, overrides: dict) -> None:
    if profile_name not in PROFILES:
        raise ValueError(f"Unknown PI05_PROFILE; expected one of {', '.join(PROFILES)}")
    profile = json.loads(Path(__file__).with_name(f"{profile_name}.json").read_text())
    config = json.loads((checkpoint / "config.json").read_text())
    if config.get("type") != "pi05":
        raise ValueError("Expected a LeRobot π0.5 checkpoint (type: pi05)")

    inputs = config["input_features"]
    cameras = [key for key, feature in inputs.items() if key.startswith("observation.images.")
               and feature.get("type") == "VISUAL"]
    state = inputs["observation.state"]["shape"][0]
    action = config["output_features"]["action"]["shape"][0]
    if {"cameras": len(cameras), "state": state, "action": action} != profile["expected_contract"]:
        raise ValueError(f"Checkpoint camera/state/action dimensions do not match {profile_name}")
    if profile["require_normalization"]:
        require_normalization(checkpoint)
    handshake, aliases = client_settings(profile, overrides, cameras)

    # Omni validates config.json before applying overrides. It emits an entire
    # generated chunk, and its processor pads missing camera slots itself.
    horizon = config["n_action_steps"]
    if type(horizon) is not int or not 0 < horizon <= config["chunk_size"]:
        raise ValueError("n_action_steps must be positive and at most chunk_size")
    config["chunk_size"] = horizon
    slots = len(cameras) + config.get("empty_cameras", 0)
    config["empty_cameras"] = 0
    handshake.update(image_resolution=config["image_resolution"], action_horizon=horizon,
                     action_dim=action, max_action_dim=config["max_action_dim"], max_cameras=slots)

    deploy = {"pipeline": "pi05", "async_chunk": False, "distributed_executor_backend": "mp",
              "dtype": config["dtype"], "stages": [{
                  "stage_id": 0, "devices": "0", "max_num_seqs": 1, "enforce_eager": True,
                  "model_class_name": "Pi05Pipeline", "model_config": {
                      "max_cameras": slots, "image_feature_keys": cameras, "image_key_map": aliases,
                      "policy_server_config": handshake,
                  },
              }]}
    output = {"config.json": config, "omni-deploy.yaml": deploy}
    for name, data in output.items():
        # JSON is valid YAML and keeps the launcher free of extra dependencies.
        (target / name).write_text(json.dumps(data, indent=2) + "\n")
    for artifact in checkpoint.iterdir():
        if artifact.name not in output:
            (target / artifact.name).symlink_to(artifact.resolve(strict=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("target", type=Path)
    args = parser.parse_args()
    try:
        stage(args.checkpoint, args.target, os.environ.get("PI05_PROFILE", ""),
              json.loads(os.environ.get("PI05_PROFILE_OVERRIDE", "{}")))
    except (OSError, TypeError, KeyError, ValueError) as error:
        parser.exit(2, f"π0.5 checkpoint preparation failed: {error}\n")
