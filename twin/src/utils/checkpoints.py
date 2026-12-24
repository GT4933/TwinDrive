"""Checkpoint selection and strict model loading for scoring and inference."""
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[3]
REFERENCE = PROJECT / "twin/weights_v2lf_run_baseline_A_seed42/best_model.pth"


def resolve_weights(arch, weights=None):
    """Resolve defaults relative to the project. Explicit paths stay relative to the caller."""
    if weights is not None:
        return Path(weights)
    if arch in ("auto", "v2lf"):
        return REFERENCE
    if arch in ("v1", "twin"):
        return PROJECT / "twin/weights/best_model.pth"
    if arch == "base":
        folder = PROJECT / "base_paper/test_"
        first = folder / "model_2.pth"
        second = folder / "checkpoint.pth.tar"
        return second if not first.is_file() and second.is_file() else first
    raise ValueError(f"No default checkpoint for {arch!r}. Supply --weights for this architecture.")


def _state_arch(state):
    """Recognize the decoder signatures of historical bare state dictionaries."""
    if any(k.startswith(("up_1_1.", "classifier_1.")) for k in state):
        return "base"
    if any(k.startswith("ego_decoder.") for k in state):
        return "v2lf" if any(k.startswith("lane_decoder.up1.") for k in state) else "v2"
    if "lane_decoder.final_conv.weight" in state:
        return "v1"
    return None


def load_model(arch, weights, device, *, metadata=None):
    # The wrapper can resolve paths without importing PyTorch or allocating CUDA memory.
    import torch
    from ..models.twindrive_v1 import TwinDriveV1
    from ..models.twindrive_v2 import TwinDriveV2, TwinDriveV2LaneFix

    path = resolve_weights(arch, weights)
    if not path.is_file():
        raise FileNotFoundError(f"Missing checkpoint '{path}'. Supply a compatible file with --weights.")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict):
        raise ValueError(f"Expected a model state dictionary in '{path}'")
    state = checkpoint.get("model_state_dict", checkpoint)
    if not isinstance(state, dict):
        raise ValueError(f"Invalid model_state_dict in '{path}'")
    state = {k.removeprefix("module."): v for k, v in state.items()}
    declared = checkpoint.get("args", {}).get("arch")
    declared = "v1" if declared == "twin" else declared
    inferred = _state_arch(state)
    if declared and inferred and declared != inferred:
        raise ValueError(f"Checkpoint '{path}' declares {declared} but contains {inferred} weights")
    detected = declared or inferred
    requested = "v1" if arch == "twin" else arch
    if requested == "auto":
        requested = detected if weights is not None else "v2lf"
    if detected and requested != detected:
        raise ValueError(f"Requested {requested} but '{path}' contains {detected} weights. Check --arch and --weights.")

    if requested == "base":
        from base_paper.model.TwinLite import TwinLiteNet
        model = TwinLiteNet()
    else:
        models = {"v1": TwinDriveV1, "v2": TwinDriveV2, "v2lf": TwinDriveV2LaneFix}
        if requested not in models:
            raise ValueError(f"Unknown architecture {requested!r} for '{path}'. Specify --arch.")
        model = models[requested]()
    try:
        model.load_state_dict(state, strict=True)
    except RuntimeError as error:
        raise ValueError(f"Checkpoint '{path}' is incompatible with {requested}: {error}") from error

    progress = checkpoint.get("progress", {})
    if metadata is not None:
        recipe = checkpoint.get("args", {})
        identity = checkpoint.get("identity", {})
        metadata.update(run_id=checkpoint.get("run_id"), update=progress.get("updates"),
                        training_lane_version=recipe.get("lane_version", "g3" if identity.get("manifest") else None),
                        training_manifest_sha256=identity.get("manifest"),
                        training_lane_manifest_sha256=identity.get("lane_manifest", identity.get("manifest")))
    print(f"Checkpoint: {path} | arch {requested} | run ID {checkpoint.get('run_id', 'unavailable')} "
          f"| update {progress.get('updates', 'unavailable')}")
    return model.to(device).eval(), requested
