"""Build or verify the pinned Experiment A inference bundle from project/."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import zipfile

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.models.twindrive_v2 import TwinDriveV2LaneFix
from src.utils.checkpoints import PROJECT, REFERENCE

LOCK = PROJECT / "twin" / "experiment_a.json"
BUNDLE = PROJECT / "outputs" / "artifacts" / "twindrive-g3-A-v1.zip"
WEIGHTS = "experiment_A.pth"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def check(data, expected, name):
    if digest(data) != expected:
        raise ValueError(f"{name} SHA-256 mismatch")


def metadata(spec):
    return dict(args=dict(arch=spec["arch"], lane_version=spec["lane_version"]),
                run_id=spec["run_id"], identity=dict(manifest=spec["training_manifest_sha256"]),
                progress=dict(updates=spec["update"]))


def validate(payload, spec):
    if set(payload) != set(metadata(spec)) | {"model_state_dict"}:
        raise ValueError("Unexpected checkpoint fields")
    if any(payload[k] != v for k, v in metadata(spec).items()):
        raise ValueError("Wrong model identity")
    state = payload["model_state_dict"]
    model = TwinDriveV2LaneFix().eval()
    model.load_state_dict(state, strict=True)
    for name, value in model.state_dict().items():
        if state[name].dtype != value.dtype or not torch.isfinite(value).all():
            raise ValueError(f"Invalid tensor {name}")


def encode(source, spec):
    check(source, spec["source_sha256"], "Original checkpoint")
    original = torch.load(io.BytesIO(source), map_location="cpu", weights_only=True)
    if (original["args"]["arch"], original["run_id"], original["progress"]["updates"],
            original["identity"]["manifest"]) != (spec["arch"], spec["run_id"], spec["update"],
                                                   spec["training_manifest_sha256"]):
        raise ValueError("Wrong source identity")
    state = original["model_state_dict"]
    payload = dict(metadata(spec), model_state_dict={
        k: state[k].detach().contiguous().clone() for k in sorted(state)})
    validate(payload, spec)
    buf = io.BytesIO()
    torch.save(payload, buf, pickle_protocol=2)
    return buf.getvalue()


def archive(weights, spec):
    manifest = dict(spec, weights_sha256=digest(weights))
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for name, data in (("manifest.json", (json.dumps(manifest, sort_keys=True, indent=2)+"\n").encode()),
                           (WEIGHTS, weights)):
            info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            z.writestr(info, data)
    return buf.getvalue()


def verify(data, lock):
    # Trust the separate project lock, never an archive's own checksums.
    check(data, lock["bundle_sha256"], "Bundle")
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        if z.namelist() != ["manifest.json", WEIGHTS]:
            raise ValueError("Unexpected bundle contents")
        weights = z.read(WEIGHTS)
        check(weights, lock["weights_sha256"], "Inference weights")
        if json.loads(z.read("manifest.json")) != dict(lock["model"], weights_sha256=digest(weights)):
            raise ValueError("Incorrect manifest")
    validate(torch.load(io.BytesIO(weights), map_location="cpu", weights_only=True), lock["model"])
    return weights


def publish(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        check(path.read_bytes(), digest(data), str(path))
        return
    with tempfile.TemporaryDirectory(dir=path.parent) as work:
        staged = Path(work) / "verified"
        staged.write_bytes(data)
        # Atomic create without replacing a file that appeared during the build.
        if sys.platform == "win32":
            staged.rename(path)  # Windows refuses an existing destination.
        else:
            path.hardlink_to(staged)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("build", "verify", "unpack"))
    parser.add_argument("--bundle", type=Path, default=BUNDLE)
    parser.add_argument("--output-dir", type=Path, help="Unpack only. Defaults to the bundle directory.")
    args = parser.parse_args()
    if args.output_dir and args.action != "unpack":
        parser.error("--output-dir requires unpack")
    torch.set_num_threads(1)
    lock = json.loads(LOCK.read_text(encoding="utf-8"))
    if args.action == "build":
        weights = encode(REFERENCE.read_bytes(), lock["model"])
        check(weights, lock["weights_sha256"], "Rebuilt weights (check the reference torch version)")
        data = archive(weights, lock["model"])
        verify(data, lock)
        publish(args.bundle, data)
    weights = verify(args.bundle.read_bytes(), lock)
    print("Verified", args.bundle, lock["bundle_sha256"])
    if args.action == "unpack":
        output = (args.output_dir or args.bundle.parent) / WEIGHTS
        publish(output, weights)
        print("Verified", output, digest(weights))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, zipfile.BadZipFile) as exc:
        sys.exit(f"Artifact error: {exc}")
