"""Deterministic sampling and recoverable checkpoints for TwinDrive g3."""
import csv
import json
import os
import random
import sys
import tempfile
import uuid
from dataclasses import dataclass
from pathlib import Path

import albumentations
import cv2
import numpy as np
import torch


def seed_run(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def capture_rng():
    # Store NumPy keys as plain integers for torch.load(weights_only=True).
    alg, keys, pos, flag, cached = np.random.get_state()
    return dict(python=random.getstate(), numpy=(alg, keys.tolist(), pos, flag, cached),
                torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [])


def restore_rng(state):
    random.setstate(state["python"])
    alg, keys, pos, flag, cached = state["numpy"]
    np.random.set_state((alg, np.asarray(keys, dtype=np.uint32), pos, flag, cached))
    torch.set_rng_state(state["torch"].cpu())
    if state["cuda"]:
        torch.cuda.set_rng_state_all([x.cpu() for x in state["cuda"]])


class EpochSampler(torch.utils.data.Sampler):
    """Recreate each permutation independently and skip only consumed samples."""
    def __init__(self, size, seed):
        self.size = size
        self.seed = seed
        self.reset(1)

    def reset(self, epoch, consumed=0):
        if not 0 <= consumed < self.size:
            raise ValueError(f"Invalid sampler offset {consumed} for {self.size} images")
        self.epoch = epoch
        self.consumed = consumed
        g = torch.Generator().manual_seed(self.seed + epoch)
        self.order = torch.randperm(self.size, generator=g).tolist()

    def __len__(self):
        return self.size - self.consumed

    def __iter__(self):
        return ((self.epoch, i) for i in self.order[self.consumed:])


@dataclass
class Progress:
    epoch: int = 1
    batch: int = 0
    updates: int = 0
    skipped: int = 0
    epoch_updates: int = 0
    lr: float = 0.
    first_lr: float = 0.
    best_score: float = -1.
    best_update: int = 0

    def record(self, success, lr, args, scheduler, end_epoch):
        self.batch += 1
        if success:
            self.updates += 1
            self.epoch_updates += 1
            if self.epoch_updates == 1:
                self.first_lr = lr
            self.lr = lr
        else:
            self.skipped += 1
        if end_epoch and not self.epoch_updates:
            raise FloatingPointError(f"No successful optimizer updates in epoch {self.epoch}")
        if args.max_updates is None:
            if end_epoch:
                scheduler.step()
            return end_epoch, end_epoch and self.epoch == args.epochs
        if success:
            scheduler.step()
        done = self.updates == args.max_updates
        return success and (done or self.updates % args.val_every_updates == 0), done

    def next_epoch(self):
        self.epoch += 1
        self.batch = self.epoch_updates = 0
        self.first_lr = self.lr = 0.


def check_resume_options(saved_args, args):
    # Preserve the historical option defaults for inspecting older recipes.
    defaults = {"arch": "v1", "semantic_weight": 1., "pseudo_lanes": False, "lane_version": "g3",
                "pseudo_dir": "masks_lanes_pseudo", "pseudo_weight": .5}
    for key, current in vars(args).items():
        if key in ("out_dir", "resume", "init_weights", "yolop_review"):
            continue
        if key in ("pseudo_dir", "pseudo_weight") and not args.pseudo_lanes:
            continue
        if key not in saved_args and key not in defaults and "seed" not in saved_args:
            # Pre-g3 recipe inspection only. Actual resume additionally checks the schema.
            continue
        saved = saved_args.get(key, defaults.get(key))
        if saved != current:
            flag = "--" + key.replace("_", "-")
            raise ValueError(f"Resume requires {flag} {saved} to match the checkpoint. Received {current}.")
    if args.yolop_review != saved_args.get("yolop_review"):
        raise ValueError("YOLOP review differs from the checkpoint. Start a fresh run.")


def provenance(report, device):
    return dict(manifest=report["manifest_sha256"], pseudo=report["pseudo_sha256"], device=device.type,
                python=sys.version.split()[0], torch=str(torch.__version__), cuda=torch.version.cuda,
                numpy=np.__version__, albumentations=albumentations.__version__, opencv=cv2.__version__)


def atomic_write(path, write, *, binary=True):
    """Leave the last successful file intact on failure, including Ctrl+C."""
    options = {} if binary else {"encoding": "utf-8", "newline": ""}
    handle = tempfile.NamedTemporaryFile(mode="wb" if binary else "w", dir=path.parent, delete=False,
                                         **options)
    temp = Path(handle.name)
    try:
        with handle:
            write(handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


class RunFiles:
    """latest is authoritative. Recover derived best and CSV files after interrupted publication."""
    def __init__(self, args, identity):
        self.root = Path(args.out_dir)
        self.latest = self.root / "latest_model.pth"
        self.best = self.root / "best_model.pth"
        self.log = self.root / "train_log.csv"
        self.identity = identity
        self.args = vars(args).copy()
        marker = self.root / "run.json"
        self.history = []
        if args.resume:
            if Path(args.resume).resolve() != self.latest.resolve() or not self.latest.is_file():
                raise ValueError("Resume from latest_model.pth in the original run directory")
            if not marker.is_file():
                raise ValueError("No g3 run metadata. Use --init-weights in a new directory for older weights.")
            meta = json.loads(marker.read_text(encoding="utf-8"))
            self.run_id = meta["run_id"]
            self.args["init_weights"] = meta["args"]["init_weights"]
        else:
            self.root.mkdir(parents=True, exist_ok=True)
            if any(self.root.iterdir()):
                raise FileExistsError(f"Refusing to overwrite {self.root}. Choose a fresh --out-dir or resume.")
            self.run_id = uuid.uuid4().hex
            with marker.open("x", encoding="utf-8") as f:
                json.dump(dict(run_id=self.run_id, args=self.args, identity=identity), f, indent=2)

    def resume(self, args):
        state = torch.load(self.latest, map_location="cpu", weights_only=True)
        if state.get("run_id") != self.run_id or state.get("identity") != self.identity:
            raise ValueError("Run, dataset fingerprints or runtime versions differ from checkpoint")
        # A–D predate the selector. They always used g3, never the LF2 overlay.
        recipe = {"lane_version": "g3", **state["args"]}
        if set(recipe) != set(vars(args)):
            raise ValueError("Incomplete or incompatible checkpoint recipe")
        check_resume_options(recipe, args)
        if args.task_weighting == "uncertainty" and "log_vars" in state["weighting_state_dict"]:
            raise ValueError("Legacy uncertainty checkpoint uses shared optimizer state. "
                             "Start a fresh run or use --init-weights for the model weights.")
        self.history = state["history"]
        self.publish(state)
        if state["progress"]["best_update"]:
            self.require_best(state["progress"]["best_update"])
        return state

    def require_best(self, update):
        if not update or not self.best.is_file():
            raise RuntimeError("No valid best checkpoint for this run")
        saved = torch.load(self.best, map_location="cpu", weights_only=True)
        if saved.get("run_id") != self.run_id or saved["progress"]["updates"] != update:
            raise RuntimeError("Best checkpoint does not belong to this run or update")

    def save(self, state, row):
        self.history.append(row)
        state.update(run_id=self.run_id, identity=self.identity, args=self.args, history=self.history)
        atomic_write(self.latest, lambda f: torch.save(state, f))
        self.publish(state)

    def publish(self, state):
        progress = state["progress"]
        if progress["best_update"] and progress["updates"] == progress["best_update"] and state["metrics"]:
            atomic_write(self.best, lambda f: torch.save(state, f))

        def csv_log(handle):
            fields = dict.fromkeys(key for row in self.history for key in row)
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(self.history)
        atomic_write(self.log, csv_log, binary=False)
