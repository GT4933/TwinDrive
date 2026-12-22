"""Training-loop regression tests. No real optimizer, backward pass or training data."""
import contextlib
import csv
import io
import random
import shlex
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import run_pipeline
from twin.src import train as tr
from src.utils.dataset import generate_mock_driving_data
from src.utils.training_state import atomic_write
import numpy as np
import torch


CPU = torch.device("cpu")


def weighting(mode="fixed"):
    return tr.TaskWeighting(["drivable", "lane", "ego"], mode)


class Echo(torch.nn.Module):
    def forward(self, x):
        return x, x, x


def validation():
    images = torch.tensor([[-1., 1.], [1., 2.], [-4., 4.], [2., -1.], [-2., -1.]])[:, None, None, :]
    road = torch.tensor([[[0, 1]], [[0, 1]], [[255, 1]], [[0, 1]], [[1, 0]]])
    lane = road.clone()
    lane[2:] = 255
    return torch.utils.data.TensorDataset(images, road, lane, torch.tensor([1., 1., 0., 0., 0.]), lane)


class LossTests(unittest.TestCase):
    def test_batch_invariance_and_coverage(self):
        val = validation()
        reference, metrics = tr.validate(Echo(), tr.DataLoader(val, batch_size=5),
                                         tr.TwinLiteLoss(), weighting(), CPU)
        self.assertEqual(metrics["val_drivable_images"], 5)
        self.assertEqual(metrics["val_drivable_pixels"], 9)
        self.assertEqual(metrics["val_idd_drivable_pixels"], 5)
        self.assertEqual(metrics["val_bdd_lane_images"], 2)
        self.assertEqual(metrics["val_idd_ego_weight"], 0)
        self.assertEqual(metrics["bdd_ll_recall"], 1)
        self.assertAlmostEqual(metrics["bdd_ll_precision"], 2 / 3)
        for batch_size in (1, 2, 3):
            loader = tr.DataLoader(tr.Subset(val, [2, 3, 4, 1, 0]), batch_size=batch_size)
            loss, actual = tr.validate(Echo(), loader, tr.TwinLiteLoss(), weighting(), CPU)
            self.assertAlmostEqual(loss, reference, places=6)
            for name in metrics:
                self.assertAlmostEqual(actual[name], metrics[name], places=6, msg=name)

    def test_relative_weights_and_ignore(self):
        stats = tr.LossTotals()
        stats.set_domains(torch.tensor([0, 1, 2, 1]))
        stats.add("drivable", torch.tensor([1., 2., 4., 99.]), torch.tensor([1., 1., .25, 0.]),
                  torch.tensor([3., 2., 3., 0.]))
        result = stats.report(tr.TaskWeighting(["drivable"]), "train")
        self.assertAlmostEqual(result["train_loss"], 4 / 2.25)
        self.assertEqual(result["train_drivable_images"], 3)
        self.assertEqual(result["train_semantic_drivable_weight"], .25)
        self.assertEqual(result["train_idd_drivable_pixels"], 2)

    def test_invalid_validation_and_loss(self):
        loader = tr.DataLoader(tr.Subset(validation(), [2, 3]))
        _, metrics = tr.validate(Echo(), loader, tr.TwinLiteLoss(), weighting(), CPU)
        with self.assertRaisesRegex(ValueError, "BDD"):
            tr.selection_score(metrics)
        with self.assertRaisesRegex(ValueError, "empty"):
            tr.validate(Echo(), [], tr.TwinLiteLoss(), weighting(), CPU)
        with self.assertRaisesRegex(FloatingPointError, "batch 1.*lane"):
            tr.checked_loss({"lane": torch.tensor(float("nan"))}, tr.TaskWeighting(["lane"]), "batch 1")


class SamplerTests(unittest.TestCase):
    def test_workers_replay_and_resume(self):
        with tempfile.TemporaryDirectory() as folder:
            generate_mock_driving_data(folder, count=8, image_size=(160, 96))
            dataset = tr.TwinDriveTrainingDataset(folder, image_size=(160, 96), geometric_aug=True, seed=13)
            sampler = tr.EpochSampler(len(dataset), 13)
            workers = tr.DataLoader(dataset, sampler=sampler, num_workers=2, persistent_workers=True,
                                    batch_size=2, prefetch_factor=1)
            single = tr.DataLoader(dataset, sampler=sampler, batch_size=2)

            def collect(loader):
                return torch.cat([batch[0][0] for batch in loader])

            reference = collect(single)
            self.assertTrue(torch.equal(reference, collect(workers)))
            sampler.reset(2)
            second = collect(workers)
            self.assertFalse(torch.equal(reference, second))
            self.assertTrue(torch.equal(second, collect(single)))
            sampler.reset(2, consumed=4)
            self.assertTrue(torch.equal(second[4:], collect(workers)))
            self.assertNotEqual(sampler.order, tr.EpochSampler(len(dataset), 16).order)
            del workers


class FakeDataset:
    filenames = [f"bdd_{i}" for i in range(5)]

    def __len__(self):
        return len(self.filenames)

    def __getitem__(self, key):
        epoch, index = key
        mask = torch.tensor([[0, 1]])
        return (torch.tensor([[[-1., float(index + epoch)]]]), mask, mask, torch.tensor(1.), mask), torch.tensor(1.)


class FakeOptimizer:
    def __init__(self):
        self.param_groups = [{"lr": .01}]

    def zero_grad(self, set_to_none):
        pass

    def state_dict(self):
        return self.param_groups

    def load_state_dict(self, state):
        self.param_groups = state


class FakeScheduler:
    def __init__(self, optimizer):
        self.optimizer = optimizer
        self.steps = 0

    def step(self):
        self.optimizer.param_groups[0]["lr"] *= .5
        self.steps += 1

    def state_dict(self):
        return {"steps": self.steps}

    def load_state_dict(self, state):
        self.steps = state["steps"]


class ControlTests(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.identity = tr.provenance({"manifest_sha256": "manifest", "pseudo_sha256": None}, CPU)

    def recipe(self, name, resume=False):
        dest = self.root / name
        target = ["--resume", str(dest / "latest_model.pth")] if resume else ["--out-dir", str(dest)]
        return tr.parse_args(["--arch", "v2lf", "--max-updates", "5", "--val-every-updates", "2",
                              "--workers", "0", "--batch-size", "2", *target])

    def simulate(self, args, outcomes):
        files = tr.RunFiles(args, self.identity)
        optimizer = FakeOptimizer()
        scheduler = FakeScheduler(optimizer)
        scaler = Mock()
        scaler.state_dict.return_value = {}
        loader = tr.DataLoader(FakeDataset(), sampler=tr.EpochSampler(5, args.seed), batch_size=2,
                               generator=torch.Generator().manual_seed(7))
        val = tr.DataLoader(validation(), batch_size=3, generator=torch.Generator().manual_seed(8))
        with patch.object(tr, "optimizer_update", side_effect=outcomes) as step, torch.no_grad(), \
                contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
            tr.run_loop(args, files, Echo(), tr.TwinLiteLoss(), weighting(args.task_weighting), optimizer, scheduler,
                        scaler, loader, val, CPU)
        self.assertEqual(step.call_count, len(outcomes))
        self.assertEqual(scheduler.steps, 5)
        return files

    def test_uncertainty_skips_empty_batch_and_rejects_shared_legacy_state(self):
        args = self.recipe("learned")
        args.task_weighting = "uncertainty"
        first = tr.EpochSampler(5, args.seed).order[:2]
        original = FakeDataset.__getitem__

        def empty_first_batch(dataset, key):
            batch, weight = original(dataset, key)
            if key[0] == 1 and key[1] in first:
                void = torch.full_like(batch[1], 255)
                batch = (batch[0], void, void, torch.tensor(0.), void)
            return batch, weight

        with patch.object(FakeDataset, "__getitem__", empty_first_batch):
            files = self.simulate(args, [True] * 5)
        state = torch.load(files.latest, weights_only=True)
        self.assertEqual(state["progress"]["skipped"], 1)
        self.assertEqual(state["progress"]["updates"], 5)
        self.assertEqual(state["history"][0]["batch"], 3)
        self.assertEqual(state["history"][0]["train_drivable_images"], 3)
        resume = self.recipe("learned", True)
        resume.task_weighting = "uncertainty"
        tr.RunFiles(resume, self.identity).resume(resume)
        state["weighting_state_dict"] = {"log_vars": torch.zeros(3)}
        torch.save(state, files.latest)
        with self.assertRaisesRegex(ValueError, "Legacy uncertainty"):
            tr.RunFiles(resume, self.identity).resume(resume)

    def test_interrupt_skip_and_exact_resume(self):
        tr.seed_run(42)
        full = self.simulate(self.recipe("full"), [True, True, False, True, True, True])
        expected_rng = random.random(), np.random.rand(), torch.rand(1).item()
        tr.seed_run(42)
        with self.assertRaises(KeyboardInterrupt):
            self.simulate(self.recipe("split"), [True, True, KeyboardInterrupt])
        args = self.recipe("split", True)
        saved = torch.load(args.resume, weights_only=True)
        self.assertEqual(saved["progress"]["batch"], 2)
        self.assertFalse(saved["done"])
        tr.seed_run(99)
        (self.root / "split" / "best_model.pth").unlink()
        (self.root / "split" / "train_log.csv").write_text("partial")
        resumed = self.simulate(args, [False, True, True, True])
        self.assertEqual(expected_rng, (random.random(), np.random.rand(), torch.rand(1).item()))
        self.assertEqual(resumed.log.read_bytes(), full.log.read_bytes())
        with resumed.log.open(newline="") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual([int(row["updates"]) for row in rows if row["score"]], [2, 4, 5])
        saved_metrics = torch.load(resumed.latest, weights_only=True)["metrics"]
        for prefix, fields in (("bdd_da", ("miou", "iou", "precision", "recall", "pixel_accuracy")),
                               ("idd_da", ("miou", "iou", "precision", "recall", "pixel_accuracy")),
                               ("bdd_ll", ("iou", "precision", "recall")), ("bdd_ego", ("miou", "iou"))):
            for field in fields:
                key = f"{prefix}_{field}"
                self.assertEqual(float(rows[-1][key]), saved_metrics[key])
                self.assertEqual(rows[1][key], "")
        self.assertEqual(rows[-1]["eval_precision"], "fp32")
        self.assertEqual(float(rows[-1]["score"]), tr.selection_score(saved_metrics))
        self.assertEqual(float(rows[0]["first_lr"]), .01)
        self.assertEqual(float(rows[0]["lr"]), .005)
        self.assertEqual(float(rows[-1]["lr"]), .01 / 16)
        self.assertEqual(int(rows[-1]["skipped_updates"]), 1)
        self.assertEqual(int(rows[1]["seen_bdd"]), 5)
        self.assertTrue(torch.load(resumed.latest, weights_only=True)["done"])
        resumed.require_best(2)
        with self.assertRaisesRegex(ValueError, "completed"):
            self.simulate(args, [])

    def test_fresh_and_resume_guards(self):
        files = self.simulate(self.recipe("guard"), [True] * 5)
        with self.assertRaises(FileExistsError):
            tr.RunFiles(self.recipe("guard"), self.identity)
        args = self.recipe("guard", True)
        with self.assertRaisesRegex(ValueError, "fingerprints"):
            tr.RunFiles(args, dict(self.identity, manifest="other")).resume(args)
        for key, value in dict(batch_size=4, lr=.001, seed=0, max_updates=10, val_every_updates=3,
                               geometric_aug=True, lane_loss="tversky", max_train_samples=100).items():
            with patch.object(args, key, value), self.assertRaisesRegex(ValueError, "Resume requires"):
                tr.RunFiles(args, self.identity).resume(args)
        files.best.unlink()
        with self.assertRaisesRegex(RuntimeError, "best"):
            files.require_best(2)

    def test_atomic_failure_keeps_previous_file(self):
        path = self.root / "latest_model.pth"
        path.write_bytes(b"previous")

        def partial(handle):
            handle.write(b"interrupted")
            raise KeyboardInterrupt

        with self.assertRaises(KeyboardInterrupt):
            atomic_write(path, partial)
        self.assertEqual(path.read_bytes(), b"previous")
        self.assertEqual(list(self.root.iterdir()), [path])

    def test_epoch_mode_and_invalid_options(self):
        args = tr.parse_args(["--epochs", "1"])
        progress, scheduler = tr.Progress(), Mock()
        self.assertEqual(progress.record(True, .01, args, scheduler, False), (False, False))
        scheduler.step.assert_not_called()
        self.assertEqual(progress.record(False, .01, args, scheduler, True), (True, True))
        scheduler.step.assert_called_once()
        with self.assertRaises(FloatingPointError):
            tr.Progress().record(False, .01, args, scheduler, True)
        for bad in ("--epochs 1 --max-updates 2", "--max-updates 0", "--val-every-updates 1",
                    "--seed -1", "--batch-size 0", "--lr nan", "--resume x --init-weights y"):
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                tr.parse_args(bad.split())

    def test_amp_skip_detection_with_test_doubles(self):
        for scale, expected in [(64, False), (128, True), (256, True)]:
            scaler = Mock()
            scaler.is_enabled.return_value = True
            scaler.get_scale.side_effect = [128, scale]
            # The scaler and its returned loss are mocks. No gradients or weights are computed.
            self.assertIs(tr.optimizer_update(Mock(), FakeOptimizer(), scaler), expected)
            scaler.step.assert_called_once()
            scaler.update.assert_called_once()

    def test_wrapper_passes_schedule_and_stops_on_error(self):
        args = run_pipeline.parse_args(["--mode", "train", "--arch", "v2lf", "--seed", "13",
                                       "--max-updates", "5480", "--val-every-updates", "548",
                                       "--run-name", "trial_1", "--no-semantic"])
        with patch.object(run_pipeline, "parse_args", return_value=args), \
                patch.object(run_pipeline.subprocess, "run") as launch, contextlib.redirect_stdout(io.StringIO()):
            launch.side_effect = lambda command, **kw: Mock(returncode=1 if "src/train.py" in command else 0)
            with self.assertRaises(SystemExit):
                run_pipeline.main()
        command = launch.call_args.args[0]
        self.assertIn("twin/src/train.py", command)
        forwarded = tr.parse_args(shlex.split(command.split("twin/src/train.py")[1]))
        self.assertEqual(forwarded.max_updates, 5480)
        self.assertEqual(forwarded.val_every_updates, 548)
        self.assertEqual(forwarded.seed, 13)
        self.assertIsNone(forwarded.epochs)
        self.assertTrue(forwarded.out_dir.endswith("_baseline_trial_1"))

    def test_budget_schedules_for_all_four_experiments(self):
        args = tr.parse_args(["--max-updates", "5480"])
        for size in (4379, 7914):
            state, scheduler = tr.Progress(), Mock()
            evaluations = []
            while state.updates < args.max_updates:
                last = (state.batch + 1) * args.batch_size >= size
                evaluate, done = state.record(True, .001, args, scheduler, last)
                if evaluate:
                    evaluations.append(state.updates)
                if done:
                    break
                if last:
                    state.next_epoch()
            self.assertEqual(evaluations, list(range(548, 5481, 548)))
            self.assertEqual(scheduler.step.call_count, 5480)
            self.assertEqual((state.epoch, state.batch), (10, 548) if size == 4379 else (6, 530))
            self.assertTrue(done)
