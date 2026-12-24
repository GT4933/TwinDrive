"""Synthetic checks for task presence, gradients and reporting. No dataset or model training."""
import copy
import io
import unittest

from twin.src import train as tr
import torch


TASKS = ("drivable", "lane", "ego")


def sample(road=True, lane=0., ego=False, *, void_lane=False, road_weight=1., heads=3, stats=None):
    logits = [torch.tensor([[[[-1., 1.]]]], requires_grad=True) for _ in TASKS[:heads]]
    target = torch.tensor([[[0, 1]]])
    void = torch.full_like(target, 255)
    extra = (logits[2], target if ego else void) if heads == 3 else ()
    losses = tr.TwinLiteLoss()(*logits[:2], target if road else void, void if void_lane else target,
                               torch.tensor([lane]), *extra, road_weights=torch.tensor([road_weight]),
                               stats=stats)
    return logits, losses


def learned(heads=3):
    weighting = tr.TaskWeighting(TASKS[:heads], mode="uncertainty")
    with torch.no_grad():
        for name, value in zip(weighting.tasks, (.3, -.7, .8)):
            weighting.log_vars[name].fill_(value)
    return weighting


class TaskWeightingTests(unittest.TestCase):
    def test_target_coverage_controls_both_terms_and_gradients(self):
        cases = [
            ({}, {"drivable"}),
            (dict(road_weight=.25, void_lane=True), {"drivable"}),
            (dict(lane=.25), {"drivable", "lane"}),
            (dict(lane=.25, void_lane=True), {"drivable"}),
            (dict(lane=1., ego=True), set(TASKS)),
            (dict(lane=0., void_lane=True, ego=True), {"drivable", "ego"}),
            (dict(lane=1., ego=True, void_lane=True, road=False), {"ego"}),
            (dict(lane=1., road_weight=0.), {"lane"}),
            (dict(road=False, void_lane=True), set()),
        ]
        for kwargs, active in cases:
            with self.subTest(**kwargs):
                weighting = learned()
                logits, losses = sample(**kwargs)
                self.assertEqual(losses.active, active)
                total = tr.checked_loss(losses, weighting, "test")
                expected = torch.tensor(0.)
                for task in active:
                    s = weighting.log_vars[task].detach()
                    expected += (-s).exp() * losses[task].detach() + s
                torch.testing.assert_close(total, expected)
                total.backward()
                for task, x in zip(TASKS, logits):
                    s = weighting.log_vars[task]
                    if task in active:
                        torch.testing.assert_close(s.grad, 1 - (-s.detach()).exp() * losses[task].detach())
                        self.assertGreater(x.grad.abs().sum().item(), 0.)
                    else:
                        self.assertIsNone(s.grad)
                        self.assertTrue(x.grad is None or not x.grad.any())

    def test_lf4_exclusion_does_not_dilute_lane_loss_or_disable_ego(self):
        # Excluded BDD, retained BDD negative and IDD pseudo-label.
        target = torch.tensor([[[0, 1]], [[1, 0]], [[0, 1]]])
        lane = torch.tensor([[[255, 255]], [[0, 0]], [[0, 1]]])
        ego = target.clone()
        ego[2] = 255
        weights = torch.tensor([0., 1., .25])
        logits = torch.zeros(3, 1, 1, 2)
        stats = tr.LossTotals()
        stats.set_domains(torch.tensor([0, 0, 1]))
        criterion = tr.TwinLiteLoss(lane_loss="tversky", lane_focal_gamma=2.)
        losses = criterion(logits, logits, target, lane, weights, logits, ego, stats=stats)
        retained = criterion(logits[1:], logits[1:], target[1:], lane[1:], weights[1:])
        torch.testing.assert_close(losses["lane"], retained["lane"])
        self.assertEqual(losses.weight_sums["lane"].item(), 1.25)
        report = stats.report(tr.TaskWeighting(TASKS), "train")
        self.assertEqual(report["train_bdd_lane_images"], 1)
        self.assertEqual(report["train_bdd_lane_pixels"], 2)
        self.assertEqual(report["train_bdd_ego_images"], 2)
        self.assertEqual(report["train_idd_ego_images"], 0)
        self.assertEqual(report["train_drivable_images"], 3)

    def test_zero_loss_is_still_supervised_and_absent_extreme_is_safe(self):
        weighting = learned(2)
        with torch.no_grad():
            weighting.log_vars["lane"].fill_(-1000)
        losses = tr.TaskLosses()
        losses.add("drivable", torch.tensor(0.), torch.tensor(.25))
        losses.add("lane", torch.tensor(0.), torch.tensor(0.))
        total = tr.checked_loss(losses, weighting, "perfect prediction")
        torch.testing.assert_close(total, weighting.log_vars["drivable"])
        total.backward()
        self.assertEqual(weighting.log_vars["drivable"].grad.item(), 1.)
        self.assertIsNone(weighting.log_vars["lane"].grad)

    def test_fixed_mode_keeps_original_sum_and_gradients(self):
        for heads in (2, 3):
            weighting = tr.TaskWeighting(TASKS[:heads])
            self.assertEqual(list(weighting.parameters()), [])
            for lane in (0., .25, 1.):
                logits, losses = sample(lane=lane, ego=True, heads=heads)
                total = weighting(losses)
                reference = sum(losses.values())
                self.assertTrue(torch.equal(total, reference))
                expected = torch.autograd.grad(reference, logits, retain_graph=True)
                for a, b in zip(torch.autograd.grad(total, logits), expected):
                    self.assertTrue(torch.equal(a, b))

    def test_reports_use_whole_period_coverage(self):
        stats = tr.LossTotals()
        weighting = learned()
        _, full = sample(lane=1., ego=True, stats=stats)
        _, last = sample(road_weight=.25, void_lane=True, stats=stats)
        report = stats.report(weighting, "train")
        self.assertEqual(report["train_drivable_weight"], 1.25)
        self.assertEqual(report["train_lane_images"], 1)
        self.assertAlmostEqual(report["train_loss"], weighting(full).item(), places=6)
        self.assertNotEqual(report["train_loss"], weighting(last).item())
        restored = tr.LossTotals(stats.totals)
        self.assertEqual(restored.report(weighting, "train"), report)
        empty = tr.LossTotals()
        sample(road=False, void_lane=True, stats=empty)
        self.assertEqual(empty.report(weighting, "val")["val_loss"], 0.)

    def test_idd_validation_ignores_absent_variances(self):
        class Echo(torch.nn.Module):
            def forward(self, x):
                return x, x, x

        x = torch.tensor([[[[-1., 1.]]]])
        road = torch.tensor([[[0, 1]]])
        void = torch.full_like(road, 255)
        weighting = learned()
        def validate():
            return tr.validate(Echo(), [(x, road, void, torch.zeros(1), void)],
                               tr.TwinLiteLoss(), weighting, torch.device("cpu"))
        before, metrics = validate()
        self.assertEqual(metrics["val_lane_weight"], 0.)
        self.assertEqual(metrics["val_ego_weight"], 0.)
        with torch.no_grad():
            for name in ("lane", "ego"):
                weighting.log_vars[name].fill_(-1.)
        self.assertEqual(validate()[0], before)
        self.assertAlmostEqual(before, weighting(sample(void_lane=True)[1]).item(), places=6)

    def test_absent_parameters_and_adamw_state_stay_frozen_after_resume(self):
        # Exercise only three disposable scalars, including nonzero Adam moments and decay.
        weighting = learned()
        optimizer = torch.optim.AdamW(weighting.parameters(), lr=.02, weight_decay=.1)
        weighting(sample(lane=1., ego=True)[1]).backward()
        optimizer.step()
        stream = io.BytesIO()
        torch.save((weighting.state_dict(), optimizer.state_dict()), stream)
        stream.seek(0)
        saved, state = torch.load(stream, weights_only=True)
        weighting = learned()
        weighting.load_state_dict(saved)
        optimizer = torch.optim.AdamW(weighting.parameters())
        optimizer.load_state_dict(state)
        previous = {p: copy.deepcopy(s) for p, s in optimizer.state.items()}
        before = {t: p.detach().clone() for t, p in weighting.log_vars.items()}
        optimizer.zero_grad(set_to_none=True)
        weighting(sample(void_lane=True)[1]).backward()
        optimizer.step()
        for task, p in weighting.log_vars.items():
            if task == "drivable":
                self.assertFalse(torch.equal(before[task], p))
                self.assertEqual(optimizer.state[p]["step"].item(), 2)
            else:
                self.assertTrue(torch.equal(before[task], p))
                for name, value in previous[p].items():
                    self.assertTrue(torch.equal(value, optimizer.state[p][name]))
