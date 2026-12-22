"""Statistics for masked losses. Reporting is independent of minibatch grouping."""
import math

import torch


class TaskLosses(dict):
    """Per-head losses with the effective label weight before denominator clamping."""
    def __init__(self):
        super().__init__()
        self.weight_sums = {}
        self._active = None

    def add(self, task, loss, weight):
        self[task] = loss
        self.weight_sums[task] = weight
        self._active = None

    @property
    def active(self):
        # A labelled task can have a perfect (zero) loss. Only target coverage matters.
        if self._active is None:
            weights = list(self.weight_sums.values())
            if weights and torch.is_tensor(weights[0]):
                # Transfer once, only in learned mode, for conditional parameter selection.
                weights = torch.stack(weights).detach().tolist()
            self._active = frozenset(t for t, w in zip(self.weight_sums, weights) if w > 0)
        return self._active


class LossTotals:
    domains = ("bdd", "idd", "semantic")

    def __init__(self, state=None, device="cpu"):
        self.totals = {k: t.to(device) for k, t in (state or {}).items()}
        self.masks = None

    def set_domains(self, ids):
        self.masks = torch.stack([ids == i for i in range(len(self.domains))])

    @torch.no_grad()
    def add(self, task, per_image, weights, pixels):
        # Accumulate on device. Do not hold computation graphs across batches.
        active = weights > 0
        values = torch.stack((per_image * weights, weights, active, pixels * active))
        # Rows contain the whole batch followed by each domain, in the same order on resume.
        grouped = values.unsqueeze(0)
        if self.masks is not None:
            grouped = torch.cat((grouped, values * self.masks[:, None, :]))
        v = grouped.sum(dim=-1, dtype=torch.float64)
        if task not in self.totals:
            self.totals[task] = torch.zeros_like(v)
        self.totals[task].add_(v)

    @torch.no_grad()
    def report(self, weighting, prefix):
        result, means = {}, TaskLosses()
        for task in weighting.tasks:
            rows = self.totals[task].tolist()
            for domain, (numerator, weight, images, pixels) in zip(("", *self.domains), rows):
                if not math.isfinite(numerator) or not math.isfinite(weight):
                    raise FloatingPointError(f"Non-finite {prefix} {task} totals")
                mean = numerator / weight if weight else 0.
                if not domain:
                    means.add(task, mean, weight)
                key = "_".join(filter(None, (prefix, domain, task)))
                result.update({key + "_loss": mean, key + "_weight": weight,
                               key + "_images": int(images), key + "_pixels": int(pixels)})
        combined = float(weighting(means))
        if not math.isfinite(combined):
            raise FloatingPointError(f"Non-finite {prefix} total")
        result[prefix + "_loss"] = combined
        return result


def checked_loss(losses, weighting, context):
    combined = weighting(losses)
    values = torch.stack([*losses.values(), combined]).detach()
    if not torch.isfinite(values).all():
        bad = [name for name, value in zip([*losses, "total"], values.tolist()) if not math.isfinite(value)]
        raise FloatingPointError(f"Non-finite loss at {context} for {', '.join(bad)}")
    return combined
