"""Optimisation steps of a grid network: AdamW without a schedule, sharpness-aware minimisation, half precision, and
recomputed batch norm statistics."""
import time

import numpy as np
import torch

from config import BETAS, CLIP, DECAY, LR, NORM_CROPS, SAM_RHO, TOY, TOY_NORM_CROPS, WARMUP
from schedule_free import AdamWScheduleFree
from trunk import set_drop


def norms_of(net):
    return [module for module in net.modules() if isinstance(module, torch.nn.modules.batchnorm._BatchNorm)]


class Loop:
    """Performs training steps with sharpness-aware minimisation: the weights are first moved by SAM_RHO along the
    gradient, and the gradient at that point is used for the update. The second pass does not change the batch norm
    statistics. A network can set its own `decay`, or turn this method off with sam = False."""

    def __init__(self, net, steps, log):
        self.params = [p for p in net.parameters() if p.requires_grad]
        self.norms = norms_of(net)
        self.optimiser = AdamWScheduleFree(self.params, LR, BETAS, getattr(net, "decay", DECAY), WARMUP)
        self.optimiser.train()
        self.sam = getattr(net, "sam", True)
        self.scaler = torch.amp.GradScaler("cuda", init_scale=2 ** 12, enabled=net.precision == torch.float16)
        self.steps, self.log = steps, log
        self.sums, self.summed = 0, 0  # losses since the last log message
        self.start, self.evaluating = time.time(), 0.0
        self.skipped, self.plain = 0, 0

    def step(self, step, losses):
        """Perform one training step. losses: a function that returns the loss and its parts for the current batch."""
        self.optimiser.zero_grad(set_to_none=True)
        loss, parts = losses()
        self.scaler.scale(loss).backward()
        if self.sam:
            self.second_pass(losses)
        self.scaler.unscale_(self.optimiser)
        torch.nn.utils.clip_grad_norm_(self.params, CLIP)
        scale = self.scaler.get_scale()
        self.scaler.step(self.optimiser)
        self.scaler.update()
        self.skipped += self.scaler.get_scale() < scale
        assert torch.isfinite(loss), f"the loss is not finite at step {step}"
        self.sums = self.sums + torch.stack([loss.detach(), *(part.detach() for part in parts)])
        self.summed += 1
        if (step + 1) % 500 == 0 or step + 1 in (100, self.steps):
            pace, (total, *parts) = self.pace(step + 1), (self.sums / self.summed).tolist()
            self.log(f"step {step + 1}/{self.steps}: loss {total:.4f} (" + "/".join(f"{v:.4f}" for v in parts) +
                     f"), {pace:.3f} s a step, {pace * (self.steps - step - 1) / 60:.1f} min to go at most, "
                     f"{self.skipped} skipped, {self.plain} without SAM")
            self.sums, self.summed = 0, 0

    def second_pass(self, losses):
        active = [p for p in self.params if p.grad is not None]
        grads = [p.grad for p in active]
        scale = self.scaler.get_scale()
        length = torch.linalg.vector_norm(torch.stack(torch._foreach_norm(grads))) / scale
        away = None
        if bool(torch.isfinite(length)):
            away = torch._foreach_mul(grads, float(SAM_RHO / (float(length) * scale + 1e-12)))
            with torch.no_grad():
                torch._foreach_add_(active, away)
        else:
            self.plain += 1
        self.optimiser.zero_grad(set_to_none=True)
        kept = [module.momentum for module in self.norms]
        for module in self.norms:
            module.momentum = 0.0
        self.scaler.scale(losses()[0]).backward()
        for module, momentum in zip(self.norms, kept):
            module.momentum = momentum
        if away is not None:
            with torch.no_grad():
                torch._foreach_sub_(active, away)

    def pace(self, done):
        """Return the seconds per step, without the time for evaluations."""
        return (time.time() - self.start - self.evaluating) / done


@torch.no_grad()
def renew_norms(net, lessons, seed):
    """Recompute the batch norm statistics for the current weights as the mean over augmented training crops. Every call
    uses the same crops."""
    norms, (crops, most) = norms_of(net), TOY_NORM_CROPS if TOY else NORM_CROPS
    for module in norms:
        module.reset_running_stats()
        module.momentum = None
    net.train()
    set_drop(net, None)
    rng, on_points = np.random.default_rng(seed), torch.Generator(lessons.table.dev).manual_seed(seed)
    size = min(most, lessons.cfg["batch"])
    for _ in range(crops // size):
        inputs, _ = lessons.batch(rng, size, on_points)
        with torch.autocast("cuda", dtype=net.precision):
            net(inputs)
    for module in norms:
        module.momentum = 0.1
