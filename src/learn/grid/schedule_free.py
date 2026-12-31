"""AdamW without a learning rate schedule, the optimiser of the grid networks. Modified from the source given in
THIRD_PARTY.md."""
import torch


class AdamWScheduleFree(torch.optim.Optimizer):
    """The optimiser. Call train() before training steps and eval() before evaluating or saving. In eval mode the
    parameters are the averaged weights; in train mode they are the point where gradients are computed."""

    def __init__(self, params, lr, betas, weight_decay, warmup_steps):
        super().__init__(params, dict(lr=lr, betas=betas, eps=1e-8, k=0, warmup_steps=warmup_steps, train_mode=False,
                                      weight_sum=0.0, lr_max=-1.0, weight_decay=weight_decay))

    @torch.no_grad()
    def move(self, training):
        for group in self.param_groups:
            beta1, _ = group["betas"]
            if group["train_mode"] == training:
                continue
            for p in group["params"]:
                state = self.state[p]
                if "z" in state:
                    p.lerp_(end=state["z"], weight=1 - beta1 if training else 1 - 1 / beta1)
            group["train_mode"] = training

    def eval(self):
        self.move(False)

    def train(self):
        self.move(True)

    @torch.no_grad()
    def step(self):
        assert self.param_groups[0]["train_mode"], "call train() before a step"
        for group in self.param_groups:
            beta1, beta2 = group["betas"]
            k = group["k"]
            rate = group["lr"] * (min((k + 1) / group["warmup_steps"], 1.0))
            group["lr_max"] = max(rate, group["lr_max"])
            weight = group["lr_max"] ** 2
            group["weight_sum"] += weight
            share = weight / group["weight_sum"]
            active = [p for p in group["params"] if p.grad is not None]
            for p in active:
                if "z" not in self.state[p]:
                    self.state[p]["z"] = torch.clone(p, memory_format=torch.preserve_format)
                    self.state[p]["exp_avg_sq"] = torch.zeros_like(p, memory_format=torch.preserve_format)
            grad = [p.grad for p in active]
            square, z = ([self.state[p][name] for p in active] for name in ("exp_avg_sq", "z"))
            torch._foreach_mul_(square, beta2)
            torch._foreach_addcmul_(square, grad, grad, value=1 - beta2)
            scale = torch._foreach_div(square, 1 - beta2 ** (k + 1))
            torch._foreach_sqrt_(scale)
            torch._foreach_add_(scale, group["eps"])
            torch._foreach_div_(grad, scale)
            torch._foreach_add_(grad, active, alpha=group["weight_decay"])
            torch._foreach_lerp_(active, z, weight=share)
            torch._foreach_add_(active, grad, alpha=rate * (beta1 * (1 - share) - 1))
            torch._foreach_sub_(z, grad, alpha=rate)
            group["k"] = k + 1
