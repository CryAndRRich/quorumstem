"""Trains a grid network with one fold left out, with a pair of folds left out, or on all labelled trees."""
import time

import numpy as np
import torch

import resume
from config import DEAD, DROP_PATH, FREE_SHIFT, MIN_STEPS
from grid_net import build
from grid_read import Reader, held_out, radius_held_out
from loop import Loop, renew_norms
from steps import evaluations, past_best
from trunk import set_drop


def snapshot(net):
    """Return a copy of the weights in half precision, with the batch norm statistics unchanged."""
    names = {name for name, _ in net.named_parameters()}
    return {name: value.half() if name in names else value.clone() for name, value in net.state_dict().items()}


def restore(cfg, state, dev):
    net = build(cfg).to(dev)
    net.load_state_dict({name: value.float() if value.is_floating_point() else value for name, value in state.items()})
    return net


def judged(reader, trees, step, log):
    """Evaluate the network and return one point of the evaluation curve. The run stops if a source is still at chance
    level."""
    if reader.cfg["learns"] == "stem":
        point = radius_held_out(reader, trees)
    else:
        point = held_out(reader, trees)
        dead = [source for source, values in point.items() if step == DEAD[0] and values["auc"] < DEAD[1]]
        assert not dead, f"no net to go on with: {dead} is still at chance at step {step}"
    log(f"held out, step {step}: " + " | ".join(f"{source} " + ", ".join(
        f"{name} {value:.4f}" for name, value in values.items()) for source, values in point.items()))
    return {"step": step, **point}


def train(lessons, unseen, steps, seed, folder, log, stop_at=None, shift=None):
    """Train the network. At every evaluation, the averaged weights get new batch norm statistics and are saved as
    folder/<step>.pt, the trees `unseen` are predicted, and the state is saved. Training stops early based on the
    evaluation curve or, if there are no unseen trees, when stop_at(step) is true. shift: a FreeShift object that is
    updated during training. Returns the entries for the job record."""
    cfg, table = lessons.cfg, lessons.table
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = build(cfg).to(table.dev)
    loop, due, state = Loop(net, steps, log), evaluations(cfg, steps), folder / "resume.state"
    log(f"{len(lessons.pool)} labelled and {len(lessons.others)} outside trees, "
        f"{sum(p.numel() for p in loop.params) / 1e6:.2f} M parameters")
    net.train()
    curve, first = resume.load(state, net, loop, rng, table)
    if first:
        log(f"goes on from step {first}")
    for step in range(first, steps):
        if shift is not None and step >= FREE_SHIFT["from"] and (step - FREE_SHIFT["from"]) % FREE_SHIFT["every"] == 0:
            log(f"step {step}: {shift.weigh(Reader(net, cfg, table, lessons.facts))}")
            net.train()
        set_drop(net, DROP_PATH[0] if step >= DROP_PATH[1] else 0.0)
        loop.step(step, lessons.losses(net, rng))
        done = step + 1
        if done not in due:
            continue
        since = time.time()
        loop.optimiser.eval()
        renew_norms(net, lessons, seed + 1)
        if done >= min(MIN_STEPS, steps):
            torch.save(snapshot(net), folder / f"{done}.pt")
        curve.append(judged(Reader(net, cfg, table, lessons.facts), unseen, done, log) if unseen else {"step": done})
        net.train()
        loop.optimiser.train()
        loop.evaluating += time.time() - since
        if done < steps and ("reads" not in cfg and past_best(curve) if unseen else stop_at(done)):
            log(f"stops at step {done}")
            break
        resume.save(state, net, loop, rng, table, shift, curve)
    return {"curve": curve, "pace": loop.pace(done), "skipped": loop.skipped}
