"""Saves and loads the complete training state of a grid network. An interrupted job continues from there and gives
exactly the same result."""
import time

import torch

COUNTERS = ("sums", "summed", "evaluating", "skipped", "plain")


def save(path, net, loop, rng, table, shift, curve):
    """Save the state after an evaluation. shift: a FreeShift object, or None."""
    state = {"net": net.state_dict(), "optimiser": loop.optimiser.state_dict(), "scaler": loop.scaler.state_dict(),
             "loop": {name: getattr(loop, name) for name in COUNTERS}, "since": time.time() - loop.start,
             "numpy": rng.bit_generator.state, "torch": torch.get_rng_state(),
             "cuda": torch.cuda.get_rng_state() if torch.cuda.is_available() else None, "curve": curve,
             "target": None if shift is None else table.row["target"]}
    part = path.with_suffix(".part")
    torch.save(state, part)
    part.replace(path)


def load(path, net, loop, rng, table):
    """Load a saved state. Returns the evaluation curve and the next step, or an empty curve and 0 if there is no saved
    state."""
    if not path.exists():
        return [], 0
    state = torch.load(path, map_location="cpu", weights_only=False)
    net.load_state_dict(state["net"])
    loop.optimiser.load_state_dict(state["optimiser"])
    loop.scaler.load_state_dict(state["scaler"])
    for name, value in state["loop"].items():
        setattr(loop, name, value.to(table.dev) if torch.is_tensor(value) else value)
    loop.start = time.time() - state["since"]
    if state["target"] is not None:
        table.row["target"] = state["target"].to(table.dev)
    rng.bit_generator.state = state["numpy"]
    torch.set_rng_state(state["torch"])
    if state["cuda"] is not None:
        torch.cuda.set_rng_state(state["cuda"])
    return state["curve"], state["curve"][-1]["step"]
