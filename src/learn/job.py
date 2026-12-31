"""Runs one job in its own process: main.py job <network> <train | read | outside> <fold>. The queue (job_queue.py)
starts the job on a GPU and finds its record when it is finished."""
import hashlib
import json
import os
import sys
import time

import torch

import grid_job
import view_job
from case import Case
from config import HANDOFF, REPEAT_STEPS, TOY, fold_name
from runfiles import NO_ROOM, write_record
from store import handed_on


def deterministic():
    """Make the results repeatable: only deterministic operations are allowed, and others cause an error."""
    assert os.environ.get("CUBLAS_WORKSPACE_CONFIG") == ":4096:8", "the queue sets CUBLAS_WORKSPACE_CONFIG"
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def digest(state):
    out = hashlib.sha256()
    for name in sorted(state):
        out.update(name.encode() + state[name].cpu().contiguous().view(-1).view(torch.uint8).numpy().tobytes())
    return out.hexdigest()


def repeated(case):
    """Train the network twice for a few steps from the same seed and check that the weights are identical."""
    found = []
    for run in range(2):
        if case.cfg["trainer"] == "grid":
            folder = case.folder / "repeat" / str(run)
            grid_job.train(case, REPEAT_STEPS, folder)
            state = torch.load(folder / f"{REPEAT_STEPS}.pt", map_location="cpu")
        else:
            state = view_job.train(case, REPEAT_STEPS)[0].state_dict()
        found.append(digest(state))
    assert found[0] == found[1], f"{case.tag}: two trainings from one seed differ: {found}"
    case.log(f"two trainings of {REPEAT_STEPS} steps agree bit for bit ({found[0][:16]})")
    return found[0]


def run(case):
    """Run the job and return its record."""
    if case.kind == "outside":
        teacher = handed_on(HANDOFF + case.member)
        steps = json.loads((teacher / "steps.json").read_text())
        return grid_job.read_outside(case, steps, torch.load(teacher / "weights" / f"{fold_name(case.fold)}.pt"))
    if case.kind == "read":
        return grid_job.read(case)
    stats = {"digest": repeated(case)} if TOY and case.fold == 0 else {}
    if case.cfg["trainer"] == "grid":
        return stats | grid_job.train(case, case.steps, case.snapshots)
    return stats | view_job.train_and_read(case)


def job_main(member, kind, fold):
    job, start = {"member": member, "kind": kind, "fold": int(fold)}, time.time()
    deterministic()
    case = Case(job)
    case.log(f"{len(case.pool)} trees to learn from, {len(case.unseen)} not seen; seed {case.seed}; GPU "
             f"{os.environ['CUDA_VISIBLE_DEVICES']} ({torch.cuda.get_device_name(0)}), torch {torch.__version__}")
    try:
        stats = run(case)
    except (torch.OutOfMemoryError, torch.AcceleratorError) as error:
        if "out of memory" not in str(error):
            raise
        case.log(f"no memory left on the GPU: {error}")
        sys.exit(NO_ROOM)
    record = {**job, "seed": case.seed, **stats, "minutes": (time.time() - start) / 60,
              "peak_gb": torch.cuda.max_memory_reserved() / 2 ** 30}
    write_record(case.folder / "jobs" / f"{case.tag}.json", record)
    case.log(f"done in {record['minutes']:.1f} min, at most {record['peak_gb']:.1f} GB of the GPU")
