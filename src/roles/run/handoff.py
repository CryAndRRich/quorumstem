"""Moves finished results to input/, where later steps read them. Each folder has an info.json that records the table,
the folds and a hash of the training code, so that networks trained with different code are never mixed."""
import hashlib
import json
import os
import shutil
import time

from common import log
from config import HANDOFF, TOY, WORK
from env import SRC
from members import MEMBERS
from store import handed_on

TRAINING = ("base", "tables", "extdata", "nets", "targets", "learn")  # the code that determines the networks


def training_code():
    out = hashlib.sha256()
    for file in sorted(file for folder in TRAINING for file in (SRC / folder).rglob("*.py")):
        out.update(f"{file.relative_to(SRC)}\n".encode() + file.read_bytes())
    return out.hexdigest()


def put_in_place(folder, name):
    """Move a finished folder to input/."""
    dest = handed_on(name)
    dest.parent.mkdir(parents=True, exist_ok=True)
    os.rename(folder, dest)
    log(f"handed on: {dest}")


def hand_on(folder, name, meta, more):
    """Write info.json (table, folds, code) and move the folder to input/."""
    info = {"code": training_code(), "table": meta["key"], "time": time.strftime("%Y-%m-%d %H:%M"),
            "folds": {tree["tree"]: tree["fold"] for tree in meta["trees"]}, **more}
    (folder / "info.json").write_text(json.dumps(info))
    put_in_place(folder, name)


def is_there(name):
    """Check whether the results already exist and were made with the current code. Results of a quick test run are
    deleted; results made with other code stop the run."""
    folder = handed_on(name)
    if not folder.exists():
        return False
    if json.loads((folder / "info.json").read_text())["code"] == training_code():
        return True
    assert TOY, f"{folder} was made by other training code: move it away first"
    shutil.rmtree(folder)
    return False


def finish_member(member, meta):
    """Finish a network whose jobs are all done: save the chosen steps, delete temporary files and move the folder to
    input/."""
    folder, more = WORK / member, {"member": member, "settings": MEMBERS[member]}
    steps = [json.loads(path.read_text())["steps"] for path in (folder / "jobs").glob(f"{member}_read_*.json")]
    if steps:
        assert all(step == steps[0] for step in steps), f"{member}: its folds were read at different steps"
        (folder / "steps.json").write_text(json.dumps(steps[0]))
    for left in ("snapshots", "repeat"):
        shutil.rmtree(folder / left, ignore_errors=True)
    hand_on(folder, HANDOFF + member, meta, more)
