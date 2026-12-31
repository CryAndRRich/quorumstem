"""Role predict: predicts all trees again with the stored weights, without training. The new predictions replace the
ones that were downloaded with the weights, and the log shows how much they differ."""
import json
import os
import shutil
import sys

import numpy as np
import torch

import grid_job
import grid_train
import view_job
from case import Case
from common import log
from config import HANDOFF, NET_TAG, TABLE, WORK, fold_name
from data import cache_key
from env import setup
from grid_read import Reader
from handoff import is_there
from job import deterministic
from job_queue import Queue
from members import folds_of
from plane_clouds import PlaneClouds
from plane_net import PlaneNet
from run_table import input_table, load_table
from runfiles import NO_ROOM, save_rows, write_record
from side_net import SideNet
from side_views import SideViews
from store import handed_on
from table import density_facts
from train_role import members_of


def has_copies(tree):
    """Return whether the tree is also predicted on thinned copies."""
    return tree["src"] == "NO" and tree["labelled"]


def read_grid(case, weights, steps):
    """Predict all trees, each with the weights of the best step for its source."""
    table, rows, copies = grid_job.table_of(case), {}, {}
    facts, place = density_facts(table), {tree["tree"]: i for i, tree in enumerate(table.trees)}
    for step, state in weights.items():
        reader = Reader(grid_train.restore(case.cfg, state, case.dev), case.cfg, table, facts)
        for tree in case.to_read():
            i, name = place[tree["tree"]], tree["tree"]
            if steps[tree["src"]] == step:
                rows[name] = reader.rows(i)
                if has_copies(tree) and case.cfg["learns"] != "stem":
                    copies[name] = reader.copies(i, rows[name][1])
    return rows, copies


def read_views(case, weights):
    trainer, rows, copies = view_job.TRAINERS[case.cfg["trainer"]], {}, {}
    if case.cfg["trainer"] == "plane":
        net = PlaneNet()
        pictures = PlaneClouds(case.dev, input_table(TABLE + case.cfg["table"], cache_key() + case.cfg["table"]))
    else:
        net, pictures = SideNet(case.cfg), SideViews(case.dev)
    net.load_state_dict(weights[case.steps])
    net.to(case.dev).eval()
    for tree in case.to_read():
        name = tree["tree"]
        rows[name] = trainer.read(net, pictures, tree)
        if has_copies(tree):
            copies[name] = trainer.read_copies(net, pictures, tree, case.trees, rows[name][1])
    return rows, copies


def reading_main(member, kind, fold):
    """Predict with one network, in a separate process."""
    deterministic()
    case = Case({"member": member, "kind": kind, "fold": int(fold)})
    folder = handed_on(HANDOFF + member)
    weights = torch.load(folder / "weights" / f"{fold_name(case.fold)}.pt", map_location="cpu")
    try:
        if case.cfg["trainer"] == "grid":
            rows, copies = read_grid(case, weights, json.loads((folder / "steps.json").read_text()))
        else:
            rows, copies = read_views(case, weights)
    except (torch.OutOfMemoryError, torch.AcceleratorError) as error:
        if "out of memory" not in str(error):
            raise
        case.log(f"no memory left on the GPU: {error}")
        sys.exit(NO_ROOM)
    for part, arrays in (("rows", rows), ("copies", copies)):
        if arrays:
            save_rows(case.file(part), arrays)
    write_record(case.folder / "jobs" / f"{case.tag}.json", {"trees": len(rows)})


def replace_predictions(member):
    """Replace the stored predictions of a network in input/ by the new ones."""
    folder, far = handed_on(HANDOFF + member), 0.0
    for path in sorted(file for part in ("rows", "copies") for file in (WORK / member / part).glob("*")):
        dest = folder / path.relative_to(WORK / member)
        if path.suffix == ".npy":
            far = max(far, float(np.abs(np.load(path).astype(np.float32) - np.load(dest)).max()))
        shutil.copyfile(path, dest.with_suffix(".part"))
        os.replace(dest.with_suffix(".part"), dest)
    log(f"{member}: " + (f"at most {far:.4f} of a logit from the stored predictions" if far else
                         "the stored predictions, bit for bit"))


def predict_main(names):
    """Run the role. names: networks or groups, as in the role train."""
    setup("predict")
    load_table(NET_TAG)
    members = members_of(names)
    for member in members:
        assert is_there(HANDOFF + member), f"no weights of {member} among the inputs"
    Queue([{"member": member, "kind": "predict", "fold": fold} for member in members for fold in folds_of(member)],
          replace_predictions, "reading").run()
