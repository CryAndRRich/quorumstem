"""The job of a SideNet, SideNet-Mask or PlaneNet: training for a fixed number of steps, followed by prediction."""
import numpy as np
import torch

import plane_train
import side_train
from config import TABLE
from data import cache_key
from plane_clouds import PlaneClouds
from run_table import input_table
from runfiles import save_rows
from side_views import SideViews

TRAINERS = {"side": side_train, "plane": plane_train}


def train(case, steps):
    """Return the trained network, the pictures that it reads and its seconds per step."""
    heights = case.store.heights(case.pool, case.fold, case.whorls)
    if case.cfg["trainer"] == "plane":
        table = input_table(TABLE + case.cfg["table"], cache_key() + case.cfg["table"])
        lessons = plane_train.Lessons(case.cfg, PlaneClouds(case.dev, table), case.pool, heights, case.stems)
    else:
        lessons = side_train.Lessons(case.cfg, SideViews(case.dev), case.pool, heights, case.seed)
    net, pace = TRAINERS[case.cfg["trainer"]].train(lessons, steps, case.seed, case.log)
    return net, lessons.pictures, pace


def train_and_read(case):
    net, pictures, pace = train(case, case.steps)
    case.file("weights").parent.mkdir(parents=True, exist_ok=True)
    torch.save({case.steps: net.state_dict()}, case.file("weights").with_suffix(".pt"))
    trainer, rows, copies = TRAINERS[case.cfg["trainer"]], {}, {}
    for tree in case.to_read():
        name = tree["tree"]
        rows[name] = trainer.read(net, pictures, tree)
        if tree["src"] == "NO" and tree["labelled"]:
            copies[name] = trainer.read_copies(net, pictures, tree, case.trees, rows[name][1])
        assert np.isfinite(rows[name]).all(), f"{case.tag}: {name} has rows without a number"
    for kind, arrays in (("rows", rows), ("copies", copies)):
        if arrays:
            save_rows(case.file(kind), arrays)
    return {"pace": pace, "trees": len(rows)}
