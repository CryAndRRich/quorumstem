"""Role teach: turns the predictions of LabelTeacher and PairTeacher into training targets for the networks that vote.
There is one set of targets for every fold left out, and one for the networks trained on all labelled trees."""
import json

import numpy as np
from scipy.special import expit

from align import aligned
from common import find_data, log
from config import (CACHE, EXT_TABLE, EXT_TAG, FOLDS, HANDOFF, NET_TAG, PAIRS, TARGETS, WORK, fold_name)
from data import labels
from env import setup
from external import ext_key
from handoff import hand_on, is_there
from job_queue import Queue
from members import LABEL_TEACHER, PAIR_TEACHER
from outside import outside_targets
from pairs import soft_rows, temperatures
from run_table import input_table, load_table
from runfiles import load_rows
from store import handed_on
from train_role import same_code


def rows_of(member, folds):
    """Load the predictions of a trained teacher: fold (or pair of folds) -> tree -> predictions of the network that did
    not see the tree."""
    return {fold: load_rows(handed_on(HANDOFF + member) / "rows" / fold_name(fold)) for fold in folds}


def outside_chances(held_out, fold, trees, table, source):
    """Return LabelTeacher's chances for the additional clouds when `fold` is left out: tree -> (teachers, 2 views,
    rows). source: function that returns the source of a tree."""
    out = {}
    for member in LABEL_TEACHER:
        heat = temperatures([rows for k, rows in held_out[member].items() if k != fold], trees, table)
        for name, rows in load_rows(WORK / member / "outside" / fold_name(fold)).items():
            out.setdefault(name, []).append(expit(rows / heat[source[name]]))
    return {name: np.stack(rows) for name, rows in out.items()}


def teach_main():
    setup("teach")
    if is_there(TARGETS):
        log("the targets of this code are there")
        return
    for member in (*LABEL_TEACHER, *PAIR_TEACHER):
        assert is_there(HANDOFF + member), f"{member} is not trained yet"
    same_code()
    meta, folds = load_table(NET_TAG), (*FOLDS, -1)
    Queue([{"member": member, "kind": "outside", "fold": fold} for member in LABEL_TEACHER for fold in folds]).run()

    table = {name: np.load(CACHE / f"rows_{name}.npy") for name in ("heat", "wmask")}
    trees, whorls = {tree["tree"]: tree for tree in meta["trees"]}, labels(find_data())[0]
    airborne = [tree for tree in meta["trees"] if tree["labelled"] and tree["src"] == "NO"]
    outside = json.loads((input_table(EXT_TABLE + EXT_TAG, ext_key() + EXT_TAG) / "meta.json").read_text())["trees"]
    rows, source = outside[-1]["off"] + outside[-1]["rows"], {tree["tree"]: tree["src"] for tree in outside}
    held_out = {member: rows_of(member, FOLDS) for member in LABEL_TEACHER}
    pairs = [rows_of(member, range(len(PAIRS))) for member in PAIR_TEACHER]
    dest, shifts = WORK / "targets", {}
    dest.mkdir(exist_ok=True)
    for fold in folds:
        name, chances = fold_name(fold), outside_chances(held_out, fold, trees, table, source)
        read = [tree for tree in outside if tree["tree"] in chances]
        for kind, values in zip(("heat", "weight"), outside_targets(read, chances, rows)):
            np.save(dest / f"outside_{kind}_{name}.npy", values)
        soft = soft_rows(pairs, trees, table, fold)
        np.save(dest / f"soft_{name}.npy", soft)
        shifts[name] = aligned([tree for tree in airborne if tree["fold"] != fold], soft, whorls)
        log(f"{name}: {len(read)} outside trees; the labels of {len(shifts[name])} NO trees move by "
            f"{min(shifts[name].values()):+.2f} to {max(shifts[name].values()):+.2f} m")
    (dest / "shifts.json").write_text(json.dumps(shifts))
    hand_on(dest, TARGETS, meta, {"outside": ext_key() + EXT_TAG})
