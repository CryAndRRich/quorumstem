"""The jobs of a grid network: training, prediction at the best step, and, for LabelTeacher, prediction of the
additional clouds."""
import shutil

import numpy as np
import torch

import grid_train
from align import FreeShift, bells
from common import SOURCES
from config import CACHE, EXT_TABLE, EXT_TAG, HEAT_SIGMA, MOVED, TOY, TOY_OUTSIDE, used
from grid_read import Reader
from loss import Lessons
from radius_targets import drop_strays, set_radius
from run_table import input_table
from runfiles import save_rows
from steps import choose_steps, common_end
from store import mixed_heat
from table import Table, density_facts

WITH_POINTS = ("bark_points", "shell_points", "point_rows")


def table_of(case):
    """Load the table onto the GPU. For PointRow the table stays in its file, because PointRow needs the GPU memory for
    many small arrays."""
    in_file = case.cfg["net"] == "point_rows"
    if in_file:  # saves time; the code never reads uninitialised memory
        torch.utils.deterministic.fill_uninitialized_memory = False
    return Table(CACHE, case.dev, case.cfg["net"] in WITH_POINTS, mapped=in_file)


def outside_table(dev, points):
    from external import ext_key
    return Table(input_table(EXT_TABLE + EXT_TAG, ext_key() + EXT_TAG), dev, points, mapped=True)


def set_lessons(case, table, pool):
    """Set the training targets of the trees `pool` (indices). Returns the FreeShift object if the network estimates the
    shift of the labels itself."""
    learns = case.cfg["learns"]
    if learns == "stem":
        set_radius(table, drop_strays(used(case.stems)))
    if learns not in ("mixed", "moved"):
        table.set_targets(table.row["heat"], table.row["wmask"])
        return None
    soft = case.store.soft(case.fold)
    heights = case.store.heights(case.pool, case.fold, case.whorls)
    airborne = [i for i in pool if table.trees[i]["src"] == "NO"]
    moved = {i: heights[table.trees[i]["tree"]] for i in pool
             if table.trees[i]["tree"] in MOVED or learns == "moved" and i in airborne}
    table.set_whorls(moved)
    heat, weight = (table.row[name].cpu().numpy() for name in ("heat", "wmask"))
    for i in pool:
        tree = table.trees[i]
        here = table.span(tree)
        if i in moved:
            heat[here], weight[here] = bells(tree["rows"], moved[i], HEAT_SIGMA[tree["src"]])
        if learns == "mixed":
            heat[here] = mixed_heat(heat[here], weight[here] > 0, soft[here], tree["src"])
    table.set_targets(heat, weight)
    if case.cfg.get("free_shift"):
        return FreeShift(table, {i: case.whorls[table.trees[i]["tree"]] for i in airborne}, soft)
    return None


def outside_lessons(case, points):
    """Load the table of the additional clouds with its targets. Returns the table and the trees that have targets."""
    if case.cfg["learns"] != "mixed":
        return None, ()
    table = outside_table(case.dev, points)
    heat, weight = case.store.outside(case.fold)
    table.set_targets(heat, weight)
    return table, [i for i, tree in enumerate(table.trees) if weight[table.span(tree)].max() > 0]


def train(case, steps, folder):
    """Train the network and save its snapshots to `folder`. Returns the training part of the job record."""
    table = table_of(case)
    facts, place = density_facts(table), {tree["tree"]: i for i, tree in enumerate(table.trees)}
    pool, unseen = ([place[tree["tree"]] for tree in trees] for trees in (case.pool, case.unseen))
    shift = set_lessons(case, table, pool)
    lessons = Lessons(case.cfg, table, facts, pool, *outside_lessons(case, case.cfg["net"] in WITH_POINTS))

    def stop_at(done):
        found = case.curves()
        return found is not None and done >= common_end(found)

    folder.mkdir(parents=True, exist_ok=True)
    return grid_train.train(lessons, unseen if case.fold >= 0 else (), steps, case.seed, folder, case.log, stop_at,
                            shift)


def read(case):
    """Predict all trees, each with the weights of the best step for its source. The weights are kept, except for
    PairTeacher, of which only the predictions are needed."""
    table, chosen = table_of(case), choose_steps(case.curves())
    facts, place = density_facts(table), {tree["tree"]: i for i, tree in enumerate(table.trees)}
    learns, rows, copies, weights = case.cfg["learns"], {}, {}, {}
    trees = () if learns == "labels" and case.fold < 0 else case.to_read()  # not used for the test trees
    for step in sorted(set(chosen.values())):
        weights[step] = torch.load(case.snapshots / f"{step}.pt", map_location="cpu")
        reader = Reader(grid_train.restore(case.cfg, weights[step], case.dev), case.cfg, table, facts)
        for tree in trees:
            i, name = place[tree["tree"]], tree["tree"]
            if chosen[tree["src"]] != step:
                continue
            if learns == "pairs":
                rows[name] = reader.two_views(i)
            elif learns == "labels":
                rows[name] = reader.view(i)[None].astype(np.float32)
            else:
                rows[name] = reader.rows(i)
                if tree["src"] == "NO" and tree["labelled"] and learns != "stem":
                    copies[name] = reader.copies(i, rows[name][1])
    for kind, arrays in (("rows", rows), ("copies", copies)):
        if arrays:
            save_rows(case.file(kind), arrays)
    if learns != "pairs":
        case.file("weights").parent.mkdir(exist_ok=True)
        torch.save(weights, case.file("weights").with_suffix(".pt"))
    shutil.rmtree(case.snapshots)
    return {"steps": chosen, "trees": len(rows)}


def smallest(trees):
    """Return the smallest additional clouds of every source, for a quick test run."""
    return [tree for source in SOURCES for tree in sorted((tree for tree in trees if tree["src"] == source),
                                                          key=lambda tree: tree["rows"])[:TOY_OUTSIDE]]


def read_outside(case, steps, weights):
    """Predict the additional clouds with a trained LabelTeacher. Each cloud is seen in two views and predicted with the
    weights of the best step for its source."""
    table, facts = outside_table(case.dev, False), density_facts(Table(CACHE, case.dev))
    place, rows = {tree["tree"]: i for i, tree in enumerate(table.trees)}, {}
    trees = smallest(table.trees) if TOY else table.trees
    for step in sorted(set(steps.values())):
        reader = Reader(grid_train.restore(case.cfg, weights[step], case.dev), case.cfg, table, facts)
        rows |= {tree["tree"]: reader.two_views(place[tree["tree"]]) for tree in trees if steps[tree["src"]] == step}
    save_rows(case.file("outside"), rows)
    return {"trees": len(rows)}
