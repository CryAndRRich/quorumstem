"""Prepares PairTeacher's predictions for the labelled trees. When a network is trained without a certain fold, it must
not learn anything from that fold through the teacher either. Each PairTeacher network was therefore trained without two
folds, and a prediction is only used if its network saw neither the tree nor the fold left out."""
import numpy as np
from scipy.special import expit

from common import SOURCES
from config import PAIRS
from scores import temperature


def temperatures(held_out, trees, table):
    """Return the temperature of a teacher for every source, fitted on every third labelled row of trees that its
    networks did not see. held_out: one dict per network, tree -> (views, rows), with the plain view first."""
    out = {}
    for source in SOURCES:
        logit, heat = [], []
        for rows in held_out:
            for name, looks in rows.items():
                tree = trees[name]
                if tree["src"] == source:
                    here = slice(tree["off"], tree["off"] + tree["rows"])
                    labelled = table["wmask"][here] > 0
                    logit.append(looks[0][labelled][::3])
                    heat.append(table["heat"][here][labelled][::3])
        out[source] = temperature(np.concatenate(logit), np.concatenate(heat))
    return out


def soft_rows(teachers, trees, table, fold):
    """Return the chance of a whorl for every row of the table when `fold` is left out (-1: no fold). Rows outside the
    training trees are 0. teachers: one dict per teacher, pair of folds -> tree -> (2 views, rows)."""
    heat = [temperatures([rows for pair, rows in nets.items() if fold not in PAIRS[pair]], trees, table)
            for nets in teachers]
    out = np.zeros(len(table["heat"]), np.float32)
    for name, tree in trees.items():
        if not tree["labelled"] or tree["fold"] == fold:
            continue
        pairs = [k for k, pair in enumerate(PAIRS) if tree["fold"] in pair and (fold < 0 or fold in pair)]
        out[tree["off"]:tree["off"] + tree["rows"]] = np.mean(
            [expit(nets[k][name] / heat[t][tree["src"]]).mean(0) for t, nets in enumerate(teachers) for k in pairs], 0)
    return out
