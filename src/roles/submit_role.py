"""Role submit: applies LogVote, HeightTrust, WindowPick, OneStep and PlotLevel to the predictions of the 25 networks
and writes submission.zip, together with the stem profiles of the role stem."""
import json
import zipfile

import numpy as np
import pandas as pd

from common import SOURCES, find_data, log
from config import NET_TAG, OUT, used
from data import labels
from env import setup
from net_rows import NetRows
from one_step import one_step, picks
from plot_level import test_levels
from run_table import load_table
from unblur import unblurred_kinds
from whorl_config import ONE_STEP, PLOT_LEVEL, SKILL_ZERO, THRESHOLDS
from window_pick import choose, picked


def whorl_lists(nets, whorls):
    """Return the whorl heights (m) of every test tree, and the chosen values and scores per source."""
    lists, report = {}, {}
    for source in SOURCES:
        chosen, f1 = choose(nets, whorls, source)
        found = {name: heights for name, heights in picked(nets, chosen, source).items() if name not in whorls}
        if source == ONE_STEP["source"]:
            settings, trust, better = one_step(nets, whorls, chosen)
            log(f"{source}: held-out F1 {np.mean(list(f1.values())):.4f} with WindowPick, "
                f"{np.mean(list(better.values())):.4f} with OneStep; settings {np.round(settings[-1], 3).tolist()}")
            found, f1 = {name: picks(settings[-1], unblurred_kinds(
                trust(nets.dense[name], nets.trees[name]["top"], -1), source)) for name in found}, better
        if source == PLOT_LEVEL["source"]:
            levels, share = test_levels(nets, chosen, whorls)
            found.update({name: np.round(found[name] - level, 2) for name, level in levels.items()})
            log(f"{source}: {share:.2f} of the variance of the levels goes with the plot; lists lowered by (cm): "
                + ", ".join(f"{name} {100 * level:+.0f}" for name, level in levels.items()))
        lists.update(found)
        mean, cuts = np.mean(list(f1.values())), [THRESHOLDS[cut] for _, cut in chosen.values()]
        votes = {kind: round(float(weight), 2) for kind, weight in zip(nets.kinds, chosen[-1][0])}
        report[source] = {"f1": float(mean), "trees": f1, "weights": votes, "thresholds": cuts}
        log(f"{source}: held-out F1 {mean:.4f}, Skill {(mean - SKILL_ZERO[source]) / (1 - SKILL_ZERO[source]):.3f}; "
            f"weights {votes}; threshold {cuts[-1]} (folds {cuts[:-1]}); "
            f"{np.mean([len(heights) for heights in found.values()]):.1f} whorls per test tree")
    return lists, report


def write_submission(path, lists, tops, stem):
    """Write the submission. stem: content of the CSV file of the role stem. A tree without a whorl gets one above its
    top, where the metric ignores it."""
    rows = [(name, round(float(height), 4), k + 1) for name in sorted(lists)
            for k, height in enumerate(lists[name] if len(lists[name]) else [tops[name] + 1.0])]
    whorls = pd.DataFrame(rows, columns=["TreeID", "Z", "whorl_number"])
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as out:
        out.writestr("branch_references.csv", whorls.to_csv(index=False))
        out.writestr("stem_references.csv", stem)
    with zipfile.ZipFile(path) as written:
        for file, column in (("branch_references.csv", "Z"), ("stem_references.csv", "D")):
            with written.open(file) as part:
                table = pd.read_csv(part, dtype={"TreeID": str})
            assert set(table["TreeID"]) == set(lists), f"{file}: not every test tree"
            assert np.isfinite(table[["Z", column]]).all(None) and (table[column] > 0).all(), f"{file}: a bad value"
    log(f"SUBMIT: {path}, {len(lists)} trees, {len(whorls)} whorls")


def submit_main():
    setup("submit")
    meta = load_table(NET_TAG)
    whorls = used(labels(find_data())[0])
    lists, report = whorl_lists(NetRows(meta), whorls)
    (OUT / "whorls.json").write_text(json.dumps(report, indent=1))
    write_submission(OUT / "submission.zip", lists, {tree["tree"]: tree["top"] for tree in meta["trees"]},
                     (OUT.with_name("stem") / "stem_references.csv").read_bytes())
