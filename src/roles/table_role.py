"""Role table <step>: builds the tables on the CPU. Each table is made from an earlier one and checked against it.

plain      all FOR-wood trees, unrolled around their stems                      -> forwood-table
outside    the additional training clouds, processed in the same way            -> forwood-ext
centre     FI trees whose frame was on a neighbouring trunk are corrected       -> forwood-table-tree
crown TAG  axis of the FI trees in forwood-table<TAG> corrected in the crown;
           with -tree also SE axes that left the stem; needs the role wood      -> forwood-table<TAG>-axis
class      NO trees of forwood-table-tree-axis on the axis of their stem class  -> forwood-table-tree-axis-class
solo       neighbouring trees removed from cut-outs; needs crown -tree          -> forwood-table-own
pines      axis of the additional pines corrected in the crown                  -> forwood-ext-axis"""
import json
import multiprocessing as mp
import os
import shutil

for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_name] = "1"  # must be set before numpy is loaded; each process handles one tree

import numpy as np  # noqa: E402

from centre import regrow, windows_of, wrong_trees  # noqa: E402
from cloud import read_points  # noqa: E402
from common import find_data, log  # noqa: E402
from config import BIN, EXCLUDE, EXT_TABLE, EXT_TAG, NET_TAG, TABLE, WORK  # noqa: E402
from data import GRIDS, POINT_KEYS, ROW_FEATS, ROW_TARGETS, build_table, cache_key  # noqa: E402
from env import setup  # noqa: E402
from external import build_external, ext_key  # noqa: E402
from handoff import put_in_place  # noqa: E402
from merge import merge  # noqa: E402
from own import pad_rows, stems_in  # noqa: E402
from pines import build_pines  # noqa: E402
from realign import assemble, build, competition_clouds  # noqa: E402
from run_table import input_table  # noqa: E402
from stem_config import AXIS, STEM_TAG, WOOD  # noqa: E402

CENTRED = "-tree"
TAIL = 30  # rows just below the crown base that may change, because their windows reach above it


def trees_of(path):
    return {tree["tree"]: tree for tree in json.loads((path / "meta.json").read_text())["trees"]}


def part(path, name, tree, start="off", length="rows"):
    return np.load(path / f"{name}.npy", mmap_mode="r")[tree[start]:tree[start] + tree[length]]


def check_below_crown(path, moved):
    """Check that the grids of the pines have not changed below the crown base, since CrownPath only corrects the axis
    in the crown."""
    old = trees_of(path)
    for name, tree in trees_of(moved).items():
        rows = max(int(tree["crown"] / BIN) - TAIL, 0) if tree["src"] == AXIS["source"] else 0
        if rows:
            share = np.mean(part(path, "counts", old[name])[:rows] != part(moved, "counts", tree)[:rows])
            assert share < 1e-3, f"{name}: {share:.2%} of the cells below the crown base changed"


def check_merge(path, moved, dest):
    """Check that every tree in dest is identical to its origin: the one in `moved` if it is there, otherwise the one in
    `path`."""
    old, new, merged = trees_of(path), trees_of(moved), trees_of(dest)
    assert list(old) == list(merged)
    pointer = {folder: np.load(folder / "pts_ptr.npy") for folder in (path, moved, dest)}
    for name, tree in merged.items():
        source, origin = (moved, new[name]) if name in new else (path, old[name])
        assert (tree["off"], tree["rows"]) == (old[name]["off"], old[name]["rows"]), name
        for key in (*GRIDS, *(f"rows_{row}" for row in (*ROW_FEATS, *ROW_TARGETS))):
            assert np.array_equal(part(source, key, origin), part(dest, key, tree)), (name, key)
        for key in POINT_KEYS:
            assert np.array_equal(part(source, f"pts_{key}", origin, "poff", "npts"),
                                  part(dest, f"pts_{key}", tree, "poff", "npts")), (name, key)
        assert np.array_equal(*(pointer[folder][at["off"]:at["off"] + at["rows"] + 1] - at["poff"]
                                for folder, at in ((source, origin), (dest, tree)))), (name, "pts_ptr")
    log(f"{dest.name}: {len(new)} moved and {len(merged) - len(new)} kept trees equal their origins")


def rebuild(source, tag, choose, axis=None):
    """Build the table TABLE + tag from TABLE + source by processing the trees chosen by choose(path, root) again. axis:
    if given, a table whose axes are used to remove neighbouring trees."""
    path, root = input_table(TABLE + source, cache_key() + source), find_data()
    clouds, moved, dest = competition_clouds(root, axis), WORK / "moved", WORK / (TABLE + tag)
    (moved / "trees").mkdir(parents=True)
    trees = choose(path, root)
    with mp.get_context("fork").Pool(8) as pool:
        made = pool.map(regrow, [(tree, *clouds[tree["tree"]], moved / "trees") for tree in trees], chunksize=1)
    made = [(pad_rows(moved / "trees", entry, tree["rows"]), frame) for tree, (entry, frame) in zip(trees, made)]
    assemble(moved, json.loads((path / "meta.json").read_text()), made, root, cache_key() + tag)
    merge(path, moved, dest)
    check_merge(path, moved, dest)
    assert not wrong_trees(dest, root), "an axis is still off the centre of its window"
    put_in_place(dest, TABLE + tag)


def shared_windows(path, root):
    """Return the trees whose cut-out contains another large trunk."""
    return [tree for tree, _ in windows_of(path, root)
            if len(stems_in(read_points(root / f"{tree['tree']}.laz")[0])) > 1]


def corrected():
    """Return the table whose axes SoloTree follows."""
    return input_table(TABLE + NET_TAG, cache_key() + NET_TAG)


def on_new_axes(tag, sources, added, wood=None, axis=None):
    """Build the table TABLE + tag + added, in which the trees of some sources have new axes. wood: masks of the stem
    points for CrownPath, which only changes the axis in the crown; axis: as in rebuild."""
    path, root = input_table(TABLE + tag, cache_key() + tag), find_data()
    trees = [tree for name, tree in trees_of(path).items() if tree["src"] in sources and name not in EXCLUDE]
    moved, dest = WORK / "moved", WORK / (TABLE + tag + added)
    build(path, competition_clouds(root, axis), wood, trees, moved, root, added)
    if wood:
        check_below_crown(path, moved)
    merge(path, moved, dest)
    check_merge(path, moved, dest)
    put_in_place(dest, dest.name)


def crown(tag):
    """Apply CrownPath to the FI trees of TABLE + tag. In the table that the networks read, apply RingLine to the SE
    trees as well."""
    stem = tag == STEM_TAG
    on_new_axes(tag, (AXIS["source"],) if stem else (AXIS["source"], "SE"), "-axis",
                input_table(WOOD + tag, cache_key() + tag), corrected() if stem else None)


def plain():
    build_table(WORK / TABLE)
    put_in_place(WORK / TABLE, TABLE)


def outside():
    build_external(WORK / EXT_TABLE)
    put_in_place(WORK / EXT_TABLE, EXT_TABLE)


def pines():
    path, dest = input_table(EXT_TABLE, ext_key()), WORK / (EXT_TABLE + EXT_TAG)
    build_pines(path, WORK, dest)
    check_below_crown(path, WORK / "pines")
    check_merge(path, WORK / "pines", dest)
    put_in_place(dest, EXT_TABLE + EXT_TAG)


STEPS = {"plain": plain, "outside": outside, "centre": lambda: rebuild("", CENTRED, wrong_trees), "crown": crown,
         "class": lambda: on_new_axes(NET_TAG, ("NO",), "-class"),
         "solo": lambda: rebuild(CENTRED, STEM_TAG, shared_windows, corrected()), "pines": pines}


def table_main(step, *tag):
    setup("table")
    for left in (WORK / "moved", WORK / "pines", *WORK.glob("forwood-*")):  # left over from an interrupted run
        shutil.rmtree(left, ignore_errors=True)
    STEPS[step](*tag)
