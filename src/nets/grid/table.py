"""Gives the grid networks access to a table (data.py, external.py): the cells around the stem, the points, and the
information and targets of every row."""
import json

import numpy as np
import torch

from augment import airborne_draw, thin_draw
from config import AIRBORNE, BIN, CLIP_QUANTILES, NR, REF_DENSITY
from data import GRIDS, POINT_KEYS, ROW_FEATS, ROW_TARGETS

GAP = 64  # largest gap between two rows that are still copied together


class Table:
    """A table with its rows on the GPU. The large arrays are also on the GPU or are read from the file for each batch.
    points: also load the single points. row["heat"] and row["wmask"] hold the original labels; row["target"] and
    row["weight"] hold what a job trains on."""

    def __init__(self, path, dev, points=False, mapped=False):
        self.dev = dev
        self.trees = json.loads((path / "meta.json").read_text())["trees"]

        def large(name):
            array = torch.from_numpy(np.load(path / f"{name}.npy", mmap_mode="c" if mapped else None))
            return array if mapped else array.to(dev)

        self.grid = {name: large(name) for name in GRIDS}
        rows = {name: np.load(path / f"rows_{name}.npy") for name in (*ROW_FEATS, *ROW_TARGETS)}
        self.row = {name: torch.from_numpy(rows[name].astype(np.float32)).to(dev) for name in rows}
        self.row["azlab"] = self.row["azlab"].long()
        self.given = {name: rows[name] for name in ("wcount", "azlab")}
        self.label_rows = [int(rows["wmask"][self.span(tree)].sum()) for tree in self.trees]
        self.per_tree = {name: np.array([tree[name] for tree in self.trees]) for name in ("rows", "off")}
        if points:
            self.points = {name: large(f"pts_{name}") for name in POINT_KEYS}
            self.first_point = torch.from_numpy(np.load(path / "pts_ptr.npy")).to(dev)
        self.set_whorls({})

    @staticmethod
    def span(tree):
        return slice(tree["off"], tree["off"] + tree["rows"])

    def gpu(self, array):
        return torch.from_numpy(np.ascontiguousarray(array)).to(self.dev)

    def set_whorls(self, moved):
        """Set the labelled whorl rows of every tree. Trees in `moved` (index -> heights in m) get new heights."""
        count, sector = (array.copy() for array in self.given.values())
        for index, heights in moved.items():
            here = self.span(self.trees[index])
            old = np.nonzero(count[here])[0]
            new = np.floor(heights / BIN).astype(int).clip(0, here.stop - here.start - 1)
            count[here] = 0
            np.add.at(count[here], new, 1)
            sector[here] = np.roll(sector[here], new[0] - old[0])  # the labelled branches move with the whorls
        self.whorls = [np.nonzero(count[self.span(tree)] > 0)[0] for tree in self.trees]
        self.whorls_below = self.gpu(np.concatenate([[0], np.cumsum(count, dtype=np.int64)]))
        self.row["azlab"] = self.gpu(sector).long()

    def set_targets(self, heat, weight):
        self.row["target"], self.row["weight"] = (
            v if torch.is_tensor(v) else self.gpu(v.astype(np.float32)) for v in (heat, weight))

    def reader(self, index):
        """Return the rows `index` of all grids on the GPU. If the table is in a file, neighbouring rows are copied
        together."""
        if self.grid["counts"].device == index.device:
            return lambda name: self.grid[name][index]
        low, high, at = runs(index)
        return lambda name: torch.cat([self.grid[name][a:b] for a, b in zip(low, high)]).to(index.device)[at]

    def take_points(self, name, index):
        field = self.points[name]
        return field[index] if field.device == index.device else field[index.cpu()].to(self.dev)

    def view(self, trees, at, stretch):
        """Return, for every position in the crops: the global row, whether it lies inside the tree, and whether it
        contains a labelled whorl. at: source positions (crops, length), sampled every `stretch` rows."""
        rows, off = (self.per_tree[name][np.asarray(trees)][:, None] for name in ("rows", "off"))
        stretch = np.asarray(stretch, float)[:, None]
        middle = np.floor(at + stretch / 2).astype(np.int64)
        low, high = (np.clip(np.ceil(v - 0.5).astype(np.int64), 0, rows) for v in (at, at + stretch))
        whorl = (self.whorls_below[self.gpu(off + high)] - self.whorls_below[self.gpu(off + low)] > 0).float()
        valid = self.gpu((middle >= 0) & (middle < rows)).float()
        return self.gpu(off + np.clip(middle, 0, rows - 1)), valid, whorl


def runs(index):
    """Group the rows `index` into runs of neighbouring rows. Returns the first and last + 1 row of every run, and the
    position of each row in the joined runs."""
    want = torch.unique(index).cpu().numpy()
    first = np.concatenate([[0], np.nonzero(np.diff(want) > GAP)[0] + 1])
    low, high = want[first], want[np.append(first[1:], len(want)) - 1] + 1
    shift = torch.from_numpy(np.cumsum(np.append(0, high - low))[:-1] - low).to(index.device)
    return low, high, index + shift[torch.searchsorted(torch.from_numpy(low).to(index.device), index, right=True) - 1]


def density_facts(table):
    """Compute statistics from the labelled trees. "keep": how the point density of airborne scans differs from
    terrestrial scans, by relative height and distance band (largest value 1); "kept": the share of points that an FI or
    SE tree keeps when thinned this way; "clip": centre and half width for compressing the log densities."""
    tenths, profiles = AIRBORNE["deciles"], {True: [], False: []}
    labelled = [i for i, tree in enumerate(table.trees) if tree["labelled"]]
    for tree in (table.trees[i] for i in labelled):
        rows = np.arange(tree["rows"])
        count = table.reader(table.gpu(rows + tree["off"]))("counts").sum(1, dtype=torch.float32)
        tenth = np.minimum(((rows + 0.5) * BIN / tree["top"] * tenths).astype(int), tenths - 1)
        profile = torch.zeros(tenths, NR, device=table.dev).index_add_(0, table.gpu(tenth), count)
        profiles[tree["src"] == "NO"].append(profile / profile.sum().clamp(min=1))
    airborne, ground = (torch.stack(profiles[key]).mean(0) for key in (True, False))
    ratio = torch.where(ground > 0, airborne / ground.clamp(min=1e-12), torch.zeros_like(airborne))
    order = torch.argsort(ratio.flatten())
    most = torch.tensor(0.95 * float(ground.sum()), device=ratio.device)
    at = torch.searchsorted(torch.cumsum(ground.flatten()[order], 0), most).clamp(max=ratio.numel() - 1)
    cap = ratio.flatten()[order][int(at)]
    keep = ratio.clamp(max=cap) / cap
    rng = np.random.default_rng(0)
    trees = [table.trees[labelled[k]] for k in rng.integers(len(labelled), size=20000)]
    density = np.array([tree["density"] for tree in trees])
    light, share = airborne_draw(rng, trees)
    share = np.where(light, share, thin_draw(rng, [tree["src"] for tree in trees]))
    logs = {"norm": np.log(REF_DENSITY / density / share), "density": np.log(density * share)}
    clip = {}
    for name, values in logs.items():
        low, high = (np.quantile(values, q) for q in CLIP_QUANTILES)
        clip[name] = (high + low) / 2, (high - low) / 2
    return {"keep": keep, "kept": float((ground * keep).sum()), "clip": clip}
