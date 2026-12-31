"""Features of the boosted regressions of TaperStem for a tree at a given height."""
import numpy as np
import pandas as pd
from scipy.ndimage import median_filter

from common import SOURCES
from config import BIN
from crown import crown_columns
from stem_config import SLICE
from taper_parts import kozak, measured

IN_CM = ("r", "q10", "q25", "q50", "q75", "thick", "sd", "gap")
OF_SLICE = ("r", "q10", "q25", "q50", "q75", "thick", "sectors", "spread", "n_in", "n", "sd", "coff", "share", "inside",
            "mad", "gap", "w")


def tree_table(trees, slices):
    """Return the features of every tree: height, relative crown base, diameter at 1.3 m from its slices (cm), number of
    reliable slices, log points per metre, and source."""
    out = {}
    for tree in trees:
        own = slices[tree["tree"]]
        breast = (own["w"] > 0) & (own["z"] >= 1.0) & (own["z"] <= 1.6)
        out[tree["tree"]] = {
            "H": tree["top"], "crown": tree["crown"] / tree["top"],
            "dbh_fit": float(np.median(own["r"][breast]) * 200) if breast.any() else np.nan,
            "n_rel": float((own["w"] > 0).sum()), "dens": np.log(tree["density"]), "src": SOURCES.index(tree["src"])}
    return pd.DataFrame(out).T.astype(float)


def features(tree, slices, at, facts, own, common, net=None, shape=None):
    """Return the features of a tree at the heights `at` (m): relative position, tree features, its own taper and the
    common taper, the nearest slice, and the measured profile. own: dbh and shape from `calibrate`; common: expected dbh
    and common shape; net: diameters of RadiusNet (cm, per row); shape: crown features and ring path. Returns (features,
    own taper, common taper) in cm."""
    top = tree["top"]
    taper, usual = kozak(at, own[0], top, own[1]), kozak(at, common[0], top, common[1])
    good = slices["w"] > 0
    if good.any():  # below 1.3 m the smoothed slices are used, because the stem base is wider
        smooth = median_filter(slices["r"][good] * 200, size=min(5, good.sum() // 2 * 2 + 1), mode="nearest")
        butt = (at < 1.3) & (at >= slices["z"][good][0] - 0.1)
        taper = np.where(butt, np.interp(at, slices["z"][good], smooth), taper)
    count = len(at)
    x = {"h": at, "hrel": at / top, "taper": taper, "pop": usual, "d_cal": np.full(count, own[0]),
         "d_gbm": np.full(count, common[0])}
    x.update({name: np.full(count, facts[name]) for name in ("H", "crown", "dens", "src", "dbh_fit", "n_rel")})
    k = np.clip(np.round((at - slices["z"][0]) / SLICE["height"]).astype(int), 0, len(slices["z"]) - 1)
    near = np.abs(slices["z"][k] - at) <= SLICE["height"]
    for name in OF_SLICE:
        x[name] = np.where(near, slices[name][k] * (200 if name in IN_CM else 1), np.nan)
    x["fit_minus_taper"] = x["r"] - taper
    x["above_rel"] = at - (slices["z"][good].max() if good.any() else 0.0)
    x["meas"] = measured(slices, top, at, taper)
    x["meas_minus_taper"] = x["meas"] - taper
    if net is not None:
        x["rnet"] = np.interp(at, (np.arange(len(net)) + 0.5) * BIN, net)
    if shape is not None:
        x.update(crown_columns(shape, at, taper))
    x["rel_frac"] = np.array([np.mean(good[np.abs(slices["z"] - height) <= 0.5]) for height in at])
    return pd.DataFrame(x), taper, usual
