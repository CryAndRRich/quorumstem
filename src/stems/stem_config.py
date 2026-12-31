"""Constants of the stem axis and the stem profiles. They are not part of the training of the networks."""
STEM_TAG = "-own"  # suffix of the table used for the stem, without neighbouring trees
WOOD = "forwood-wood"  # + suffix of a table: masks of its stem points, from the role wood
WOOD_MODEL = "fsct-model"  # folder with the weights of FSCT

# --- axis ---
# CrownPath. Grid: slab height and cell size (m), cells per side, largest step between slabs (cells). Ring score: half
# width of the ring (m), number of points that fill a sector, weight of the score of all points, penalty for points
# inside the bark. Path: penalty per squared cell of a step, pull to the old axis below the crown base, softmax factor,
# smoothing. source: the source whose axes are corrected
AXIS = {"slab": 0.2, "cell": 0.02, "cells": 49, "reach": 3, "ring_tol": 0.015, "ring_n": 3, "all": 0.5, "inside": 0.5,
        "step": 0.15, "anchor": 0.05, "temp": 20.0, "smooth": 2.0, "source": "FI"}
# ClassAxis: number of the stem class in the NO files, step and height of the slices (m), smallest number of points per
# slice, smallest number of slices, smoothing
CLASS_AXIS = {"class": 4, "step": 0.25, "slice": 0.5, "min": 4, "slices": 8, "smooth": 100.0}
# RingLine: an SE tree gets the new axis if both lines are more than "apart" (m) from each other at this share of the
# heights below "top", a share of the tree height
RING_LINE = {"apart": 0.05, "share": 0.1, "top": 0.8}
# CentreTrunk: side length of the FI cut-outs and its tolerance (m), distance from the centre above which the axis is on
# the wrong trunk (m), radius of the points used for the second fit (m)
WINDOW = {"side": 6.0, "slack": 0.1, "off": 0.5, "reach": 1.0}
# SoloTree: smallest size of a trunk relative to the largest one; voxel size and longest link (m). The paths of the
# target tree start within "stem" (m) of its axis, up to the share "top" of its height, and at the highest point of the
# cloud ("tip": depth, largest distance from the axis; m)
OWN = {"share": 0.1, "voxel": 0.05, "link": 0.15, "stem": 0.1, "top": 0.85, "tip": (0.3, 0.5)}

# --- TaperStem ---
SOURCES_DENSE = ("FI", "SE")  # sources with stem masks and ring paths
# Slices: height and lowest position (m), smallest number of points, largest widening (m), points used for a fit, inlier
# band (m), largest share of points inside, number of sectors and how many need points, neighbours and limit of the
# outlier test, height range for the tilt (m)
SLICE = {"height": 0.1, "from": 0.3, "n_min": 30, "widen": 0.3, "n_fit": 2000, "band": (-0.01, 0.02),
         "inside_max": 0.2, "sectors": 16, "min_sectors": 9, "mad_k": 5, "mad_z": 3.0, "tilt_win": 0.5}
# Profile: step (m), prior standard deviations of b1 and of a diameter (cm). Measured profile: smallest number of
# slices, range of the taper exponent, largest relative difference from the taper, half width of the smoothing (m)
PROFILE = {"step": 0.1, "sd_b1": 0.2, "sd_d": 1.0, "min_rel": 5, "taper_p": (0.4, 1.4), "clamp": 0.15, "lowess": 1.2}
BANDS = (0.0, 2.0, 5.0, 10.0, 1e9)  # limits of the height bands used for weighting (m)
# taper curve of Norway spruce over bark, used as the start of every fit: a0 a1 a2 b1..b5
KOZAK = (0.8795844, 0.9457765, 0.1061692, 0.6624965, 0.3781478, -0.4418430, -0.5154988, 0.0197963)
BOOSTING = {"n_estimators": 400, "learning_rate": 0.03, "num_leaves": 15, "min_child_samples": 20, "subsample": 0.8,
            "subsample_freq": 1, "colsample_bytree": 0.8, "verbose": -1, "random_state": 0, "deterministic": True,
            "force_row_wise": True, "n_jobs": 2}
# How the profiles of a source are made. wood: slices in the crown only use stem points; crown: use the crown, the ring
# path and RadiusNet as features; whole: predict the size of the whole stem from tree height, crown and stem points;
# bag: number of regressions on bootstrap samples that are averaged; learns: the profiles that the regressions correct
RECIPES = {"FI": {"wood": True, "crown": True, "whole": False, "bag": 0, "learns": ("taper", "label", "slices")},
           "NO": {"wood": False, "crown": False, "whole": True, "bag": 0, "learns": ("label",)},
           "SE": {"wood": False, "crown": False, "whole": False, "bag": 10, "learns": ("taper",)}}
CROWN = {"step": 0.5, "bark": 0.05}  # crown features: height step and smallest distance from the bark (m)
# Ring path: slab height, step and number of radii, sectors, shifts of the centre (m), half width of the ring (radius
# steps), smallest and largest number of points per slab, distance from the axis and from whorls (m), penalty for steps,
# mean decrease of the radius per slab (m)
RINGS = {"slab": 0.2, "step": 0.0025, "radii": 124, "sectors": 12, "shift": 0.06, "half": 3, "n_min": 12,
         "n_max": 2500, "reach": 0.42, "whorl": 0.06, "lam": 0.3, "taper": 0.001}
# Displaced scans. Separation of the scans: points per block, upward jump that starts a new scan (share of the height),
# largest number of scans. Arcs: distance from the axis (m), share of the height, smallest and largest number of points,
# points and tries of RANSAC, half width of the ring (m). Joint fit: smallest arc (degrees), largest share of points
# inside, distance and window of the knots (m), stiffness of centres and radius, edge of an arc (degrees), half widths
# of the ring (cm)
SCANS = {"block": 100, "rise": 0.35, "most": 40, "reach": 0.16, "top": 0.93, "n_min": 25, "n_max": 3000, "n_fit": 400,
         "tries": 150, "band": 0.006, "span": 80, "inside": 0.15, "knot": 0.25, "window": 0.8, "smooth": (1.0, 3.0),
         "edge": 75, "bands": (2.5, 2.0, 1.5, 1.2, 1.0, 0.8, 0.8, 0.8)}
# share of the difference between joint diameter and profile that is added, its limit (cm), number of cells needed
JOINT = {"gain": 0.25, "clip": 4.0, "cells": 10}
# Width of the points of the stem class in NO trees: class number, largest height and slice height (m), smallest and
# largest number of points per slice
CLASS_WIDTH = {"class": 4, "top": 6.0, "slice": 0.5, "min": 4, "most": 200}
# verticality filter of the stem points: voxel size and radius of the neighbourhood (m), threshold
VERTICAL = {"voxel": 0.02, "radius": 0.1, "threshold": 0.7}
# settings of FSCT; "stem": number of the stem class; "near": distance from the bark for a check in the log (m)
FSCT = {"box": 6.0, "overlap": 0.5, "min_pts": 1000, "max_pts": 20000, "k": 16, "stem": 3, "near": 0.03}

# --- PathStem, TwinMean, StemCurve ---
HALVES, HALVES_SEED = 20, 28  # WidthAnchor: number of fits to random halves of the points, seed
PATH_SHARE = {"FI": 0.5, "NO": 0.92, "SE": 0.5}  # weight of PathStem in the mean of both profiles
STRAY = 1.0  # a stem label this far (m) from both neighbours is treated as an error
STIFFNESS = (10, 30, 100, 300, 1000, 3000)  # StemCurve: values of the stiffness that are tried
