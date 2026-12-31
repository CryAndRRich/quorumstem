"""Constants shared by the tables, the networks and the vote. Constants read by tables/ and extdata/ are part of the key
of a table, so changing one of them requires new tables. Constants for the stem axis and the stem profiles are in
stem_config.py."""
import os
from pathlib import Path

ROOT, RUN = Path(os.environ.get("FORWOOD_ROOT", ".")), os.environ.get("FORWOOD_RUN", "run")
GPUS = os.environ.get("FORWOOD_GPUS", "")  # "7:78,3:45": GPU number and the GB that may be used on it
TOY = bool(os.environ.get("FORWOOD_TOY"))  # quick test run of the whole code; its results are not used
WORK, OUT = ROOT / "work" / RUN, ROOT / "out" / RUN
CACHE = WORK / "table"  # hard links to the table that this run uses
INPUT = Path("input")  # part of the table key; env.py sets common.INPUT to ROOT / "input"

# --- tables (these values are part of the table key) ---
BIN = 0.01  # height of a row (m)
AZ = 32  # sectors around the stem
AXIS_SLICE, AXIS_R = 0.5, 0.35
AXIS_DENSE = 15000.0
FRAME = {  # stem frame: slabs, circle search, tracking, smoothing, crown taper, ring mode
    "slab": 0.05, "n_min": 30, "max_half": 0.25, "reach": 0.6, "n_fit": 2000, "iters": 200, "sparse_n": 300,
    "rmin": 0.01, "rmax": 0.6, "shift": 0.35, "tol_rel": (0.08, 0.15), "tol_abs": ((0.005, 0.02), (0.015, 0.04)),
    "min_inl": 8, "min_frac": 0.15, "min_sec": 3, "r_default": 0.1,
    "start": (1.0, 3.0), "hint_band": (1.0, 4.0), "hint_cell": 0.2, "hint_every": 5,
    "grow_up": 1.05, "grow_down": 1.5, "shrink": 0.6, "reach_pad": 0.12, "max_miss": 60, "pass_b_extra": 10,
    "lam_axis": 5e3, "lam_r": 5e3, "w_coarse": 1e-3, "w_coarse_sparse": 1.0, "max_dev": 0.3, "ref_min": 10,
    "rel_sec": 9, "rel_boost": 4.0, "rel_dev": 0.1, "taper_min": 10, "taper_p": (0.4, 1.4), "mono_from": 1.3,
    "mono_allow": 0.002,
    "mode_bin": 0.002, "mode_bw": 0.003, "mode_bw_rel": 0.03, "mode_tol": 0.005, "mode_rel": 0.05}
BARK_EDGES = (-0.06, -0.03, -0.015, -0.005, 0.005, 0.015, 0.03, 0.05, 0.08, 0.12, 0.18, 0.27, 0.4, 0.6, 0.9, 1.3)
NR = len(BARK_EDGES) - 1  # edges of the distance bands around the bark
RELIEF = {"band": 0.06, "half": 15, "clip_mm": 100}
ORIGIN = {"surface": 0.03, "out": (0.03, 0.3), "reach": 0.01}
RHO_MAX, DEDUP, INT_Q = 2.8, 0.005, (0.01, 0.99)
AZ_OFF = (0.6, 3.0)
TOL = 0.05  # a predicted whorl is correct within this distance (m)
HEAT_SIGMA = {"FI": 0.03, "NO": 0.06, "SE": 0.03}  # width of the Gaussian around each label (m)
N_FOLDS = 5
STRAY_XY = 1.0
EXT = {  # additional clouds: selection, limits, cleaning, removal of FOR-wood trees
    "seed": 0, "sys_plots": ("BR01", "BR02", "BR03", "BR04", "BR05", "BR06", "BR07", "BR08", "KA09", "KA10", "KA11",
                             "SP02"),
    "sys_species": ("PicAbi", "PinSyl"), "sys_platforms": ("TLS-on", "ULS-on", "ULS-off"), "sys_off": 200,
    "height": (8.0, 36.0), "f_uls": 300, "f_tls": 300, "restarts": 5, "max_pts": 1_500_000, "below": 0.5,
    "min_pts": 3000, "print_n": 30000, "dup_h": 0.3, "dup_d": 0.05}

# --- folders in input/ ---
TABLE, EXT_TABLE = "forwood-table", "forwood-ext"
# Suffixes of the table names. "-tree": the central trunk is used in clouds with several trees; "-own": the other trees
# are also removed; "-axis": the axis is corrected in the crown. All networks read NET_TAG, except two PlaneNets that
# read CLASS_TAG, in which the axis of the NO trees follows the points of the stem class.
NET_TAG, EXT_TAG = "-tree-axis", "-axis"
CLASS_TAG = NET_TAG + "-class"
HANDOFF = "forwood-quorumstem-"  # + name of the network: folder with its results
TARGETS = HANDOFF + "targets"  # folder with the training targets made by the role teach
# pretrained weights from which a SideNet starts: trained without labels (DINOv3), or on the classes of ImageNet
PHOTO_WEIGHTS = {"dinov3": "dinov3-weights/convnext_tiny.dinov3_lvd1689m.safetensors",
                 "imagenet": "convnext-weights/convnext_tiny.fb_in22k.safetensors"}
# labelled trees that are not used at all, and why
EXCLUDE = {"219": "its frame follows a neighbouring trunk 1.65 m from the labelled stem"}

# --- folds and targets ---
FOLDS = range(N_FOLDS)
PAIRS = tuple((a, b) for a in FOLDS for b in FOLDS if a < b)  # pairs of folds that PairTeacher leaves out
LABEL_SHARE = {"FI": 1.0, "NO": 0.5, "SE": 1.0}  # share of the label in the target; rest: PairTeacher
ALIGN = {"reach": 20, "prior": 6.0}  # HeightAlign: largest shift of the labels and standard deviation of its prior (cm)
FREE_SHIFT = {"reach": 20, "prior": 5.9, "from": 350, "every": 250}  # the same for the shift estimated during training
MOVED, LEFT_OUT = {"301": -0.71}, ("204",)  # FI labels that do not fit: shift (m); not used
# Targets for the additional clouds. below: share of the tree height that is used; peak: chance of a certain whorl; gap:
# allowed distance between whorls relative to the median; stretch: second view for networks without sectors; airborne:
# weight of airborne scans of trees that were not also scanned from the ground
OUTSIDE = {"below": 0.8, "peak": 0.5, "gap": (0.5, 2.0), "stretch": 1.1, "airborne": 0.3}
OUTSIDE_SHARE = 0.5  # number of crops from additional clouds per labelled crop

# --- training of the grid networks ---
CROP = 1024  # rows in a training crop
LR, DECAY, WARMUP, BETAS = 2e-3, 1e-2, 300, (0.9, 0.999)
CLIP = 1.0  # largest gradient norm
SAM_RHO = 0.05  # step length of sharpness-aware minimisation
MIN_STEPS = 500  # no earlier step can be chosen as the best one
EVAL_EVERY, EVAL_EARLY = 250, (125, 2000)  # steps between evaluations; more frequent ones at the start
EARLY_STOP = (3000, 2.0)  # earliest stop: this step, and this multiple of the best step
SMOOTH = 3  # length of the moving average that is used to choose the best step
NORM_CROPS = (512, 16)  # crops and batch size for recomputing the batch norm statistics
DEAD = (1000, 0.55)  # the run stops if the AUC of a source is below this value at this step
STRETCH = (0.8, 0.15)  # share of crops that are stretched, and the largest stretch
HIDE = {"share": 0.5, "most": 3, "rows": (10, 50)}  # hidden height ranges in a crop
THIN = (0.3, 0.02)  # share of crops that are thinned, and the smallest share of points kept
THIN_NO = (0.3, 0.1, 0.5)  # NO: share of crops thinned a second time, range of the share kept
AIRBORNE = {"share": 0.3, "density": (400.0, 2000.0), "deciles": 10}  # FI, SE: thinned like airborne scans (points/m)
NO_LIGHT = 0.2  # share of crops without intensity and returns
CLIP_QUANTILES = (0.1, 0.9)  # quantiles between which the log density is not compressed
DROP_PATH = (0.1, 300)  # stochastic depth: rate, and the step at which it starts
SPLICE = {"share": 0.5, "cut": 0.7, "most": 3, "longest": 1.5}  # internodes that are removed or repeated
HEIGHT_WIDTH, HEIGHT_CLIP = 2.0, (0.2, 5.0)  # weighting of the training trees by tree height
REF_DENSITY = 1e4  # points/m
AZIMUTH_WEIGHT, RHYTHM_WEIGHT = 0.2, 0.1  # weights of the two additional losses of the rhythm network
RHYTHM_BIN, RHYTHM_GAPS = 2, (3, 100)  # row height (cm); shortest and longest internode (rows)
VIEWS = {"rolls": 4, "stretch": (0.9, 1.0, 1.1)}  # views of a tree that are averaged, each also mirrored

# --- quick test run ---
TOY_STEPS, REPEAT_STEPS, TOY_NORM_CROPS = 30, 12, (32, 16)
TOY_VIEWS, TOY_OUTSIDE = {"rolls": 2, "stretch": (0.9, 1.0)}, 2

ROW = {"plain": 0, "mean": 1}  # predictions stored per tree: one view, mean of all views
LOG_EVERY = 600  # seconds between two progress messages


def used(labels):
    """Return the labels (a dict by tree) without the trees in EXCLUDE."""
    return {tree: value for tree, value in labels.items() if tree not in EXCLUDE}


def fold_name(fold):
    return "full" if fold < 0 else f"f{fold}"


def tag(job):
    return f"{job['member']}_{job['kind']}_{fold_name(job['fold'])}"
