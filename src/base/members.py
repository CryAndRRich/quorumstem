"""The 30 networks of QuorumStem and the jobs that train them. Fields of an entry:

trainer  grid: trained on crops of the unrolled stem (grid_job.py); side: on whole trees seen from the side
         (side_train.py); plane: on half planes around the stem (plane_train.py)
learns   labels: only from the labels; pairs: only from the labels, leaving out two folds at a time; stem: from the
         labelled diameters; mixed: labels, for NO averaged with PairTeacher, plus the additional clouds; moved: labels,
         for NO shifted by HeightAlign
key      name of the random seed (grid)
seed     number of the random seed (side, plane)
reads    steps at which a network without early stopping is evaluated
table    suffix of the table that a PlaneNet reads
photos   pretrained weights from which a SideNet starts (config.PHOTO_WEIGHTS)
room     GPU memory that a job needs (GB)"""
from config import CLASS_TAG, FOLDS, NET_TAG, PAIRS, TOY

LONG = {"trainer": "grid", "steps": 8000, "batch": 16}
METRE = {"trainer": "grid", "net": "shell", "learns": "mixed", "steps": 6000, "batch": 16, "by_metres": True, "room": 6,
         "reads": (*range(250, 1501, 250), *range(2000, 6001, 500))}
POINT = {"trainer": "grid", "net": "point_rows", "learns": "moved", "steps": 4000, "batch": 8, "by_metres": True,
         "room": 17, "reads": tuple(range(500, 4001, 500))}
SIDE = {"trainer": "side", "learns": "moved", "steps": 1100, "batch": 8, "neck": 64, "photo_rate": 2e-4,
        "new_rate": 6e-3, "decay": 0.02, "drop": 0.0, "bell": 1.0, "masked": False, "photos": "dinov3", "room": 9}
SIDE_MASK = {**SIDE, "steps": 727, "neck": 128, "photo_rate": 9.25968563947961e-05, "new_rate": 0.00999785395309992,
             "decay": 0.037112699726268676, "drop": 0.1, "bell": 1.0484973327818716, "masked": True, "room": 10}
PLANE = {"trainer": "plane", "learns": "moved", "steps": 2000, "batch": 24, "table": NET_TAG, "room": 6}

MEMBERS = {
    # LabelTeacher: creates the targets for the additional clouds
    "label_shell": {**LONG, "net": "shell", "learns": "labels", "key": "m3v", "room": 6},
    "label_ring": {**LONG, "net": "ring", "learns": "labels", "key": "m1", "room": 4},
    # PairTeacher: second opinion on the labelled NO trees
    "pair_shell": {**LONG, "net": "shell", "learns": "pairs", "key": "m3v", "room": 6},
    "pair_ring": {**LONG, "net": "ring", "learns": "pairs", "key": "m1", "room": 4},
    "radius": {**LONG, "net": "ring", "learns": "stem", "key": "m1r", "room": 4},
    # the 25 networks that vote
    "near_ring": {**LONG, "net": "ring", "learns": "mixed", "key": "m1", "room": 4},
    "near_bark": {**LONG, "net": "bark", "learns": "mixed", "key": "m2v", "room": 5},
    "near_shell": {**LONG, "net": "shell", "learns": "mixed", "key": "m3v", "room": 6},
    "near_rhythm": {**LONG, "net": "rhythm", "learns": "mixed", "key": "v3v", "room": 6},
    "near_bark_points": {**LONG, "net": "bark_points", "learns": "mixed", "key": "b2", "room": 10},
    "near_shell_points": {**LONG, "net": "shell_points", "learns": "mixed", "key": "b3", "room": 13},
    "metre_1": {**METRE, "key": "m3v_e"},
    "metre_2": {**METRE, "key": "m3v_f", "ends": True},  # more crops from the top and the base of tall trees
    "metre_3": {**METRE, "key": "m3v_g", "free_shift": True},  # estimates the shift of the NO labels during training
    "point_row_1": {**POINT, "key": "points_a"},
    "point_row_2": {**POINT, "key": "points_b"},
    **{f"side_{seed}": {**SIDE, "seed": seed} for seed in range(1, 5)},
    **{f"side_mask_{k}": {**SIDE_MASK, "seed": 7 + k} for k in range(1, 5)},
    **{f"side_mask_{k}": {**SIDE_MASK, "seed": 7 + k, "photos": "imagenet"} for k in (5, 6)},
    **{f"plane_{seed}": {**PLANE, "seed": seed} for seed in (1, 2)},
    **{f"plane_{seed}": {**PLANE, "seed": seed, "table": CLASS_TAG} for seed in (3, 4)}}

LABEL_TEACHER, PAIR_TEACHER = ("label_ring", "label_shell"), ("pair_ring", "pair_shell")
# the six kinds of networks; the logits of the networks of one kind are averaged before the vote
KINDS = {"near": ("near_ring", "near_bark", "near_shell", "near_rhythm", "near_bark_points", "near_shell_points"),
         "metre": ("metre_1", "metre_2", "metre_3"), "point_row": ("point_row_1", "point_row_2"),
         "side": tuple(f"side_{k}" for k in range(1, 5)), "side_mask": tuple(f"side_mask_{k}" for k in range(1, 7)),
         "plane": tuple(f"plane_{k}" for k in range(1, 5))}
# group names for the command line, longest jobs first
GROUPS = {"teachers": ("pair_shell", "label_shell", "pair_ring", "label_ring"),
          "voters": ("near_bark_points", "near_shell_points", "point_row_1", "point_row_2", *KINDS["metre"],
                     "near_rhythm", "near_shell", "near_bark", *KINDS["plane"], *KINDS["side"], *KINDS["side_mask"],
                     "near_ring")}


def folds_of(member):
    """Return the folds that are left out in turn when a network is trained (pairs of folds for PairTeacher). -1 stands
    for the network trained on all labelled trees. A quick test run trains all teacher networks, because the targets
    depend on them, but only two versions of the others."""
    learns = MEMBERS[member]["learns"]
    if learns == "pairs":
        return tuple(range(len(PAIRS)))
    return (0, -1) if TOY and learns != "labels" else (*FOLDS, -1)


def jobs_of(members):
    """Return the list of jobs, one per fold. Grid networks need a separate prediction job, because their best step is
    only known after all folds have been trained. The other networks predict at the end of their training."""
    kinds = {"grid": ("train", "read"), "side": ("train",), "plane": ("train",)}
    return [{"member": member, "kind": kind, "fold": fold} for member in members
            for kind in kinds[MEMBERS[member]["trainer"]] for fold in folds_of(member)]
