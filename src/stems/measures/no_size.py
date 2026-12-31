"""Estimates the size of NO trees. In these airborne scans, almost no slice shows a circle of the stem. The diameter at
1.3 m is therefore predicted from the tree height, the crown width and the width of the points that the data provider
classified as stem."""
import laspy
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.spatial.distance import pdist

from stem_config import CLASS_WIDTH
from stem_metric import band_of, eval_heights
from taper_parts import kozak


def class_width(slices):
    """Return the median distance (m) between two points of the same slice, with equal weight for every slice, or NaN
    without slices."""
    if not slices:
        return np.nan
    rng, most = np.random.default_rng(0), CLASS_WIDTH["most"]
    apart = [pdist(q if len(q) <= most else q[rng.choice(len(q), most, replace=False)]) for q in slices]
    value, weight = np.concatenate(apart), np.concatenate([np.full(len(d), 1 / len(d)) for d in apart])
    order = np.argsort(value)
    total = np.cumsum(weight[order])
    return float(value[order][np.searchsorted(total, 0.5 * total[-1])])


def widths(path, top):
    """Return the crown width (m; from the 2 to 98 % range in x and y above 0.3 of the tree height) and the width of the
    stem class on the lower stem (m; NaN if it cannot be measured)."""
    las = laspy.read(path, laz_backend=laspy.LazBackend.Lazrs)
    xyz = np.column_stack([np.asarray(las.x), np.asarray(las.y), np.asarray(las.z)])
    crown = xyz[xyz[:, 2] > 0.3 * top, :2]
    stem = xyz[np.asarray(las.classification) == CLASS_WIDTH["class"]]
    slices = [stem[(stem[:, 2] >= low) & (stem[:, 2] < low + CLASS_WIDTH["slice"]), :2]
              for low in np.arange(0.0, CLASS_WIDTH["top"], CLASS_WIDTH["slice"])]
    return (float(np.mean(np.percentile(crown, 98, 0) - np.percentile(crown, 2, 0))),
            class_width([q for q in slices if len(q) >= CLASS_WIDTH["min"]]))


def whole_size(stem, top, shape, dbh, weights):
    """Return the diameter at 1.3 m (cm) whose taper curve fits a labelled stem best over all heights of the metric.
    weights: weights of the height bands. The search covers +-0.5 in the logarithm of dbh."""
    heights = eval_heights(*stem[[0, -1], 0])
    diameters, weight = np.interp(heights, stem[:, 0], stem[:, 1]) * 100, weights[band_of(heights)]

    def loss(size):
        fit = np.minimum.accumulate(kozak(heights, np.exp(size), top, shape))
        return (weight * (fit - diameters) ** 2).sum()

    return float(np.exp(minimize_scalar(loss, bounds=(np.log(dbh) - 0.5, np.log(dbh) + 0.5), method="bounded").x))


def predict_sizes(train, sizes, rest, top, width):
    """Predict the size of the trees `rest` with a linear regression on the logarithms of height, crown width and width
    of the stem class, fitted on the trees `train`. width: tree -> (crown, stem class or NaN). Trees without a stem
    class width use a model without it."""
    known = {name for name, (_, stem_class) in width.items() if np.isfinite(stem_class)}

    def columns(names, count):
        return np.column_stack([np.ones(len(names)), np.log([top[name] for name in names]),
                                *(np.log([width[name][k] for name in names]) for k in range(count))])

    fits = {count: np.linalg.lstsq(columns(names, count), np.log([sizes[name] for name in names]), rcond=None)[0]
            for count, names in ((1, train), (2, [name for name in train if name in known])) if names}
    return {name: float(np.exp(columns([name], 1 + (name in known)) @ fits[1 + (name in known)])[0]) for name in rest}
