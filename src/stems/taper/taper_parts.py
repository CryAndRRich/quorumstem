"""Building blocks of TaperStem: the taper curve, its calibration to the slices of a tree, the measured profile,
isotonic regression and the boosted regressions."""
import lightgbm
import numpy as np
from scipy.optimize import least_squares

from stem_config import BOOSTING, KOZAK, PROFILE, SLICE


def kozak(height, dbh, top, shape):
    """Taper curve: diameter over bark (cm) at the given heights (m) for a tree with height `top` (m) and diameter `dbh`
    (cm) at 1.3 m. shape: a0 a1 a2 b1..b5."""
    a0, a1, a2, b1, b2, b3, b4, b5 = shape
    q = np.clip(np.asarray(height, float) / top, 0, 0.9999)
    y = (1 - np.sqrt(q)) / (1 - np.sqrt(1.3 / top))
    power = b1 * y ** 0.1 + b2 * q ** 4 + b3 * np.arcsin(1 - np.sqrt(q)) + b4 / np.exp(dbh / top) + b5 * dbh * y
    return a0 * dbh ** a1 * top ** a2 * y ** power


def fit_shape(rows):
    """Fit the shape of the taper curve to labelled rows [(height, diameter, dbh, top)], starting from KOZAK."""
    rows = np.array(rows, float)
    height, diameter, dbh, top = rows[(rows[:, 0] < rows[:, 3]) & (rows[:, 3] > 2.0)].T
    return least_squares(lambda shape: kozak(height, dbh, top, shape) - diameter, KOZAK, loss="soft_l1", f_scale=1.0,
                         max_nfev=2000).x


def calibrate(slices, top, dbh, spread, shape):
    """Fit dbh and the shape parameter b1 of one tree to its reliable slices. The fit is pulled towards the expected dbh
    (standard deviation `spread` of its logarithm) and the common b1."""
    use = (slices["w"] > 0) & (slices["z"] < top)
    height, diameter, weight = slices["z"][use], slices["r"][use] * 200, np.sqrt(slices["w"][use])

    def bent(change):
        out = shape.copy()
        out[3] += change
        return out

    def residuals(v):
        fit = weight * (kozak(height, np.exp(v[0]), top, bent(v[1])) - diameter) / PROFILE["sd_d"]
        return np.concatenate([fit, [(v[0] - np.log(dbh)) / spread, v[1] / PROFILE["sd_b1"]]])

    size, change = least_squares(residuals, [np.log(dbh), 0.0], max_nfev=200).x
    return float(np.exp(size)), bent(change)


def lowess(at, height, value, weight):
    """Local linear regression of value(height), evaluated at the heights `at`, with tricube weights."""
    out = np.full(len(at), np.nan)
    for i, middle in enumerate(at):
        near = weight * np.clip(1 - (np.abs(height - middle) / PROFILE["lowess"]) ** 3, 0, None) ** 3
        if (near > 0).sum() < 3:
            continue
        rows = np.stack([np.ones_like(height), height - middle], 1) * np.sqrt(near)[:, None]
        out[i] = np.linalg.lstsq(rows, value * np.sqrt(near), rcond=None)[0][0]
    return out


def measured(slices, top, at, taper):
    """Return a profile (cm) at the heights `at` from the slices alone: smoothed diameters that stay close to a simple
    taper, up to the height where the slices are reliable, and the taper above. With too few slices, `taper` is
    returned."""
    good = (slices["w"] > 0) & (slices["z"] < top)
    if good.sum() < PROFILE["min_rel"]:
        return np.asarray(taper, float)
    height, diameter, weight = slices["z"][good], slices["r"][good] * 200, slices["w"][good]
    metre = max(int(1.0 / SLICE["height"]), 1)
    share = np.convolve((slices["w"] > 0).astype(float), np.ones(metre) / metre)[:len(slices["z"])]
    crown = float(slices["z"][np.nonzero(share >= 0.5)[0][-1]]) if (share >= 0.5).any() else float(height.max())
    use = (height >= 1.3) & (height <= crown) & (height < top - 0.5)
    if use.sum() >= PROFILE["min_rel"]:
        x, y = np.log(top - height[use]), np.log(diameter[use])
        power = np.clip(np.polyfit(x, y, 1, w=np.sqrt(weight[use]))[0], *PROFILE["taper_p"])
        own = np.exp(np.average(y - power * x, weights=weight[use])) * np.clip(top - at, 0, None) ** power
    else:
        own = np.asarray(taper, float)
    smooth = lowess(at, height, diameter, weight)
    inside = np.isfinite(smooth) & (at >= height.min() - SLICE["height"]) & (at <= crown)
    held = np.clip(np.nan_to_num(smooth), (1 - PROFILE["clamp"]) * own, (1 + PROFILE["clamp"]) * own)
    out = np.where(inside & (at >= 1.3), held, own)
    return np.where(inside & (at < 1.3), smooth, out)


def falling(values):
    """Isotonic regression: the least-squares fit of a sequence that never increases."""
    mean, count = [], []
    for value in values:
        mean.append(-float(value))
        count.append(1)
        while len(mean) > 1 and mean[-2] > mean[-1]:
            total = count[-2] + count[-1]
            mean[-2:] = [(mean[-2] * count[-2] + mean[-1] * count[-1]) / total]
            count[-2:] = [total]
    return -np.repeat(mean, count)


class Boosting:
    """A boosted regression, or the mean of `bag` regressions that are each trained on a bootstrap sample of the
    trees."""

    def __init__(self, bag=0):
        self.bag = bag

    def fit(self, x, y):
        if not self.bag:
            self.models = [lightgbm.LGBMRegressor(**BOOSTING).fit(x, y)]
            return self
        rng, self.models = np.random.default_rng(0), []
        trees, tree = np.unique(x["H"].to_numpy(), return_inverse=True)
        for k in range(self.bag):
            weight = np.bincount(rng.integers(0, len(trees), len(trees)), minlength=len(trees))[tree]
            seeds = {"random_state": k, "bagging_seed": k, "feature_fraction_seed": k}
            self.models.append(lightgbm.LGBMRegressor(**{**BOOSTING, **seeds}).fit(
                x[weight > 0], np.asarray(y)[weight > 0], sample_weight=weight[weight > 0]))
        return self

    def predict(self, x):
        return np.mean([model.predict(x) for model in self.models], 0)
