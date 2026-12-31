"""The model of PathStem for NO. Since hardly any slice shows the stem, a profile is the size of the tree times a shape,
both predicted from features of the whole tree, with a small correction from the points near the stem."""
import numpy as np

from ground_model import boosted, judged

RELATIVE = np.array([0, 0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0])  # relative heights
SHAPE_FACTS = 2, 4  # features used for the shape: two models, whose diameters are averaged
SIZE = slice(3, 9)  # range of relative heights whose mean diameter is the size
DIAMETERS = ("axis", "circle_5", "circle_12", "circle_30", "sectors_12", "sectors_30", "quarter_30")
QUALITY = ("covered_30", "points_30", "spread_30", "inside_30", "off_30")
BOOSTING = {"n_estimators": 150, "learning_rate": 0.03, "num_leaves": 5, "min_child_samples": 40,
            "colsample_bytree": 0.5, "reg_lambda": 5.0}


def tree_facts(points, axis):
    """Return the logarithms of four features: the diameter at 1.3 m that fits the whole stem best, the tree height, the
    crown radius between 50 and 90 % of the height, and the number of points."""
    height, tall, nodes = points[:, 2], axis["height"], axis["heights"]
    away = np.hypot(*(points[:, side] - np.interp(height, nodes, axis["line"][:, side]) for side in (0, 1)))
    relative, crown = height / tall, []
    for low in (0.5, 0.6, 0.7, 0.8):
        inside = (relative > low) & (relative < low + 0.1)
        crown.append(np.quantile(away[inside], 0.9) if inside.sum() > 5 else 0.3)
    return np.array([np.log(2 * axis["breast"]), np.log(tall), np.log(np.mean(crown)), np.log(len(points))])


class Ridge:
    def __init__(self, facts, wanted, strength):
        self.mean, self.spread, self.level = facts.mean(0), facts.std(0) + 1e-9, wanted.mean(0)
        scaled = (facts - self.mean) / self.spread
        self.slopes = np.linalg.solve(scaled.T @ scaled + strength * np.eye(scaled.shape[1]),
                                      scaled.T @ (wanted - self.level))

    def __call__(self, facts):
        return (facts - self.mean) / self.spread @ self.slopes + self.level


class SizeAndShape:
    """Predicts size and shape. trees: [(facts, height, labelled stem)]; count: the shape uses the first `count`
    features."""

    def __init__(self, trees, count):
        self.count, facts, profiles = count, np.array([tree[0] for tree in trees]), []
        for _, tall, (heights, diameters) in trees:
            at = RELATIVE * tall
            profile, above = np.interp(at, heights, diameters), at > heights[-1]
            profile[above] = diameters[-1] * (tall - at[above]) / max(tall - heights[-1], 0.1)
            profiles.append(profile)
        profiles = np.array(profiles)
        size = profiles[:, SIZE].mean(1)
        self.size = Ridge(facts, np.log(size), 2.0)
        self.shape = Ridge(facts[:, :count], profiles / size[:, None], 1.0)

    def __call__(self, facts, tall, at):
        return np.interp(at / tall, RELATIVE, self.shape(facts[:self.count]) * np.exp(self.size(facts)))


def features_of(tree, first):
    """Return the measurements near the stem relative to the first profile."""
    measured = tree["measures"]
    return np.column_stack([*(np.clip(measured[name] - first, -0.15, 0.15) for name in DIAMETERS),
                            *(measured[name] for name in QUALITY), tree["at"] / tree["height"], first, tree["at"]])


class CorrectedShape:
    """Size and shape with the correction from the points near the stem. It is trained on first profiles that were
    predicted without the tree itself."""

    def __init__(self, trees, stems, count):
        known = {name: (tree["facts"], tree["height"], stems[name]) for name, tree in trees.items()}
        self.first, features, wanted = SizeAndShape(list(known.values()), count), [], []
        for name, tree in trees.items():
            others = SizeAndShape([one for other, one in known.items() if other != name], count)
            first, read = others(tree["facts"], tree["height"], tree["at"]), judged(tree["at"], stems[name])
            features.append(features_of(tree, first)[read])
            wanted.append(np.interp(tree["at"][read], *stems[name]) - first[read])
        self.regressions = boosted(np.concatenate(features), np.concatenate(wanted), 5, **BOOSTING)

    def diameters(self, tree):
        first = self.first(tree["facts"], tree["height"], tree["at"])
        features = features_of(tree, first)
        return first + np.mean([one.predict(features) for one in self.regressions], 0)


class AirborneModel:
    """The complete model, trained on labelled trees."""

    def __init__(self, trees, stems):
        self.models = [CorrectedShape(trees, stems, count) for count in SHAPE_FACTS]

    def diameters(self, tree):
        return np.mean([model.diameters(tree) for model in self.models], 0)
