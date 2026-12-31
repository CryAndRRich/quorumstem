"""Log messages about a new StemTable: errors of the stem frame against the labels, and trees with a second trunk."""
import numpy as np

from cloud import axis_at
from common import SOURCES, log

SECOND_TRUNK = 0.3  # a second trunk is reported if it has this share of the points of the first


def frame_errors(tree, frame, stem):
    """Return the errors (cm) of the coarse axis, of the stem centre and of the diameter at the labelled stem rows."""
    height, diameter, at = stem[:, 0], stem[:, 1], stem[:, 2:4]
    along = {name: np.interp(height, frame["z"], frame[name]) for name in ("x", "y", "r")}
    coarse = np.hypot(*(axis_at(np.array(tree["coef"]), height) - at).T)
    centre = np.hypot(along["x"] - at[:, 0], along["y"] - at[:, 1])
    return 100 * coarse, 100 * centre, 100 * (2 * along["r"] - diameter)


def report_source(trees, frames, stems, rows):
    """Log the errors for the trees of one source. rows: the row arrays of its labelled trees."""
    labelled = [tree for tree in trees if tree["labelled"]]
    coarse, centre, diameter = (np.concatenate(errors) for errors in zip(*(
        frame_errors(tree, frames[tree["tree"]], stems[tree["tree"]]) for tree in labelled)))
    points = [tree["npts"] / 1e3 for tree in trees]
    clicked = np.mean([(row["azlab"] >= 0).sum() / max(row["wcount"].sum(), 1) for row in rows])
    log(f"{trees[0]['src']}: {len(labelled)} labelled + {len(trees) - len(labelled)} test trees; points a metre "
        f"{np.median([tree['density'] for tree in trees]):.0f}; height "
        f"{np.median([tree['top'] for tree in trees]):.1f} m; later returns "
        f"{np.mean([tree['late'] for tree in trees]):.1%}; error of the centre: coarse axis {np.median(coarse):.1f}, "
        f"frame {np.median(centre):.1f} cm (median); of the diameter: RMSE {np.sqrt(np.mean(diameter ** 2)):.2f}, bias "
        f"{diameter.mean():+.2f} cm; points of a tree {np.median(points):.0f} k ({min(points):.0f} to "
        f"{max(points):.0f}); whorls with an azimuth {clicked:.0%}")


def report_table(trees, frames, stems, rows):
    """Log the errors for all sources. rows: the row arrays of all trees, in the same order as `trees`."""
    for source in SOURCES:
        report_source([tree for tree in trees if tree["src"] == source], frames, stems,
                      [row for tree, row in zip(trees, rows) if tree["src"] == source and tree["labelled"]])
    for tree in trees:
        found = tree["trunks"]
        if len(found) > 1 and found[1][2] >= SECOND_TRUNK * found[0][2]:
            log(f"{tree['tree']} has more than one trunk at breast height: " + "; ".join(
                f"{points} points {away:.2f} m from the frame" for _, _, points, away in found))
