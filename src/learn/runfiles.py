"""Reads and writes the files in the folder of a network: jobs/<tag>.json (record of a finished job), rows/<fold>
(predictions for every row of the trees that were not used for training), copies/<fold> (the same for NO trees that were
thinned like the test trees) and weights/<fold>.pt."""
import json

import numpy as np

NO_ROOM = 4  # exit code of a job that ran out of GPU memory


def save_rows(path, arrays):
    """Save predictions {tree: (views, rows)} as path.npy in half precision, with the rows of all trees joined, and
    path.json with {tree: [first row, number of rows]}."""
    path.parent.mkdir(exist_ok=True)
    places, first = {}, 0
    for tree in sorted(arrays):
        places[tree] = [first, arrays[tree].shape[1]]
        first += arrays[tree].shape[1]
    np.save(f"{path}.npy", np.concatenate([arrays[tree] for tree in places], 1).astype(np.float16))
    path.with_name(f"{path.name}.json").write_text(json.dumps(places))


def load_rows(path):
    rows = np.load(f"{path}.npy")
    return {tree: rows[:, first:first + count].astype(np.float32)
            for tree, (first, count) in json.loads(path.with_name(f"{path.name}.json").read_text()).items()}


def write_record(path, record):
    """Write the record of a job in a single operation, because the queue checks for this file."""
    path.parent.mkdir(exist_ok=True)
    path.with_suffix(".part").write_text(json.dumps(record))
    path.with_suffix(".part").replace(path)
