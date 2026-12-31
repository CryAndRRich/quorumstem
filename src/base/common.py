"""Logging, the three data sources (FI, NO, SE) and the folder with the point clouds of the competition."""
import sys
import time

from config import INPUT

T0 = time.time()
SOURCES = ("FI", "NO", "SE")


def log(msg):
    print(f"{time.strftime('%H:%M:%S')} [{(time.time() - T0) / 60:6.1f} min] {msg}", flush=True)


def source(tree):
    return "FI" if tree.isdigit() else ("NO" if tree.startswith("plot") else "SE")


def find_data():
    for depth in range(5):
        hits = sorted(INPUT.glob("/".join(["*"] * depth + ["branch_references.csv"])))
        if hits:
            root = hits[0].parent
            assert (root / "stem_references.csv").exists() and len(list(root.glob("*.laz"))) == 253, \
                f"{root}: expected 2 csv and 253 laz files, flat"
            return root
    raise FileNotFoundError(f"no branch_references.csv under {INPUT}")


class Tee:
    """Copies everything that is printed to a log file."""

    def __init__(self, path):
        self.out, self.file = sys.stdout, open(path, "a")

    def __getattr__(self, name):
        return getattr(self.out, name)

    def write(self, text):
        self.out.write(text)
        self.file.write(text)

    def flush(self):
        self.out.flush()
        self.file.flush()
