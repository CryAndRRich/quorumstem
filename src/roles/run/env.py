"""Setup shared by all roles: input folder, check of the package versions, and log."""
import importlib.metadata
import shutil
import sys
from pathlib import Path

import common
from common import Tee, log
from config import OUT, ROOT, WORK

SRC = Path(__file__).resolve().parents[2]
LOCK, PYTHON = SRC.parent / "requirements.txt", (3, 13)

common.INPUT = ROOT / "input"


def check_packages():
    """Check that Python and all packages have the versions given in requirements.txt. Nothing is installed."""
    wrong = []
    for name, version in (line.strip().split("==") for line in LOCK.read_text().splitlines()
                          if "==" in line and not line.startswith("#")):
        try:
            found = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            found = "missing"
        if found != version:
            wrong.append(f"{name} {found} (needed {version})")
    assert not wrong and sys.version_info[:2] == PYTHON, f"python {sys.version.split()[0]}, {LOCK.name}: {wrong}"


def setup(role, room=2):
    """Start the log of a role, check the packages, and check that `room` GB of disk space are free."""
    for folder in (WORK, OUT):
        folder.mkdir(parents=True, exist_ok=True)
    sys.stdout = Tee(OUT / f"{role}.log")
    check_packages()
    free = shutil.disk_usage(WORK).free / 2 ** 30
    assert free > room, f"{free:.0f} GB free on the disk of {WORK}, {room} needed"
    log(f"{role}: python {sys.version.split()[0]}, packages as in {LOCK.name}, {free:.0f} GB free, code {SRC}")
