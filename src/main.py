"""QuorumStem: finds the whorl heights and stem diameters of conifers in laser scans. This file starts every step:
python src/main.py <role> [arguments]. The script server.sh sets the environment and calls it.

base/      constants, list of the 30 networks, table of a run
tables/    StemFrame and StemTable: every tree unrolled around its stem
extdata/   download and table of the additional training clouds
axis/      choice of the right trunk and correction of its axis: window/ (CentreTrunk, SoloTree), crown_path/
           (CrownPath), ClassAxis
nets/      inputs and networks: grid/ (NearNet, MetreNet, teachers, RadiusNet), point_row/ (PointRow), views/ (SideNet,
           PlaneNet)
targets/   training targets from LabelTeacher and PairTeacher, HeightAlign
learn/     training and prediction, one process per job: grid/ (grid networks, PointRow), views/ (SideNet, PlaneNet)
whorls/    from predictions to whorl heights: LogVote, WindowPick, PlotLevel
stems/     stem diameters: measures/ (measurements of a tree), taper/ (TaperStem), NeighbourPull, FSCT, metric
pathstem/  PathStem, the second measurement of the stem: axes/, circles/, models/
roles/     the steps of a run: table, wood, train, teach, predict, stem, submit; run/ (shared code)

All module names are unique, because every folder is added to the import path. The text of tables/ and extdata/ is part
of the key of the tables, and that of the training code is stored with every network."""
import sys
from importlib import import_module
from pathlib import Path

sys.path[1:1] = [str(folder) for folder in sorted(Path(__file__).resolve().parent.rglob("[a-z]*")) if folder.is_dir()]
import env  # noqa: E402, F401  (sets the input folder for all modules)

# role -> module and function
ROLES = {"table": ("table_role", "table_main"), "wood": ("wood_role", "wood_main"),
         "train": ("train_role", "train_main"), "teach": ("teach_role", "teach_main"), "job": ("job", "job_main"),
         "predict": ("predict_role", "predict_main"), "reading": ("predict_role", "reading_main"),
         "stem": ("stem_role", "stem_main"), "submit": ("submit_role", "submit_main")}

if __name__ == "__main__":
    module, name = ROLES[sys.argv[1]]
    getattr(import_module(module), name)(*sys.argv[2:])
