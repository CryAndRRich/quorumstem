#!/bin/bash
# Runs QuorumStem from the raw point clouds to submission.zip.
#   bash reproduce.sh          trains all networks
#   bash reproduce.sh predict  uses the published weights in input/, without training and without the additional clouds
# Three variables must be set:
#   FORWOOD_ROOT=<folder that contains input/> FORWOOD_PY=<python> FORWOOD_GPUS=0:70,1:70 bash reproduce.sh
# FORWOOD_GPUS lists the GPUs and the memory (GB) that may be used on each. input/ must contain the files listed in
# checksums.txt. Every step is run by server.sh and writes its log to $FORWOOD_ROOT/out/quorumstem/<step>/console.log.
# The script stops at the first step that fails. When it is started again, it continues from there.
set -eu
mode=${1:-train}
case $mode in train|predict) ;; *) echo "train or predict, not $mode" >&2; exit 2 ;; esac
cd "$(dirname "$0")"
: "${FORWOOD_ROOT:?set it to the folder that contains input/}"
: "${FORWOOD_PY:?set it to a Python with the packages of requirements.txt}"
: "${FORWOOD_GPUS:?set it to the GPUs and their GB, e.g. 0:70}"
input=$FORWOOD_ROOT/input
(cd "$input" && sha256sum --check --quiet "$OLDPWD/checksums.txt")
run() { echo "$(date '+%F %T') $*"; bash server.sh "$@"; }
make() { local made=$1; shift; [ -e "$input/$made" ] || run "$@"; }  # builds only missing tables

make forwood-table table plain                    # StemFrame, StemTable
make forwood-table-tree table centre              # CentreTrunk
make forwood-wood-tree wood -tree
make forwood-table-tree-axis table crown -tree    # CrownPath, RingLine: the table that the networks read
make forwood-table-tree-axis-class table class    # ClassAxis: the NO trees for two of the PlaneNets
make forwood-table-own table solo                 # SoloTree: the table used for the stem
make forwood-wood-own wood -own
make forwood-table-own-axis table crown -own
if [ "$mode" = train ]; then
  make forwood-ext table outside                  # the additional training clouds
  make forwood-ext-axis table pines
  run train teachers                              # LabelTeacher, PairTeacher
  run teach                                       # training targets, HeightAlign
  run train voters,radius                         # the 25 networks that vote, RadiusNet
else
  run predict voters,radius                       # the same 26 networks, with the published weights
fi
run stem                                          # TaperStem, PathStem, TwinMean, NeighbourPull, StemCurve
run submit                                        # LogVote, HeightTrust, Unblur, WindowPick, OneStep, PlotLevel
echo "submission: $FORWOOD_ROOT/out/quorumstem/submit/submission.zip"
