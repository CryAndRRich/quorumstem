#!/bin/bash
# Runs one step of the method, for example in the background:
#   FORWOOD_GPUS=7:78,3:45 nohup bash server.sh <role> [arguments] > /dev/null 2>&1 &
# FORWOOD_GPUS lists the GPUs and the memory (GB) that may be used on each. The roles train, teach, predict and wood
# need it. FORWOOD_TOY=1 starts a quick test run of the whole code, whose results are not written to input/.
# The input is read from $FORWOOD_ROOT/input, working files go to work/ and the log goes to out/.
# If a run is interrupted, start it again with the same command and it continues.
set -u
cd "$(dirname "$0")"
case $1 in train|teach|predict|wood) : "${FORWOOD_GPUS:?set it to the GPUs and their GB, e.g. 7:78}" ;; esac
export FORWOOD_ROOT=${FORWOOD_ROOT:?set it to the folder that contains input/}
export FORWOOD_RUN=quorumstem/${FORWOOD_TOY:+toy_}$(IFS=_; echo "${*//,/_}")
[ "$1" = stem ] && export OMP_NUM_THREADS=1  # this step starts one process per tree
export PYTHONDONTWRITEBYTECODE=1
export PYTHON_CPU_COUNT=${PYTHON_CPU_COUNT:-16}
export NUMPY_MADVISE_HUGEPAGE=0  # huge pages can block a process when little memory is free
export PYTHONWARNINGS="ignore:X does not have valid feature names"  # repeated on every lightgbm call
export TMPDIR=$FORWOOD_ROOT/work/$FORWOOD_RUN
mkdir -p "$TMPDIR" "$FORWOOD_ROOT/out/$FORWOOD_RUN"
exec "${FORWOOD_PY:?set it to a Python with the packages of requirements.txt}" src/main.py "$@" \
  >> "$FORWOOD_ROOT/out/$FORWOOD_RUN/console.log" 2>&1
