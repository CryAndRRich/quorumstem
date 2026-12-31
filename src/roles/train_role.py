"""Role train: trains the given networks with one common queue. The results of a network are moved to input/ when its
last job is finished."""
from config import HANDOFF, NET_TAG, TARGETS, WORK
from env import setup
from handoff import finish_member, is_there, training_code
from job_queue import Queue
from members import GROUPS, MEMBERS, jobs_of
from run_table import load_table

DISK = 12  # disk space for snapshots and weights (GB)


def same_code():
    """Make sure that an interrupted run is only continued with the code that started it."""
    path = WORK / "code.txt"
    if path.exists():
        assert path.read_text() == training_code(), f"{WORK} was begun by other training code"
    path.write_text(training_code())


def members_of(names):
    """Return the networks for a comma-separated list of networks and groups, longest jobs first."""
    members = [member for name in names.split(",") for member in GROUPS.get(name, (name,))]
    unknown = [member for member in members if member not in MEMBERS]
    assert not unknown, f"unknown members {unknown}; there are {[*GROUPS, *MEMBERS]}"
    return members


def train_main(names):
    members = members_of(names)
    setup("train", DISK)
    same_code()
    meta = load_table(NET_TAG)
    if any(MEMBERS[member]["learns"] in ("mixed", "moved") for member in members):
        assert is_there(TARGETS), "their targets are not there yet: role teach"
    missing = [member for member in members if not is_there(HANDOFF + member)]
    Queue(jobs_of(missing), lambda member: finish_member(member, meta)).run()
