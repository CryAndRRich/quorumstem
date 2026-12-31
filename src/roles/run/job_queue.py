"""Runs jobs on the GPUs given in FORWOOD_GPUS, each job in its own process (job.py, role reading)."""
import os
import shutil
import signal
import subprocess
import sys
import time
from collections import Counter

from common import log
from config import GPUS, LOG_EVERY, WORK, tag
from env import SRC
from members import MEMBERS, folds_of
from runfiles import NO_ROOM

CONTEXT = 1  # memory that must stay free on a GPU when a job starts (GB)
APART = 10  # seconds between two starts on one GPU, so that the first job has allocated its memory
DISK_LOW = 15  # with less free disk space (GB), no job starts and failed jobs do not count as errors
PAUSE = 600  # seconds without a new job on a GPU that ran out of memory
JOB_ENV = {"OMP_NUM_THREADS": "1", "PYTHONUNBUFFERED": "1", "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
           "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}


def budgets(text):
    """Convert "7:78,3:45" to {"7": 78.0, "3": 45.0}: GPU number -> memory that may be used (GB)."""
    return {gpu: float(room) for gpu, room in (part.split(":") for part in text.strip().split(","))}


def free_memory(gpu):
    """Return the free memory of a GPU (GB), including the effect of other users."""
    out = subprocess.run(["nvidia-smi", "-i", gpu, "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True, check=True).stdout
    return int(out) / 1024


def disk_low():
    return shutil.disk_usage(WORK).free / 1024 ** 3 < DISK_LOW


class Queue:
    """Starts jobs in order on the GPU with the most memory left; prediction jobs come before training jobs. If a job is
    killed from outside, its GPU is no longer used and all its jobs move to other GPUs. The first GPU in the list is
    always kept; there the job is started again after a pause. A job that runs out of memory is tried again later, and
    its GPU gets no new job for PAUSE seconds. No job starts while the disk is almost full. After any other error a job
    is tried once more; if it fails again, the other jobs continue and the run ends with an error. The file WORK/gpus
    (same format as FORWOOD_GPUS) changes the GPUs and their memory during a run; jobs above a lower limit are stopped
    and started again later."""

    def __init__(self, jobs, finished=lambda member: None, role="job"):
        self.jobs, self.finished, self.role = jobs, finished, role
        self.waiting = [job for job in jobs if not self.record(job).exists()]
        self.running, self.failures, self.lost, self.taken = {}, Counter(), [], set()
        self.budget, self.home, self.asked = budgets(GPUS), next(iter(budgets(GPUS))), None
        self.last_start, self.last_line = Counter(), 0.0
        self.members = list(dict.fromkeys(job["member"] for job in jobs))
        log(f"{len(jobs)} jobs, {len(self.waiting)} to do, on {self.budget} (GPU: GB)")

    @staticmethod
    def record(job):
        return WORK / job["member"] / "jobs" / f"{tag(job)}.json"

    def ready(self, job):
        """Return whether a job can start. A prediction job needs the training of its own fold and the evaluation curves
        of all folds."""
        if job["kind"] != "read":
            return True
        folds = {job["fold"], *(fold for fold in folds_of(job["member"]) if fold >= 0)}
        return all(self.record({**job, "kind": "train", "fold": fold}).exists() for fold in folds)

    def used(self, gpu):
        return sum(MEMBERS[job["member"]]["room"] for job, at, _ in self.running.values() if at == gpu)

    def start(self, job, gpu):
        folder = WORK / job["member"] / "logs"
        folder.mkdir(parents=True, exist_ok=True)
        with open(folder / f"{tag(job)}.log", "a") as out:
            process = subprocess.Popen(
                [sys.executable, str(SRC / "main.py"), self.role, job["member"], job["kind"], str(job["fold"])],
                env={**os.environ, **JOB_ENV, "CUDA_VISIBLE_DEVICES": gpu}, stdin=subprocess.DEVNULL, stdout=out,
                stderr=subprocess.STDOUT)
        self.waiting.remove(job)
        self.running[tag(job)] = job, gpu, process
        self.last_start[gpu] = time.time()
        log(f"{tag(job)} starts on GPU {gpu} (process {process.pid})")

    def start_some(self):
        if disk_low():
            return
        now = time.time()  # one time for the whole round, otherwise a small job could overtake a large one
        for job in sorted((job for job in self.waiting if self.ready(job)), key=lambda job: job["kind"] != "read"):
            room = MEMBERS[job["member"]]["room"]
            left = {gpu: most - self.used(gpu) for gpu, most in self.budget.items()}
            for gpu in sorted(left, key=left.get, reverse=True):
                if (left[gpu] >= room and now - self.last_start[gpu] > APART
                        and free_memory(gpu) >= room + CONTEXT):
                    self.start(job, gpu)
                    break

    def give_up(self, gpu):
        """Stop using a GPU, because someone else needs it."""
        del self.budget[gpu]
        for _, at, process in self.running.values():
            if at == gpu and process.poll() is None:
                process.terminate()
        log(f"GPU {gpu} is given up; left: {self.budget}")

    def shrink(self):
        """Stop the newest jobs on a GPU until the others fit into its memory limit."""
        for name, (_, gpu, process) in reversed(list(self.running.items())):
            left = sum(MEMBERS[other["member"]]["room"] for key, (other, at, _) in self.running.items()
                       if at == gpu and key not in self.taken)
            if left > self.budget.get(gpu, 0) and process.poll() is None:
                self.taken.add(name)
                process.terminate()

    def collect(self):
        for name, (job, gpu, process) in list(self.running.items()):
            code = process.poll()
            if code is None:
                continue
            del self.running[name]
            taken = name in self.taken
            self.taken.discard(name)
            if self.record(job).exists():  # written at the very end of a job
                log(f"{name} is done")
                continue
            self.waiting.insert(0, job)
            if taken:
                log(f"{name} is taken off GPU {gpu}")
            elif code < 0:
                log(f"{name} was stopped on GPU {gpu} (signal {-code})")
                if gpu == self.home:
                    self.last_start[gpu] = time.time() + PAUSE
                elif gpu in self.budget:
                    self.give_up(gpu)
            elif code == NO_ROOM:
                self.last_start[gpu] = time.time() + PAUSE
                log(f"{name} found no memory on GPU {gpu}: no start there for {PAUSE // 60} min")
            elif disk_low():
                log(f"{name} ended on GPU {gpu} with an almost full disk: it waits for {DISK_LOW} GB")
            else:
                self.failures[name] += 1
                log(f"{name} FAILED on GPU {gpu} (exit code {code}): {WORK / job['member'] / 'logs' / name}.log")
                if self.failures[name] > 1:
                    self.waiting.remove(job)
                    self.lost.append(name)
        if disk_low() and (self.waiting or self.running):
            return
        busy = {job["member"] for job, _, _ in self.running.values()}
        for member in list(self.members):
            if member not in busy and all(self.record(job).exists() for job in self.jobs if job["member"] == member):
                self.members.remove(member)
                self.finished(member)

    def line(self):
        """Log the progress from time to time."""
        if time.time() - self.last_line < LOG_EVERY:
            return
        self.last_line = time.time()
        where = {gpu: [name for name, (_, at, _) in self.running.items() if at == gpu] for gpu in self.budget}
        log(f"{len(self.jobs) - len(self.waiting) - len(self.running) - len(self.lost)} of {len(self.jobs)} jobs done, "
            f"{len(self.waiting)} waiting; " + "; ".join(
                f"GPU {gpu}: {', '.join(names) or 'none'}" for gpu, names in where.items()))

    def run(self):
        signal.signal(signal.SIGTERM, lambda *_: sys.exit("stopped"))
        try:
            while True:
                self.collect()
                if not self.waiting and not self.running:
                    break
                asked = WORK / "gpus"
                if asked.exists() and asked.read_text() != self.asked:
                    self.asked = asked.read_text()
                    self.budget = budgets(self.asked)
                    log(f"new budgets: {self.budget}")
                    self.shrink()
                self.start_some()
                stuck = not self.running and all(MEMBERS[job["member"]]["room"] > max(self.budget.values(), default=0)
                                                 for job in self.waiting if self.ready(job))
                assert not stuck, f"no GPU for {[tag(job) for job in self.waiting]} (budgets {self.budget})"
                self.line()
                time.sleep(2)
        finally:
            for _, _, process in self.running.values():
                process.terminate()
        assert not self.lost, f"these jobs failed twice: {self.lost}"
