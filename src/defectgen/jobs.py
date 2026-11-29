"""Run CLI jobs in parallel, one worker per GPU, with live prefixed output and a time budget.

Used by the Kaggle launcher (2 x T4): each worker pins its subprocess to one GPU via
CUDA_VISIBLE_DEVICES and pulls the next job from a shared queue. Before starting a job a worker
checks the session time budget, so the session ends cleanly (outputs saved) instead of being
killed mid-run.
"""

from __future__ import annotations

import os
import queue
import subprocess
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass

PrintFn = Callable[[str], None]


@dataclass(frozen=True)
class Job:
    name: str
    cmd: list[str]


@dataclass(frozen=True)
class JobResult:
    name: str
    gpu: int
    returncode: int | None  # None = skipped (did not fit the time budget)
    minutes: float

    @property
    def ok(self) -> bool:
        return self.returncode == 0


class TimeBudget:
    """Wall-clock budget for a session, e.g. 11 h inside Kaggle's 12 h limit."""

    def __init__(self, hours: float, start: float | None = None) -> None:
        self.hours = hours
        self.start = time.time() if start is None else start

    def remaining_hours(self) -> float:
        return self.hours - (time.time() - self.start) / 3600

    def fits(self, needed_hours: float) -> bool:
        return self.remaining_hours() >= needed_hours


def stream(cmd: list[str], env: dict[str, str], prefix: str, print_fn: PrintFn) -> int:
    """Run `cmd`, printing every output line with `prefix`. Returns the exit code."""
    proc = subprocess.Popen(
        cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        print_fn(f"{prefix}{line.rstrip()}")
    return proc.wait()


def run_jobs(
    jobs: list[Job],
    gpus: list[int],
    budget: TimeBudget | None = None,
    est_hours_per_job: float = 0.0,
    print_fn: PrintFn = print,
) -> list[JobResult]:
    """Run jobs across `gpus` (one at a time per GPU). Returns results in completion order.

    The time estimate for the next job is the max of `est_hours_per_job` and the slowest job
    seen so far, so the guard gets more accurate as the session goes on.
    """
    if not gpus:
        raise ValueError("Need at least one GPU id")
    pending: queue.Queue[Job] = queue.Queue()
    for job in jobs:
        pending.put(job)
    results: list[JobResult] = []
    durations_h: list[float] = []
    lock = threading.Lock()

    def worker(gpu: int) -> None:
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu)}
        while True:
            try:
                job = pending.get_nowait()
            except queue.Empty:
                return
            with lock:
                estimate = max([est_hours_per_job, *durations_h])
            if budget is not None and not budget.fits(estimate):
                print_fn(
                    f"[gpu{gpu}] skip {job.name}: needs ~{estimate:.2f} h, "
                    f"{budget.remaining_hours():.2f} h left in this session"
                )
                with lock:
                    results.append(JobResult(job.name, gpu, None, 0.0))
                continue
            print_fn(f"[gpu{gpu}] start {job.name}")
            started = time.time()
            code = stream(job.cmd, env, f"[gpu{gpu}|{job.name}] ", print_fn)
            minutes = (time.time() - started) / 60
            print_fn(f"[gpu{gpu}] end {job.name}: exit={code} after {minutes:.1f} min")
            with lock:
                durations_h.append(minutes / 60)
                results.append(JobResult(job.name, gpu, code, round(minutes, 2)))

    threads = [threading.Thread(target=worker, args=(g,), daemon=True) for g in gpus]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    return results
