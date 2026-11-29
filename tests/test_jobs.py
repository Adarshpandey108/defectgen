import sys
import threading
import time

import pytest

from defectgen.jobs import Job, TimeBudget, run_jobs, stream


def _py(code: str) -> list[str]:
    return [sys.executable, "-c", code]


def _collector():
    lines: list[str] = []
    lock = threading.Lock()

    def add(line: str) -> None:
        with lock:
            lines.append(line)

    return lines, add


def test_stream_prefixes_output_and_returns_code():
    lines, add = _collector()
    code = stream(_py("print('a'); print('b'); raise SystemExit(3)"), {}, "[x] ", add)
    assert code == 3
    assert lines == ["[x] a", "[x] b"]


def test_each_worker_gets_its_own_gpu():
    lines, add = _collector()
    show_gpu = _py("import os; print(os.environ['CUDA_VISIBLE_DEVICES'])")
    jobs = [Job(f"j{i}", show_gpu) for i in range(4)]
    results = run_jobs(jobs, gpus=[0, 1], print_fn=add)
    assert len(results) == 4 and all(r.ok for r in results)
    for r in results:
        assert f"[gpu{r.gpu}|{r.name}] {r.gpu}" in lines


def test_jobs_run_in_parallel():
    jobs = [Job(f"j{i}", _py("import time; time.sleep(0.6)")) for i in range(2)]
    started = time.time()
    run_jobs(jobs, gpus=[0, 1], print_fn=lambda _: None)
    assert time.time() - started < 1.1  # two 0.6 s jobs on two workers overlap


def test_failures_are_reported_not_raised():
    results = run_jobs([Job("bad", _py("raise SystemExit(1)"))], [0], print_fn=lambda _: None)
    assert results[0].returncode == 1 and not results[0].ok


def test_budget_skips_jobs_that_do_not_fit():
    lines, add = _collector()
    budget = TimeBudget(hours=1.0)
    job = Job("long", _py("print('ran')"))
    results = run_jobs([job], [0], budget, est_hours_per_job=2.0, print_fn=add)
    assert results[0].returncode is None
    assert not any("ran" in line for line in lines)


def test_time_budget_math():
    budget = TimeBudget(hours=2.0, start=time.time() - 3600)
    assert 0.99 < budget.remaining_hours() < 1.01
    assert budget.fits(0.5) and not budget.fits(1.5)


def test_run_jobs_needs_a_gpu():
    with pytest.raises(ValueError):
        run_jobs([], gpus=[])
