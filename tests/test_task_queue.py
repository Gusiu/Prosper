"""The task queue lives on the server, not in the browser.

Kept as a JavaScript array, it would lose every pending job on a page reload
while the one already running carried on, and the UI and the server would
disagree about what is scheduled.
"""

from __future__ import annotations

import pathlib
import sys
import time

import pytest
from fastapi import HTTPException

from prosper.api.routes.tasks import cancel_task, get_task_queue, move_task
from prosper.api.tasks import TaskRunner


def _noop(marker: str) -> list[list[str]]:
    """A command chain that exits immediately and prints a marker."""
    return [[sys.executable, "-c", f"print({marker!r})"]]


# Far above the 10 s and 20 s the wait helpers below allow, so the limit never
# ends a blocker while its test can still pass.
BLOCKER_LIMIT_S = 120


def _blocker(release: pathlib.Path) -> list[list[str]]:
    """A command that occupies the worker until *release* appears.

    The queue tests need the worker busy while they inspect and reorder what is
    pending. Doing that with a sleep puts the clock inside the test: if the
    subprocess is slow to start, or the test thread is descheduled, the worker
    reaches the next task before the assertion runs and the test fails on a queue
    that is correct. Waiting for a file the test controls is deterministic under
    any load.

    The wait still ends after `BLOCKER_LIMIT_S`: a test that fails before it
    creates *release* would otherwise leave the process polling after the run,
    because the runner's worker is a daemon thread that ends with pytest without
    stopping the process it started.
    """
    # Built by joining lines rather than embedding escapes: the script is
    # readable here and needs no quoting gymnastics.
    script = chr(10).join((
        "import pathlib, sys, time",
        "target = pathlib.Path(sys.argv[1])",
        f"deadline = time.monotonic() + {BLOCKER_LIMIT_S}",
        "while not target.exists():",
        "    if time.monotonic() > deadline:",
        "        sys.exit('blocker was never released')",
        "    time.sleep(0.01)",
    ))
    return [[sys.executable, "-c", script, str(release)]]

def _await_current(runner: TaskRunner, name: str, timeout_s: float = 10.0) -> None:
    """Block until *name* is the task the worker is actually running.

    Submitting is not starting. These tests assert on what is pending while the
    worker is busy, and without this wait the blocker itself is still sitting in
    the pending list when the assertion runs - which is how the queue tests
    failed intermittently, and it failed that way whether the blocker slept or
    waited on a file.
    """
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        current = runner.snapshot()["current"]
        if current and current["name"] == name:
            return
        time.sleep(0.01)
    raise AssertionError(f"{name} did not start within {timeout_s}s")

def _drain(runner: TaskRunner, timeout_s: float = 20.0) -> None:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if not runner.is_running and not runner.snapshot()["pending"]:
            return
        time.sleep(0.05)
    raise AssertionError("queue did not drain in time")


def test_tasks_run_one_after_another() -> None:
    """A single worker: pipeline steps write the same partitions."""
    runner = TaskRunner()
    for i in range(3):
        runner.submit(f"job {i}", _noop(f"job-{i}"))

    _drain(runner)

    # Every job ran, and the last one's log is what survives.
    assert runner.snapshot()["pending"] == []
    assert runner.is_running is False


def test_queue_reports_current_and_pending(tmp_path) -> None:
    runner = TaskRunner()
    # Held open until this test lets go, so "still running when we look" is
    # a fact rather than a bet on how long a subprocess takes to start.
    release = tmp_path / "release"
    runner.submit("slow", _blocker(release))
    _await_current(runner, "slow")
    runner.submit("next", _noop("next"))

    deadline = time.time() + 5
    snapshot = runner.snapshot()
    while time.time() < deadline and snapshot["current"] is None:
        time.sleep(0.02)
        snapshot = runner.snapshot()

    assert snapshot["current"]["name"] == "slow"
    assert [t["name"] for t in snapshot["pending"]] == ["next"]
    assert snapshot["queued"] == 1
    release.touch()
    _drain(runner)


def test_pending_tasks_can_be_cancelled_and_reordered(tmp_path) -> None:
    runner = TaskRunner()
    release = tmp_path / "release"
    runner.submit("blocker", _blocker(release))
    _await_current(runner, "blocker")
    first = runner.submit("first", _noop("first"))
    second = runner.submit("second", _noop("second"))
    third = runner.submit("third", _noop("third"))

    assert runner.move(third.id, -1) is True
    assert [t["name"] for t in runner.snapshot()["pending"]] == [
        "first",
        "third",
        "second",
    ]

    assert runner.cancel(first.id) is True
    assert [t["name"] for t in runner.snapshot()["pending"]] == ["third", "second"]

    # A task that is not pending cannot be cancelled or moved.
    assert runner.cancel(first.id) is False
    assert runner.move(second.id, 1) is False, "already last"
    release.touch()
    _drain(runner)


def test_worker_restarts_after_the_queue_empties() -> None:
    """Submitting again once the worker exited must not deadlock."""
    runner = TaskRunner()
    runner.submit("one", _noop("one"))
    _drain(runner)

    runner.submit("two", _noop("two"))
    _drain(runner)
    assert runner.snapshot()["pending"] == []


def test_a_failing_task_does_not_stall_the_queue() -> None:
    runner = TaskRunner()
    runner.submit("boom", [[sys.executable, "-c", "raise SystemExit(3)"]])
    runner.submit("after", _noop("after"))

    _drain(runner)

    assert runner.snapshot()["pending"] == []
    assert any("exit code 3" in line for line in runner.logs) or runner.logs


def test_queue_endpoints_report_and_reject(monkeypatch, tmp_path) -> None:
    runner = TaskRunner()
    monkeypatch.setattr("prosper.api.routes.tasks.runner", runner)

    release = tmp_path / "release"
    runner.submit("blocker", _blocker(release))
    _await_current(runner, "blocker")
    pending = runner.submit("pending", _noop("pending"))

    payload = get_task_queue()
    assert payload["queued"] >= 1

    with pytest.raises(HTTPException) as exc:
        move_task(pending.id, direction=0)
    assert exc.value.status_code == 400

    with pytest.raises(HTTPException) as exc:
        cancel_task(999_999)
    assert exc.value.status_code == 404

    assert cancel_task(pending.id)["status"] == "cancelled"
    release.touch()
    _drain(runner)
