"""Renders run in worker threads, never more at once than the runner's cap."""

from __future__ import annotations

import asyncio
import threading

import pytest

from ptychodus.webapp.rendering.offload import RenderRunner


class _PairedRender:
    """Blocks like a read until a second render is running beside it.

    Each call waits at a two-party barrier, so six renders under a cap of two pass in
    pairs, and a cap of one breaks the barrier on its timeout instead of hanging. A cap
    that let a third render in would show as a peak of three only if it entered before
    a pair had left, so this proves the cap is reached, not that it holds.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._barrier = threading.Barrier(2, timeout=10.0)
        self._active = 0
        self.peak = 0
        self.threads: set[int] = set()

    def __call__(self, value: int) -> int:
        with self._lock:
            self._active += 1
            self.peak = max(self.peak, self._active)
            self.threads.add(threading.get_ident())

        self._barrier.wait()

        with self._lock:
            self._active -= 1

        return value * 2


class _GatedRender:
    """Blocks like a read until the test releases it."""

    def __init__(self) -> None:
        self.release = threading.Event()

    def __call__(self, value: int) -> int:
        if not self.release.wait(timeout=10.0):
            raise TimeoutError('The render was never released.')

        return value * 2


async def test_renders_run_off_the_event_loop_within_the_cap() -> None:
    runner = RenderRunner(2)
    render = _PairedRender()

    results = await asyncio.gather(*(runner.run(render, value) for value in range(6)))

    assert results == [0, 2, 4, 6, 8, 10]
    assert render.peak == 2
    assert threading.get_ident() not in render.threads


async def test_the_loop_answers_while_a_render_runs() -> None:
    """A render run on the loop's own thread would block it until the gate timed out."""
    runner = RenderRunner(1)
    render = _GatedRender()
    task = asyncio.ensure_future(runner.run(render, 1))

    for _ in range(3):
        await asyncio.sleep(0)

    assert not task.done()
    render.release.set()
    assert await task == 2


async def test_an_error_reaches_the_caller() -> None:
    with pytest.raises(ZeroDivisionError):
        await RenderRunner(1).run(divmod, 1, 0)


def test_a_runner_needs_room_for_one_render() -> None:
    with pytest.raises(ValueError, match='at least 1'):
        RenderRunner(0)

    assert RenderRunner(3).concurrency == 3
