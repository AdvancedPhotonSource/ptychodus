"""Skip optional-extra test packages when their dependencies are absent.

Also hosts the shared ``qapp`` fixture, and an autouse fixture that gives back any handler
a command's ``main()`` adds to the root logger. It imports PyQt5 inside the fixture body rather
than at module scope so this conftest stays importable on a bare install, where the
``tests/view/`` and ``tests/controller/`` subtrees that use it are dropped anyway.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Iterator
from importlib.util import find_spec

import pytest

# Keeps QApplication([]) from SIGABRTing on headless machines (no X11/Wayland display);
# developers with a real display can pre-set the env var to override.
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

# One BLAS thread per process, set before anything loads numpy and inherited by every child a
# test spawns. The suite's arrays are small, and under xdist every worker would otherwise run a
# full-width thread pool, whose first LAPACK call waits seconds for its threads on a busy
# machine. Developers can pre-set either variable to override.
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')

# tests/webapp/ needs the "webapp" extra plus pytest-asyncio. Its own conftest
# imports sqlalchemy eagerly, so the directory has to be dropped before pytest descends
# into it -- pytest.importorskip in a conftest is reported as an error, not a skip.
_WEBAPP_TEST_DEPS = (
    'aiosqlite',
    'fastapi',
    'pydantic_settings',
    'pytest_asyncio',
    'sqlalchemy',
)


def _has_fastmcp_server() -> bool:
    """Whether ``fastmcp`` can actually serve, not merely whether it is importable.

    fastmcp 4.x is a meta-package over ``fastmcp-slim[client,server]``, so
    ``find_spec('fastmcp')`` succeeds on an install that carries only the client
    half; even ``fastmcp.server`` imports there. The absence shows up solely as an
    ImportError raised from the ``FastMCP`` symbol, which is what
    ``ptychodus.webapp.mcp_server`` imports -- so the symbol is the only gate that
    turns that install into a skip rather than a collection error.
    """
    try:
        from fastmcp import FastMCP  # noqa: F401
    except ImportError:
        return False

    return True


collect_ignore = []

if any(find_spec(name) is None for name in _WEBAPP_TEST_DEPS) or not _has_fastmcp_server():
    collect_ignore.append('webapp')

# tests/agent/ needs the "agent" extra, and runs the agent against the real webapp, so it
# needs the webapp's tests' dependencies too.
_AGENT_TEST_DEPS = (
    'ag_ui',
    'latex2mathml',
    'markdown_it',
    'mdit_py_plugins',
    'nh3',
    'pydantic_ai',
)

if 'webapp' in collect_ignore or any(find_spec(name) is None for name in _AGENT_TEST_DEPS):
    collect_ignore.append('agent')

# tests/webapp/browser/ drives the web UI through pytest-playwright, from the dev group.
if find_spec('pytest_playwright') is None:
    collect_ignore.append('webapp/browser')

if find_spec('PyQt5') is None:
    collect_ignore.append('view')
    collect_ignore.append('controller')


@pytest.fixture(scope='session')
def qapp():
    """A single QApplication shared across all Qt tests in the session."""
    from PyQt5.QtWidgets import QApplication

    app = QApplication.instance()

    if app is None:
        app = QApplication([])

    return app


@pytest.fixture(autouse=True)
def _restore_root_log_handlers() -> Iterator[None]:
    """Close and drop root-logger handlers a test added, such as a command's action log.

    A command's ``main()`` attaches a file handler for its log, which would otherwise
    outlive the test and its temporary directory, and write every later test's records.
    """
    root = logging.getLogger()
    before = list(root.handlers)
    yield

    for handler in root.handlers[:]:
        if handler not in before:
            root.removeHandler(handler)
            handler.close()
