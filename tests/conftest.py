"""Shared test setup."""

import os

import pytest


@pytest.hookimpl(trylast=True)
def pytest_sessionfinish(session):
    """With every extra installed, a skipped test means a dependency went missing, not that all is well."""
    reporter = session.config.pluginmanager.get_plugin("terminalreporter")
    if os.environ.get("SEGCRAFT_FULL_TESTS") == "1" and reporter.stats.get("skipped"):
        reporter.write_line("SEGCRAFT_FULL_TESTS=1: skipped tests count as a failure.", red=True)
        session.exitstatus = pytest.ExitCode.TESTS_FAILED
