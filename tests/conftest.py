"""Shared pytest fixtures for test isolation."""

from collections.abc import Generator

import pytest

from src.util.logging import LoggerWrapper


@pytest.fixture(autouse=True)
def reset_logger() -> Generator[None]:
    """Reset LoggerWrapper state before and after every test to prevent handler leaks."""
    LoggerWrapper.reset()
    yield
    LoggerWrapper.reset()
