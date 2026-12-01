from __future__ import annotations

from collections.abc import AsyncIterator
from pathlib import Path

import pytest

from .harness import World, make_world


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    for item in items:
        if "tests/requirements/" in str(item.fspath).replace("\\", "/"):
            item.add_marker(pytest.mark.e2e)


@pytest.fixture
async def world(tmp_path: Path, request: pytest.FixtureRequest) -> AsyncIterator[World]:
    """`parametrize("world", [{cfg overrides}], indirect=True)` tweaks the platform config."""
    async for w in make_world(tmp_path / "w", **getattr(request, "param", {})):
        yield w


@pytest.fixture
async def marker_world(tmp_path: Path) -> AsyncIterator[World]:
    from .harness import ANSWER_MARKER

    async for w in make_world(tmp_path / "w", answer=f"{ANSWER_MARKER} done"):
        yield w
