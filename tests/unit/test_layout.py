import importlib

import pytest


@pytest.mark.parametrize("module", ["protocol", "bootstrap", "agent", "engine", "cli"])
def test_package_layout_imports(module: str) -> None:
    importlib.import_module(f"trishool_miner.{module}")
