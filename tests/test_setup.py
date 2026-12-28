import importlib

import pytest


@pytest.mark.parametrize("package", ["pipeline", "search", "eval"])
def test_package_is_importable(package: str) -> None:
    assert importlib.import_module(package).__name__ == package
