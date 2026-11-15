"""Smoke test: every module imports."""

import importlib
import pkgutil

import flair


def test_every_module_imports():
    for m in pkgutil.walk_packages(flair.__path__, "flair."):
        if not m.ispkg and m.name != "flair.__main__":
            importlib.import_module(m.name)
