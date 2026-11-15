"""Smoke tests: every module imports, and every command module exposes `main`."""

import importlib
import pkgutil
import subprocess
import sys

import flair

COMMANDS = {
    "agent.shortlist",
    "evaluation.agent_eval",
    "app.annotate",
    "features.embed",
    "evaluation.eval_sample",
    "evaluation.evaluate",
    "ingest.niche_selection",
    "extract.ocr",
    "pricing.train",
    "features.build",
    "app.review",
    "pricing.sale",
    "pricing.score",
    "evaluation.eval_vision",
}
HEAVY = ("torch", "lightgbm", "mlx", "mlx_vlm", "mlflow", "transformers")


def modules():
    return [
        m.name for m in pkgutil.walk_packages(flair.__path__, "flair.") if not m.ispkg and m.name != "flair.__main__"
    ]


def test_every_module_imports():
    for name in modules():
        importlib.import_module(name)


def test_command_modules_expose_main():
    for name in COMMANDS:
        assert callable(importlib.import_module(f"flair.{name}").main), name


def test_importing_a_module_loads_no_heavy_dependency():
    # torch and LightGBM must never share a process: nothing heavy may be imported at module load.
    code = (
        "import importlib, sys\n"
        f"for n in {modules()!r}: importlib.import_module(n)\n"
        f"print([h for h in {HEAVY!r} if h in sys.modules])\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "[]", out.stdout
