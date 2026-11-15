import importlib
import inspect
import subprocess
import sys
from types import SimpleNamespace

from flair import cli


def targets():
    return [t for t, _, _ in cli.COMMANDS.values()] + [t for t, _ in cli.EVAL.values()]


def test_every_target_is_a_function_taking_argv():
    for target in targets():
        module, function = target.split(":")
        params = list(inspect.signature(getattr(importlib.import_module(module), function)).parameters)
        assert params[:1] == ["argv"], target


def test_help_lists_every_command(capsys):
    assert cli.main(["--help"]) == 0
    out = capsys.readouterr().out
    for name in [*cli.COMMANDS, "run", "paths", "eval"]:
        assert name in out


def test_no_arguments_is_a_usage_error(capsys):
    assert cli.main([]) == 2
    assert "usage: flair" in capsys.readouterr().out


def test_unknown_command_and_tool(capsys):
    assert cli.main(["nope"]) == 2
    assert "unknown command" in capsys.readouterr().err
    assert cli.main(["eval", "nope"]) == 2
    assert "unknown tool" in capsys.readouterr().err


def test_dispatch_puts_fixed_arguments_first(monkeypatch):
    seen = []
    monkeypatch.setattr(cli, "call", lambda target, prog, args: seen.append((target, prog, args)) or 0)
    assert cli.main(["features", "--db", "x.sqlite"]) == 0
    assert cli.main(["eval", "vision", "--test"]) == 0
    assert seen == [
        ("flair.features.build:main", "flair features", ["--db", "x.sqlite"]),
        ("flair.evaluation.eval_vision:main", "flair eval vision", ["--test"]),
    ]


def fake_run(monkeypatch, fail_on=None):
    commands = []

    def run(cmd, **kwargs):
        commands.append(cmd)
        return SimpleNamespace(returncode=1 if fail_on and fail_on in cmd else 0)

    monkeypatch.setattr(cli.subprocess, "run", run)
    return commands


def test_run_chains_the_stages_in_separate_processes(monkeypatch):
    commands = fake_run(monkeypatch)
    assert cli.main(["run", "--db", "x.sqlite", "--nice", "0"]) == 0
    assert commands == [[sys.executable, "-m", "flair", step, "--db", "x.sqlite"] for step in cli.PIPELINE]


def test_run_range_nice_and_failure(monkeypatch):
    commands = fake_run(monkeypatch, fail_on="score")
    assert cli.main(["run", "--from", "features", "--to", "agent"]) == 1
    assert [c[6] for c in commands] == ["features", "score"]  # stops at the first failure
    assert commands[0][:3] == ["nice", "-n", "10"]


def test_dry_run_runs_nothing(monkeypatch, capsys):
    commands = fake_run(monkeypatch)
    assert cli.main(["run", "--dry-run"]) == 0
    assert commands == [] and "== agent" in capsys.readouterr().out


def test_paths(capsys, monkeypatch):
    monkeypatch.delenv("FLAIR_DB", raising=False)
    monkeypatch.setenv("FLAIR_DATA", "somewhere")
    assert cli.main(["paths"]) == 0
    assert "somewhere/agent.sqlite" in capsys.readouterr().out


def loaded_after(command: str, *heavy: str) -> list[str]:
    code = (
        "import sys\nfrom flair import cli\n"
        f"try:\n    cli.main({[command, '--help']!r})\nexcept SystemExit:\n    pass\n"
        f"print([h for h in {list(heavy)!r} if h in sys.modules])\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    return eval(out.stdout.strip().splitlines()[-1])


def test_a_command_never_loads_the_other_side_of_the_torch_lightgbm_split():
    assert loaded_after("score", "torch", "mlx") == []
    assert loaded_after("embed", "lightgbm", "mlx") == []
    assert loaded_after("features", "lightgbm") == []
    assert loaded_after("price", "torch", "mlx") == []
    assert loaded_after("sale", "torch", "mlx") == []
