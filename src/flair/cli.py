"""Single entry point: `flair <command> [options]`.

A command is imported only when it is called, so `flair score` never loads torch and `flair embed` never loads
LightGBM: the two cannot share a process. `flair run` chains the stages of a pass, each in its own process.
"""

import argparse
import importlib
import subprocess
import sys
import time
from pathlib import Path

from flair.config import Paths

# name -> (module:function, arguments added in front of the user's, one-line help)
COMMANDS: dict[str, tuple[str, tuple[str, ...], str]] = {
    "ocr": ("flair.extract.ocr:main", (), "read the text of downloaded photos (macOS, cached)"),
    "embed": ("flair.features.embed:main", (), "encode new photos into SigLIP vectors (torch)"),
    "features": ("flair.features.build:main", (), "build the price features (torch), cached"),
    "price": ("flair.pricing.train:main", (), "fit and evaluate the price model (LightGBM, MLflow)"),
    "sale": ("flair.pricing.sale:main", (), "fit and evaluate the sale-speed model"),
    "score": ("flair.pricing.score:main", (), "score recent listings and pick the shortlist"),
    "agent": ("flair.agent.shortlist:main", (), "inspect the shortlist with the local vision model"),
    "review": ("flair.app.review:main", (), "serve the human review page"),
    "niches": ("flair.ingest.niche_selection:main", (), "niche selection report"),
    "sell": ("flair.agent.sell:main", (), "pre-fill a listing from photos and price it (seller side)"),
    "find": ("flair.agent.find:main", (), "answer a request in plain words with recent listings (vision model)"),
}
EVAL: dict[str, tuple[str, str]] = {
    "fields": ("flair.evaluation.evaluate:main", "extraction metrics, field by field"),
    "extract": ("flair.evaluation.evaluate:extract_sample", "rule-based extraction of a jsonl sample"),
    "vision": ("flair.evaluation.eval_vision:main", "train and evaluate the vision heads"),
    "agent": ("flair.evaluation.agent_eval:main", "agent metrics, question by question"),
    "sample": ("flair.evaluation.eval_sample:main", "draw the annotation sets"),
    "speed": ("flair.evaluation.speed:main", "share sold before each revisit, by relative price"),
    "sell": ("flair.evaluation.sell_eval:main", "seller side against what sellers declared"),
    "figures": ("flair.evaluation.figures:main", "every figure of the project page, recomputed"),
    "find": ("flair.evaluation.find_eval:main", "answer the find requests with one system"),
    "judge": ("flair.app.judge:main", "blind judging page for the find answers"),
    "annotate": ("flair.app.annotate:main", "blind annotation web app"),
}
PIPELINE = ("embed", "features", "score", "agent")  # one pass; torch stages first, then LightGBM, then MLX


def help_text() -> str:
    lines = ["usage: flair <command> [options]", "", "commands:"]
    lines += [f"  {name:<9}{help_}" for name, (_, _, help_) in COMMANDS.items()]
    lines += [
        f"  {'run':<9}chain the stages of a pass: {' → '.join(PIPELINE)}",
        f"  {'paths':<9}show where the data lives",
        f"  {'eval':<9}evaluation tools: {', '.join(EVAL)}",
        "",
        "`flair <command> --help` lists the options of a command.",
    ]
    return "\n".join(lines)


def eval_help_text() -> str:
    return "\n".join(
        ["usage: flair eval <tool> [options]", "", "tools:"]
        + [f"  {name:<9}{help_}" for name, (_, help_) in EVAL.items()]
    )


def call(target: str, prog: str, args: list[str]) -> int:
    module, function = target.split(":")
    sys.argv[0] = prog  # argparse prints it in its usage line
    result = getattr(importlib.import_module(module), function)(args)
    return int(result or 0)


def paths(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="flair paths", description="Show where the data lives.")
    ap.add_argument("--db", default=None, help="collector database (default: $FLAIR_DB or $FLAIR_DATA/vinted.sqlite)")
    args = ap.parse_args(argv)
    p = Paths(Path(args.db)) if args.db else Paths.default()
    for name in ("db", "agent_db", "embeddings", "images", "features_cache", "pricer", "mlflow_uri", "eval", "silver"):
        print(f"{name:<15}{getattr(p, name)}")
    return 0


def run(argv: list[str]) -> int:
    """`flair run`: one pass, each stage in its own process (torch and LightGBM must not share one) under `nice`;
    stops at the first stage that fails."""
    ap = argparse.ArgumentParser(
        prog="flair run", description=f"One pass: {' → '.join(PIPELINE)}, one process per stage."
    )
    ap.add_argument("--db", default=None, help="collector database, passed to every stage")
    ap.add_argument("--from", dest="first", choices=PIPELINE, default=PIPELINE[0])
    ap.add_argument("--to", dest="last", choices=PIPELINE, default=PIPELINE[-1])
    ap.add_argument("--nice", type=int, default=10, help="priority of heavy stages (0 disables nice)")
    ap.add_argument("--dry-run", action="store_true", help="print the commands without running them")
    args = ap.parse_args(argv)
    steps = PIPELINE[PIPELINE.index(args.first) : PIPELINE.index(args.last) + 1]
    started = time.monotonic()
    for step in steps:
        cmd = [sys.executable, "-m", "flair", step] + (["--db", args.db] if args.db else [])
        if args.nice > 0:
            cmd = ["nice", "-n", str(args.nice), *cmd]
        print(f"== {step}: {' '.join(cmd)}", flush=True)
        if args.dry_run:
            continue
        t0 = time.monotonic()
        code = subprocess.run(cmd).returncode
        print(f"== {step}: {'ok' if code == 0 else f'failed ({code})'} in {time.monotonic() - t0:.0f} s", flush=True)
        if code:
            return code
    if not args.dry_run:
        print(f"== pass finished in {time.monotonic() - started:.0f} s")
    return 0


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if not argv or argv[0] in ("-h", "--help", "help"):
        print(help_text())
        return 0 if argv else 2
    name, rest = argv[0], argv[1:]
    if name == "run":
        return run(rest)
    if name == "paths":
        return paths(rest)
    if name == "eval":
        if not rest or rest[0] in ("-h", "--help"):
            print(eval_help_text())
            return 0 if rest else 2
        if rest[0] not in EVAL:
            print(f"flair eval: unknown tool {rest[0]!r}\n\n{eval_help_text()}", file=sys.stderr)
            return 2
        return call(EVAL[rest[0]][0], f"flair eval {rest[0]}", rest[1:])
    if name not in COMMANDS:
        print(f"flair: unknown command {name!r}\n\n{help_text()}", file=sys.stderr)
        return 2
    target, fixed, _ = COMMANDS[name]
    return call(target, f"flair {name}", [*fixed, *rest])
