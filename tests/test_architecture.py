"""Architecture rules: sub-packages form layers, and a lower layer never imports a higher one.

Layers, lowest first: foundations (the package root) < ingest < extract < features < pricing < agent < app
< evaluation. `KNOWN_VIOLATIONS` and `KNOWN_CYCLES` list what is still to fix; both must match reality
exactly, so fixing one forces removing its entry.
"""

import ast
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src" / "flair"

LAYERS = ["", "ingest", "extract", "features", "pricing", "agent", "app", "evaluation"]  # "" is the package root
RANK = {name: i for i, name in enumerate(LAYERS)}

KNOWN_VIOLATIONS: set[tuple[str, str]] = set()
KNOWN_CYCLES: list[frozenset[str]] = []


def modules() -> dict[str, str]:
    """Module name -> layer (its sub-package, or "" at the package root)."""
    found = {}
    for path in SRC.rglob("*.py"):
        if path.stem == "__init__" or "static" in path.parts:
            continue
        found[path.stem] = path.parent.name if path.parent != SRC else ""
    return found


def imports(mods: dict[str, str]):
    """Edges (importer, imported) between flair modules, lazy imports included."""
    edges = set()
    for path in SRC.rglob("*.py"):
        if path.stem == "__init__":
            continue
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.ImportFrom) and node.module and node.module.split(".")[0] == "flair":
                parts = node.module.split(".")
                if len(parts) >= 3:
                    edges.add((path.stem, parts[2]))
                elif len(parts) == 2 and parts[1] in mods and not (SRC / parts[1]).is_dir():
                    edges.add((path.stem, parts[1]))
                else:  # `from flair import x` or `from flair.<layer> import x`
                    edges |= {(path.stem, a.name) for a in node.names}
            elif isinstance(node, ast.Import):
                edges |= {(path.stem, a.name.split(".")[-1]) for a in node.names if a.name.startswith("flair.")}
    return {(a, b) for a, b in edges if b != a and b in mods}


def cycles(edges):
    """Strongly connected components with more than one module (Tarjan)."""
    graph = {}
    for a, b in edges:
        graph.setdefault(a, set()).add(b)
        graph.setdefault(b, set())
    index, low, stack, on, found, counter = {}, {}, [], set(), [], [0]

    def visit(v):
        index[v] = low[v] = counter[0]
        counter[0] += 1
        stack.append(v)
        on.add(v)
        for w in graph[v]:
            if w not in index:
                visit(w)
                low[v] = min(low[v], low[w])
            elif w in on:
                low[v] = min(low[v], index[w])
        if low[v] == index[v]:
            comp = set()
            while True:
                w = stack.pop()
                on.discard(w)
                comp.add(w)
                if w == v:
                    break
            if len(comp) > 1:
                found.append(frozenset(comp))

    for v in graph:
        if v not in index:
            visit(v)
    return found


def test_every_module_lives_in_a_known_layer():
    assert set(modules().values()) <= set(LAYERS)


def test_no_import_goes_up_a_layer():
    mods = modules()
    violations = {(a, b) for a, b in imports(mods) if RANK[mods[b]] > RANK[mods[a]]}
    assert violations == KNOWN_VIOLATIONS


def test_no_import_cycles():
    assert sorted(map(sorted, cycles(imports(modules())))) == sorted(map(sorted, KNOWN_CYCLES))


def external_imports(path: Path) -> set[str]:
    found = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            found |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            found.add(node.module.split(".")[0])
    return found


def test_torch_and_lightgbm_stay_on_their_own_side():
    # torch (SigLIP) and LightGBM each ship their own OpenMP and cannot share a process.
    for path in (SRC / "pricing").glob("*.py"):
        assert not external_imports(path) & {"torch", "transformers"}, path.name
    for path in (SRC / "features").glob("*.py"):
        assert not external_imports(path) & {"lightgbm", "mlflow"}, path.name


def test_the_verdict_code_calls_no_model():
    # "The model reads, the code decides": decide.py stays free of any model, HTTP or image library.
    assert not external_imports(SRC / "agent" / "decide.py") & {"httpx", "mlx", "mlx_vlm", "PIL", "langgraph", "torch"}
