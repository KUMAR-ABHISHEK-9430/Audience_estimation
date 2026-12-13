"""Fail if any module other than the evaluation package reads the truth tables.

Rules checked on every Python file under ``src/audience`` and ``jobs``:

1. Only ``audience.evaluate`` may import ``audience.evaluate.truth`` or ``read_truth``.
2. Only ``audience.evaluate`` and the generator's writer (``generate/run.py``) may touch
   ``settings.paths.truth``.
3. No module may hard-code a ``truth`` directory in a string.
"""

from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCANNED = [ROOT / "src" / "audience", ROOT / "jobs"]
EVALUATE = ROOT / "src" / "audience" / "evaluate"
WRITERS = {ROOT / "src" / "audience" / "generate" / "run.py"}


def violations(source: str, path: Path) -> list[str]:
    """Return a list of truth-isolation violations in one file's source."""
    in_evaluate = EVALUATE in path.parents
    found = []
    tree = ast.parse(source)
    # Docstrings and bare string statements are documentation, not file access.
    doc_nodes = {id(n.value) for n in ast.walk(tree) if isinstance(n, ast.Expr)}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module and not in_evaluate:
            names = {a.name for a in node.names}
            if node.module.startswith("audience.evaluate.truth") or (
                node.module == "audience.evaluate" and names & {"truth", "read_truth"}
            ):
                found.append(f"{path}:{node.lineno} imports the truth reader")
        if isinstance(node, ast.Import) and not in_evaluate:
            for alias in node.names:
                if alias.name.startswith("audience.evaluate.truth"):
                    found.append(f"{path}:{node.lineno} imports the truth reader")
        if (
            isinstance(node, ast.Attribute)
            and node.attr == "truth"
            and isinstance(node.value, ast.Attribute)
            and node.value.attr == "paths"
            and not in_evaluate
            and path not in WRITERS
        ):
            found.append(f"{path}:{node.lineno} uses settings.paths.truth")
        if (
            isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and id(node) not in doc_nodes
        ):
            text = node.value.replace("\\", "/")
            if ("data/truth" in text or "/truth/" in text) and not in_evaluate:
                found.append(f"{path}:{node.lineno} hard-codes a truth path")
    return found


def test_no_module_outside_evaluate_reads_truth():
    problems = []
    for base in SCANNED:
        for path in base.rglob("*.py"):
            problems += violations(path.read_text(encoding="utf-8"), path)
    assert not problems, "\n".join(problems)


def test_checker_catches_bad_code():
    fake = ROOT / "src" / "audience" / "weight" / "bad.py"
    bad = (
        "from audience.evaluate.truth import read_truth\n"
        "x = settings.paths.truth\n"
        "y = 'data/truth/panel_selection'\n"
    )
    assert len(violations(bad, fake)) == 3
    assert violations("from audience.evaluate.truth import read_truth", EVALUATE / "x.py") == []
