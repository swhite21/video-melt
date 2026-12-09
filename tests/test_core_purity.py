"""The signal core must stay numpy-only (it is the reference for a browser port)."""

import ast
from pathlib import Path

CORE = Path(__file__).resolve().parents[1] / "src" / "video_melt" / "core"
ALLOWED = {"numpy", "__future__", "dataclasses", "typing", "math"}


def test_core_imports_only_numpy():
    for py in CORE.glob("*.py"):
        tree = ast.parse(py.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                if node.level:  # relative import inside core
                    continue
                names = [node.module]
            else:
                continue
            for n in names:
                assert n.split(".")[0] in ALLOWED, f"{py.name} imports {n}"
