"""Inspect installed dependency consumers and local Python imports without executing code."""

from __future__ import annotations

import ast
import importlib.metadata
import os
from pathlib import Path
import time

from packaging.requirements import InvalidRequirement, Requirement
from packaging.utils import canonicalize_name


def import_names(distribution: str) -> set[str]:
    """Find import names from distribution metadata with a normalized fallback."""
    names = {distribution.replace("-", "_")}
    try:
        dist = importlib.metadata.distribution(distribution)
        names.update((dist.read_text("top_level.txt") or "").splitlines())
        for file in dist.files or []:
            if file.suffix == ".py" and file.parts:
                names.add(file.parts[0] if len(file.parts) > 1 else file.stem)
    except (OSError, ValueError, importlib.metadata.PackageNotFoundError):
        pass
    return {name for name in names if name.isidentifier()}


def imports_in_file(source: bytes, names: set[str]):
    """Identify static absolute imports and explicit ImportError handlers."""
    tree = ast.parse(source)
    guarded = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Try):
            continue
        for handler in node.handlers:
            if handler.type is None or any(isinstance(stmt, ast.Raise) for stmt in handler.body):
                continue
            types = handler.type.elts if isinstance(handler.type, ast.Tuple) else [handler.type]
            if any(isinstance(t, ast.Name) and t.id in {"ImportError", "ModuleNotFoundError"} for t in types):
                guarded.update(child for stmt in node.body for child in ast.walk(stmt))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and not node.level and node.module:
            modules = [node.module]
        else:
            continue
        if any(module.split(".")[0] in names for module in modules):
            yield node.lineno, node in guarded


def usage(snapshot, owner, directories):
    """Report reverse dependencies and bounded import evidence, never recommending removal."""
    consumers = set()
    for name, package in snapshot["packages"].items():
        for raw in package["requires_dist"]:
            try:
                req = Requirement(raw)
            except InvalidRequirement:
                continue
            if canonicalize_name(req.name) == owner and (
                    not req.marker or req.marker.evaluate({**snapshot["markers"], "extra": ""})):
                consumers.add(name)
    names = import_names(owner)
    needles = [name.encode() for name in names]
    result = {"consumers": sorted(consumers), "imports": [], "partial": False}
    deadline = time.monotonic() + 4

    def inaccessible(_error):
        """Mark incomplete directory traversal."""
        result["partial"] = True

    for directory in directories:
        root = Path(directory)
        for base, children, files in os.walk(root, onerror=inaccessible):
            children[:] = [d for d in children if not d.startswith(".") and
                           d not in {"__pycache__", "node_modules", "venv", "tests", "test"}]
            for filename in files:
                if time.monotonic() > deadline or len(result["imports"]) >= 100:
                    result["partial"] = True
                    return result
                if not filename.endswith(".py"):
                    continue
                path = Path(base) / filename
                try:
                    if path.is_symlink() or not path.is_file() or path.stat().st_size > 2_000_000:
                        result["partial"] = True
                        continue
                    source = path.read_bytes()
                    if not any(needle in source for needle in needles):
                        continue
                    for line, guarded in imports_in_file(source, names):
                        result["imports"].append({"path": str(path.relative_to(root.parent)),
                                                  "line": line, "guarded": guarded})
                except (OSError, SyntaxError, ValueError, RecursionError):
                    result["partial"] = True
    return result
