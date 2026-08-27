"""
Repository-level checks that would have caught the demo's failure modes before
a user did.

The demo that shipped had `predict_context` referenced but never defined -- a
NameError that only fired once a user had recorded audio and pressed a button.
Nothing compiled it, nothing imported it, nothing tested it. These checks are
cheap and catch that class of defect at collection time.
"""

from __future__ import annotations

import ast
import compileall
import importlib
import io
import sys
from contextlib import redirect_stdout
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
PACKAGE_DIRS = ("models", "training", "evaluation", "inference", "benchmarks", "scripts", "tests")


def python_files() -> list[Path]:
    files = [REPO_ROOT / "demo.py"]
    for package in PACKAGE_DIRS:
        files.extend(sorted((REPO_ROOT / package).glob("*.py")))
    return [f for f in files if f.exists()]


def test_every_python_file_compiles():
    """Byte-compile the tree. A syntax error anywhere fails here, not at runtime."""
    buffer = io.StringIO()
    with redirect_stdout(buffer):
        ok = compileall.compile_dir(
            str(REPO_ROOT), quiet=1, force=True, rx=__import__("re").compile(r"\.git|__pycache__")
        )
    assert ok, f"compileall reported failures:\n{buffer.getvalue()}"


@pytest.mark.parametrize(
    "module",
    [
        "demo",
        "inference.audio_io",
        "inference.cascade",
        "inference.decision",
        "inference.features",
        "inference.runtime",
        "models.backbone",
        "models.heads",
        "models.turn_model",
        "evaluation.calibration",
        "evaluation.metrics",
        "training.audio_compat",
        "training.data",
        "training.train",
    ],
)
def test_module_imports(module):
    """Every runtime module must import with only declared dependencies installed."""
    sys.path.insert(0, str(REPO_ROOT))
    importlib.import_module(module)


@pytest.mark.parametrize("path", python_files(), ids=lambda p: p.name)
def test_no_undefined_names_at_module_scope(path):
    """
    Catch the `predict_context` class of bug: a name used by a function but
    defined nowhere in its module and imported from nowhere.

    Deliberately conservative -- it only reports names that are not builtins,
    not imported, not assigned anywhere in the module, and not function/class
    parameters or comprehension targets. It will not catch every scoping bug,
    but it catches "the function was never pasted in".
    """
    tree = ast.parse(path.read_text(), filename=str(path))

    defined: set[str] = set(dir(__import__("builtins")))
    defined.update({"__file__", "__name__", "__doc__", "__builtins__", "self", "cls"})

    used: set[str] = set()

    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                defined.add((alias.asname or alias.name).split(".")[0])
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            defined.add(node.name)
        elif isinstance(node, ast.arg):
            defined.add(node.arg)
        elif isinstance(node, ast.Name):
            if isinstance(node.ctx, (ast.Store, ast.Del)):
                defined.add(node.id)
            else:
                used.add(node.id)
        elif isinstance(node, ast.ExceptHandler) and node.name:
            defined.add(node.name)
        elif isinstance(node, ast.Global):
            defined.update(node.names)

    undefined = sorted(used - defined)
    assert not undefined, f"{path.name} uses undefined name(s): {undefined}"


def test_no_hardcoded_colab_paths():
    """
    `/content/...` is a Colab-only path. It must not appear in importable code:
    a repository that only runs inside one notebook session is not reproducible.
    Shell helpers under scripts/ are allowed to reference it.
    """
    # Assembled at runtime so this checker does not match itself.
    needle = "/" + "content" + "/"
    offenders = []
    for path in python_files():
        # scripts/ may target Colab explicitly; this file contains the pattern
        # by necessity.
        if path.parent.name == "scripts" or path.name == Path(__file__).name:
            continue
        for i, line in enumerate(path.read_text().splitlines(), 1):
            stripped = line.strip()
            if needle in line and not stripped.startswith("#"):
                offenders.append(f"{path.name}:{i}: {stripped}")
    assert not offenders, "Colab-only paths in importable code:\n" + "\n".join(offenders)


def test_demo_exposes_the_entry_points_it_advertises():
    """The demo's call graph must be complete before it is launched."""
    sys.path.insert(0, str(REPO_ROOT))
    demo = importlib.import_module("demo")
    for name in ("main", "analyze", "build_ui", "build_engine", "discover_checkpoints"):
        assert callable(getattr(demo, name)), f"demo.{name} is missing or not callable"


def test_demo_reports_a_clear_error_when_no_checkpoint_exists(monkeypatch, capsys):
    """
    Startup with no weights must explain what to do, not raise a traceback.
    This is the first thing a fresh clone hits.
    """
    sys.path.insert(0, str(REPO_ROOT))
    demo = importlib.import_module("demo")
    monkeypatch.setattr(demo, "discover_checkpoints", lambda: [])
    monkeypatch.setattr(sys, "argv", ["demo.py"])

    assert demo.main() == 1
    stderr = capsys.readouterr().err
    assert "No checkpoint found" in stderr
    assert "training.train" in stderr


def test_requirements_cover_every_third_party_import():
    """
    Every third-party top-level import must be declared. The shipped demo
    depended on `resampy`, which was never in requirements.txt -- it happened to
    be absent from Colab, and inference died with ModuleNotFoundError.
    """
    requirements = (REPO_ROOT / "requirements.txt").read_text().lower()

    # import name -> distribution name, where they differ
    distribution = {
        "sklearn": "scikit-learn",
        "yaml": "pyyaml",
        "soundfile": "soundfile",
        "PIL": "pillow",
    }
    stdlib = set(sys.stdlib_module_names)
    local = {"models", "training", "evaluation", "inference", "benchmarks", "scripts", "tests", "demo"}

    missing = {}
    for path in python_files():
        tree = ast.parse(path.read_text(), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names = [a.name.split(".")[0] for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [node.module.split(".")[0]] if node.module and node.level == 0 else []
            else:
                continue
            for name in names:
                if name in stdlib or name in local or name.startswith("_"):
                    continue
                declared = distribution.get(name, name).lower()
                if declared not in requirements:
                    missing.setdefault(declared, set()).add(path.name)

    assert not missing, "undeclared third-party dependencies: " + ", ".join(
        f"{k} (used in {sorted(v)})" for k, v in sorted(missing.items())
    )
