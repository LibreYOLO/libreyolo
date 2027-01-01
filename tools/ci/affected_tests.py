#!/usr/bin/env python3
"""Selects the unit tests a pull request can affect.

``code_map.py`` records on every push to ``dev`` which library functions each test file
runs. This script finds the functions that changed since that commit and returns the test
files that run them, the ones that changed, the ones not in the map, and ``ALWAYS``. When
it cannot tell, it returns every test file. The whole suite still runs on ``dev`` and
before a release.

    python tools/ci/affected_tests.py --map code-map.json

Standard library only.
"""

from __future__ import annotations

import argparse
import ast
import fnmatch
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path, PurePosixPath

sys.path.insert(0, str(Path(__file__).parent))
from shard_pytest import discover_test_files, file_weight, select_os_compat_files

# Quick checks of the public API, and the tests that read the source instead of running it
ALWAYS = (
    "tests/unit/cli/test_errors.py",
    "tests/unit/cli/test_help_ascii.py",
    "tests/unit/test_factory.py",
    "tests/unit/test_hf_hub_repo_usage.py",
    "tests/unit/test_no_*_sample.py",
    "tests/unit/test_repository_capability_language.py",
    "tests/unit/test_untrusted_checkpoints.py",
)
# A change here can affect any test
EVERYTHING = re.compile(r"pyproject\.toml|uv\.lock|setup\.py|\.github/workflows/unit-tests\.yml|\.github/actions/.*|tools/ci/.*|tests/[^/]*|tests/.*/conftest\.py")
MAX_SHARDS = 8
SHARD_WEIGHT = 1_500_000


def parts(source: str) -> dict[str, str]:
    """Every function by its name, and the rest of the module as ``""``. No comments or docstrings."""
    functions: dict[str, str] = {}

    def strip(node, prefix=""):
        body = []
        for child in node.body:
            if isinstance(child, ast.FunctionDef | ast.AsyncFunctionDef):
                drop_docstring(child)
                name = prefix + child.name
                # Overloads and property setters share a name
                functions[name] = functions.get(name, "") + ast.dump(child)
                continue
            if isinstance(child, ast.ClassDef):
                strip(child, f"{prefix}{child.name}.")
            body.append(child)
        drop_docstring(node)
        node.body = [child for child in node.body if child in body]

    def drop_docstring(node):
        for child in ast.walk(node):
            body = getattr(child, "body", None)
            if isinstance(body, list) and body and isinstance(body[0], ast.Expr):
                if isinstance(getattr(body[0], "value", None), ast.Constant) and isinstance(body[0].value.value, str):
                    del body[0]

    tree = ast.parse(source)
    strip(tree)
    functions[""] = "\n".join(ast.dump(child) for child in tree.body)
    return functions


def changed_functions(old: str, new: str) -> set[str]:
    """Names of the functions that differ. ``""`` means code outside functions."""
    before, after = parts(old), parts(new)
    changed = {name for name in before.keys() | after.keys() if before.get(name) != after.get(name)}
    # Imports that were only added cannot change what the old code does
    lines = before[""].splitlines()
    rest = [line for line in after[""].splitlines() if line in lines or not line.startswith("Import")]
    if rest == lines:
        changed.discard("")
    return changed


def git(*args: str) -> str:
    return subprocess.run(["git", *args], capture_output=True, text=True, encoding="utf-8", check=True).stdout


def affected(code_map: dict, tests: list[str]) -> tuple[set[str], str]:
    """The affected test files, and why everything runs if it does."""
    base = code_map["commit"]
    selected = set(tests) - set(code_map["tests"])
    functions: dict[str, list[str]] = code_map["functions"]
    runners: dict[str, set[str]] = {}
    for function, test_files in functions.items():
        runners.setdefault(function.split("::")[0], set()).update(test_files)
    sources = {test: Path(test).read_text(encoding="utf-8") for test in tests}

    for line in git("diff", "--name-status", "--no-renames", base, "HEAD").splitlines():
        status, path = line.split("\t")
        if EVERYTHING.fullmatch(path):
            return set(tests), path
        if path in tests:
            selected.add(path)
        # Data, scripts and helpers are found by name in the tests that use them
        name = PurePosixPath(path)
        mentions = {test for test, text in sources.items() if name.name in text or f"{name.stem} import" in text}
        if not path.startswith("libreyolo/") or name.suffix != ".py":
            if path.startswith("libreyolo/") and not mentions:
                return set(tests), path
            if name.suffix != ".md" or len(mentions) < 20:
                selected |= mentions
            continue
        if status == "A":
            continue  # only runs through code that changed too
        old = git("show", f"{base}:{path}")
        new = "" if status == "D" else git("show", f"HEAD:{path}")
        for function in changed_functions(old, new):
            known = functions.get(f"{path}::{function}")
            if known is None and function not in parts(old) and "." not in function:
                continue  # a new function, which only runs through code that changed too
            if known is None:
                known = runners.get(path)
            if known is None:
                return set(tests), f"{path} {function}".strip()
            selected |= set(known)
    return selected & set(tests), ""


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--map", help="Code map. Without it, every test is selected")
    args = parser.parse_args()

    tests = discover_test_files(Path("tests/unit"))
    selected, reason = set(tests), "no code map"
    if args.map and Path(args.map).is_file():
        code_map = json.loads(Path(args.map).read_text())
        if subprocess.run(["git", "fetch", "-q", "--depth=1", "origin", code_map["commit"]]).returncode:
            reason = "the commit of the code map is gone"
        else:
            selected, reason = affected(code_map, tests)
    chosen = sorted(selected | {t for t in tests if any(fnmatch.fnmatch(t, name) for name in ALWAYS)})
    total = min(MAX_SHARDS, math.ceil(sum(file_weight(t) for t in chosen) / SHARD_WEIGHT)) or 1
    result = {
        "tests": " ".join(chosen),
        "total": total,
        "shards": json.dumps(list(range(1, total + 1))),
        "os-compat": " ".join(select_os_compat_files(sorted(selected))),
        "distributed": " ".join(t for t in chosen if "mark.distributed" in Path(t).read_text(encoding="utf-8")),
        "fiftyone": "tests/unit/test_integrations_fiftyone.py" in selected,
    }
    summary = f"{len(chosen)} of {len(tests)} test files" + (f" ({reason})" if reason else "")
    print(summary, *(chosen if not reason else []), sep="\n", file=sys.stderr)
    for key, file in (("GITHUB_OUTPUT", result), ("GITHUB_STEP_SUMMARY", None)):
        if key in os.environ:
            with open(os.environ[key], "a", encoding="utf-8") as out:
                out.write("".join(f"{k}={v}\n" for k, v in file.items()) if file else summary + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
