"""Records which library functions every unit test file runs, for ``affected_tests.py``.

A pytest plugin for Python 3.12+: ``CODE_MAP_DIR=out PYTHONPATH=tools/ci pytest -p code_map``.
``sys.monitoring`` reports a function once per test file and then costs nothing. Processes
that the tests start are recorded too, through a ``.pth`` file (``code_map.py install``).

    python tools/ci/code_map.py merge out code-map.json
"""

from __future__ import annotations

import atexit
import inspect
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
LIBRARY = str(REPO / "libreyolo") + os.sep
TOOL = 4
_out = None


def _on_start(code, offset):
    if code.co_filename.startswith(LIBRARY) and code.co_flags & inspect.CO_OPTIMIZED:
        path = Path(code.co_filename).relative_to(REPO).as_posix()
        # Written at once: a spawned process may end without running exit handlers
        _out.write(f"{path}::{code.co_qualname.split('.<locals>')[0]}\n")
        _out.flush()
    return sys.monitoring.DISABLE


def _record(test_file: str) -> None:
    global _out
    monitoring = sys.monitoring
    if _out is None:
        monitoring.use_tool_id(TOOL, "code_map")
        monitoring.register_callback(TOOL, monitoring.events.PY_START, _on_start)
        monitoring.set_events(TOOL, monitoring.events.PY_START)
        atexit.register(monitoring.set_events, TOOL, 0)
    else:
        _out.close()
        monitoring.restart_events()
    os.environ["CODE_MAP_TEST"] = test_file
    name = f"{Path(test_file).stem}-{abs(hash(test_file))}-{os.getpid()}.txt"
    _out = open(Path(os.environ["CODE_MAP_DIR"]) / name, "a", encoding="utf-8")
    _out.write(test_file + "\n")


def pytest_configure(config):
    out = Path(os.environ["CODE_MAP_DIR"]).resolve()
    out.mkdir(parents=True, exist_ok=True)
    os.environ["CODE_MAP_DIR"] = str(out)


def pytest_runtest_logstart(nodeid, location):
    # With xdist only the workers run tests
    if os.environ.get("PYTEST_XDIST_WORKER") or "PYTEST_XDIST_WORKER_COUNT" not in os.environ:
        test_file = nodeid.split("::")[0]
        if os.environ.get("CODE_MAP_TEST") != test_file:
            _record(test_file)


def install() -> None:
    """Record in every Python process of this environment that a test starts."""
    import site

    line = (
        "import os, sys; os.environ.get('CODE_MAP_TEST') and "
        f"(sys.path.append({str(Path(__file__).parent)!r}), "
        "__import__('code_map')._record(os.environ['CODE_MAP_TEST']))\n"
    )
    (Path(site.getsitepackages()[-1]) / "code_map.pth").write_text(line)


def merge(folder: str, target: str) -> None:
    """Turn the recordings into the commit, its test files and ``{"path::function": [test files]}``."""
    functions, tests = defaultdict(set), set()
    for recording in Path(folder).rglob("*.txt"):
        test_file, *lines = recording.read_text(encoding="utf-8").splitlines()
        tests.add(test_file)
        for line in lines:
            functions[line].add(test_file)
    code_map = {
        "commit": os.environ["GITHUB_SHA"],
        "tests": sorted(tests),
        "functions": {k: sorted(v) for k, v in sorted(functions.items())},
    }
    Path(target).write_text(json.dumps(code_map))
    print(f"{len(functions)} functions, {len(tests)} test files")


if __name__ == "__main__":
    {"install": install, "merge": merge}[sys.argv[1]](*sys.argv[2:])
