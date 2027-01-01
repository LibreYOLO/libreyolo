"""Unit tests for tools/ci/affected_tests.py and tools/ci/code_map.py (tests of a PR)."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

TOOLS = Path(__file__).resolve().parents[2] / "tools" / "ci"

MODEL = '''"""Model."""
import os

SIZE = 1


class Model:
    """A model."""

    stride = 8

    def predict(self):
        """Predict."""
        return helper()  # comment

    def train(self):
        return 2


def helper():
    return 1
'''
MAP = {
    "libreyolo/model.py::Model.predict": ["tests/unit/test_predict.py", "tests/unit/test_all.py"],
    "libreyolo/model.py::Model.train": ["tests/unit/test_train.py"],
    "libreyolo/model.py::helper": ["tests/unit/test_predict.py"],
}
ALL = ["test_all.py", "test_docs.py", "test_other.py", "test_predict.py", "test_train.py"]
RUNNERS = {"test_predict.py", "test_all.py", "test_train.py"}


@pytest.fixture
def tool(monkeypatch):
    monkeypatch.syspath_prepend(str(TOOLS))
    import affected_tests

    return affected_tests


@pytest.fixture
def repo(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    files = {
        "libreyolo/model.py": MODEL,
        "libreyolo/unknown.py": "def f():\n    return 1\n",
        "libreyolo/data.yaml": "a: 1\n",
        "docs/guide.md": "Guide\n",
        "pyproject.toml": "",
        "tests/unit/cli/conftest.py": "",
        **{f"tests/unit/{name}": "" for name in RUNNERS | {"test_other.py"}},
        "tests/unit/test_docs.py": "open('docs/guide.md')\n",
    }
    for path, text in files.items():
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(text)
    subprocess.run(["git", "init", "-q"], check=True)
    for name in ("user.name", "user.email"):
        subprocess.run(["git", "config", name, "test"], check=True)
    commit()


def commit():
    subprocess.run(["git", "add", "-A"], check=True)
    subprocess.run(["git", "commit", "-qm", "test", "--no-gpg-sign", "--no-verify"], check=True)


@pytest.mark.parametrize(
    "path,old,new,expected",
    [
        ("libreyolo/model.py", "return 2", "return 3", {"test_train.py"}),
        ("libreyolo/model.py", "return helper()", "return 5", {"test_predict.py", "test_all.py"}),
        # Comments, docstrings and added imports change nothing
        ("libreyolo/model.py", "# comment", "# other", set()),
        ("libreyolo/model.py", "Predict.", "Other.", set()),
        ("libreyolo/model.py", "import os", "import os\nimport sys", set()),
        # Code outside functions, and a method that may override another, reach the whole file
        ("libreyolo/model.py", "SIZE = 1", "SIZE = 2", RUNNERS),
        ("libreyolo/model.py", "stride = 8", "stride = 16", RUNNERS),
        ("libreyolo/model.py", "    def train", "    def val(self):\n        pass\n\n    def train", RUNNERS),
        # Files that are not Python go to the tests that name them
        ("docs/guide.md", "Guide", "Other", {"test_docs.py"}),
        ("tests/unit/test_other.py", "", "x = 1", {"test_other.py"}),
        # Nobody knows who uses these
        ("libreyolo/unknown.py", "1", "2", "all"),
        ("libreyolo/data.yaml", "1", "2", "all"),
        ("pyproject.toml", "", "x = 1", "all"),
        ("tests/unit/cli/conftest.py", "", "x = 1", "all"),
    ],
)
def test_selects_the_tests_that_run_the_changed_code(tool, repo, path, old, new, expected):
    Path(path).write_text(Path(path).read_text().replace(old, new, 1))
    commit()
    tests = tool.discover_test_files(Path("tests/unit"))
    code_map = {"commit": "HEAD~1", "tests": [f"tests/unit/{name}" for name in ALL], "functions": MAP}
    selected, reason = tool.affected(code_map, tests)
    assert bool(reason) == (expected == "all")
    assert selected == (set(tests) if expected == "all" else {f"tests/unit/{name}" for name in expected})


def test_a_test_file_that_was_never_recorded_runs(tool, repo):
    tests = tool.discover_test_files(Path("tests/unit"))
    code_map = {"commit": "HEAD", "tests": tests[1:], "functions": MAP}
    assert tool.affected(code_map, tests) == ({tests[0]}, "")


def test_everything_runs_without_a_map(tool, repo, tmp_path, monkeypatch):
    output = tmp_path / "output.txt"
    monkeypatch.setenv("GITHUB_OUTPUT", str(output))
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    monkeypatch.setattr(tool, "ALWAYS", ())
    monkeypatch.setattr(sys, "argv", ["affected_tests.py", "--map", "missing.json"])
    tool.main()
    result = dict(line.split("=", 1) for line in output.read_text().splitlines())
    assert len(result["tests"].split()) == 5
    assert json.loads(result["shards"]) == [1]


def test_the_tests_that_always_run_exist(tool):
    root = TOOLS.parents[1]
    assert [test for test in tool.ALWAYS if not list(root.glob(test))] == []


@pytest.mark.skipif(sys.version_info < (3, 12), reason="sys.monitoring needs Python 3.12")
def test_code_map_records_the_functions_of_each_test_file(tmp_path):
    for name, size in (("one", "parse_imgsz_str('640')"), ("two", "1")):
        (tmp_path / f"test_{name}.py").write_text(
            f"from libreyolo.cli.command_utils import parse_imgsz_str\ndef test(): {size}\n"
        )
    env = {**os.environ, "PYTHONPATH": f"{TOOLS.parents[1]}{os.pathsep}{TOOLS}", "CODE_MAP_DIR": str(tmp_path / "map"), "PYTEST_ADDOPTS": "", "GITHUB_SHA": "abc"}
    for name in ("CODE_MAP_TEST", "PYTEST_XDIST_WORKER", "PYTEST_XDIST_WORKER_COUNT"):
        env.pop(name, None)
    command = [sys.executable, "-m", "pytest", "-q", "-p", "code_map", "-p", "no:cacheprovider", "test_one.py", "test_two.py"]
    subprocess.run(command, cwd=tmp_path, env=env, check=True)
    subprocess.run([sys.executable, str(TOOLS / "code_map.py"), "merge", "map", "map.json"], cwd=tmp_path, env=env, check=True)
    code_map = json.loads((tmp_path / "map.json").read_text())
    assert code_map["commit"] == "abc"
    assert code_map["tests"] == ["test_one.py", "test_two.py"]
    assert code_map["functions"]["libreyolo/cli/command_utils.py::parse_imgsz_str"] == ["test_one.py"]
