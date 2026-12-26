"""Unit tests for libreyolo.utils.general.increment_path."""

from pathlib import Path

import pytest

from libreyolo.utils.general import increment_path

pytestmark = pytest.mark.unit


def test_free_path_is_returned_unchanged(tmp_path):
    target = tmp_path / "runs" / "exp"
    result = increment_path(target)
    assert result == target
    assert isinstance(result, Path)
    assert not target.exists()  # mkdir defaults to False


def test_accepts_str_and_returns_path(tmp_path):
    result = increment_path(str(tmp_path / "exp"))
    assert result == tmp_path / "exp"
    assert isinstance(result, Path)


def test_exist_ok_reuses_existing_path(tmp_path):
    target = tmp_path / "exp"
    target.mkdir()
    assert increment_path(target, exist_ok=True) == target


def test_existing_directory_gets_counter_from_two(tmp_path):
    (tmp_path / "exp").mkdir()
    assert increment_path(tmp_path / "exp") == tmp_path / "exp2"
    (tmp_path / "exp2").mkdir()
    assert increment_path(tmp_path / "exp") == tmp_path / "exp3"


def test_first_gap_is_used(tmp_path):
    for name in ("exp", "exp2", "exp4"):
        (tmp_path / name).mkdir()
    assert increment_path(tmp_path / "exp") == tmp_path / "exp3"


def test_sep_goes_between_name_and_counter(tmp_path):
    (tmp_path / "exp").mkdir()
    assert increment_path(tmp_path / "exp", sep="_") == tmp_path / "exp_2"
    (tmp_path / "exp_2").mkdir()
    assert increment_path(tmp_path / "exp", sep="_") == tmp_path / "exp_3"


def test_existing_file_keeps_its_extension(tmp_path):
    result_file = tmp_path / "result.json"
    result_file.write_text("{}")
    assert increment_path(result_file) == tmp_path / "result2.json"
    (tmp_path / "result2.json").write_text("{}")
    assert increment_path(result_file) == tmp_path / "result3.json"
    assert increment_path(result_file, sep="-") == tmp_path / "result-2.json"


def test_existing_file_without_extension(tmp_path):
    (tmp_path / "LOG").write_text("")
    assert increment_path(tmp_path / "LOG") == tmp_path / "LOG2"


def test_directory_with_dot_in_name_is_not_split(tmp_path):
    (tmp_path / "run.v1").mkdir()
    assert increment_path(tmp_path / "run.v1") == tmp_path / "run.v12"


def test_mkdir_creates_returned_directory_with_parents(tmp_path):
    target = tmp_path / "a" / "b" / "exp"
    first = increment_path(target, mkdir=True)
    assert first == target and first.is_dir()
    second = increment_path(target, mkdir=True)
    assert second == tmp_path / "a" / "b" / "exp2" and second.is_dir()


def test_mkdir_with_exist_ok_on_existing_directory(tmp_path):
    target = tmp_path / "exp"
    target.mkdir()
    assert increment_path(target, exist_ok=True, mkdir=True) == target
    assert target.is_dir()


def test_counter_has_no_upper_bound(tmp_path):
    (tmp_path / "exp").mkdir()
    for n in range(2, 1200):
        (tmp_path / f"exp{n}").mkdir()
    result = increment_path(tmp_path / "exp")
    assert result == tmp_path / "exp1200"
    assert not result.exists()


def test_mkdir_reserves_the_directory_instead_of_trusting_a_check(tmp_path, monkeypatch):
    """Two callers that both saw the name as free still get separate directories."""
    # A stale "does it exist?" answer is what a concurrent caller would see.
    monkeypatch.setattr(Path, "exists", lambda self: False)
    first = increment_path(tmp_path / "predict", mkdir=True)
    second = increment_path(tmp_path / "predict", mkdir=True)
    assert (first, second) == (tmp_path / "predict", tmp_path / "predict2")
    assert first.is_dir() and second.is_dir()


def test_concurrent_mkdir_calls_get_distinct_directories(tmp_path):
    import threading

    workers = 16
    barrier = threading.Barrier(workers)
    claimed = []

    def claim():
        barrier.wait()
        claimed.append(increment_path(tmp_path / "predict", mkdir=True))

    threads = [threading.Thread(target=claim) for _ in range(workers)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(set(claimed)) == workers
    assert all(path.is_dir() for path in claimed)


def _symlink(path: Path, target: Path, *, target_is_directory: bool = False) -> Path:
    try:
        path.symlink_to(target, target_is_directory=target_is_directory)
    except OSError as exc:
        pytest.skip(f"symlinks unavailable: {exc}")
    return path


def _broken_symlink(path: Path) -> Path:
    _symlink(path, path.with_name(path.name + ".missing-target"))
    assert path.is_symlink() and not path.exists()
    return path


def test_broken_symlink_file_is_not_a_free_path(tmp_path):
    _broken_symlink(tmp_path / "result.json")
    assert increment_path(tmp_path / "result.json") == tmp_path / "result2.json"


def test_broken_symlink_directories_are_not_free_paths(tmp_path):
    _broken_symlink(tmp_path / "exp")
    _broken_symlink(tmp_path / "exp2")
    assert increment_path(tmp_path / "exp") == tmp_path / "exp3"


def test_mkdir_skips_broken_symlink(tmp_path):
    _broken_symlink(tmp_path / "exp")
    result = increment_path(tmp_path / "exp", mkdir=True)
    assert result == tmp_path / "exp2"
    assert result.is_dir()


def test_live_symlink_to_dotted_directory_is_not_split(tmp_path):
    real_dir = tmp_path / "real"
    real_dir.mkdir()
    _symlink(tmp_path / "run.v1", real_dir, target_is_directory=True)
    assert increment_path(tmp_path / "run.v1") == tmp_path / "run.v12"
