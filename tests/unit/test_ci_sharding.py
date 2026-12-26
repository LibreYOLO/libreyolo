"""Unit tests for tools/ci/shard_pytest.py (CI sharding and OS-compat selection)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SCRIPT_PATH = _REPO_ROOT / "tools" / "ci" / "shard_pytest.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("shard_pytest", _SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_shards_partition_all_unit_tests_disjointly_and_deterministically():
    mod = _load_module()
    all_files = mod.discover_test_files(Path("tests/unit"), repo_root=_REPO_ROOT)
    assert len(all_files) > 100

    for total in (3, 4):
        shards_a = mod.partition_shards(all_files, total, repo_root=_REPO_ROOT)
        shards_b = mod.partition_shards(all_files, total, repo_root=_REPO_ROOT)
        assert shards_a == shards_b
        assert len(shards_a) == total
        assert all(len(s) > 0 for s in shards_a)

        union = [f for s in shards_a for f in s]
        assert len(union) == len(set(union)), "duplicate files across shards"
        assert set(union) == set(all_files), "missing or extra files across shards"


def test_heavy_files_spread_across_different_shards():
    mod = _load_module()
    all_files = mod.discover_test_files(Path("tests/unit"), repo_root=_REPO_ROOT)
    shards = mod.partition_shards(all_files, 4, repo_root=_REPO_ROOT)

    top4 = [
        "tests/unit/test_export_axelera.py",
        "tests/unit/test_axelera_backend.py",
        "tests/unit/test_detr_cpu_export_matrix.py",
        "tests/unit/test_export_axelera_deepcopy.py",
    ]
    shard_of = {
        f: idx
        for idx, shard in enumerate(shards)
        for f in shard
        if f in top4
    }
    assert set(shard_of) == set(top4)
    assert len(set(shard_of.values())) == 4, f"top 4 heaviest files should land on distinct shards: {shard_of}"


def test_os_compat_selects_critical_cross_os_files_and_changed_files():
    mod = _load_module()
    all_files = mod.discover_test_files(Path("tests/unit"), repo_root=_REPO_ROOT)
    selected = set(mod.select_os_compat_files(all_files))

    for required in (
        "tests/unit/test_main_guard.py",
        "tests/unit/test_import_without_torch.py",
        "tests/unit/test_serialization.py",
        "tests/unit/test_untrusted_checkpoints.py",
        "tests/unit/test_export_support.py",
        "tests/unit/test_factory.py",
        "tests/unit/test_dataset_loading.py",
    ):
        assert required in selected, f"{required} missing from OS-compat slice"
    assert any(p.startswith("tests/unit/cli/") for p in selected)
    assert any(p.startswith("tests/unit/doctor/") for p in selected)

    # A changed model test file not in the default slice must be added when passed via changed.
    extra = next(f for f in all_files if f not in selected)
    with_changed = set(mod.select_os_compat_files(all_files, changed={extra}))
    assert extra in with_changed
    assert selected.issubset(with_changed)
