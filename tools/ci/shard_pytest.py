#!/usr/bin/env python3
"""Deterministic pytest file sharding and cross-OS PR test selection for CI.

Zero third-party dependencies so it can run anywhere before or inside ``uv run``.

Two modes:

* ``shard``: partitions every ``test_*.py`` under ``--root`` into ``--total``
  disjoint shards using Longest-Processing-Time-first (LPT) bin packing. Heavy
  files receive explicit weights so no two slow files land on the same shard.
  The union of shards ``1..total`` is guaranteed to equal the complete file set.

* ``os-compat``: selects the high-signal cross-OS compatibility slice (CLI,
  datasets/paths/YAML, checkpoint serialization/untrusted loading, spawn/main
  guard, torch-free subprocess imports, device/backend/export dispatch, core
  factory/results/API) plus any unit test files changed relative to
  ``--base-ref``. Used on pull requests for macOS and Windows runners so PRs get
  fast multi-OS signal while Linux shards run 100% of the unit suite.

Passing ``-- <pytest args...>`` executes ``python -m pytest <files> <args>``
directly without shell quoting differences across bash and PowerShell.
"""

from __future__ import annotations

import argparse
import fnmatch
import subprocess
import sys
from pathlib import Path

# Approximate relative weights (bytes-equivalent) for the slowest unit test
# files so LPT bin-packing spreads them evenly across shards. Any file not
# listed falls back to its file size on disk.
HEAVY_FILE_WEIGHTS: dict[str, int] = {
    "tests/unit/test_export_axelera.py": 400_000,
    "tests/unit/test_axelera_backend.py": 320_000,
    "tests/unit/test_detr_cpu_export_matrix.py": 300_000,
    "tests/unit/test_export_axelera_deepcopy.py": 260_000,
    "tests/unit/test_import_without_torch.py": 220_000,
    "tests/unit/test_rfdetr_compile_readiness.py": 220_000,
    "tests/unit/test_segformer.py": 200_000,
    "tests/unit/test_rfdetr_autobatch_probe.py": 180_000,
    "tests/unit/test_trellis2.py": 180_000,
    "tests/unit/test_grad_accum.py": 160_000,
    "tests/unit/test_instanthmr.py": 160_000,
    "tests/unit/test_swinir.py": 150_000,
    "tests/unit/test_loopdvr.py": 150_000,
    "tests/unit/test_gtr_seg.py": 150_000,
    "tests/unit/test_gtr_sem.py": 130_000,
    "tests/unit/test_riodetrv2.py": 130_000,
    "tests/unit/test_domedetr.py": 130_000,
    "tests/unit/test_yolo9_training_stability.py": 130_000,
    "tests/unit/test_dfine.py": 120_000,
    "tests/unit/test_deim.py": 120_000,
    "tests/unit/test_deimv2.py": 120_000,
    "tests/unit/test_rfdetr.py": 120_000,
    "tests/unit/test_rtdetrv2.py": 120_000,
    "tests/unit/test_rtdetrv4.py": 120_000,
    "tests/unit/test_yolo9.py": 120_000,
    "tests/unit/test_yolonas.py": 120_000,
    "tests/unit/test_rtmdet.py": 110_000,
    "tests/unit/test_ddrnet.py": 110_000,
    "tests/unit/test_pidnet.py": 110_000,
    "tests/unit/test_hrnet.py": 110_000,
    "tests/unit/test_ddp_coordinator.py": 220_000,
    "tests/unit/test_main_guard.py": 150_000,
    "tests/unit/test_ddp_distributed.py": 140_000,
    "tests/unit/test_yolo9_int8_onnx_export.py": 110_000,
    "tests/unit/test_quantize.py": 110_000,
}

# Subdirectories under tests/unit whose tests exercise OS-sensitive paths, CLI
# parsing, filesystem/YAML I/O, or platform diagnostics.
OS_COMPAT_DIRS: tuple[str, ...] = (
    "tests/unit/cli/",
    "tests/unit/data/",
    "tests/unit/doctor/",
)

# Glob patterns (matched against repo-relative POSIX paths) for top-level unit
# test files that exercise OS-specific behavior: multiprocessing spawn,
# subprocesses, filesystem paths/encoding, checkpoint serialization, device
# dispatch (MPS/CoreML/CPU), core factory/results/API, and ONNX/TS portability.
OS_COMPAT_PATTERNS: tuple[str, ...] = (
    "tests/unit/test_main_guard.py",
    "tests/unit/test_import_without_torch.py",
    "tests/unit/test_serialization.py",
    "tests/unit/test_untrusted_checkpoints.py",
    "tests/unit/test_download.py",
    "tests/unit/test_image_cache.py",
    "tests/unit/test_increment_path.py",
    "tests/unit/test_logging.py",
    "tests/unit/test_factory.py",
    "tests/unit/test_model_factory.py",
    "tests/unit/test_results*.py",
    "tests/unit/test_predict_kwargs.py",
    "tests/unit/test_list_batch_predict.py",
    "tests/unit/test_dataset_loading.py",
    "tests/unit/test_*_dataset.py",
    "tests/unit/test_export_support.py",
    "tests/unit/test_export_coreml.py",
    "tests/unit/test_torchscript_device_portable.py",
    "tests/unit/test_backend_postprocess.py",
    "tests/unit/test_backend_validation_adapter.py",
    "tests/unit/test_yolo9_onnx_raw_contract.py",
    "tests/unit/test_validator_device.py",
    "tests/unit/test_ci_sharding.py",
    "tests/unit/test_*macos*.py",
    "tests/unit/test_*windows*.py",
    "tests/unit/test_*platform*.py",
    "tests/unit/test_*mps*.py",
    "tests/unit/test_*coreml*.py",
    "tests/unit/test_*path*.py",
    "tests/unit/test_*device*.py",
    "tests/unit/test_*encoding*.py",
)


def discover_test_files(root: Path, repo_root: Path | None = None) -> list[str]:
    """Return sorted repo-relative POSIX paths for all ``test_*.py`` under ``root``."""
    base = repo_root if repo_root is not None else Path.cwd()
    root_abs = root if root.is_absolute() else (base / root)
    files: list[str] = []
    for path in root_abs.rglob("test_*.py"):
        if not path.is_file():
            continue
        rel = path.relative_to(base).as_posix()
        files.append(rel)
    files.sort()
    return files


def file_weight(rel: str, repo_root: Path | None = None, weights: dict[str, int] | None = None) -> int:
    """Approximate relative run time of a test file."""
    weight_map = HEAVY_FILE_WEIGHTS if weights is None else weights
    if rel in weight_map:
        return weight_map[rel]
    try:
        return max(((repo_root or Path.cwd()) / rel).stat().st_size, 1_000)
    except OSError:
        return 1_000


def partition_shards(
    files: list[str],
    total: int,
    *,
    repo_root: Path | None = None,
    weights: dict[str, int] | None = None,
) -> list[list[str]]:
    """Deterministically partition ``files`` into ``total`` balanced shards (LPT)."""
    if total < 1:
        raise ValueError(f"total shards must be >= 1, got {total}")

    def _weight(rel: str) -> int:
        return file_weight(rel, repo_root, weights)

    ranked = sorted(files, key=lambda rel: (-_weight(rel), rel))
    buckets: list[list[str]] = [[] for _ in range(total)]
    loads: list[int] = [0] * total
    for rel in ranked:
        idx = min(range(total), key=lambda i: (loads[i], i))
        buckets[idx].append(rel)
        loads[idx] += _weight(rel)
    for bucket in buckets:
        bucket.sort()
    return buckets


def _changed_files(base_ref: str, repo_root: Path) -> set[str]:
    """Return POSIX paths added/modified since ``base_ref`` (best-effort)."""
    for rev_spec in (f"{base_ref}...HEAD", f"{base_ref}..HEAD"):
        try:
            proc = subprocess.run(
                ["git", "diff", "--name-only", "--diff-filter=ACMR", rev_spec],
                cwd=str(repo_root),
                capture_output=True,
                text=True,
                check=False,
            )
        except OSError:
            return set()
        if proc.returncode == 0:
            return {
                line.strip().replace("\\", "/")
                for line in proc.stdout.splitlines()
                if line.strip()
            }
    return set()


def select_os_compat_files(
    files: list[str],
    *,
    changed: set[str] | None = None,
) -> list[str]:
    """Select the cross-OS compatibility slice plus any PR-changed test files."""
    selected: list[str] = []
    changed_set = changed or set()
    for rel in files:
        if rel in changed_set:
            selected.append(rel)
            continue
        if any(rel.startswith(prefix) for prefix in OS_COMPAT_DIRS):
            selected.append(rel)
            continue
        if any(fnmatch.fnmatch(rel, pat) for pat in OS_COMPAT_PATTERNS):
            selected.append(rel)
    selected.sort()
    return selected


def _split_cli_args(argv: list[str]) -> tuple[list[str], list[str] | None]:
    if "--" in argv:
        idx = argv.index("--")
        return argv[:idx], argv[idx + 1 :]
    return argv, None


def main(argv: list[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    own_args, pytest_args = _split_cli_args(raw_argv)

    parser = argparse.ArgumentParser(description="CI pytest file sharder & OS-compat selector")
    sub = parser.add_subparsers(dest="mode", required=True)

    p_shard = sub.add_parser("shard", help="Select one balanced shard of unit test files")
    p_shard.add_argument("--root", default="tests/unit", help="Root test directory")
    p_shard.add_argument("--shard", type=int, required=True, help="1-based shard index")
    p_shard.add_argument("--total", type=int, required=True, help="Total number of shards")

    p_shard.add_argument("--files", default="", help="Shard only these files, separated by spaces")

    p_os = sub.add_parser("os-compat", help="Select cross-OS compatibility unit tests (+ PR diff)")
    p_os.add_argument("--root", default="tests/unit", help="Root test directory")
    p_os.add_argument(
        "--base-ref",
        default=None,
        help="Optional git base ref (e.g. origin/dev) whose changed test files are also included",
    )

    args = parser.parse_args(own_args)
    repo_root = Path.cwd()
    all_files = discover_test_files(Path(args.root), repo_root=repo_root)

    if args.mode == "shard":
        if not (1 <= args.shard <= args.total):
            parser.error(f"--shard must be in [1, {args.total}], got {args.shard}")
        shards = partition_shards(args.files.split() or all_files, args.total, repo_root=repo_root)
        selected = shards[args.shard - 1]
    else:
        changed = _changed_files(args.base_ref, repo_root) if args.base_ref else set()
        selected = select_os_compat_files(all_files, changed=changed)

    if pytest_args is None:
        for path in selected:
            print(path)
        return 0

    if not selected:
        print(f"[shard_pytest] No test files selected for mode={args.mode}.", file=sys.stderr)
        return 0

    print(
        f"[shard_pytest] mode={args.mode} selected {len(selected)}/{len(all_files)} test files",
        file=sys.stderr,
        flush=True,
    )
    cmd = [sys.executable, "-m", "pytest", *selected, *pytest_args]
    return subprocess.run(cmd, cwd=str(repo_root)).returncode


if __name__ == "__main__":
    raise SystemExit(main())
