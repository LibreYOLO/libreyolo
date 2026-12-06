"""Checks on the dataset YAML itself (``config.*``)."""

from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from typing import Optional

from ...data.utils import parse_names_keys, parse_nc
from ..config import DoctorConfig
from ..report import Finding, Severity
from ..snapshot import DatasetSnapshot
from . import register


@register("config.missing_names")
def check_missing_names(snap: DatasetSnapshot, cfg: DoctorConfig) -> Iterator[Finding]:
    # {a: x} normalizes to no names; config.names_not_contiguous reports it.
    if not snap.names and _names_keys_error(snap) is None:
        yield Finding(
            "config.missing_names",
            Severity.ERROR,
            "The YAML defines no class names ('names' is missing or empty).",
        )


def _names_keys_error(snap: DatasetSnapshot) -> Optional[str]:
    """The loader's error for the raw ``names`` keys, or None when they are valid.

    Reads the raw keys: ``snap.names`` (``normalize_names``) reads ``true``
    as 1 and ``'0'`` as 0 and drops a key such as ``a``, so it cannot show
    these errors.
    """
    raw_names = snap.raw_config.get("names")
    if not isinstance(raw_names, dict):
        return None
    try:
        parse_names_keys(raw_names, snap.yaml_path)
    except ValueError as exc:
        return str(exc)
    return None


@register("config.names_not_contiguous")
def check_names_not_contiguous(
    snap: DatasetSnapshot, cfg: DoctorConfig
) -> Iterator[Finding]:
    error = _names_keys_error(snap)
    if error is not None:
        yield Finding("config.names_not_contiguous", Severity.ERROR, error)


@register("config.invalid_nc")
def check_invalid_nc(snap: DatasetSnapshot, cfg: DoctorConfig) -> Iterator[Finding]:
    raw_nc = snap.raw_config.get("nc")
    if raw_nc is None:
        return
    try:
        parse_nc(raw_nc, snap.yaml_path)
    except ValueError as exc:
        yield Finding("config.invalid_nc", Severity.ERROR, str(exc))


@register("config.nc_names_mismatch")
def check_nc_names_mismatch(
    snap: DatasetSnapshot, cfg: DoctorConfig
) -> Iterator[Finding]:
    raw_nc = snap.raw_config.get("nc")
    if raw_nc is None or not snap.names:
        return
    try:
        nc = parse_nc(raw_nc, snap.yaml_path)
    except ValueError:
        return  # config.invalid_nc reports it
    if _names_keys_error(snap) is not None:
        return  # config.names_not_contiguous reports it, as the loader does
    if nc != len(snap.names):
        yield Finding(
            "config.nc_names_mismatch",
            Severity.ERROR,
            f"nc={nc} but 'names' defines {len(snap.names)} classes.",
            details={"nc": nc, "names": len(snap.names)},
        )


@register("config.missing_split")
def check_missing_split(snap: DatasetSnapshot, cfg: DoctorConfig) -> Iterator[Finding]:
    if not snap.raw_config.get("train"):
        yield Finding(
            "config.missing_split",
            Severity.ERROR,
            "The YAML defines no 'train' split.",
        )
    if not snap.raw_config.get("val"):
        yield Finding(
            "config.missing_split",
            Severity.WARNING,
            "The YAML defines no 'val' split; training cannot be evaluated.",
        )


@register("config.path_not_found")
def check_path_not_found(snap: DatasetSnapshot, cfg: DoctorConfig) -> Iterator[Finding]:
    # Validate every configured entry: with list splits, one good directory
    # must not hide a missing or empty sibling.
    for split_name in ("train", "val", "test"):
        if not snap.raw_config.get(split_name):
            continue
        resolved = snap.config.get(split_name)
        entries = resolved if isinstance(resolved, list) else [resolved]
        missing: list[Path] = []
        empty: list[Path] = []
        for entry in entries:
            if not entry:
                continue
            path = Path(entry)
            if not path.exists():
                missing.append(path)
            elif path.is_dir() and not _contains_images(path):
                empty.append(path)
        if missing:
            yield Finding(
                "config.path_not_found",
                Severity.ERROR,
                f"'{split_name}' path(s) do not exist.",
                split=split_name,
                paths=missing[: cfg.max_examples],
                count=len(missing),
            )
        if empty:
            yield Finding(
                "config.path_not_found",
                Severity.ERROR,
                f"'{split_name}' path(s) exist but contain no images.",
                split=split_name,
                paths=empty[: cfg.max_examples],
                count=len(empty),
            )
        # .txt list entries pass the checks above even when they resolve to
        # zero images (empty file, only comments); catch that via the split.
        split_snap = snap.split(split_name)
        has_records = split_snap is not None and bool(split_snap.records)
        if not has_records and not missing and not empty:
            yield Finding(
                "config.path_not_found",
                Severity.ERROR,
                f"'{split_name}' resolves to no images.",
                split=split_name,
                paths=[Path(e) for e in entries if e][: cfg.max_examples],
            )


def _contains_images(directory: Path) -> bool:
    from ...data.utils import IMG_FORMATS

    return any(
        f.suffix.lower() in IMG_FORMATS for f in directory.rglob("*") if f.is_file()
    )


@register("config.duplicate_names")
def check_duplicate_names(
    snap: DatasetSnapshot, cfg: DoctorConfig
) -> Iterator[Finding]:
    counts = Counter(snap.names.values())
    duplicated = {name: n for name, n in counts.items() if n > 1}
    if duplicated:
        listing = ", ".join(f"'{name}' x{n}" for name, n in sorted(duplicated.items()))
        yield Finding(
            "config.duplicate_names",
            Severity.WARNING,
            f"Multiple class ids share the same name: {listing}.",
            details={"duplicates": duplicated},
        )
