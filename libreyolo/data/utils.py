"""
Data utilities for LibreYOLO.

Provides dataset auto-download, path resolution, and configuration loading.

Supports YAML configs with:
- Directory paths (e.g., val: images/val)
- Text file paths (e.g., val: val2017.txt)
- COCO JSON annotation paths (e.g., annotations: {val: annotations/val.json})
- List paths (e.g., val: [path1, path2])
- Python download scripts
"""

import logging
import os
import shutil
import tempfile
import zipfile
from pathlib import Path, PurePath
from typing import Dict, List, Optional, Union
from urllib.parse import urlparse

import requests
import yaml
from tqdm import tqdm

from ..utils.hf_hub import apply_hf_endpoint, hf_unreachable_hint

logger = logging.getLogger(__name__)

# Default datasets directory (can be overridden via environment variable)
DATASETS_DIR = Path(os.getenv("LIBREYOLO_DATASETS_DIR", Path.home() / "datasets"))

# Built-in datasets directory (shipped with package)
BUILTIN_DATASETS_DIR = Path(__file__).parent.parent / "config" / "datasets"

# Supported image extensions
IMG_FORMATS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".gif",
    ".tif",
    ".tiff",
    ".webp",
    ".pfm",
}


def polygon_to_cxcywh(coords: list[float]) -> tuple[float, float, float, float]:
    """Derive normalized cxcywh bounding box from polygon vertices."""
    xs = coords[0::2]
    ys = coords[1::2]
    cx = (min(xs) + max(xs)) / 2
    cy = (min(ys) + max(ys)) / 2
    w = max(xs) - min(xs)
    h = max(ys) - min(ys)
    return cx, cy, w, h


def resolve_dataset_yaml(data: str) -> Path:
    """
    Resolve a dataset YAML path.

    Searches in the following order:
    1. Exact path (if exists)
    2. Current working directory
    3. Built-in datasets directory (libreyolo/config/datasets/)

    Args:
        data: Dataset name (e.g., "coco8.yaml") or path to YAML file.

    Returns:
        Resolved Path to the YAML file.

    Raises:
        FileNotFoundError: If the dataset YAML cannot be found.
    """
    data_path = Path(data)

    # 1. Check if it's an absolute path that exists
    if data_path.is_absolute() and data_path.exists():
        return data_path

    # 2. Check current working directory
    if data_path.exists():
        return data_path.resolve()

    # 3. Add .yaml extension if not present
    if not data.endswith((".yaml", ".yml")):
        data = f"{data}.yaml"
        data_path = Path(data)

    # 4. Check current working directory again with extension
    if data_path.exists():
        return data_path.resolve()

    # 5. Check built-in datasets directory
    builtin_path = BUILTIN_DATASETS_DIR / data_path.name
    if builtin_path.exists():
        return builtin_path

    # Also try without .yaml for directory-style names
    builtin_path_alt = BUILTIN_DATASETS_DIR / f"{data_path.stem}.yaml"
    if builtin_path_alt.exists():
        return builtin_path_alt

    raise FileNotFoundError(
        f"Dataset '{data}' not found. Searched in:\n"
        f"  - {Path.cwd()}\n"
        f"  - {BUILTIN_DATASETS_DIR}\n"
        f"Available built-in datasets: {list_builtin_datasets()}"
    )


def list_builtin_datasets() -> list:
    """List all built-in dataset configurations."""
    if not BUILTIN_DATASETS_DIR.exists():
        return []
    return [f.stem for f in BUILTIN_DATASETS_DIR.glob("*.yaml")]


def get_img_files(path: Union[str, Path, List], prefix: str = "", *, formats=None) -> List[Path]:
    """
    Get list of image files from various input formats.

    Supports:
    1. Directory path - recursively finds all images
    2. Text file (.txt) - reads paths line by line
    3. List of paths - processes each element

    Args:
        path: Directory path, .txt file path, or list of paths.
        prefix: Optional prefix to prepend to relative paths.

    Returns:
        List of resolved Path objects to image files.

    Raises:
        FileNotFoundError: If path doesn't exist.
        ValueError: If no valid images found.
    """
    formats = IMG_FORMATS if formats is None else formats
    if isinstance(path, list):
        # Handle list of paths recursively
        img_files = []
        for p in path:
            img_files.extend(get_img_files(p, prefix, formats=formats))
        return img_files

    path = Path(path)

    # Apply prefix if path is relative
    if prefix and not path.is_absolute():
        path = Path(prefix) / path

    if path.is_dir():
        # Directory: recursively find all images
        img_files = []
        for ext in formats:
            img_files.extend(path.rglob(f"*{ext}"))
            img_files.extend(path.rglob(f"*{ext.upper()}"))
        return sorted(set(img_files))

    elif path.suffix.lower() == ".txt":
        # Text file: read paths line by line
        if not path.exists():
            raise FileNotFoundError(f"Image list file not found: {path}")

        img_files = []
        with open(path, "r") as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#"):
                    # Handle relative paths in txt file
                    img_path = Path(line)
                    if not img_path.is_absolute():
                        # Relative to txt file's parent directory
                        img_path = path.parent / img_path
                    if img_path.suffix.lower() in formats:
                        img_files.append(img_path)
        return sorted(img_files)

    elif path.suffix.lower() in formats:
        # Single image file
        if not path.exists():
            raise FileNotFoundError(f"Image file not found: {path}")
        return [path]

    elif not path.exists():
        # A missing image directory (a dataset that was never downloaded, or
        # a typo in the data yaml) used to fall through to the error below.
        raise FileNotFoundError(f"Image directory not found: {path}")

    else:
        raise ValueError(f"Unsupported path format: {path}")


def img2label_paths(img_paths: List[Path]) -> List[Path]:
    """
    Convert image paths to corresponding label paths.

    Convention:
    - Replace 'images' with 'labels' in path
    - Change extension to '.txt'

    Args:
        img_paths: List of image file paths.

    Returns:
        List of corresponding label file paths.

    Example:
        >>> img_paths = [Path("/data/images/train/001.jpg")]
        >>> label_paths = img2label_paths(img_paths)
        >>> print(label_paths)  # [Path("/data/labels/train/001.txt")]
    """
    label_paths = []
    for img_path in img_paths:
        # Convert path to string for replacement
        path_str = str(img_path)

        # Replace an 'images' path segment with 'labels'. Anchor on path
        # separators so only a whole ``images`` directory component is rewritten
        # (e.g. ``/data/images_old/x`` must NOT become ``/data/labels_old/x``).
        for sep in (os.sep, "/", "\\"):
            # Interior segment: /images/ -> /labels/
            path_str = path_str.replace(f"{sep}images{sep}", f"{sep}labels{sep}")
            # Trailing segment: .../images -> .../labels (end of string only)
            suffix = f"{sep}images"
            if path_str.endswith(suffix):
                path_str = path_str[: -len(suffix)] + f"{sep}labels"

        # Change extension to .txt
        label_path = Path(path_str).with_suffix(".txt")
        label_paths.append(label_path)

    return label_paths


def replace_images_dir(path: Union[str, PurePath], target_dir: str) -> PurePath:
    """Replace the last directory named exactly ``images`` with ``target_dir``.

    Dense targets (semantic masks, depth, flow, edge and normal maps) mirror
    the images tree this way. Only a whole directory component matches, so
    ``images_v2/`` and a file named ``images_0001.png`` are kept, and an outer
    ``images`` directory is left alone when a nested one exists. Without an
    ``images`` directory the path is returned unchanged.

    A ``str`` is returned as a :class:`~pathlib.Path`; any other path keeps
    its type, so a ``PureWindowsPath`` stays one on POSIX.
    """
    path = Path(path) if isinstance(path, str) else path
    parts = list(path.parts)
    for index in range(len(parts) - 2, -1, -1):
        if parts[index] == "images":
            parts[index] = target_dir
            return type(path)(*parts)
    return path


def is_same_file(a: PurePath, b: PurePath) -> bool:
    """Return whether ``a`` and ``b`` name the same file.

    Equal paths always match. Different paths match when both exist and
    resolve to one file: a case-only difference on a case-insensitive file
    system, a symlink, or a hard link.
    """
    if a == b:
        return True
    try:
        return os.path.samefile(a, b)
    except OSError:
        return False


def reject_self_target(img_path: PurePath, target: PurePath, target_dir: str) -> PurePath:
    """Return ``target``, or raise if it is the image file itself.

    A required dense target resolves to its own image, for example, when the
    image path has no ``images`` directory and the target keeps the image's
    name and extension, or when the target is a link to the image or differs
    only in case on a case-insensitive file system. Reading the image as its
    target would silently corrupt training and validation.

    Raises:
        FileNotFoundError: If ``target`` and ``img_path`` are the same file.
    """
    if is_same_file(img_path, target):
        raise FileNotFoundError(
            f"The target for image {img_path} resolves to the image itself "
            f"({target}). Each target needs its own file, under the "
            f"'{target_dir}' directory that mirrors the 'images' directory."
        )
    return target


def normalize_classes_field(
    classes: Optional[Union[List[int], str]],
) -> Optional[List[int]]:
    """Normalize and validate a ``classes=`` field to a clean int list.

    Accepts ``None``, a list of ids, or a comma-separated string (CLI
    convenience, matching how ``device="0,1"`` is written), e.g. ``"0,3,5"``.
    Raises on an empty list, a negative id, or a duplicate id -- the same
    checks regardless of entry point, so a malformed value (a typo'd CLI
    string, an empty list, a corrupted checkpoint's saved training config)
    fails loudly here instead of silently building an empty or wrong remap
    later in ``build_class_remap``. Shared by ``TrainConfig`` and
    ``ValidationConfig`` so ``classes=`` is validated the same way whether it
    was given directly or auto-inherited from a checkpoint.
    """
    if classes is None:
        return None
    if isinstance(classes, str):
        classes = [c for c in classes.split(",") if c.strip()]
    parsed = [int(c) for c in classes]
    if not parsed:
        raise ValueError("classes must be a non-empty list when given")
    if any(c < 0 for c in parsed):
        raise ValueError(f"classes must be non-negative ids, got {parsed}")
    if len(set(parsed)) != len(parsed):
        raise ValueError(f"classes must not contain duplicates, got {parsed}")
    return parsed


def build_class_remap(
    classes: Optional[List[int]], single_cls: bool = False
) -> Optional[Dict[int, int]]:
    """Build the ``{orig_id: new_id}`` mapping for training on a class
    subset. ``None`` when ``classes`` is ``None`` (no filtering).

    Without ``single_cls``, every kept id maps to itself: original class ids
    are preserved (not compacted to a contiguous range), so a checkpoint
    trained this way stays interchangeable with the full dataset's ids --
    external tools (a standard COCO-style evaluator, an exported ONNX model
    read by raw index, a person who knows "id 7 = train") need no
    translation layer. The cost is that the head still covers every index up
    to the highest kept id; slots for ids below it that were not requested
    simply never receive positive supervision, the same as a class with zero
    occurrences in an ordinary dataset.

    With ``single_cls``, every kept id maps to ``0`` instead: classes filters
    which boxes count at all, single_cls then collapses the kept ones to one
    merged class -- that direction is an intentional, explicit remap in
    either case. Shared by ``load_data_config`` and by the ``data_dir=`` (no
    dataset yaml) training path, which has no ``load_data_config`` call to
    derive it from.
    """
    if classes is None:
        return None
    ordered = sorted(set(int(c) for c in classes))
    if single_cls:
        return {orig_id: 0 for orig_id in ordered}
    return {orig_id: orig_id for orig_id in ordered}


def load_data_config(
    data: str,
    autodownload: bool = True,
    allow_scripts: bool = False,
    *,
    single_cls: bool = False,
    classes: Optional[List[int]] = None,
    validate_classes: bool = True,
) -> Dict:
    """
    Load dataset configuration from YAML file.

    Supports YAML formats:
    - Directory paths: train/val point to directories (e.g., "images/train")
    - File list paths: train/val can be .txt files (e.g., "train2017.txt")
    - Native COCO JSON annotations via annotations: {train: "...", val: "..."}

    If the dataset doesn't exist locally and a download URL/script is specified
    in the YAML, it will be automatically downloaded.

    Args:
        data: Dataset name (e.g., "coco8") or path to YAML file.
        autodownload: Whether to auto-download missing datasets.
        allow_scripts: Whether to allow execution of Python download scripts
            embedded in YAML configs. When False, only URL-based downloads are
            permitted and script-based downloads are skipped with a warning.
        single_cls: Return a one-class detection view while retaining the source
            class names privately for native COCO category mapping.
        classes: Train on only these original dataset class ids. Ids are
            kept as-is, not compacted to a contiguous range, so predictions
            stay directly comparable to the original dataset/checkpoint
            numbering. ``nc``/``names`` are left untouched (the head still
            covers every index up to the highest kept id); ``_class_remap``
            (``{orig_id: orig_id}`` for kept ids) is returned in the config
            for callers to thread into label parsers, which drop boxes for
            ids not present. Source annotations are untouched. Combined with
            ``single_cls``, the kept classes collapse to one merged class
            (``{orig_id: 0}``) instead.
        validate_classes: Check the class fields before any download and
            before the ``single_cls``/``classes`` overrides: the keys of a
            ``names`` mapping must be the class ids ``0..N-1``, returned as
            ints (see ``parse_names_keys``), then ``nc`` must match the number
            of ``names`` when the YAML declares both. Only tools that inspect
            broken YAMLs (LibreDoctor) turn it off; ``names`` is then returned
            as written.

    Raises:
        FileNotFoundError: If the dataset YAML cannot be found.
        ValueError: If the configuration is invalid, including, when
            ``validate_classes`` is set, ``names`` keys that are not the
            class ids ``0..N-1`` (see ``parse_names_keys``), or an ``nc``
            that is not a whole number (see ``parse_nc``) or differs from the
            number of ``names``.

    Returns:
        Dictionary with dataset configuration including:
        - path: Dataset root path
        - train/val/test: Resolved paths (directory or .txt file)
        - {split}_img_files: List of resolved image paths (when discoverable;
          not set for a split with a COCO JSON, which lists its own images)
        - {split}_label_files: List of resolved label paths (same rule)
        - {split}_annotation_file: Resolved COCO JSON path (when configured)
        - names: Class names list, or dict keyed by int class id
        - nc: Number of classes

    Example:
        >>> config = load_data_config("coco8")
        >>> print(config["train"])  # Path to training images
    """
    # Resolve YAML path
    yaml_path = resolve_dataset_yaml(data)

    # Load YAML
    with open(yaml_path, "r") as f:
        config = yaml.safe_load(f)

    if validate_classes:
        # Keys first: with names {0: a, 2: c} the nc count is not the cause.
        if isinstance(config, dict) and isinstance(config.get("names"), dict):
            config["names"] = parse_names_keys(config["names"], yaml_path)
        _check_nc_matches_names(config, yaml_path)

    from ..utils.event_histogram import validate_input_profile
    profile = validate_input_profile(config.get("input_profile"))
    if profile is not None:
        if config.get("channels", 2) != 2:
            raise ValueError("Event histogram datasets require channels: 2")
        if config.get("annotations"):
            raise ValueError("Event histogram datasets currently use YOLO text labels")

    # Resolve dataset root path
    dataset_path = _resolve_dataset_path(config, yaml_path)
    config["path"] = str(dataset_path)
    config["yaml_file"] = str(yaml_path)

    # Check if dataset exists, download if needed
    if autodownload:
        config = check_dataset(config, yaml_path, allow_scripts=allow_scripts)

    # A split with a COCO JSON lists its own images; its image root can be a
    # large shared folder, so it is not scanned (#1078).
    _resolve_coco_annotation_paths(config, dataset_path)

    # Resolve train/val/test paths and pre-compute image lists when possible.
    for split in ("train", "val", "test"):
        if split in config and config[split]:
            split_value = config[split]

            if isinstance(split_value, list):
                split_path = [
                    str(path if Path(path).is_absolute() else dataset_path / path)
                    for path in split_value
                ]
                config[split] = split_path
            else:
                split_path_obj = Path(split_value)
                split_path = (
                    split_path_obj
                    if split_path_obj.is_absolute()
                    else dataset_path / split_path_obj
                )
                config[split] = str(split_path)

            if config.get(f"{split}_annotation_file"):
                if not isinstance(split_path, list) and not Path(split_path).exists():
                    logger.warning(
                        "Image directory for COCO split '%s' not found at %s "
                        "(dataset root %s, from %s).",
                        split,
                        split_path,
                        dataset_path,
                        yaml_path,
                    )
                continue

            img_files = []
            try:
                img_files = get_img_files(split_path, formats={".npy"} if profile else None)
                if img_files:
                    config[f"{split}_img_files"] = img_files
                    config[f"{split}_label_files"] = img2label_paths(img_files)
            except (FileNotFoundError, ValueError) as e:
                # Split path doesn't exist yet or contains no supported images.
                search_error = e
            else:
                search_error = None
            if not img_files:
                logger.warning(
                    "No images found for split '%s' at %s (dataset root %s, from %s)%s",
                    split,
                    split_path,
                    dataset_path,
                    yaml_path,
                    f": {search_error}" if search_error else ".",
                )

    # Keep 'root' for backward compatibility
    config["root"] = str(dataset_path)

    if classes is not None:
        ordered = sorted(set(int(c) for c in classes))
        declared_nc = config.get("nc")
        if declared_nc is not None and any(c >= int(declared_nc) for c in ordered):
            raise ValueError(
                f"classes={ordered} contains an id outside this dataset's "
                f"declared nc={declared_nc}"
            )
        config["_class_remap"] = build_class_remap(ordered, single_cls=single_cls)
        if single_cls:
            # Collapsing to one merged class is still an explicit remap;
            # stash the originals the same way plain single_cls does below.
            config["_original_names"] = config.get("names")
            config["_original_nc"] = config.get("nc")
            config["nc"] = 1
            config["names"] = {0: "object"}
        # Without single_cls, nc/names are left exactly as declared: classes=
        # keeps original dataset class ids, it does not compact them, so
        # there is nothing to override here -- only which boxes reach the
        # loss changes, threaded separately via _class_remap.
    elif single_cls:
        config["_original_names"] = config.get("names")
        config["_original_nc"] = config.get("nc")
        config["nc"] = 1
        config["names"] = {0: "object"}

    return config


def parse_nc(nc: object, yaml_path: str | os.PathLike) -> int:
    """Read a dataset YAML's ``nc`` as a class count.

    YAML can deliver ``nc`` as a non-negative int, a whole-number float
    (``2.0``) or a string of decimal digits (``'2'``, ``' 2 '``); each is read
    as that count. The value itself is not changed: callers keep ``nc`` as
    written and use the result only to compare or to range over classes.

    Raises:
        ValueError: If ``nc`` is a bool, negative, fractional, inf or nan, a
            non-numeric string or any other type. The message names
            ``yaml_path``.
    """
    count = None
    if isinstance(nc, bool):
        pass  # bool is an int subclass, but `nc: true` is not a class count.
    elif isinstance(nc, int):
        count = nc
    elif isinstance(nc, float) and nc.is_integer():  # False for inf and nan
        count = int(nc)
    elif isinstance(nc, str) and nc.strip().isdecimal():
        try:
            count = int(nc)
        except ValueError:  # past Python's int-from-string digit limit
            pass
    if count is None or count < 0:
        raise ValueError(
            f"Dataset YAML {yaml_path} declares nc={nc!r}, which is not a whole "
            "number of classes."
        )
    return count


def resolve_dataset_nc(config: dict, fallback: int) -> int:
    """Return a loaded dataset config's class count.

    An explicit ``nc`` wins and is read by ``parse_nc`` (``0`` is a valid
    count; ``nc: null`` counts as absent). Without it, the number of
    ``names`` when they are a list, tuple or dict. Otherwise ``fallback``
    (the model's class count). ``single_cls`` needs nothing here:
    ``load_data_config`` already sets ``nc: 1`` for it.

    Raises:
        ValueError: If ``nc`` is not a whole number of classes (see ``parse_nc``).
    """
    nc = config.get("nc")
    if nc is not None:
        return parse_nc(nc, config.get("yaml_file"))
    names = config.get("names")
    if isinstance(names, (list, tuple, dict)):
        return len(names)
    return fallback


def parse_names_keys(names: dict, yaml_path: str | os.PathLike) -> dict[int, object]:
    """Read a dataset YAML's ``names`` mapping as class ids ``0..N-1``.

    Class ids are zero-indexed and contiguous. A key may be an int or a string
    of decimal digits (``'0'``, ``' 1 '``), read as that id. The result maps
    each id, as an int and in id order, to its value as written; ``{}`` is a
    valid empty project.

    Raises:
        ValueError: If a key is a bool, a float, a non-digit string or any
            other type, if two keys read as the same id (``0`` and ``'0'``),
            or if the ids are not exactly ``0..N-1``. The message names
            ``yaml_path``.
    """
    by_id: dict[int, object] = {}
    raw_key_of: dict[int, object] = {}
    for key, value in names.items():
        class_id = None
        if isinstance(key, bool):
            pass  # bool is an int subclass, but `true: a` is not a class id.
        elif isinstance(key, int):
            class_id = key
        elif isinstance(key, str) and key.strip().isdecimal():
            try:
                class_id = int(key)
            except ValueError:  # past Python's int-from-string digit limit
                pass
        if class_id is None:
            raise ValueError(
                f"Dataset YAML {yaml_path} has 'names' key {key!r}, which is not "
                "a class id; class ids are zero-indexed, contiguous integers."
            )
        if class_id in raw_key_of:
            raise ValueError(
                f"Dataset YAML {yaml_path} has 'names' keys "
                f"{raw_key_of[class_id]!r} and {key!r}, which are the same class "
                f"id {class_id}; class ids are zero-indexed and contiguous."
            )
        raw_key_of[class_id] = key
        by_id[class_id] = value
    expected = set(range(len(by_id)))
    if set(by_id) != expected:
        missing = sorted(expected - set(by_id))
        unexpected = sorted(set(by_id) - expected)
        raise ValueError(
            f"Dataset YAML {yaml_path} has 'names' keys that are not the class "
            f"ids 0..{len(by_id) - 1}; class ids are zero-indexed and contiguous: "
            f"missing {missing}, unexpected {unexpected}."
        )
    return {class_id: by_id[class_id] for class_id in sorted(by_id)}


def _check_nc_matches_names(config: object, yaml_path: Path) -> None:
    """Raise if a dataset YAML declares an ``nc`` that disagrees with ``names``.

    Skipped when the YAML root is not a mapping, when ``nc`` or ``names`` is
    omitted, or when ``names`` is not a list, tuple or dict. ``nc`` is read
    by ``parse_nc``; ``nc: 0`` with ``names: []`` is a valid empty project.
    """
    if not isinstance(config, dict):
        return
    nc = config.get("nc")
    names = config.get("names")
    if nc is None or not isinstance(names, (list, tuple, dict)):
        return
    count = parse_nc(nc, yaml_path)
    if count != len(names):
        raise ValueError(
            f"Dataset YAML {yaml_path} declares nc={count} but 'names' has "
            f"{len(names)}; nc must equal the number of names."
        )


def _resolve_coco_annotation_paths(config: Dict, dataset_path: Path) -> None:
    annotations = config.get("annotations")
    if annotations is None:
        return
    if not isinstance(annotations, dict):
        raise ValueError(
            "Dataset 'annotations' must map split names to COCO JSON paths, "
            "for example: annotations: {train: annotations/train.json}"
        )

    for split in ("train", "val", "test"):
        annotation_path = annotations.get(split)
        if not annotation_path:
            continue
        path = Path(annotation_path)
        if not path.is_absolute():
            path = dataset_path / path
        config[f"{split}_annotation_file"] = str(path)


def get_coco_annotation_file(config: Dict, split: str) -> Optional[str]:
    """Return the resolved COCO JSON path for a split, if configured."""
    annotation_file = config.get(f"{split}_annotation_file")
    return str(annotation_file) if annotation_file else None


def get_coco_image_dir(config: Dict, split: str, default: str) -> str:
    """Return the resolved image root to pair with a configured COCO JSON file."""
    split_path = config.get(split)
    if isinstance(split_path, list):
        raise ValueError(
            "Native COCO JSON loading expects one image directory per split; "
            f"got a list for '{split}'."
        )
    if Path(str(split_path)).suffix.lower() == ".txt":
        raise ValueError(
            "Native COCO JSON loading expects an image directory, not an image "
            f"list file for '{split}'."
        )
    return str(split_path) if split_path else default


def resolve_default_coco_image_dir(data_path: Path | str, split: str, json_file: str) -> str:
    """Return the default COCO image directory for a split and JSON filename."""
    data_path = Path(data_path)
    split_name = f"{split}2017" if f"{split}2017" in Path(json_file).name else split
    if (data_path / "images" / split_name).exists():
        return f"images/{split_name}"
    return split_name


def _resolve_dataset_path(config: Dict, yaml_path: Path) -> Path:
    """Resolve the dataset root path from config.

    A relative ``path`` in a user's own YAML (including ``.`` and ``./sub``)
    means "relative to the folder this YAML is in", as in the Ultralytics
    format. Bundled YAMLs (``coco8.yaml`` and friends) live inside the package,
    so their relative ``path`` names a folder under ``DATASETS_DIR`` instead,
    which is also where they auto-download.
    """
    if not config.get("path"):
        # Use YAML file's parent directory
        return yaml_path.parent.resolve()

    path = Path(config["path"]).expanduser()
    if path.is_absolute():
        return path

    datasets_path = DATASETS_DIR / path
    yaml_relative = (yaml_path.parent / path).resolve()

    if _is_builtin_yaml(yaml_path):
        if datasets_path.exists() or not yaml_relative.exists():
            return datasets_path
        return yaml_relative

    # User YAML: its own folder wins.
    if yaml_relative.exists():
        return yaml_relative
    # Backward compatibility: a named folder already under DATASETS_DIR.
    if datasets_path.exists():
        return datasets_path
    # Nothing on disk yet: a downloadable dataset lands in DATASETS_DIR,
    # anything else is reported against the YAML's folder.
    return datasets_path if config.get("download") else yaml_relative


def _is_builtin_yaml(yaml_path: Path) -> bool:
    try:
        Path(yaml_path).resolve().relative_to(BUILTIN_DATASETS_DIR.resolve())
        return True
    except ValueError:
        return False


def check_dataset(
    config: Dict, yaml_path: Path | None = None, allow_scripts: bool = False
) -> Dict:
    """
    Check if dataset exists, download if missing and URL/script is provided.

    Supports:
    - URL downloads (ZIP files)
    - Python script execution (multiline download scripts, requires allow_scripts=True)

    Args:
        config: Dataset configuration dictionary.
        yaml_path: Path to the YAML file (for script context).
        allow_scripts: Whether to allow execution of Python download scripts.
            When False, script-based downloads are skipped with a warning.

    Returns:
        Updated configuration with resolved paths.
    """
    dataset_path = Path(config["path"])

    # Check if dataset exists by looking for train/val paths
    exists = False
    for split in ("train", "val"):
        if split in config and config[split]:
            split_values = config[split]
            if not isinstance(split_values, list):
                split_values = [split_values]
            for split_value in split_values:
                split_path = Path(split_value)
                if not split_path.is_absolute():
                    split_path = dataset_path / split_path
                # Check if it's a directory with contents or a .txt file that exists
                if split_path.is_dir() and any(split_path.iterdir()):
                    exists = True
                    break
                elif split_path.is_file():
                    exists = True
                    break
            if exists:
                break

    if exists:
        return config

    # Dataset doesn't exist, check for download URL/script
    download_spec = config.get("download")
    if not download_spec:
        logger.warning(
            "Dataset not found at %s and no download specified.", dataset_path
        )
        return config

    logger.info("Dataset not found at %s", dataset_path)

    # Check if download is a Python script (multiline or contains Python code)
    if _is_python_script(download_spec):
        if not allow_scripts:
            logger.warning(
                "Dataset YAML contains a Python download script but "
                "allow_scripts=False. Skipping script execution. "
                "Pass allow_scripts=True to load_data_config() to enable."
            )
            return config

        logger.info("Executing embedded download script from %s", yaml_path or "config")
        _execute_download_script(download_spec, config, yaml_path)
    else:
        # Treat as URL
        download_dataset(download_spec, dataset_path)

    return config


def _is_python_script(download_spec: str) -> bool:
    """Check if download specification is a Python script.

    Only explicit HTTP(S) URLs are treated as data downloads. Everything else
    is treated as executable script content and therefore subject to the
    ``allow_scripts`` gate.
    """
    stripped = download_spec.strip()
    parsed = urlparse(stripped)
    if parsed.scheme in {"http", "https"}:
        return False
    return True


def _execute_download_script(
    script: str, config: Dict, yaml_path: Path | None = None
) -> None:
    """
    Execute a Python download script.

    The script has access to:
    - yaml: The full config dict
    - path: The dataset root path
    - Path: pathlib.Path class

    Args:
        script: Python code to execute.
        config: Dataset configuration.
        yaml_path: Path to YAML file.
    """
    logger.info("Executing download script...")

    # Map common YOLO dataset-script helper imports to LibreYOLO equivalents.
    script = script.replace(
        "from ultralytics.utils.downloads import download",
        "from libreyolo.data.utils import download",
    )
    script = script.replace(
        "from ultralytics.utils import ASSETS_URL",
        "from libreyolo.data.utils import ASSETS_URL",
    )

    # Create execution context with useful variables
    context = {
        "yaml": config,
        "path": Path(config["path"]),
        "yaml_file": yaml_path,
        "Path": Path,
        "os": os,
    }

    try:
        exec(script, context)
        logger.info("Download script completed.")
    except Exception as e:
        logger.warning("Download script failed: %s", e)
        raise


def download_dataset(url: str, dest: Path) -> None:
    """
    Download and extract a dataset from URL.

    Supports:
    - ZIP files (http/https URLs ending in .zip)
    - Hugging Face datasets (huggingface.co URLs)

    Args:
        url: Download URL.
        dest: Destination directory.
    """
    logger.info("Downloading dataset from %s...", url)

    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)

    # Handle different URL types
    if url.startswith("http"):
        if url.endswith(".zip"):
            _download_and_extract_zip(url, dest)
        else:
            # Assume it's a direct download or HF dataset
            _download_and_extract_zip(url, dest)
    else:
        raise ValueError(f"Unsupported download URL format: {url}")

    logger.info("Dataset extracted to %s", dest)


def _merge_into(src: Path, dst: Path, root: Optional[Path] = None) -> None:
    """Move ``src``'s contents into ``dst`` without deleting or overwriting anything.

    Never follows symlinks in ``dst`` and never writes outside ``root``
    (the top-level destination), so a download cannot escape the dataset
    folder through an existing link.
    """
    root = (root or dst).resolve()
    if not src.is_dir() or src.is_symlink():
        return
    dst.mkdir(parents=True, exist_ok=True)
    for item in src.iterdir():
        target = dst / item.name
        if target.is_symlink():
            logger.warning("Skipping %s: the destination is a symlink.", target)
            continue
        if not target.resolve().is_relative_to(root):
            logger.warning("Skipping %s: it resolves outside %s.", target, root)
            continue
        if item.is_symlink():
            logger.warning("Skipping %s: symlinks in downloaded archives are ignored.", item.name)
            continue
        if not target.exists():
            shutil.move(str(item), str(target))
        elif item.is_dir() and target.is_dir():
            _merge_into(item, target, root)
        else:
            logger.warning("Keeping existing %s; not overwritten by the download.", target)


def _safe_archive_root(name: str) -> bool:
    """A ZIP root folder name that cannot point outside the extraction folder."""
    return (
        name not in ("", ".", "..")
        and "\\" not in name
        and ":" not in name
        and not Path(name).is_absolute()
        and len(Path(name).parts) == 1
    )


def _download_and_extract_zip(url: str, dest: Path) -> None:
    """Download and extract a ZIP file."""
    # Create temp file for download
    with tempfile.NamedTemporaryFile(suffix=".zip", delete=False) as tmp:
        tmp_path = Path(tmp.name)

    try:
        # Download with progress bar
        _download_file(url, tmp_path)

        # Extract
        logger.info("Extracting to %s...", dest)
        dest.mkdir(parents=True, exist_ok=True)

        with zipfile.ZipFile(tmp_path, "r") as zf:
            # Every layout extracts into a private scratch folder and is then
            # merged into dest without overwriting or deleting anything: dest
            # can be a user's own folder (a YAML with ``path: .``). The scratch
            # folder lives inside dest, so only dest needs to be writable.
            names = zf.namelist()
            # A single root folder only when every entry sits inside it;
            # top-level files beside one folder are kept, not dropped.
            root_dirs = set(n.split("/")[0] for n in names)
            if not all("/" in n for n in names):
                root_dirs = set()
            scratch = Path(tempfile.mkdtemp(prefix=".libreyolo-extract-", dir=dest))
            try:
                zf.extractall(scratch)
                src = scratch
                if len(root_dirs) == 1:
                    # A single root folder: merge its contents, not the folder.
                    root_dir = root_dirs.pop()
                    if _safe_archive_root(root_dir):
                        src = scratch / root_dir
                    if not src.resolve().is_relative_to(scratch.resolve()):
                        src = scratch
                _merge_into(src, dest)
            finally:
                shutil.rmtree(scratch, ignore_errors=True)

    finally:
        # Clean up temp file
        if tmp_path.exists():
            tmp_path.unlink()


def _download_file(url: str, dest: Path, chunk_size: int = 8192) -> None:
    """Download a file with progress bar."""
    url = apply_hf_endpoint(url)
    try:
        response = requests.get(url, stream=True, allow_redirects=True)
    except Exception as e:
        hint = hf_unreachable_hint(e, url)
        if hint:
            logger.warning(hint.strip())
        raise
    response.raise_for_status()

    total_size = int(response.headers.get("content-length", 0))

    with open(dest, "wb") as f:
        with tqdm(
            total=total_size,
            unit="B",
            unit_scale=True,
            unit_divisor=1024,
            desc=f"Downloading {dest.name}",
        ) as pbar:
            for chunk in response.iter_content(chunk_size=chunk_size):
                if chunk:
                    f.write(chunk)
                    pbar.update(len(chunk))


def safe_download(
    url: str,
    dest: Optional[Union[str, Path]] = None,
    unzip: bool = True,
    delete: bool = True,
) -> Path:
    """
    Download a file safely with automatic retry and extraction.

    Args:
        url: URL to download from.
        dest: Destination path or directory.
        unzip: Whether to extract ZIP files.
        delete: Whether to delete the ZIP after extraction.

    Returns:
        Path to downloaded/extracted content.
    """
    if dest is None:
        dest = DATASETS_DIR

    dest = Path(dest)

    # If dest is a directory, use filename from URL
    if dest.is_dir() or not dest.suffix:
        filename = Path(urlparse(url).path).name
        filepath = dest / filename
        dest.mkdir(parents=True, exist_ok=True)
    else:
        filepath = dest
        filepath.parent.mkdir(parents=True, exist_ok=True)

    # Download
    _download_file(url, filepath)

    # Extract if ZIP
    if unzip and filepath.suffix == ".zip":
        extract_dir = filepath.parent / filepath.stem
        with zipfile.ZipFile(filepath, "r") as zf:
            zf.extractall(extract_dir)

        if delete:
            filepath.unlink()

        return extract_dir

    return filepath


# Assets URL for pre-converted COCO labels
ASSETS_URL = "https://github.com/ultralytics/assets/releases/download/v0.0.0"


def download(
    urls: Union[str, List[str]],
    dir: Union[str, Path] = ".",
    unzip: bool = True,
    delete: bool = True,
    threads: int = 1,
) -> None:
    """
    Download files from URLs with optional extraction.

    Args:
        urls: Single URL or list of URLs to download.
        dir: Destination directory.
        unzip: Extract zip files after download.
        delete: Delete zip files after extraction.
        threads: Number of parallel downloads (for multiple URLs).

    Example:
        >>> download(["http://example.com/data.zip"], dir="./datasets")
    """
    from concurrent.futures import ThreadPoolExecutor

    if isinstance(urls, str):
        urls = [urls]

    dir = Path(dir)
    dir.mkdir(parents=True, exist_ok=True)

    def download_one(url: str) -> None:
        """Download and optionally extract a single URL."""
        filename = Path(url).name
        filepath = dir / filename

        # Download
        logger.info("Downloading %s...", filename)
        _download_file(url, filepath)

        # Extract if zip
        if unzip and filepath.suffix == ".zip":
            logger.info("Extracting %s...", filename)
            with zipfile.ZipFile(filepath, "r") as zf:
                zf.extractall(dir)
            if delete:
                filepath.unlink()

    # Download all URLs
    if threads > 1 and len(urls) > 1:
        with ThreadPoolExecutor(max_workers=threads) as executor:
            executor.map(download_one, urls)
    else:
        for url in urls:
            download_one(url)
