"""Dataset session for LibreLabel: enumerate images and round-trip YOLO labels.

Thin wrapper over LibreYOLO's own ``load_data_config`` / ``img2label_paths`` so
that the image<->label mapping and ``data.yaml`` resolution are *identical* to
what training uses -- LibreLabel writes labels exactly where the trainer reads
them. No database; the filesystem dataset is the store.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import re
import shutil
import time
from pathlib import Path
from typing import List, Optional, Tuple

import yaml

from libreyolo.data.utils import (
    get_coco_annotation_file,
    get_img_files,
    img2label_paths,
    load_data_config,
)

from .labelio import (
    format_annotations,
    has_degenerate_polygon,
    has_obb_shaped_rows,
    has_out_of_bounds_coords,
    has_out_of_range_rows,
    has_unsupported_rows,
    has_zero_area_box,
    parse_annotations,
    sanitize_annotations,
)


def _names_to_list(names) -> List[str]:
    """Normalise ``names`` (dict ``{0: cat}`` or list) to an ordered list."""
    if names is None:
        return []
    if isinstance(names, dict):
        return [str(names[k]) for k in sorted(names, key=lambda x: int(x))]
    return [str(n) for n in names]


def _resolve_data_arg(data: str) -> str:
    """Accept a ``data.yaml`` path, or a directory that contains one."""
    p = Path(data)
    if p.is_dir():
        for cand in ("data.yaml", "dataset.yaml"):
            if (p / cand).exists():
                return str(p / cand)
        yamls = sorted(p.glob("*.yaml")) + sorted(p.glob("*.yml"))
        if yamls:
            return str(yamls[0])
        raise FileNotFoundError(f"No dataset YAML found in directory: {p}")
    return data


def _atomic_write_text(path: Path, text: str) -> None:
    """Write via a temp file + ``os.replace`` so a label is never half-written."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def folder_yaml(folder: str) -> Optional[str]:
    """Return an existing dataset YAML inside ``folder`` (``data.yaml`` /
    ``dataset.yaml``, else the first ``*.yaml`` / ``*.yml``), or ``None``."""
    p = Path(folder)
    if not p.is_dir():
        return None
    for cand in ("data.yaml", "dataset.yaml"):
        if (p / cand).exists():
            return str(p / cand)
    ys = sorted(p.glob("*.yaml")) + sorted(p.glob("*.yml"))
    return str(ys[0]) if ys else None


def count_images(folder: str) -> int:
    """How many supported images live under ``folder`` (recursive); 0 if none."""
    p = Path(folder)
    if not p.is_dir():
        return 0
    try:
        return len(get_img_files(p))
    except (FileNotFoundError, ValueError):
        return 0


def scaffold_data_yaml(folder: str, names: Optional[List[str]] = None,
                       task: Optional[str] = None) -> str:
    """Write a minimal LibreYOLO ``data.yaml`` for a bare folder of images.

    The folder of images *is* the dataset: the YAML is written beside the images
    (the exact layout ``libreyolo train`` reads) with a single ``train`` split
    pointing at the folder, so labels round-trip alongside the images and flow
    straight into training -- no export, no copy, nothing moved. The recursive
    scan means this works for a flat folder *and* an ``images/`` sub-tree (where
    the ``images``->``labels`` convention puts labels in a parallel ``labels/``).

    Returns the path to the written YAML. Raises ``FileNotFoundError`` if the
    folder is missing or holds no supported images, and ``FileExistsError`` if a
    dataset YAML is already there (open that instead of overwriting it).
    """
    p = Path(folder)
    if not p.is_dir():
        raise FileNotFoundError(f"Not a folder: {folder}")
    existing = folder_yaml(folder)
    if existing:
        raise FileExistsError(existing)
    if not get_img_files(p):
        raise FileNotFoundError(f"No images found in {folder}")
    classes = [str(n).strip() for n in (names or []) if str(n).strip()]
    cfg = {
        "path": p.resolve().as_posix(),   # forward slashes: unambiguous in YAML on every OS
        "train": ".",
        "names": classes,
        "nc": len(classes),
    }
    t = str(task or "").strip().lower()
    if t and t != "detect":               # detect is the default; only stamp non-default tasks
        cfg["task"] = t
    text = (
        "# LibreLabel project -- created from a folder of images.\n"
        "# Labels are written next to the images, where `libreyolo train` reads them.\n"
        "# Add a `val:` split (a held-out set) before training for real.\n\n"
        + yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True)
    )
    out = p / "data.yaml"
    _atomic_write_text(out, text)
    return str(out)


def update_class_names(yaml_file: str, names: List[str]) -> None:
    """Rewrite a dataset YAML's ``names`` / ``nc`` in place, preserving every
    other key. Callers must only rename or append (never delete or reorder) so
    existing label class ids keep their meaning."""
    p = Path(yaml_file)
    original = p.read_text(encoding="utf-8")
    cfg = yaml.safe_load(original) or {}
    cfg["names"] = list(names)
    cfg["nc"] = len(names)
    # Keep the leading comment block (LibreLabel project hints) that safe_dump drops.
    comment = "\n".join(l for l in original.splitlines() if l.lstrip().startswith("#"))
    body = yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True)
    _atomic_write_text(p, (comment + "\n\n" + body) if comment else body)


# Image types the upload wizard accepts (matches what the labeler can render).
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def _write_json_atomic(path: Path, obj) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def load_sidecar(base: str) -> dict:
    """Read the optional ``librelabel.json`` sidecar (project name + per-class
    colors) the New Project wizard writes next to ``data.yaml``. Convenience only;
    a missing or malformed sidecar is never fatal."""
    try:
        p = Path(base) / "librelabel.json"
        if p.is_file():
            d = json.loads(p.read_text(encoding="utf-8"))
            return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        pass
    return {}


def _project_root(data: str) -> Path:
    """The folder LibreLabel treats as a project: the dir holding ``data.yaml``."""
    p = Path(data)
    return p.parent if p.is_file() else p


def set_sidecar_name(data: str, name: str) -> str:
    """Update (or create) the project display name in the ``librelabel.json``
    sidecar next to ``data.yaml``. Returns the project root path."""
    return update_sidecar(data, name=str(name))


def update_sidecar(data: str, **fields) -> str:
    """Merge ``fields`` (name / description / instructions / ...) into the
    ``librelabel.json`` sidecar next to ``data.yaml``; ``None`` values are
    ignored. Returns the project root path."""
    root = _project_root(data)
    sc = load_sidecar(str(root)) or {}
    for k, v in fields.items():
        if v is not None:
            sc[k] = v
    try:
        _write_json_atomic(root / "librelabel.json", sc)
    except OSError:
        pass
    return str(root)


def trash_project(data: str) -> str:
    """Soft-delete a project: move its whole folder to ``~/.librelabel/trash/``
    (recoverable) rather than erasing anything. Returns the trash path."""
    root = _project_root(data)
    if not root.is_dir():
        raise FileNotFoundError(f"Not a folder: {root}")
    trash = Path.home() / ".librelabel" / "trash"
    trash.mkdir(parents=True, exist_ok=True)
    dest = trash / f"{int(time.time())}-{root.name or 'dataset'}"
    shutil.move(str(root), str(dest))
    return str(dest)


def save_uploaded_image(dst: str, name: str, data: bytes) -> str:
    """Write one browser-uploaded image into ``<dst>/images/train/`` (created on
    demand). The name is reduced to a safe basename and only known image
    extensions are accepted, so an upload can never escape the destination.
    Refuses to write into an existing dataset or over an existing file: uploads
    happen *before* the create-project guard runs, so without this a mistaken
    destination would silently overwrite images (whose labels then describe the
    wrong pixels)."""
    safe = Path(str(name)).name.strip()
    if not safe:
        raise ValueError("empty filename")
    if Path(safe).suffix.lower() not in IMG_EXTS:
        raise ValueError(f"unsupported file type: {safe}")
    if not data:
        raise ValueError("empty file")
    if folder_yaml(dst):
        raise FileExistsError(
            "That folder is already a dataset (it has a data.yaml) - open it instead, "
            "or pick an empty folder for the new project.")
    out_dir = Path(dst) / "images" / "train"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / safe
    if out.exists():
        raise FileExistsError(f"{safe} already exists in that folder - not overwriting it.")
    tmp = out.with_suffix(out.suffix + ".uptmp")
    tmp.write_bytes(data)
    os.replace(tmp, out)
    return str(out)


def create_uploaded_project(dst: str, *, name: Optional[str] = None,
                            description: str = "", color: str = "",
                            classes: Optional[List[str]] = None,
                            colors: Optional[List[str]] = None,
                            task: Optional[str] = None,
                            make_val: bool = False, val_frac: float = 0.2) -> str:
    """Turn just-uploaded images (``<dst>/images/train``) into a real LibreYOLO
    dataset: an optional held-out ``val`` split, a ``data.yaml`` the trainer reads
    directly, and a ``librelabel.json`` sidecar (name + per-class colors).
    Returns the path to the written ``data.yaml``."""
    base = Path(dst)
    if folder_yaml(str(base)):
        raise FileExistsError(
            "That folder already has a dataset config (data.yaml). Pick an empty or new folder.")
    train_dir = base / "images" / "train"
    try:
        imgs = sorted(str(i) for i in get_img_files(train_dir)) if train_dir.is_dir() else []
    except (FileNotFoundError, ValueError):
        imgs = []
    if not imgs:
        raise FileNotFoundError("No uploaded images found - add some images first.")
    cls = [str(c).strip() for c in (classes or []) if str(c).strip()]
    cols = list(colors or [])

    has_val = False
    if make_val and len(imgs) >= 4:
        k = max(1, min(len(imgs) - 1, int(round(len(imgs) * float(val_frac)))))
        val_dir = base / "images" / "val"
        val_dir.mkdir(parents=True, exist_ok=True)
        for i in random.Random(1234).sample(range(len(imgs)), k):
            src = Path(imgs[i])
            os.replace(src, val_dir / src.name)
        has_val = True

    cfg = {"path": base.resolve().as_posix(), "train": "images/train"}
    if has_val:
        cfg["val"] = "images/val"
    cfg["names"] = cls
    cfg["nc"] = len(cls)
    t = str(task or "").strip().lower()
    if t and t != "detect":
        cfg["task"] = t
    text = (
        "# LibreLabel project -- created with the New Project wizard.\n"
        "# Labels are written next to the images, where `libreyolo train` reads them.\n\n"
        + yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True)
    )
    _atomic_write_text(base / "data.yaml", text)

    sidecar = {
        "name": name or base.name,
        "description": description or "",
        "color": color or "",
        "class_colors": {cls[i]: cols[i] for i in range(min(len(cls), len(cols))) if cols[i]},
    }
    try:
        _write_json_atomic(base / "librelabel.json", sidecar)
    except OSError:
        pass
    return str(base / "data.yaml")


def create_linked_project(src: str, *, name: Optional[str] = None,
                          classes: Optional[List[str]] = None,
                          colors: Optional[List[str]] = None,
                          task: Optional[str] = None,
                          projects_dir: Optional[str] = None) -> str:
    """Create a LINKED project: label a folder of images without writing anything
    into it -- not even ``data.yaml``. The project (config, labels, sidecar) lives
    in ``~/.librelabel/projects/<slug>``; the images are referenced through an
    absolute-path manifest and never copied, moved, or annotated in place.

    The tradeoff (documented in the yaml comment): because the labels are not
    next to the images, training needs a copy Export first. Returns the path to
    the managed ``data.yaml``."""
    srcp = Path(src)
    if not srcp.is_dir():
        raise FileNotFoundError(f"Not a folder: {src}")
    imgs = sorted(str(Path(i).resolve()) for i in get_img_files(srcp))
    if not imgs:
        raise FileNotFoundError(f"No images found in {src}")

    base_dir = Path(projects_dir) if projects_dir else Path.home() / ".librelabel" / "projects"
    slug = re.sub(r"[^A-Za-z0-9_-]+", "-", srcp.name).strip("-") or "project"
    proj = base_dir / f"{slug}-{time.strftime('%Y%m%d-%H%M%S')}"
    n = 1
    while proj.exists():
        n += 1
        proj = base_dir / f"{slug}-{time.strftime('%Y%m%d-%H%M%S')}-{n}"
    proj.mkdir(parents=True)

    manifest = proj / "images.txt"
    _atomic_write_text(manifest, "\n".join(Path(i).as_posix() for i in imgs) + "\n")

    cls = [str(c).strip() for c in (classes or []) if str(c).strip()]
    cfg = {"path": proj.resolve().as_posix(), "train": "images.txt",
           "names": cls, "nc": len(cls)}
    t = str(task or "").strip().lower()
    if t and t != "detect":
        cfg["task"] = t
    text = (
        "# LibreLabel LINKED project -- the images stay in place, untouched:\n"
        f"#   {srcp.resolve().as_posix()}\n"
        "# Labels live here (labels/), NOT next to the images, so training this\n"
        "# yaml directly finds no labels: use LibreLabel's Export to produce a\n"
        "# self-contained training copy.\n\n"
        + yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True)
    )
    _atomic_write_text(proj / "data.yaml", text)

    cols = list(colors or [])
    sidecar = {
        "name": name or srcp.name,
        "linked": True,
        "source": str(srcp.resolve()),
        "class_colors": {cls[i]: cols[i] for i in range(min(len(cls), len(cols))) if cols[i]},
    }
    _write_json_atomic(proj / "librelabel.json", sidecar)
    return str(proj / "data.yaml")


class DatasetSession:
    """An open dataset: ordered images across train/val/test + label R/W."""

    def __init__(self, data: str):
        resolved = _resolve_data_arg(str(data))
        cfg = load_data_config(resolved, autodownload=False)
        self.yaml_file = cfg.get("yaml_file", resolved)
        self.root = cfg.get("path") or cfg.get("root") or ""
        self.names = _names_to_list(cfg.get("names"))
        nc = cfg.get("nc")
        self.nc = int(nc) if nc else len(self.names)
        # Optional wizard sidecar: project display name + per-class colors.
        self._sidecar = load_sidecar(str(self.root)) or load_sidecar(
            str(Path(self.yaml_file).parent))
        # Linked project: images stay in their source folder; every label lives
        # under the managed project dir instead of being derived from the image
        # path (the hash suffix keeps same-named images from sharing a file).
        self.linked = bool(isinstance(self._sidecar, dict) and self._sidecar.get("linked"))
        _linked_lab = Path(self.yaml_file).parent / "labels"

        self._items: List[Tuple[Path, Path, str]] = []
        seen: dict = {}                # normalized label path -> normalized image path
        self._path_splits: dict = {}   # normalized label path -> {splits it appears in}
        label_clash: Optional[Tuple[str, str]] = None   # two DIFFERENT images, one label file
        for split in ("train", "val", "test"):
            imgs = cfg.get(f"{split}_img_files") or []
            if not imgs and get_coco_annotation_file(cfg, split) and cfg.get(split):
                # load_data_config does not scan a COCO split's image root.
                try:
                    imgs = get_img_files(cfg[split])
                except (FileNotFoundError, ValueError):
                    imgs = []
            labels = cfg.get(f"{split}_label_files") or img2label_paths(
                [Path(i) for i in imgs]
            )
            for ip, lp in zip(imgs, labels, strict=True):
                if self.linked:
                    h = hashlib.sha1(
                        os.path.normcase(os.path.normpath(str(ip))).encode("utf-8")
                    ).hexdigest()[:8]
                    lp = _linked_lab / split / f"{Path(ip).stem}-{h}.txt"
                # A yaml may reuse a folder across splits; expose each label file
                # once so a single image can't be saved twice under two ids -- but
                # remember every split it was in, for exact-overlap leakage detection.
                key = os.path.normcase(os.path.normpath(str(lp)))
                ikey = os.path.normcase(os.path.normpath(str(ip)))
                self._path_splits.setdefault(key, set()).add(split)
                if key in seen:
                    # Same label file again. Same image -> split overlap (leakage,
                    # handled by insights). DIFFERENT image (a.jpg + a.png) -> both
                    # would round-trip through one .txt, silently clobbering each
                    # other; remember it so the session goes read-only below.
                    if label_clash is None and seen[key] != ikey:
                        label_clash = (Path(seen[key]).name, Path(ip).name)
                    continue
                seen[key] = ikey
                self._items.append((Path(ip), Path(lp), split))

        # Raw split sources (resolved paths/lists) so the duplicate fixer can
        # refuse .txt-manifest splits, where deleting a file leaves a dangling row.
        self._split_sources = {
            s: cfg.get(s) for s in ("train", "val", "test") if cfg.get(s)
        }
        self.writable, self.reason = self._check_writable()
        if self.writable and label_clash:
            self.writable = False
            self.reason = (
                "Two different images resolve to the same label file "
                f"({label_clash[0]} and {label_clash[1]} share a name): saving one "
                "would overwrite the other's labels. Rename one and reopen."
            )
        # Pose (kpt_shape), semantic-seg (masks_dir) and depth datasets store dense
        # labels LibreLabel can't edit; writing YOLO boxes would pollute them. The
        # `task:` key alone is enough to know -- a depth yaml may omit depths_dir
        # (the loader defaults it), a classify yaml uses no .txt labels at all, and
        # an OBB yaml's 9-field rows are oriented rectangles we'd corrupt if saved as
        # arbitrary polygons -- so treat those tasks as view-only on the task key too.
        task = str(cfg.get("task") or "").strip().lower()
        self._task = task   # used to disambiguate 4-point (OBB-vs-polygon) rows on read/write
        # obb is editable: its 9-field rows are 4-corner quads that round-trip
        # byte-identically as 4-vertex polygons (see labelio), so LibreLabel can
        # author oriented boxes without corrupting them.
        dense = (cfg.get("kpt_shape") or cfg.get("masks_dir")
                 or cfg.get("depths_dir") or cfg.get("depth")
                 or task in ("depth", "classify", "pose"))
        if self.writable and dense:
            self.writable = False
            self.reason = ("Keypoint / mask / depth / classify dataset: view-only in "
                           "LibreLabel - it edits boxes and polygons, and saving would drop "
                           "or corrupt the dense / task-specific labels.")
        self._deleted: set = set()  # ids of duplicates removed this session (tombstones)

    # -- safety ------------------------------------------------------------
    def _check_writable(self) -> Tuple[bool, str]:
        """Guard against label paths that ``img2label_paths`` mis-derives.

        ``img2label_paths`` rewrites every whole ``images`` directory component
        to ``labels``, so a root that itself sits under ``images`` (e.g.
        ``my/images/proj/images/train``) derives a wrong label path and would
        silently corrupt the dataset. Detect that up front and make the session
        read-only. Components that only start with ``images`` (``images_v2``,
        ``images_0001.jpg``) are left alone by the rewrite and are safe.
        """
        if self.linked:
            return True, ""   # labels live in the managed dir; no derivation traps apply
        root = None
        if self.root:
            try:
                root = Path(self.root).resolve()
            except Exception:  # noqa: BLE001
                root = None
        for ip, lp, _ in self._items:
            # img2label_paths rewrites only whole "images" directory components
            # (e.g. "images_2026" or "images_0001.jpg" stay as they are). More than
            # one is kept read-only as a conservative policy, even inside the root:
            # it is the only guard for splits outside the root.
            risky = [p for p in ip.parts[:-1] if p == "images"]
            if len(risky) > 1:
                return (
                    False,
                    "Ambiguous dataset layout: the image path has more than one 'images' "
                    "folder, and every one of them is rewritten to 'labels', so saving "
                    "could write labels to the wrong place. Rename the outer 'images' "
                    "folder (e.g. to 'imgs/') and reopen.",
                )
            if lp == ip:
                return False, f"Could not derive a label path for {ip}."
            # A single 'images' segment is fine *inside* the dataset (the conventional
            # images/->labels/ sibling layout), but if it sits ABOVE the root -- e.g. a
            # flat folder /home/me/images/cats opened as `train: .` -- the rewrite still
            # fires and sends labels OUTSIDE the dataset. Require the label path to stay
            # within the root for any image that is itself under the root.
            if root is not None:
                try:
                    ip.resolve().relative_to(root)
                except ValueError:
                    continue   # image not under the dataset root (unusual) -> don't second-guess
                try:
                    lp.resolve().relative_to(root)
                except ValueError:
                    return (
                        False,
                        "Saving would write labels outside the dataset folder: an ancestor "
                        "path segment named 'images' gets rewritten to 'labels'. Move the "
                        "images into an 'images/' subfolder (or rename the ancestor) and reopen.",
                    )
        return True, ""

    # -- queries -----------------------------------------------------------
    def __len__(self) -> int:
        return len(self._items)

    def meta(self) -> dict:
        return {
            "root": str(self.root),
            "yaml": str(self.yaml_file),
            "names": self.names,
            "nc": self.nc,
            "count": len(self._items),
            "writable": self.writable,
            "reason": self.reason,
            "task": self._task or "detect",
            "linked": self.linked,
            "source": (self._sidecar.get("source") or "") if self.linked else "",
            "has_val": any(s in ("val", "test") for _, _, s in self._items),
            "name": (self._sidecar.get("name") or "") if isinstance(self._sidecar, dict) else "",
            "description": (self._sidecar.get("description") or "") if isinstance(self._sidecar, dict) else "",
            "instructions": (self._sidecar.get("instructions") or "") if isinstance(self._sidecar, dict) else "",
            "colors": [
                (self._sidecar.get("class_colors", {}) or {}).get(n)
                for n in self.names
            ] if isinstance(self._sidecar, dict) else [],
        }

    def _status(self, lp: Path) -> str:
        if not lp.exists():
            return "unlabeled"
        try:
            return "labeled" if lp.stat().st_size > 0 else "empty"
        except OSError:
            return "unlabeled"

    def list_images(self) -> List[dict]:
        rows = []
        for i, (ip, lp, split) in enumerate(self._items):
            status = "deleted" if i in self._deleted else self._status(lp)
            rows.append({"id": i, "name": ip.name, "split": split, "status": status})
        return rows

    def stats(self) -> dict:
        """Aggregate the on-disk (accepted) labels into a dataset-health summary."""
        from collections import Counter

        counts: Counter = Counter()
        labeled = empty = total_boxes = 0
        for i, (_ip, lp, _split) in enumerate(self._items):
            if i in self._deleted or not lp.exists():
                continue
            try:
                text = lp.read_text(encoding="utf-8")
            except OSError:
                continue
            anns = parse_annotations(text)
            if anns:
                labeled += 1
                total_boxes += len(anns)
                for a in anns:
                    counts[a["cls"]] += 1
            else:
                empty += 1
        n = len(self.names)
        top = [
            [self.names[c] if 0 <= c < n else str(c), cnt]
            for c, cnt in counts.most_common(12)
        ]
        live = len(self._items) - len(self._deleted)
        return {
            "total": live,
            "labeled": labeled,
            "empty": empty,
            "unlabeled": live - labeled - empty,
            "boxes": total_boxes,
            "classes": top,
        }

    def insights(self) -> dict:
        """Dataset intelligence: dimension stats + perceptual-hash duplicates.

        Decodes each image once (downscaled) to compute a dHash and read its
        size. Cached for the session. Surfaces the data-quality issues that
        matter most for YOLO training: duplicate images and, especially,
        train/val *leakage* (the same image in two splits).
        """
        if getattr(self, "_insights_cache", None) is not None:
            return self._insights_cache

        from collections import Counter

        from PIL import Image

        dims: list = []          # (w, h, idx, split)
        hashes: dict = {}        # dhash -> [idx, ...]
        failed = 0
        for i, (ip, _lp, split) in enumerate(self._items):
            if i in self._deleted:
                continue
            try:
                with Image.open(ip) as im:
                    w, h = im.size
                    g = list(im.convert("L").resize((9, 8)).getdata())
            except Exception:  # noqa: BLE001
                failed += 1
                continue
            dims.append((w, h, i, split))
            bits = 0
            for row in range(8):
                base = row * 9
                for col in range(8):
                    bits = (bits << 1) | (1 if g[base + col] > g[base + col + 1] else 0)
            hashes.setdefault(bits, []).append(i)

        def _stat(vals):
            if not vals:
                return {"min": 0, "max": 0, "mean": 0, "median": 0}
            s = sorted(vals)
            return {
                "min": s[0], "max": s[-1],
                "mean": round(sum(s) / len(s)),
                "median": s[len(s) // 2],
            }

        ws = [d[0] for d in dims]
        hs = [d[1] for d in dims]
        mp = [round(w * h / 1e6, 2) for w, h, _i, _s in dims]
        res_top = Counter((w, h) for w, h, _i, _s in dims).most_common(6)
        name = lambda i: self._items[i][0].name  # noqa: E731
        split_of = lambda i: self._items[i][2]    # noqa: E731

        dup_groups = []
        leak_groups = []
        for ids in hashes.values():
            if len(ids) < 2:
                continue
            grp = {"ids": ids, "names": [name(i) for i in ids],
                   "splits": sorted({split_of(i) for i in ids})}
            dup_groups.append(grp)
            if len(grp["splits"]) > 1:
                leak_groups.append(grp)
        dup_groups.sort(key=lambda g: -len(g["ids"]))
        # Exact same label-path listed in >1 split (deduped out of _items, so the
        # dHash pass above can't see it) -- still real train/val leakage.
        kidx = {os.path.normcase(os.path.normpath(str(self._items[i][1]))): i
                for i in range(len(self._items)) if i not in self._deleted}
        for key, splits in self._path_splits.items():
            if len(splits) > 1 and key in kidx:
                i = kidx[key]
                leak_groups.append({"ids": [i], "names": [name(i)],
                                    "splits": sorted(splits), "exact": True})

        self._insights_cache = {
            "count": len(self._items) - len(self._deleted),
            "measured": len(dims),
            "failed": failed,
            "width": _stat(ws),
            "height": _stat(hs),
            "megapixels": _stat(mp) if mp else {"min": 0, "max": 0, "mean": 0, "median": 0},
            "top_resolutions": [[w, h, c] for (w, h), c in res_top],
            "duplicate_groups": dup_groups[:50],
            "duplicate_image_count": sum(len(g["ids"]) for g in dup_groups),
            "leakage_groups": leak_groups[:50],
        }
        return self._insights_cache

    def quality(self, imgsz: int = 640) -> dict:
        """Geometry-lint accepted labels: tiny / sliver / full-frame boxes.

        Surfaces annotations a detector physically can't learn from at ``imgsz``
        (a few-pixel box), plus absurd aspect ratios and whole-frame boxes that
        are almost always slips. Reports only -- never edits a label.
        """
        from .quality import lint_annotations

        flagged: List[dict] = []
        counts = {"tiny": 0, "sliver": 0, "fullframe": 0}
        total_issues = 0
        for i, (ip, lp, _split) in enumerate(self._items):
            if i in self._deleted or not lp.exists():
                continue
            anns, editable = self.read_label(i)
            if not editable:
                continue   # view-only/dense (e.g. OBB) labels: don't lint a partial polygon view
            if not anns:
                continue
            issues = lint_annotations(anns, imgsz=imgsz)
            if issues:
                total_issues += len(issues)
                for it in issues:
                    counts[it["type"]] = counts.get(it["type"], 0) + 1
                flagged.append({"id": i, "name": ip.name, "count": len(issues),
                                "issues": issues})
        flagged.sort(key=lambda d: -d["count"])
        return {"imgsz": imgsz, "issues": total_issues, "counts": counts,
                "flagged": flagged[:100]}

    def resolve_duplicates(self, ids: List[int], *, purge: bool = False) -> dict:
        """Collapse a duplicate/leakage group to one survivor (reversible default).

        Keeps exactly one copy -- preferring the ``train`` copy so train/val
        leakage is eliminated -- and MOVES the rest (image + its label, together)
        into ``<root>/.librelabel_quarantine/`` so a probabilistic perceptual-hash
        match is never destructive. ``purge=True`` hard-deletes instead. Removed
        ids are tombstoned so open image ids stay stable for the UI. No-op +
        raises when the session is read-only; refuses ``.txt``-manifest splits
        (deleting a file there would leave a dangling manifest line).
        """
        import shutil

        if not self.writable:
            raise RuntimeError(self.reason)
        if self.linked:
            raise RuntimeError(
                "This is a linked project: the source images are never moved or "
                "deleted. Fix duplicates in the source folder, or export a copy.")
        valid = [i for i in dict.fromkeys(ids)
                 if 0 <= i < len(self._items) and i not in self._deleted]
        if len(valid) < 2:
            return {"removed": [], "kept": valid[0] if valid else None,
                    "quarantine": None}
        # Prefer a survivor that actually has labels (then train split, then lowest
        # id): keeping an unlabelled train copy while quarantining the only labelled
        # copy would silently turn a labelled image unlabelled after Fix.
        def _labelled(i):
            lp = self._items[i][1]
            try:
                return lp.exists() and lp.stat().st_size > 0
            except OSError:
                return False

        rank = {"train": 0, "val": 1, "test": 2}
        keep = min(valid, key=lambda i: (0 if _labelled(i) else 1,
                                         rank.get(self._items[i][2], 3), i))
        redundant = [i for i in valid if i != keep]
        # A split defined by an explicit file list (a .txt manifest OR an inline YAML
        # list of image files) still references the file we'd move/delete, leaving a
        # dangling entry on the next load -- refuse so the user fixes the list first.
        _listed = (".txt", ".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff")
        for i in redundant:
            src = self._split_sources.get(self._items[i][2])
            srcs = src if isinstance(src, list) else [src]
            if any(str(x).lower().endswith(_listed) for x in srcs):
                raise RuntimeError(
                    "This split is defined by an explicit file list (a .txt manifest or "
                    "an inline YAML image list); update the list before pruning so no "
                    "dangling references are left.")
        qbase = Path(self.root) if self.root else Path(self.yaml_file).parent
        qroot = qbase / ".librelabel_quarantine"
        # A broad/recursive split (e.g. ``train: .``) rglob-scans the whole tree, so a
        # quarantine dir INSIDE it would be rediscovered on the next load/train and the
        # cleanup wouldn't stick. Refuse pruning such a split rather than silently
        # un-quarantining. (Purge has no quarantine dir, so it's unaffected.)
        if not purge:
            try:
                qres = qroot.resolve()
            except OSError:
                qres = qroot
            # Check EVERY split, not just the redundant ids' own: a broad split
            # elsewhere (e.g. `test: .`) would still rglob the quarantine dir back in.
            for src in self._split_sources.values():
                for s in (src if isinstance(src, list) else [src]):
                    if not s:
                        continue
                    try:
                        d = Path(s).resolve()
                    except OSError:
                        continue
                    if d.is_dir() and (qres == d or d in qres.parents):
                        raise RuntimeError(
                            "A split is a recursive directory that would re-scan the "
                            "quarantine folder; prune with purge, or point the split at a "
                            "narrower images/ subdirectory.")
        removed: List[dict] = []
        for i in redundant:
            ip, lp, split = self._items[i]
            try:
                if purge:
                    # Delete the IMAGE first: if that fails (lock/permission) the
                    # OSError below skips the tombstone with the labelled pair fully
                    # intact -- we never delete a label whose image survives (which
                    # would silently turn a labelled image unlabelled). Once the image
                    # is gone, the label cleanup is best-effort (an orphaned label is
                    # ignored by the loader, which iterates images).
                    if ip.exists():
                        ip.unlink()
                    try:
                        if lp.exists():
                            lp.unlink()
                    except OSError:
                        pass
                else:
                    dst_img = qroot / "images" / split / f"{i}_{ip.name}"   # id prefix: never collide
                    dst_lbl = qroot / "labels" / split / f"{i}_{lp.name}"
                    dst_img.parent.mkdir(parents=True, exist_ok=True)
                    dst_lbl.parent.mkdir(parents=True, exist_ok=True)
                    moved_img = False
                    if ip.exists():
                        shutil.move(str(ip), str(dst_img))
                        moved_img = True
                    try:
                        if lp.exists():
                            shutil.move(str(lp), str(dst_lbl))
                    except OSError:
                        if moved_img:  # roll back so the item stays consistent
                            shutil.move(str(dst_img), str(ip))
                        raise
            except OSError:
                continue
            self._deleted.add(i)
            removed.append({"id": i, "name": ip.name, "split": split})
        self._insights_cache = None  # dimensions / dup groups changed
        return {"removed": removed, "kept": keep,
                "kept_name": self._items[keep][0].name,
                "mode": "purge" if purge else "quarantine",
                "quarantine": None if purge else str(qroot)}

    def _check_index(self, idx: int) -> None:
        if not (0 <= idx < len(self._items)):
            raise IndexError(f"image id out of range: {idx}")

    def image_path(self, idx: int) -> Path:
        self._check_index(idx)
        return self._items[idx][0]

    def has_label_file(self, idx: int) -> bool:
        """Whether a label ``.txt`` exists on disk (an empty file = reviewed background)."""
        self._check_index(idx)
        return self._items[idx][1].exists()

    def read_label(self, idx: int) -> Tuple[List[dict], bool]:
        """Return ``(annotations, editable)`` - mixed box/polygon annotations.

        ``editable`` is ``False`` for files holding keypoint/pose or malformed rows
        (which we don't parse), so a save never silently drops those fields.
        """
        self._check_index(idx)
        lp = self._items[idx][1]
        if not lp.exists():
            return [], self.writable   # a read-only session stays inert even for unlabeled images
        text = lp.read_text(encoding="utf-8")
        # A file is editable only if the whole dataset is writable (a dense/pose/OBB
        # dataset's box-shaped rows are a partial view we must never round-trip) AND
        # the file has no rows a save would silently alter: keypoint/malformed rows,
        # an out-of-[0,nc) class, or out-of-[0,1] coordinates the sanitizers clamp.
        editable = self.writable and not (
            has_unsupported_rows(text)
            or has_out_of_range_rows(text, self.nc)
            or has_out_of_bounds_coords(text)
            or has_degenerate_polygon(text)
            or has_zero_area_box(text)
            # 4-point rows are OBB-or-polygon-ambiguous only when the dataset declares
            # no task; segment (free polygons) and obb (oriented boxes) both edit them
            or (self._task not in ("segment", "obb") and has_obb_shaped_rows(text)))
        return parse_annotations(text), editable

    def label_rev(self, idx: int) -> int:
        """A monotonic revision token for the label file (its mtime in ns, 0 if
        absent), so a save can detect that another teammate rewrote it meanwhile."""
        self._check_index(idx)
        lp = self._items[idx][1]
        try:
            return lp.stat().st_mtime_ns if lp.exists() else 0
        except OSError:
            return 0

    # -- mutation ----------------------------------------------------------
    def write_label(self, idx: int, annotations: List[dict], expected_rev: Optional[int] = None) -> int:
        """Write annotations (boxes and/or polygons) atomically. Returns count.

        ``expected_rev`` (a :meth:`label_rev` token) enables optimistic concurrency:
        if the file was rewritten since the caller loaded it (another teammate saved),
        the write is refused so collaborative edits don't clobber each other.
        """
        self._check_index(idx)
        if idx in self._deleted:
            # Tombstoned by duplicate/leakage cleanup: a stale client must not be
            # able to recreate a label file for a removed image.
            raise RuntimeError("This image was removed during duplicate cleanup; it is no longer editable.")
        if not self.writable:
            raise RuntimeError(self.reason)
        lp = self._items[idx][1]
        if expected_rev is not None and self.label_rev(idx) != expected_rev:
            raise RuntimeError("This image was changed by someone else since you opened it; "
                               "reload it before saving so their labels aren't overwritten.")
        if lp.exists():
            existing = lp.read_text(encoding="utf-8")
            if has_unsupported_rows(existing):
                raise RuntimeError("This label file has keypoint/unsupported rows; it is read-only.")
            if has_out_of_range_rows(existing, self.nc):
                raise RuntimeError("This label file has class ids outside the dataset's nc; it is read-only.")
            if has_out_of_bounds_coords(existing):
                raise RuntimeError("This label file has coordinates outside [0, 1]; it is read-only.")
            if has_degenerate_polygon(existing):
                raise RuntimeError("This label file has a zero-area (collinear/collapsed) polygon; it is read-only.")
            if has_zero_area_box(existing):
                raise RuntimeError("This label file has a zero-width/height box; it is read-only.")
            if self._task not in ("segment", "obb") and has_obb_shaped_rows(existing):
                raise RuntimeError("This label file has 4-point (OBB/quad) rows; without task: segment "
                                   "or task: obb they're ambiguous and kept read-only.")
        clean = sanitize_annotations(annotations, self.nc)
        lp.parent.mkdir(parents=True, exist_ok=True)
        _atomic_write_text(lp, format_annotations(clean))
        return len(clean)
