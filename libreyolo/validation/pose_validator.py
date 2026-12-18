"""Pose validator for LibreYOLO.

Computes COCO-style keypoint metrics (OKS-AP) via pycocotools'
``COCOeval(iouType='keypoints')``. Inputs can be either:

- YOLO-pose ``data.yaml`` with ``kpt_shape`` and YOLO labels.
- COCO keypoints JSON plus ``images_dir``.
"""

from __future__ import annotations

import json
import logging
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, TYPE_CHECKING

import numpy as np
from tqdm import tqdm

from libreyolo.data import (
    COCO17_OKS_SIGMAS,
    default_oks_sigmas,
    get_coco_annotation_file,
    get_coco_image_dir,
    get_img_files,
    img2label_paths,
    load_data_config,
    resolve_default_coco_image_dir,
)
from libreyolo.data.pose_dataset import (
    MAX_REPORTED_BAD_LINES,
    format_bad_label_lines,
    parse_yolo_pose_label_line,
)

from .base import BaseValidator
from .config import ValidationConfig, wants_more_plot_samples

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from libreyolo.models.base import BaseModel


class PoseValidator(BaseValidator):
    """YOLO-pose/COCO-keypoints OKS-AP validator."""

    task = "pose"

    def __init__(
        self,
        model: "BaseModel",
        config: Optional[ValidationConfig] = None,
        **kwargs,
    ) -> None:
        super().__init__(model, config, **kwargs)
        self._coco_gt = None
        self._image_records: List[dict] = []
        self._predictions: List[dict] = []
        self._num_keypoints: int | None = None
        self._category_id: int = 0
        self._last_coco_eval = None
        self._val_sample_records: List[dict] = []
        self._pose_skeleton: tuple[tuple[int, int], ...] = ()

    # PoseValidator runs a per-image loop driven by COCO JSON, so it does not
    # use the BaseValidator dataloader-template path. The required hooks below
    # are intentionally no-ops and ``run()`` is overridden.

    def _setup_dataloader(self):
        return None

    def _init_metrics(self) -> None:
        self._predictions = []

    def _warmup_model(self, n_warmup: int = 1) -> None:
        return None

    def _preprocess_batch(self, batch):  # pragma: no cover - unused
        raise NotImplementedError("PoseValidator does not use a batch dataloader.")

    def _postprocess_predictions(self, preds, batch):  # pragma: no cover
        raise NotImplementedError("PoseValidator does not use a batch dataloader.")

    def _update_metrics(self, detections, targets, img_info, img_ids):  # pragma: no cover
        raise NotImplementedError("PoseValidator does not use a batch dataloader.")

    def _compute_metrics(self) -> Dict[str, float]:
        return {}

    def _print_results(self, metrics: Dict[str, float]) -> None:  # pragma: no cover
        return None

    # =========================================================================
    # Custom run loop
    # =========================================================================

    def run(self, **_kwargs) -> Dict[str, float]:
        try:
            from pycocotools.coco import COCO  # noqa: F401
            from pycocotools.cocoeval import COCOeval  # noqa: F401
        except ImportError as exc:
            raise ImportError(
                "Pose validation requires pycocotools. "
                "Install with: pip install pycocotools"
            ) from exc

        self._setup_paths()
        self._load_coco_gt()

        self._predictions = []
        self._last_coco_eval = None
        self._val_sample_records = []
        self.seen = 0
        self.speed = {
            "preprocess": 0.0,
            "inference": 0.0,
            "postprocess": 0.0,
            "total": 0.0,
        }

        total_start = time.time()
        self._predict_all()
        self.speed["total"] = time.time() - total_start

        metrics = self._evaluate_oks_ap()
        self.config.to_yaml(self.save_dir / "config.yaml")

        if self.config.save_plots:
            try:
                self._save_plots(metrics)
            except Exception as exc:
                logger.warning("Failed to save validation plots: %s", exc)

        if self.seen > 0:
            metrics["speed/total_ms"] = self.speed["total"] / self.seen * 1000
            metrics["speed/total_s"] = self.speed["total"]
            metrics["speed/images_seen"] = self.seen

        if self.config.verbose:
            self._log_metrics(metrics)
        return metrics

    # =========================================================================
    # Setup
    # =========================================================================

    def _setup_paths(self) -> None:
        if self.config.save_dir:
            self.save_dir = Path(self.config.save_dir)
        else:
            model_tag = f"{self.model._get_model_name()}_{self.model.size}"
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            self.save_dir = Path("runs/val") / f"{model_tag}_{timestamp}_pose"
        self.save_dir.mkdir(parents=True, exist_ok=True)

        if self.config.keypoints_json:
            if not self.config.images_dir:
                raise ValueError(
                    "PoseValidator requires images_dir with keypoints_json."
                )
            self._kpts_json = Path(self.config.keypoints_json)
            self._images_dir = Path(self.config.images_dir)
            if not self._kpts_json.exists():
                raise FileNotFoundError(f"Annotations JSON not found: {self._kpts_json}")
            if not self._images_dir.is_dir():
                raise FileNotFoundError(f"Images dir not found: {self._images_dir}")
            return

        if not self.config.data:
            raise ValueError(
                "PoseValidator requires either YOLO-pose data.yaml via data=... "
                "or keypoints_json + images_dir."
            )
        data_cfg = load_data_config(
            self.config.data,
            autodownload=True,
            allow_scripts=self.config.allow_download_scripts,
        )
        annotation_file = get_coco_annotation_file(data_cfg, self.config.split)
        if annotation_file:
            data_root = Path(data_cfg["root"])
            kpts_json = Path(annotation_file)
            if not kpts_json.is_absolute():
                kpts_json = data_root / kpts_json
            default_image_dir = resolve_default_coco_image_dir(
                data_root,
                self.config.split,
                kpts_json.name,
            )
            images_dir = Path(
                get_coco_image_dir(data_cfg, self.config.split, default_image_dir)
            )
            if not images_dir.is_absolute():
                images_dir = data_root / images_dir
            if kpts_json.exists() and self._is_coco_keypoints_annotation_file(kpts_json):
                if not images_dir.is_dir():
                    raise FileNotFoundError(f"Images dir not found: {images_dir}")
                self._kpts_json = kpts_json
                self._images_dir = images_dir
                return
        self._kpts_json, self._images_dir = self._build_coco_gt_from_yolo()

    @staticmethod
    def _is_coco_keypoints_annotation_file(path: Path) -> bool:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        categories = data.get("categories") or []
        if any(cat.get("keypoints") for cat in categories):
            return True
        annotations = data.get("annotations") or []
        return any("keypoints" in ann and "num_keypoints" in ann for ann in annotations)

    def _build_coco_gt_from_yolo(self) -> tuple[Path, Path | None]:
        from PIL import Image

        data_cfg = load_data_config(
            self.config.data,
            autodownload=True,
            allow_scripts=self.config.allow_download_scripts,
        )
        split = self.config.split
        img_files = data_cfg.get(f"{split}_img_files")
        label_files = data_cfg.get(f"{split}_label_files")
        if not img_files:
            split_value = data_cfg.get(split)
            if not split_value:
                raise FileNotFoundError(f"Dataset yaml has no {split!r} split")
            img_files = get_img_files(split_value)
            label_files = img2label_paths(img_files)

        kpt_shape = data_cfg.get("kpt_shape")
        if not kpt_shape:
            raise ValueError("YOLO-pose validation requires kpt_shape in data.yaml")
        num_keypoints = int(kpt_shape[0])
        keypoint_dim = int(kpt_shape[1]) if len(kpt_shape) > 1 else 3
        self._num_keypoints = num_keypoints

        names = data_cfg.get("names") or {0: "object"}
        if isinstance(names, dict):
            categories_source = [
                (int(idx), str(name))
                for idx, name in sorted(names.items(), key=lambda item: int(item[0]))
            ]
        else:
            categories_source = [(idx, str(name)) for idx, name in enumerate(names)]
        if not categories_source:
            categories_source = [(0, "object")]
        kpt_names = data_cfg.get("keypoints") or [
            f"keypoint_{i}" for i in range(num_keypoints)
        ]
        skeleton = data_cfg.get("skeleton", [])

        images, annotations = [], []
        ann_id = 1
        bad_lines = 0
        bad_examples: List[str] = []
        for img_id, img_path in enumerate([Path(p) for p in img_files]):
            with Image.open(img_path) as img:
                width, height = img.size
            images.append(
                {
                    "id": img_id,
                    "file_name": str(img_path),
                    "width": width,
                    "height": height,
                }
            )

            label_path = Path(label_files[img_id])
            if not label_path.exists():
                continue
            for lineno, line in enumerate(
                label_path.read_text().splitlines(), start=1
            ):
                parts = line.split()
                if not parts:
                    continue
                try:
                    cls_id, bbox, kpts = parse_yolo_pose_label_line(
                        parts, num_keypoints, keypoint_dim
                    )
                except ValueError as exc:
                    bad_lines += 1
                    if len(bad_examples) < MAX_REPORTED_BAD_LINES:
                        bad_examples.append(f"{label_path}:{lineno}: {exc}")
                    continue
                cx, cy, bw, bh = bbox.astype(float)
                x = (cx - bw * 0.5) * width
                y = (cy - bh * 0.5) * height
                box_w = bw * width
                box_h = bh * height
                keypoints = kpts.astype(float).copy()
                keypoints[:, 0] *= width
                keypoints[:, 1] *= height
                annotations.append(
                    {
                        "id": ann_id,
                        "image_id": img_id,
                        "category_id": int(cls_id),
                        "bbox": [x, y, box_w, box_h],
                        "area": box_w * box_h,
                        "iscrowd": 0,
                        "keypoints": keypoints.reshape(-1).tolist(),
                        "num_keypoints": int((keypoints[:, 2] > 0).sum()),
                    }
                )
                ann_id += 1

        if bad_lines:
            logger.warning(
                "Pose validation: skipped %d ground-truth label line(s) that "
                "do not parse as %d-keypoint labels; they are excluded from "
                "the reported metrics. Offending line(s):\n%s",
                bad_lines,
                num_keypoints,
                format_bad_label_lines(bad_examples, bad_lines),
            )
        if images and not annotations:
            raise FileNotFoundError(
                "No YOLO pose labels were found for the validation split. "
                "Provide pose label files or a COCO keypoints annotation JSON."
            )

        coco = {
            "info": {},
            "licenses": [],
            "images": images,
            "annotations": annotations,
            "categories": [
                {
                    "id": class_id,
                    "name": name,
                    "supercategory": "object",
                    "keypoints": list(kpt_names),
                    "skeleton": skeleton,
                }
                for class_id, name in categories_source
            ],
        }
        out = self.save_dir / "ground_truth_yolo_pose.json"
        with out.open("w") as f:
            json.dump(coco, f)
        return out, None

    def _load_coco_gt(self) -> None:
        from pycocotools.coco import COCO

        self._coco_gt = COCO(str(self._kpts_json))
        cats = self._coco_gt.loadCats(self._coco_gt.getCatIds())
        self._category_id = self._infer_category_id()
        self._category_ids = [int(cat["id"]) for cat in sorted(cats, key=lambda c: int(c["id"]))]
        self._image_records = self._coco_gt.loadImgs(self._coco_gt.getImgIds())
        if self._num_keypoints is None:
            keypoints = cats[0].get("keypoints", []) if cats else []
            self._num_keypoints = len(keypoints) or None
        skeleton = cats[0].get("skeleton", []) if cats else []
        self._pose_skeleton = self._normalize_skeleton(skeleton)

    def _normalize_skeleton(self, skeleton) -> tuple[tuple[int, int], ...]:
        pairs: list[tuple[int, int]] = []
        for edge in skeleton or []:
            if not isinstance(edge, (list, tuple)) or len(edge) != 2:
                continue
            try:
                a, b = int(edge[0]), int(edge[1])
            except (TypeError, ValueError):
                continue
            pairs.append((a, b))
        if not pairs:
            return ()
        min_idx = min(min(a, b) for a, b in pairs)
        max_idx = max(max(a, b) for a, b in pairs)
        if self._num_keypoints and min_idx >= 1 and max_idx <= self._num_keypoints:
            pairs = [(a - 1, b - 1) for a, b in pairs]
        return tuple((a, b) for a, b in pairs if a >= 0 and b >= 0)

    def _infer_category_id(self) -> int:
        cats = self._coco_gt.loadCats(self._coco_gt.getCatIds())
        if not cats:
            return 0
        for cat in cats:
            if cat.get("name") == "person":
                return int(cat["id"])
        return int(cats[0]["id"])

    def _prediction_category_id(self, cls_id: int) -> int:
        category_ids = getattr(self, "_category_ids", [])
        if 0 <= cls_id < len(category_ids):
            return int(category_ids[cls_id])
        if cls_id in category_ids:
            return int(cls_id)
        return int(self._category_id)

    # =========================================================================
    # Inference loop
    # =========================================================================

    def _predict_all(self) -> None:
        verbose = self.config.verbose
        records = self._image_records
        pbar = tqdm(
            records,
            desc="Pose val",
            total=len(records),
            disable=not verbose or not sys.stderr.isatty(),
            file=sys.stderr,
        )
        for record in pbar:
            file_name = record["file_name"]
            image_id = int(record["id"])
            img_path = Path(file_name)
            if not img_path.is_absolute():
                img_path = self._images_dir / file_name
            if not img_path.exists():
                logger.warning("Skipping missing image: %s", img_path)
                continue
            self._predict_image(img_path, image_id)
            self.seen += 1

    def _predict_image(self, img_path: Path, image_id: int) -> None:
        result = self.model(
            str(img_path),
            conf=self.config.conf_thres,
            iou=self.config.iou_thres,
            imgsz=self.config.imgsz,
            max_det=self.config.max_det,
        )

        if self.config.save_plots and wants_more_plot_samples(
            self.config, len(self._val_sample_records)
        ):
            try:
                pb = (
                    result.boxes.xyxy.cpu().numpy()
                    if len(result) > 0
                    else np.zeros((0, 4), np.float32)
                )
                ps = (
                    result.boxes.conf.cpu().numpy()
                    if len(result) > 0
                    else np.zeros(0, np.float32)
                )
                pc = (
                    result.boxes.cls.cpu().numpy().astype(int)
                    if len(result) > 0
                    else np.zeros(0, int)
                )
                kp = (
                    result.keypoints.data.cpu().numpy()
                    if len(result) > 0 and result.keypoints is not None
                    else None
                )
                self._val_sample_records.append({
                    "img_path": img_path,
                    "image_id": image_id,
                    "pred_boxes": pb,
                    "pred_scores": ps,
                    "pred_classes": pc,
                    "pred_keypoints": kp,
                })
            except Exception as exc:
                logger.warning("Failed to collect pose plot sample data: %s", exc)

        if result.keypoints is None or len(result) == 0:
            return

        kpts = result.keypoints.data
        scores = result.boxes.conf
        classes = getattr(result.boxes, "cls", None)
        # Convert to numpy / list for JSON friendliness.
        kpts_np = kpts.detach().cpu().numpy() if hasattr(kpts, "detach") else kpts
        scores_np = scores.detach().cpu().numpy() if hasattr(scores, "detach") else scores
        if classes is None:
            classes_np = np.full(len(scores_np), self._category_id)
        else:
            classes_np = (
                classes.detach().cpu().numpy()
                if hasattr(classes, "detach")
                else classes
            )

        for instance_kpts, score, cls_id in zip(kpts_np, scores_np, classes_np):
            flat = []
            for x, y, v in instance_kpts:
                flat.extend([float(x), float(y), float(v)])
            self._predictions.append(
                {
                    "image_id": image_id,
                    "category_id": self._prediction_category_id(int(cls_id)),
                    "keypoints": flat,
                    "score": float(score),
                }
            )

    # =========================================================================
    # Evaluation
    # =========================================================================

    def _evaluate_oks_ap(self) -> Dict[str, float]:
        from pycocotools.cocoeval import COCOeval

        pred_path = self.save_dir / "predictions.json"
        with pred_path.open("w") as f:
            json.dump(self._predictions, f)

        if not self._predictions:
            logger.warning("No pose predictions produced; returning zero metrics.")
            return {
                "metrics/keypoints_mAP50-95": 0.0,
                "metrics/keypoints_mAP50": 0.0,
                "metrics/keypoints_mAP75": 0.0,
                "metrics/keypoints_mAP_M": 0.0,
                "metrics/keypoints_mAP_L": 0.0,
                "metrics/keypoints_AR50-95": 0.0,
                "metrics/keypoints_AR50": 0.0,
                "metrics/keypoints_AR75": 0.0,
                "metrics/keypoints_AR_M": 0.0,
                "metrics/keypoints_AR_L": 0.0,
            }

        coco_dt = self._coco_gt.loadRes(str(pred_path))
        coco_eval = COCOeval(self._coco_gt, coco_dt, iouType="keypoints")
        sigmas = self._resolve_oks_sigmas()
        if sigmas is not None:
            coco_eval.params.kpt_oks_sigmas = np.asarray(sigmas, dtype=np.float64)
        coco_eval.evaluate()
        coco_eval.accumulate()
        coco_eval.summarize()
        self._last_coco_eval = coco_eval

        stats = coco_eval.stats  # length 10 for keypoints
        return {
            "metrics/keypoints_mAP50-95": float(stats[0]),
            "metrics/keypoints_mAP50": float(stats[1]),
            "metrics/keypoints_mAP75": float(stats[2]),
            "metrics/keypoints_mAP_M": float(stats[3]),
            "metrics/keypoints_mAP_L": float(stats[4]),
            "metrics/keypoints_AR50-95": float(stats[5]),
            "metrics/keypoints_AR50": float(stats[6]),
            "metrics/keypoints_AR75": float(stats[7]),
            "metrics/keypoints_AR_M": float(stats[8]),
            "metrics/keypoints_AR_L": float(stats[9]),
        }

    def _save_plots(self, metrics: Dict[str, float]) -> None:
        from .val_plotter import ValPlotter, _POSE_METRIC_GROUPS  # noqa: PLC0415

        plots_dir = self.save_dir / "plots"

        def _safe(fn, *args, **kwargs):
            try:
                fn(*args, **kwargs)
            except Exception as exc:
                logger.warning("Plot failed (%s): %s", fn.__name__, exc)

        # Remap keypoints_ keys to the short lookup keys expected by _POSE_METRIC_GROUPS
        key_map = {
            "metrics/keypoints_mAP50-95": "kp_map50-95",
            "metrics/keypoints_mAP50":    "kp_map50",
            "metrics/keypoints_mAP75":    "kp_map75",
            "metrics/keypoints_mAP_M":    "kp_map_m",
            "metrics/keypoints_mAP_L":    "kp_map_l",
            "metrics/keypoints_AR50-95":  "kp_ar50-95",
            "metrics/keypoints_AR50":     "kp_ar50",
            "metrics/keypoints_AR75":     "kp_ar75",
            "metrics/keypoints_AR_M":     "kp_ar_m",
            "metrics/keypoints_AR_L":     "kp_ar_l",
        }
        pm = {key_map[k]: v for k, v in metrics.items() if k in key_map}
        if pm:
            _safe(ValPlotter.plot_metrics_bar, pm,
                  plots_dir / "pose_metrics.png",
                  title="Pose Metrics (OKS-AP)",
                  groups=_POSE_METRIC_GROUPS)

        # PR / P-conf / R-conf curves from the keypoints COCOeval
        if self._last_coco_eval is not None and self._coco_gt is not None:
            cat_names = [c.get("name", str(c["id"]))
                         for c in self._coco_gt.loadCats(self._coco_gt.getCatIds())]
            _safe(ValPlotter.plot_pr_curves,
                  self._last_coco_eval, cat_names, plots_dir, "keypoints")

        # Sample images — GT boxes from COCO + pred boxes/keypoints
        if self._val_sample_records and self._coco_gt is not None:
            try:
                import cv2  # noqa: PLC0415
            except ImportError:
                logger.warning("opencv-python-headless not found — skipping pose sample images")
                return
            samples_dir = plots_dir / "samples"
            for idx, sample in enumerate(self._val_sample_records):
                img_bgr = cv2.imread(str(sample["img_path"]))
                if img_bgr is None:
                    continue
                # GT: bounding boxes derived from COCO annotations
                ann_ids = self._coco_gt.getAnnIds(imgIds=[sample["image_id"]])
                anns = self._coco_gt.loadAnns(ann_ids)
                gt_boxes = np.array(
                    [[a["bbox"][0], a["bbox"][1],
                      a["bbox"][0] + a["bbox"][2], a["bbox"][1] + a["bbox"][3]]
                     for a in anns], dtype=np.float32
                ) if anns else np.zeros((0, 4), np.float32)
                gt_keypoints = []
                for ann in anns:
                    kpts = ann.get("keypoints")
                    if kpts:
                        gt_keypoints.append(
                            np.asarray(kpts, dtype=np.float32).reshape(-1, 3)
                        )
                gt_keypoints_arr = (
                    np.stack(gt_keypoints) if gt_keypoints else None
                )
                category_ids = getattr(self, "_category_ids", []) or []
                if len(category_ids) > 1:
                    # Multi-class pose: label GT/predictions by class in the plot.
                    cat_to_idx = {int(c): i for i, c in enumerate(category_ids)}
                    gt_classes = np.array(
                        [cat_to_idx.get(int(a.get("category_id", 0)), 0) for a in anns],
                        dtype=int,
                    )
                    names = getattr(self.model, "names", None)
                    class_names = (
                        [str(names.get(i, i)) for i in range(len(category_ids))]
                        if isinstance(names, dict)
                        else names
                    )
                else:
                    # Single-class pose is visually category-agnostic.
                    gt_classes = np.zeros(len(anns), int)
                    class_names = None
                _safe(
                    ValPlotter.plot_val_sample,
                    img_bgr,
                    gt_boxes, gt_classes,
                    sample["pred_boxes"], sample["pred_classes"], sample["pred_scores"],
                    class_names,
                    samples_dir / f"val_sample_{idx:02d}.jpg",
                    gt_keypoints=gt_keypoints_arr,
                    pred_keypoints=sample.get("pred_keypoints"),
                    keypoint_edges=self._pose_skeleton,
                )
        logger.info("Pose plots saved → %s", plots_dir)

    def _log_metrics(self, metrics: Dict[str, float]) -> None:
        for key in (
            "metrics/keypoints_mAP50-95",
            "metrics/keypoints_mAP50",
            "metrics/keypoints_mAP75",
        ):
            if key in metrics:
                logger.info("%s: %.4f", key, metrics[key])

    def _resolve_oks_sigmas(self) -> list[float] | None:
        if self.config.oks_sigmas:
            return list(self.config.oks_sigmas)
        if self._num_keypoints == 17:
            return list(COCO17_OKS_SIGMAS)
        if self._num_keypoints:
            return default_oks_sigmas(self._num_keypoints)
        return None
