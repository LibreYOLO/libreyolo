"""Validation result visualisations for LibreYOLO."""

import logging
import re
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

# Re-exported: ConfusionMatrix used to be defined in this module.
from .confusion_matrix import ConfusionMatrix, _box_iou as _box_iou_numpy, _in_crowd

logger = logging.getLogger(__name__)

_COLOR_GT = (50, 200, 50)    # BGR green  — ground-truth
_COLOR_PRED = (30, 80, 220)  # BGR red-ish — predictions
_ALPHA_MASK = 0.35           # mask overlay opacity
_COLOR_TP = (50, 200, 50)    # BGR green  — visualize: true positive
_COLOR_FP = (40, 40, 235)    # BGR red    — visualize: false positive
_COLOR_FN = (0, 165, 255)    # BGR orange — visualize: false negative

# Grouped metric definitions for the bar chart (lookup key is lowercase)
_METRIC_GROUPS = [
    ("mAP",       "#4C8EDA",
     [("map50-95", "mAP50-95"), ("map50", "mAP50"), ("map75", "mAP75"),
      ("map_small", "S"), ("map_medium", "M"), ("map_large", "L")]),
    ("AR",        "#F5A623",
     [("ar1", "AR@1"), ("ar10", "AR@10"), ("ar100", "AR@100"),
      ("ar_small", "S"), ("ar_medium", "M"), ("ar_large", "L")]),
    ("Precision", "#6BAE6D",
     [("p50-95", "P@50-95"), ("p50", "P@50"), ("p75", "P@75")]),
    ("Recall",    "#A87DC8",
     [("r50-95", "R@50-95"), ("r50", "R@50"), ("r75", "R@75")]),
]

_POSE_METRIC_GROUPS = [
    ("OKS-AP", "#4C8EDA",
     [("kp_map50-95", "AP50-95"), ("kp_map50", "AP50"), ("kp_map75", "AP75"),
      ("kp_map_m", "AP_M"), ("kp_map_l", "AP_L")]),
    ("OKS-AR", "#F5A623",
     [("kp_ar50-95", "AR50-95"), ("kp_ar50", "AR50"), ("kp_ar75", "AR75"),
      ("kp_ar_m", "AR_M"), ("kp_ar_l", "AR_L")]),
]


# ---------------------------------------------------------------------------
# visualize=True matching (#887)
# ---------------------------------------------------------------------------

#: Confidence at or above which a prediction is drawn by ``visualize``; the
#: same threshold the sample-image plot draws with.
VISUALIZE_CONF_THRES = 0.25
#: IoU at or above which a prediction can match a ground-truth box.
VISUALIZE_IOU_THRES = 0.5


def visualize_conf_thres(configured) -> float:
    """The confidence ``visualize`` draws at: 0.25, or the run's ``conf`` if higher.

    Postprocessing has already dropped predictions below the configured
    threshold, so drawing below it would report their objects as misses.
    """
    try:
        return max(VISUALIZE_CONF_THRES, float(configured))
    except (TypeError, ValueError):
        return VISUALIZE_CONF_THRES


_VISUALIZE_NAME = re.compile(r"^\d{6}_.*\.jpg$")
#: ``visualize`` sorts its images into these subdirectories: an image with any
#: false positive or false negative (a wrong top-1 for classification) goes to
#: ``errors/``, the rest to ``correct/``.
VISUALIZE_SUBDIRS = ("errors", "correct")


def reset_visualize_dir(save_dir: Path) -> Path:
    """Return ``save_dir/visualize``, cleared of images from an earlier run.

    Only files matching the ``<index>_<stem>.jpg`` names ``visualize`` writes
    are removed, so a reused run directory never mixes two runs' images.
    """
    out_dir = Path(save_dir) / "visualize"
    for folder in (out_dir, *(out_dir / sub for sub in VISUALIZE_SUBDIRS)):
        if folder.is_dir():
            for path in folder.iterdir():
                if path.is_file() and _VISUALIZE_NAME.match(path.name):
                    path.unlink()
    return out_dir


def visualize_subdir(correct: bool) -> str:
    """The ``visualize`` subdirectory for an image: ``correct`` or ``errors``."""
    return VISUALIZE_SUBDIRS[1] if correct else VISUALIZE_SUBDIRS[0]


def image_metrics_entry(match: Dict[str, np.ndarray]) -> Dict[str, float]:
    """One image's ``image_metrics`` entry from a :func:`match_detections` result.

    ``precision`` is ``tp / (tp + fp)`` and ``recall`` ``tp / (tp + fn)``, each
    0.0 when its denominator is 0; ``f1`` is their harmonic mean.
    """
    tp = int(match["tp"].sum())
    fp = len(match["tp"]) - tp
    fn = int(match["fn"].sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "tp": tp,
        "fp": fp,
        "fn": fn,
    }


def match_detections(
    pred_boxes: np.ndarray,    # (N, 4) xyxy pixel coords
    pred_classes: np.ndarray,  # (N,) int
    pred_scores: np.ndarray,   # (N,) float
    gt_boxes: np.ndarray,      # (M, 4) xyxy pixel coords
    gt_classes: np.ndarray,    # (M,) int
    conf_thres: float = VISUALIZE_CONF_THRES,
    iou_thres: float = VISUALIZE_IOU_THRES,
    crowd_boxes: Optional[np.ndarray] = None,  # (K, 4) xyxy pixel coords
    crowd_classes: Optional[np.ndarray] = None,  # (K,) int
) -> Dict[str, np.ndarray]:
    """Split one image's boxes into true positives, false positives and misses.

    Predictions below ``conf_thres`` are dropped. The rest are matched one to
    one with ground truth of the same class, by descending IoU at
    ``iou_thres``. A matched prediction is a true positive, an unmatched one a
    false positive, and an unmatched ground-truth box a false negative, so a
    box with the wrong class counts as one false positive plus one false
    negative. An unmatched prediction inside a same-class crowd region
    (``crowd_boxes``, COCO ``iscrowd=1``) is dropped instead, as mAP ignores
    it (#934).

    Returns ``keep`` (bool mask over the input predictions), ``tp`` (bool mask
    over the kept predictions) and ``fn`` (bool mask over the ground truth).
    """
    pred_boxes = np.asarray(pred_boxes, dtype=np.float64).reshape(-1, 4)
    pred_classes = np.asarray(pred_classes).astype(int).reshape(-1)
    pred_scores = np.asarray(pred_scores, dtype=np.float64).reshape(-1)
    gt_boxes = np.asarray(gt_boxes, dtype=np.float64).reshape(-1, 4)
    gt_classes = np.asarray(gt_classes).astype(int).reshape(-1)

    keep = pred_scores >= conf_thres
    kept_boxes, kept_classes = pred_boxes[keep], pred_classes[keep]
    tp = np.zeros(len(kept_boxes), dtype=bool)
    fn = np.ones(len(gt_boxes), dtype=bool)

    if len(kept_boxes) and len(gt_boxes):
        iou = _box_iou_numpy(gt_boxes, kept_boxes)  # (M, N)
        same_class = gt_classes[:, None] == kept_classes[None, :]
        gt_idxs, pred_idxs = np.where((iou >= iou_thres) & same_class)
        order = np.argsort(-iou[gt_idxs, pred_idxs], kind="stable")
        for gi, pi in zip(gt_idxs[order], pred_idxs[order]):
            if fn[gi] and not tp[pi]:
                fn[gi] = False
                tp[pi] = True

    ignored = ~tp & _in_crowd(
        kept_boxes, kept_classes, crowd_boxes, crowd_classes, iou_thres
    )
    if ignored.any():
        keep[np.flatnonzero(keep)[ignored]] = False
        tp = tp[~ignored]

    return {"keep": keep, "tp": tp, "fn": fn}


# ---------------------------------------------------------------------------
# Confusion-matrix accumulator
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# ValPlotter
# ---------------------------------------------------------------------------

class ValPlotter:
    """Saves validation result visualisations to a plots/ subdirectory."""

    @staticmethod
    def _coco_category_names(coco_eval, cat_ids: list[int]) -> Dict[int, str]:
        coco_gt = getattr(coco_eval, "cocoGt", None)
        if coco_gt is None or not hasattr(coco_gt, "loadCats"):
            return {}
        try:
            cats = coco_gt.loadCats(cat_ids)
        except Exception:
            return {}
        return {int(cat["id"]): str(cat.get("name", cat["id"])) for cat in cats}

    @staticmethod
    def _class_name(
        class_names,
        index: int,
        category_id: int | None = None,
        category_names: Optional[Dict[int, str]] = None,
    ) -> str:
        if isinstance(class_names, dict):
            if category_id is not None and category_id in class_names:
                return str(class_names[category_id])
            if index in class_names:
                return str(class_names[index])
        if category_id is not None and category_names and category_id in category_names:
            return category_names[category_id]
        if class_names and not isinstance(class_names, dict) and index < len(class_names):
            return str(class_names[index])
        return f"cls{category_id}" if category_id is not None else str(index)

    # ------------------------------------------------------------------ #
    # Metrics summary — grouped subplots (mAP | AR | P/R)
    # ------------------------------------------------------------------ #
    @staticmethod
    def plot_metrics_bar(
        metrics: Dict[str, float],
        save_path: Path,
        title: str = "Metrics",
        groups=None,
    ) -> None:
        plt = ValPlotter._require_matplotlib()

        def _norm(k: str) -> str:
            return (
                k.lower()
                .replace("metrics/", "")
                .replace("(b)", "")
                .replace("(m)", "")
                .strip()
            )

        lookup = {_norm(k): float(v) for k, v in metrics.items() if "speed" not in k}

        # Build active groups (only those with at least one matching key)
        active = []
        for grp_name, grp_color, key_pairs in (groups or _METRIC_GROUPS):
            entries = [(lbl, lookup[lk]) for lk, lbl in key_pairs if lk in lookup]
            if entries:
                active.append((grp_name, grp_color, entries))

        if not active:
            return

        ncols = len(active)
        fig, axes = plt.subplots(
            1, ncols,
            figsize=(4.2 * ncols, max(3.5, max(len(e) for _, _, e in active) * 0.45 + 1.5)),
            squeeze=False,
        )
        fig.suptitle(title, fontsize=12, fontweight="bold")

        for col, (grp_name, color, entries) in enumerate(active):
            ax = axes[0, col]
            labels = [lbl for lbl, _ in entries]
            vals = [v for _, v in entries]
            y_pos = range(len(entries))

            ax.barh(y_pos, vals, color=color, edgecolor="white", linewidth=0.7, alpha=0.88)
            ax.set_yticks(y_pos)
            ax.set_yticklabels(labels, fontsize=9)
            ax.set_xlim(0, 1.0)
            ax.set_title(grp_name, fontsize=10, fontweight="bold")
            ax.set_xlabel("Score", fontsize=8)
            ax.grid(axis="x", alpha=0.2, linestyle="--")
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.invert_yaxis()

            for y, val in zip(y_pos, vals):
                ax.text(
                    min(val + 0.012, 0.98), y, f"{val:.3f}",
                    va="center", ha="left", fontsize=8,
                )

        fig.tight_layout()
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        logger.info("Saved metrics chart → %s", save_path)

    # ------------------------------------------------------------------ #
    # Per-class AP bar chart — sorted descending
    # ------------------------------------------------------------------ #
    @staticmethod
    def plot_per_class_ap(
        coco_eval,
        class_names: List[str],
        save_path: Path,
        label: str = "Box",
    ) -> None:
        plt = ValPlotter._require_matplotlib()

        if coco_eval is None or not hasattr(coco_eval, "eval") or coco_eval.eval is None:
            logger.warning("COCOeval not available — skipping per-class AP chart")
            return

        precision = coco_eval.eval.get("precision")  # (T, R, K, A, M)
        if precision is None:
            return

        cat_ids = list(coco_eval.params.catIds)
        category_names = ValPlotter._coco_category_names(coco_eval, cat_ids)
        nc = len(cat_ids)
        ap_vals, ap_names = [], []
        for k in range(nc):
            p = precision[:, :, k, 0, -1]
            valid = p[p > -1]
            if not len(valid):
                continue
            ap_vals.append(float(valid.mean()))
            name = ValPlotter._class_name(
                class_names, k, int(cat_ids[k]), category_names
            )
            ap_names.append(name)

        if not ap_vals:
            return
        n_shown = len(ap_vals)

        # Sort descending by AP
        order = np.argsort(ap_vals)[::-1]
        ap_vals = [ap_vals[i] for i in order]
        ap_names = [ap_names[i] for i in order]

        fig_h = max(4, n_shown * 0.32 + 1.5)
        fig, ax = plt.subplots(figsize=(7, fig_h))
        cmap = plt.get_cmap("RdYlGn")
        bars = ax.barh(
            range(n_shown), ap_vals,
            color=[cmap(v) for v in ap_vals],
            edgecolor="white", linewidth=0.5,
        )
        ax.set_yticks(range(n_shown))
        ax.set_yticklabels(ap_names, fontsize=max(6, 9 - n_shown // 15))
        ax.set_xlim(0, 1.08)
        ax.set_title(f"Per-class mAP50-95 ({label}) — sorted", fontsize=11, fontweight="bold")
        ax.set_xlabel("mAP50-95")
        ax.grid(axis="x", alpha=0.25, linestyle="--")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.invert_yaxis()

        fs_val = max(6, 8 - n_shown // 20)
        for bar, val in zip(bars, ap_vals):
            ax.text(
                val + 0.005, bar.get_y() + bar.get_height() / 2,
                f"{val:.3f}", va="center", fontsize=fs_val,
            )

        fig.tight_layout()
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        logger.info("Saved per-class AP chart → %s", save_path)

    # ------------------------------------------------------------------ #
    # Per-class Recall bar chart — sorted descending
    # ------------------------------------------------------------------ #
    @staticmethod
    def plot_per_class_recall(
        coco_eval,
        class_names: List[str],
        save_path: Path,
        label: str = "Box",
    ) -> None:
        plt = ValPlotter._require_matplotlib()

        if coco_eval is None or not hasattr(coco_eval, "eval") or coco_eval.eval is None:
            logger.warning("COCOeval not available — skipping per-class recall chart")
            return

        recall = coco_eval.eval.get("recall")  # (T, K, A, M)
        if recall is None:
            return

        cat_ids = list(coco_eval.params.catIds)
        category_names = ValPlotter._coco_category_names(coco_eval, cat_ids)
        nc = len(cat_ids)
        rec_vals, rec_names = [], []
        for k in range(nc):
            r = recall[:, k, 0, -1]
            valid = r[r > -1]
            if not len(valid):
                continue
            rec_vals.append(float(valid.mean()))
            name = ValPlotter._class_name(
                class_names, k, int(cat_ids[k]), category_names
            )
            rec_names.append(name)

        if not rec_vals:
            return
        n_shown = len(rec_vals)

        order = np.argsort(rec_vals)[::-1]
        rec_vals = [rec_vals[i] for i in order]
        rec_names = [rec_names[i] for i in order]

        fig_h = max(4, n_shown * 0.32 + 1.5)
        fig, ax = plt.subplots(figsize=(7, fig_h))
        cmap = plt.get_cmap("RdYlGn")
        bars = ax.barh(
            range(n_shown), rec_vals,
            color=[cmap(v) for v in rec_vals],
            edgecolor="white", linewidth=0.5,
        )
        ax.set_yticks(range(n_shown))
        ax.set_yticklabels(rec_names, fontsize=max(6, 9 - n_shown // 15))
        ax.set_xlim(0, 1.08)
        ax.set_title(f"Per-class Recall@50-95 ({label}) — sorted", fontsize=11, fontweight="bold")
        ax.set_xlabel("Recall@50-95")
        ax.grid(axis="x", alpha=0.25, linestyle="--")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.invert_yaxis()

        fs_val = max(6, 8 - n_shown // 20)
        for bar, val in zip(bars, rec_vals):
            ax.text(
                val + 0.005, bar.get_y() + bar.get_height() / 2,
                f"{val:.3f}", va="center", fontsize=fs_val,
            )

        fig.tight_layout()
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        logger.info("Saved per-class recall chart → %s", save_path)

    # ------------------------------------------------------------------ #
    # Confusion matrix heatmap
    # ------------------------------------------------------------------ #
    @staticmethod
    def plot_confusion_matrix(
        matrix: np.ndarray,
        class_names: List[str],
        save_path: Path,
        normalize: bool = True,
        background: bool = True,
    ) -> None:
        """Draw ``matrix[actual, predicted]`` as a heatmap.

        ``background`` says whether the last row and column are the detection
        background class; classification matrices have none.
        """
        plt = ValPlotter._require_matplotlib()

        size = matrix.shape[0]  # (nc+1, nc+1) with background, else (nc, nc)
        nc = size - 1 if background else size
        labels = [ValPlotter._class_name(class_names, k) for k in range(nc)]
        if background:
            labels.append("background")

        disp = matrix.astype(float)
        if normalize:
            row_sums = disp.sum(axis=1, keepdims=True)
            row_sums[row_sums == 0] = 1
            disp = disp / row_sums

        # Grows with the class count up to ~100 classes; a wider matrix
        # (ImageNet, LVIS) keeps that canvas instead of an unbounded one.
        side = min(max(6, size * 0.5 + 1.5), 52)
        fig, ax = plt.subplots(figsize=(side, side * 0.85))
        im = ax.imshow(disp, interpolation="nearest", cmap="Blues",
                       vmin=0, vmax=1.0 if normalize else None)
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

        ticks = np.arange(size)
        fs = max(5, 9 - size // 8)
        if size <= 100:
            ax.set_xticks(ticks)
            ax.set_yticks(ticks)
            ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=fs)
            ax.set_yticklabels(labels, fontsize=fs)
        else:  # too many classes for readable tick labels
            ax.set_xticks([])
            ax.set_yticks([])

        # Fixed threshold: 0.5 for normalised (values in [0,1]),
        # or 30% of max for raw counts.
        thresh = 0.5 if normalize else disp.max() * 0.3
        show_cells = size <= 30  # skip text for very large matrices
        fs_cell = max(4, 7 - size // 10)
        if show_cells:
            for i in range(size):
                for j in range(size):
                    v = disp[i, j]
                    txt = f"{v:.2f}" if normalize else str(int(matrix[i, j]))
                    ax.text(
                        j, i, txt,
                        ha="center", va="center",
                        color="white" if v > thresh else "black",
                        fontsize=fs_cell,
                    )

        ax.set_ylabel("Actual", fontsize=10)
        ax.set_xlabel("Predicted", fontsize=10)
        suffix = " (normalised)" if normalize else ""
        ax.set_title(f"Confusion Matrix{suffix}", fontsize=11, fontweight="bold")
        fig.tight_layout()
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        logger.info("Saved confusion matrix → %s", save_path)

    # ------------------------------------------------------------------ #
    # Precision–Recall, P–Conf and R–Conf curves
    # ------------------------------------------------------------------ #
    @staticmethod
    def plot_pr_curves(
        coco_eval,
        class_names: List[str],
        save_dir: Path,
        label: str = "box",
    ) -> None:
        """Save three plots to save_dir using pycocotools eval data (IoU = 0.5).

        Files produced:
          pr_curve_{label}.png
          precision_conf_{label}.png
          recall_conf_{label}.png

        Mean across classes is drawn as a thick black line.
        Per-class lines are thin; legend is shown only when nc ≤ 5.
        """
        plt = ValPlotter._require_matplotlib()

        if coco_eval is None or not hasattr(coco_eval, "eval") or coco_eval.eval is None:
            logger.warning("COCOeval not available — skipping PR curves")
            return

        prec_arr = coco_eval.eval.get("precision")  # (T, R, K, A, M)
        score_arr = coco_eval.eval.get("scores")     # (T, R, K, A, M)
        if prec_arr is None:
            return

        # IoU=0.5 (index 0), all areas (index 0), maxDet=100 (index -1)
        p_mat = prec_arr[0, :, :, 0, -1].copy().astype(float)   # (101, K)
        s_mat = (score_arr[0, :, :, 0, -1].copy().astype(float)
                 if score_arr is not None else None)

        p_mat[p_mat < 0] = np.nan
        if s_mat is not None:
            s_mat[s_mat < 0] = np.nan

        rec_thrs = np.linspace(0.0, 1.0, 101)
        nc = p_mat.shape[1]
        cat_ids = list(getattr(coco_eval.params, "catIds", []))
        category_names = ValPlotter._coco_category_names(coco_eval, cat_ids)
        names = [
            ValPlotter._class_name(
                class_names,
                k,
                int(cat_ids[k]) if k < len(cat_ids) else None,
                category_names,
            )
            for k in range(nc)
        ]
        show_legend = nc <= 5

        cmap_cls = plt.get_cmap("tab20" if nc > 10 else "tab10")
        threshold_label = "OKS=0.5" if label.lower() == "keypoints" else "IoU=0.5"

        p_mean = np.nanmean(p_mat, axis=1)   # (101,)
        s_mean = (np.nanmean(s_mat, axis=1)  # (101,)
                  if s_mat is not None else None)

        save_dir.mkdir(parents=True, exist_ok=True)

        def _base_ax(xlabel: str, ylabel: str, ttl: str):
            fig, ax = plt.subplots(figsize=(7, 5))
            ax.set_xlabel(xlabel, fontsize=10)
            ax.set_ylabel(ylabel, fontsize=10)
            ax.set_title(ttl, fontsize=11, fontweight="bold")
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1.05)
            ax.grid(alpha=0.2, linestyle="--")
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            return fig, ax

        # -------- 1. Precision–Recall ----------------------------------------
        fig, ax = _base_ax(
            "Recall", "Precision",
            f"Precision–Recall ({label.upper()}, {threshold_label})",
        )
        for k in range(nc):
            v = ~np.isnan(p_mat[:, k])
            if v.any():
                ax.plot(
                    rec_thrs[v], p_mat[v, k],
                    color=cmap_cls(k % 20 / 20),
                    linewidth=0.8, alpha=0.45,
                    label=names[k] if show_legend else None,
                )
        valid_m = ~np.isnan(p_mean)
        ax.plot(
            rec_thrs[valid_m], p_mean[valid_m],
            color="black", linewidth=2.5, zorder=5,
            label=f"mean  AP={np.nanmean(p_mean):.3f}",
        )
        ax.legend(fontsize=8, loc="lower left")
        fig.tight_layout()
        fig.savefig(save_dir / f"pr_curve_{label}.png", dpi=150, bbox_inches="tight")
        plt.close(fig)
        logger.info("Saved PR curve → %s", save_dir / f"pr_curve_{label}.png")

        if s_mat is None:
            logger.warning("'scores' not in COCOeval — skipping P-conf and R-conf plots")
            return

        # -------- 2. Precision–Confidence ------------------------------------
        fig, ax = _base_ax(
            "Confidence threshold", "Precision",
            f"Precision vs Confidence ({label.upper()}, {threshold_label})",
        )
        for k in range(nc):
            v = ~np.isnan(p_mat[:, k]) & ~np.isnan(s_mat[:, k])
            if v.any():
                s_k = s_mat[v, k]
                p_k = p_mat[v, k]
                order = np.argsort(s_k)
                ax.plot(
                    s_k[order], p_k[order],
                    color=cmap_cls(k % 20 / 20),
                    linewidth=0.8, alpha=0.45,
                    label=names[k] if show_legend else None,
                )
        v_m = ~np.isnan(p_mean) & ~np.isnan(s_mean)
        if v_m.any():
            om = np.argsort(s_mean[v_m])
            ax.plot(
                s_mean[v_m][om], p_mean[v_m][om],
                color="black", linewidth=2.5, zorder=5,
                label="mean",
            )
        ax.legend(fontsize=8, loc="lower right")
        fig.tight_layout()
        fig.savefig(save_dir / f"precision_conf_{label}.png", dpi=150, bbox_inches="tight")
        plt.close(fig)
        logger.info("Saved P-conf curve → %s", save_dir / f"precision_conf_{label}.png")

        # -------- 3. Recall–Confidence ---------------------------------------
        fig, ax = _base_ax(
            "Confidence threshold", "Recall",
            f"Recall vs Confidence ({label.upper()}, {threshold_label})",
        )
        for k in range(nc):
            v = ~np.isnan(s_mat[:, k])
            if v.any():
                s_k = s_mat[v, k]
                r_k = rec_thrs[v]
                order = np.argsort(s_k)
                ax.plot(
                    s_k[order], r_k[order],
                    color=cmap_cls(k % 20 / 20),
                    linewidth=0.8, alpha=0.45,
                    label=names[k] if show_legend else None,
                )
        v_m2 = ~np.isnan(s_mean)
        if v_m2.any():
            om2 = np.argsort(s_mean[v_m2])
            ax.plot(
                s_mean[v_m2][om2], rec_thrs[v_m2][om2],
                color="black", linewidth=2.5, zorder=5,
                label="mean",
            )
        ax.legend(fontsize=8, loc="upper right")
        fig.tight_layout()
        fig.savefig(save_dir / f"recall_conf_{label}.png", dpi=150, bbox_inches="tight")
        plt.close(fig)
        logger.info("Saved R-conf curve → %s", save_dir / f"recall_conf_{label}.png")

    # ------------------------------------------------------------------ #
    # F1–Confidence curve
    # ------------------------------------------------------------------ #
    @staticmethod
    def plot_f1_curve(
        curves: Dict[str, np.ndarray],
        class_names: List[str],
        save_path: Path,
        label: str = "box",
    ) -> None:
        """Save the F1 vs confidence plot from ``COCOEvaluator.confidence_curves``.

        One thin line per class and the class mean as a thick black line,
        annotated with the confidence where the mean peaks.
        """
        plt = ValPlotter._require_matplotlib()

        px = np.asarray(curves["px"], dtype=float)
        f1 = np.asarray(curves["f1"], dtype=float)
        labels = [int(v) for v in curves["labels"]]
        if not f1.size:
            return
        show_legend = len(labels) <= 5
        cmap_cls = plt.get_cmap("tab20" if len(labels) > 10 else "tab10")

        fig, ax = plt.subplots(figsize=(7, 5))
        ax.set_xlabel("Confidence threshold", fontsize=10)
        ax.set_ylabel("F1", fontsize=10)
        ax.set_title(
            f"F1 vs Confidence ({label.upper()}, IoU=0.5)",
            fontsize=11, fontweight="bold",
        )
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.05)
        ax.grid(alpha=0.2, linestyle="--")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        for row, class_index in enumerate(labels):
            ax.plot(
                px, f1[row],
                color=cmap_cls(row % 20 / 20),
                linewidth=0.8, alpha=0.45,
                label=(
                    ValPlotter._class_name(class_names, class_index)
                    if show_legend else None
                ),
            )
        mean = f1.mean(axis=0)
        best = int(mean.argmax())
        ax.plot(
            px, mean,
            color="black", linewidth=2.5, zorder=5,
            label=f"mean  F1={mean[best]:.3f} at {px[best]:.3f}",
        )
        ax.legend(fontsize=8, loc="lower left")
        fig.tight_layout()
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        logger.info("Saved F1-conf curve → %s", save_path)

    # ------------------------------------------------------------------ #
    # Single validation-sample image — GT left | Predictions right
    # ------------------------------------------------------------------ #
    @staticmethod
    def plot_val_sample(
        img_bgr: np.ndarray,
        gt_boxes: np.ndarray,       # (M, 4) xyxy float
        gt_classes: np.ndarray,     # (M,) int
        pred_boxes: np.ndarray,     # (N, 4) xyxy float
        pred_classes: np.ndarray,   # (N,) int
        pred_scores: np.ndarray,    # (N,) float
        class_names: Optional[List[str]],
        save_path: Path,
        pred_masks: Optional[np.ndarray] = None,  # (N, H, W) original pixel space
        gt_masks: Optional[np.ndarray] = None,    # (M, H, W) original pixel space
        gt_keypoints: Optional[np.ndarray] = None,
        pred_keypoints: Optional[np.ndarray] = None,
        keypoint_edges: Optional[tuple[tuple[int, int], ...]] = None,
        conf_thres: float = 0.25,
    ) -> None:
        """Save a side-by-side composite: Ground Truth (left) | Predictions (right)."""
        cv2 = ValPlotter._require_cv2()

        h, w = img_bgr.shape[:2]

        def _cls_name(c: int) -> str:
            return ValPlotter._class_name(class_names, c, c)

        def _put_label(canvas, text: str, x1: int, y: int, color: tuple, above: bool) -> None:
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
            if above:
                y0 = max(y - th - 3, 0)
                cv2.rectangle(canvas, (x1, y0), (x1 + tw + 4, y0 + th + 3), color, -1)
                cv2.putText(canvas, text, (x1 + 2, y0 + th),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
            else:
                y1_end = min(y + th + 3, h - 1)
                cv2.rectangle(canvas, (x1, y), (x1 + tw + 4, y1_end), color, -1)
                cv2.putText(canvas, text, (x1 + 2, y + th),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)

        def _draw_keypoints(
            canvas: np.ndarray,
            keypoints: Optional[np.ndarray],
            color_bgr: tuple,
        ) -> np.ndarray:
            if keypoints is None:
                return canvas
            arr = np.asarray(keypoints)
            if arr.size == 0:
                return canvas
            if arr.ndim == 2:
                arr = arr[None, ...]

            from PIL import Image  # noqa: PLC0415
            from libreyolo.utils.drawing import draw_keypoints  # noqa: PLC0415

            rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
            pil = Image.fromarray(rgb)
            drawn = draw_keypoints(
                pil,
                arr,
                point_color=color_bgr[::-1],
                edge_color=color_bgr[::-1],
                edges=keypoint_edges or (),
                conf_thres=conf_thres,
            )
            return cv2.cvtColor(np.asarray(drawn), cv2.COLOR_RGB2BGR)

        # ---- Left panel: Ground Truth ----
        img_gt = img_bgr.copy()
        if gt_masks is not None and len(gt_masks):
            overlay = img_gt.copy()
            for m in gt_masks:
                if m.ndim != 2:
                    m = m[0]
                if m.shape != (h, w):
                    m = cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
                overlay[m > 0] = _COLOR_GT
            cv2.addWeighted(overlay, _ALPHA_MASK, img_gt, 1 - _ALPHA_MASK, 0, img_gt)
        for i, box in enumerate(gt_boxes):
            x1, y1, x2, y2 = int(box[0]), int(box[1]), int(box[2]), int(box[3])
            cv2.rectangle(img_gt, (x1, y1), (x2, y2), _COLOR_GT, 2)
            _put_label(img_gt, _cls_name(int(gt_classes[i])), x1, y1, _COLOR_GT, above=True)
        img_gt = _draw_keypoints(img_gt, gt_keypoints, _COLOR_GT)

        # ---- Right panel: Predictions ----
        img_pred = img_bgr.copy()

        if pred_masks is not None and len(pred_masks):
            overlay = img_pred.copy()
            for idx, mask in enumerate(pred_masks):
                if idx < len(pred_scores) and pred_scores[idx] < conf_thres:
                    continue
                m = mask if mask.ndim == 2 else mask[0]
                if m.shape != (h, w):
                    m = cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
                overlay[m > 0] = _COLOR_PRED
            cv2.addWeighted(overlay, _ALPHA_MASK, img_pred, 1 - _ALPHA_MASK, 0, img_pred)

        for i, box in enumerate(pred_boxes):
            if pred_scores[i] < conf_thres:
                continue
            x1, y1, x2, y2 = int(box[0]), int(box[1]), int(box[2]), int(box[3])
            cv2.rectangle(img_pred, (x1, y1), (x2, y2), _COLOR_PRED, 2)
            text = f"{_cls_name(int(pred_classes[i]))} {pred_scores[i]:.2f}"
            _put_label(img_pred, text, x1, y2, _COLOR_PRED, above=False)
        pred_kpts = pred_keypoints
        if pred_kpts is not None and len(pred_scores):
            pred_kpts = np.asarray(pred_kpts)[np.asarray(pred_scores) >= conf_thres]
        img_pred = _draw_keypoints(img_pred, pred_kpts, _COLOR_PRED)

        # ---- Header bar with panel labels ----
        header_h = 26
        header = np.full((header_h, w * 2 + 4, 3), 35, dtype=np.uint8)
        cv2.putText(header, "Ground Truth", (8, header_h - 7),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, _COLOR_GT, 1, cv2.LINE_AA)
        cv2.putText(header, "Predictions", (w + 12, header_h - 7),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, _COLOR_PRED, 1, cv2.LINE_AA)

        # ---- Compose ----
        divider = np.full((h, 4, 3), 90, dtype=np.uint8)
        row = np.hstack([img_gt, divider, img_pred])
        combined = np.vstack([header, row])

        save_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(save_path), combined)
        logger.info("Saved val sample → %s", save_path)

    # ------------------------------------------------------------------ #
    # visualize=True images (#887)
    # ------------------------------------------------------------------ #
    @staticmethod
    def _fit_font_scale(cv2, lines: List[str], max_width: int, scale: float) -> float:
        """Shrink ``scale`` until the widest of ``lines`` fits ``max_width``."""
        widest = max(lines, key=len) if lines else ""
        while scale > 0.25:
            (tw, _), _ = cv2.getTextSize(widest, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
            if tw <= max_width:
                break
            scale *= 0.9
        return scale

    @staticmethod
    def _readable_canvas(cv2, img_bgr: np.ndarray, min_side: int = 320):
        """Upscale tiny images (e.g. 32x32) so the drawn text is legible.

        Returns the canvas and the integer scale factor applied to it.
        """
        h, w = img_bgr.shape[:2]
        factor = max(1, int(np.ceil(min_side / max(min(h, w), 1))))
        if factor == 1:
            return img_bgr.copy(), 1
        return (
            cv2.resize(img_bgr, (w * factor, h * factor), interpolation=cv2.INTER_NEAREST),
            factor,
        )

    @staticmethod
    def plot_classify_visualize(
        img_bgr: np.ndarray,
        gt_name: str,
        pred_name: str,
        pred_score: float,
        save_path: Path,
        show_labels: bool = True,
        show_conf: bool = True,
        correct: Optional[bool] = None,
    ) -> None:
        """Save one classified image framed green (correct) or red (wrong).

        With ``show_labels`` the label and the top-1 prediction are written on
        the image, sized to fit its width; ``show_conf`` adds the score.
        """
        cv2 = ValPlotter._require_cv2()
        canvas, _ = ValPlotter._readable_canvas(cv2, img_bgr)
        h, w = canvas.shape[:2]
        if correct is None:
            correct = gt_name == pred_name
        frame = _COLOR_TP if correct else _COLOR_FP
        cv2.rectangle(canvas, (0, 0), (w - 1, h - 1), frame, max(2, w // 160))

        pred_text = f"Pred: {pred_name}" if show_labels else "Pred"
        if show_conf:
            pred_text += f" {pred_score:.2f}"
        lines = [(pred_text, frame)]
        if show_labels:
            lines.insert(0, (f"GT: {gt_name}", _COLOR_TP))
        if show_labels or show_conf:
            pad = max(4, w // 100)
            scale = ValPlotter._fit_font_scale(
                cv2, [t for t, _ in lines], w - 2 * pad, max(0.4, w / 900)
            )
            thickness = max(1, int(round(scale * 1.5)))
            (_, th), base = cv2.getTextSize("Ag", cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
            line_h = th + base + pad
            overlay = canvas.copy()
            cv2.rectangle(overlay, (0, 0), (w, min(line_h * len(lines) + pad, h)), (20, 20, 20), -1)
            cv2.addWeighted(overlay, 0.6, canvas, 0.4, 0, canvas)
            for i, (text, color) in enumerate(lines):
                cv2.putText(canvas, text, (pad, pad + th + i * line_h),
                            cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)

        save_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(save_path), canvas)

    @staticmethod
    def plot_detection_visualize(
        img_bgr: np.ndarray,
        gt_boxes: np.ndarray,
        gt_classes: np.ndarray,
        pred_boxes: np.ndarray,
        pred_classes: np.ndarray,
        pred_scores: np.ndarray,
        class_names: Optional[List[str]],
        save_path: Path,
        show_labels: bool = True,
        show_conf: bool = True,
        conf_thres: float = VISUALIZE_CONF_THRES,
        iou_thres: float = VISUALIZE_IOU_THRES,
        crowd_boxes: Optional[np.ndarray] = None,
        crowd_classes: Optional[np.ndarray] = None,
    ) -> None:
        """Save one image with its true positives, false positives and misses.

        True positives are green, false positives red and false negatives
        (unmatched ground truth) orange; a header counts each. Matching is
        :func:`match_detections`, so predictions a crowd region ignores are
        not drawn.
        """
        cv2 = ValPlotter._require_cv2()
        match = match_detections(
            pred_boxes, pred_classes, pred_scores, gt_boxes, gt_classes,
            conf_thres=conf_thres, iou_thres=iou_thres,
            crowd_boxes=crowd_boxes, crowd_classes=crowd_classes,
        )
        canvas, factor = ValPlotter._readable_canvas(cv2, img_bgr)
        h, w = canvas.shape[:2]
        gt_boxes = np.asarray(gt_boxes, dtype=np.float64).reshape(-1, 4) * factor
        gt_classes = np.asarray(gt_classes).astype(int).reshape(-1)
        keep = match["keep"]
        boxes = np.asarray(pred_boxes, dtype=np.float64).reshape(-1, 4)[keep] * factor
        classes = np.asarray(pred_classes).astype(int).reshape(-1)[keep]
        scores = np.asarray(pred_scores, dtype=np.float64).reshape(-1)[keep]

        scale = max(0.4, min(h, w) / 1400)
        thickness = max(1, int(round(scale * 1.5)))

        def _draw(box, color, text, below=False):
            # Predictions are labelled above their box and misses below it,
            # so a wrong-class pair on one object keeps both labels readable.
            x1, y1, x2, y2 = (int(round(v)) for v in box)
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, max(2, thickness * 2))
            if not text:
                return
            fs = ValPlotter._fit_font_scale(cv2, [text], w - 4, scale)
            (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, fs, thickness)
            label_h = th + base + 2
            x = min(max(x1, 0), max(w - tw - 4, 0))
            if below:
                y0 = y2 if y2 + label_h <= h else y2 - label_h  # else inside
            else:
                y0 = y1 - label_h if y1 - label_h >= 0 else y1  # else inside
            y0 = min(max(y0, 0), max(h - label_h, 0))
            cv2.rectangle(canvas, (x, y0), (x + tw + 4, y0 + th + base + 2), color, -1)
            cv2.putText(canvas, text, (x + 2, y0 + th + 1), cv2.FONT_HERSHEY_SIMPLEX,
                        fs, (255, 255, 255), thickness, cv2.LINE_AA)

        def _text(cls: int, score: Optional[float]) -> str:
            parts = []
            if show_labels:
                parts.append(ValPlotter._class_name(class_names, int(cls), int(cls)))
            if show_conf and score is not None:
                parts.append(f"{score:.2f}")
            return " ".join(parts)

        for gi in np.flatnonzero(match["fn"]):
            _draw(gt_boxes[gi], _COLOR_FN, _text(gt_classes[gi], None), below=True)
        for i in range(len(boxes)):
            color = _COLOR_TP if match["tp"][i] else _COLOR_FP
            _draw(boxes[i], color, _text(classes[i], scores[i]))

        n_tp = int(match["tp"].sum())
        counts = [
            (f"TP {n_tp}", _COLOR_TP),
            (f"FP {len(boxes) - n_tp}", _COLOR_FP),
            (f"FN {int(match['fn'].sum())}", _COLOR_FN),
            (f"conf>={conf_thres:g} IoU>={iou_thres:g}", (200, 200, 200)),
        ]
        header_scale = ValPlotter._fit_font_scale(
            cv2, ["   ".join(t for t, _ in counts)], w - 16, max(0.45, w / 1600)
        )
        (_, th), base = cv2.getTextSize("Ag", cv2.FONT_HERSHEY_SIMPLEX, header_scale, 1)
        header_h = th + base + 12
        header = np.full((header_h, w, 3), 35, dtype=np.uint8)
        x = 8
        for text, color in counts:
            cv2.putText(header, text, (x, header_h - base - 5), cv2.FONT_HERSHEY_SIMPLEX,
                        header_scale, color, 1, cv2.LINE_AA)
            (tw, _), _ = cv2.getTextSize(text + "   ", cv2.FONT_HERSHEY_SIMPLEX, header_scale, 1)
            x += tw

        save_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(save_path), np.vstack([header, canvas]))

    # ------------------------------------------------------------------ #
    # Dependency helpers (lazy — not imported at module level)
    # ------------------------------------------------------------------ #
    @staticmethod
    def _require_matplotlib():
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt  # noqa: PLC0415
            return plt
        except ImportError:
            raise ImportError(
                "matplotlib is required for save_plots. "
                "Install with: pip install 'libreyolo[plots]'"
            )

    @staticmethod
    def _require_cv2():
        try:
            import cv2  # noqa: PLC0415
            return cv2
        except ImportError:
            raise ImportError(
                "opencv-python-headless is required for sample image plots. "
                "Install with: pip install opencv-python-headless"
            )
