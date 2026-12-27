"""Training images of LibreYOLO26: the mosaic, the colors, and turned images for oriented boxes.

The mosaic and the colors are those of the recipe behind the published RF100-VL scores.
"""

from __future__ import annotations

import math
import random

import cv2
import numpy as np

from ...data.augment.color import augment_hsv
from ...data.augment.mosaic import get_mosaic_coordinate
from ...data.augment.yolo9 import YOLO9MosaicMixupDataset, YOLO9TrainTransform
from ...preprocess.libreyolo26 import FILL

MIN_SIDE = 1.0
# What must be left of a box after cutting: pixels per side, and part of its area
MIN_CUT_SIDE = 2.0
MIN_VISIBLE = 0.1


def warp(image, matrix, offset, size):
    """Moves every point p of the image to ``matrix @ p + offset``."""
    # OpenCV counts from the middle of a pixel, labels from its corner
    matrix = np.column_stack([matrix, matrix @ [0.5, 0.5] + offset - 0.5])
    return cv2.warpAffine(image, matrix, size, borderValue=(FILL,) * 3)


def warp_boxes(rows, matrix, offset, size):
    """Moves boxes with their image. Drops those with too little left inside ``size``."""
    corners = rows[:, [0, 1, 2, 1, 2, 3, 0, 3]].reshape(-1, 4, 2) @ matrix.T + offset
    low, high = corners.min(axis=1), corners.max(axis=1)
    area = (high - low).prod(axis=1)
    low, high = low.clip(0, size), high.clip(0, size)
    left = high - low
    kept = (left >= MIN_CUT_SIDE).all(axis=1) & (left.prod(axis=1) >= MIN_VISIBLE * area)
    return np.column_stack([low, high, rows[:, 4:]])[kept].astype(np.float32), kept


def warp_outline(ring, matrix, offset, size):
    """Moves a polygon with its image and cuts it at the four sides (Sutherland and Hodgman, 1974)."""
    ring = ring @ matrix.T + offset
    for axis, far in ((0, False), (0, True), (1, False), (1, True)):
        depth = size[axis] - ring[:, axis] if far else ring[:, axis]
        inside, following = depth >= 0, np.roll(ring, -1, axis=0)
        if inside.all():
            continue
        crosses = inside != np.roll(inside, -1)
        share = depth / np.where(crosses, depth - np.roll(depth, -1), 1.0)
        points = np.stack([ring, ring + share[:, None] * (following - ring)], axis=1)
        ring = points[np.stack([inside, crosses], axis=1)]
    return ring


def change_colors(image):
    """Random brightness, saturation and color balance, together in one matrix."""
    brightness, saturation = random.uniform(0.65, 1.35), random.uniform(0.5, 1.5)
    balance = [[brightness * random.uniform(0.94, 1.06)] for _ in range(3)]
    return cv2.transform(image, balance * (saturation * np.eye(3) + (1 - saturation) / 3))


class ColorTransform(YOLO9TrainTransform):
    """The shared transform with other color changes."""

    def __init__(self, hsv_prob, **kwargs):
        super().__init__(hsv_prob=0.0, **kwargs)
        self.color_prob = hsv_prob

    def __call__(self, image, targets, input_dim, segments=None):
        if random.random() < self.color_prob:
            image = change_colors(image)
        return super().__call__(image, targets, input_dim, segments)


class Mosaic(YOLO9MosaicMixupDataset):
    """Four images that meet at a random point, seen through a random window near the middle."""

    def _get_mosaic_item(self, index):
        height, width = self.input_dim
        whole = 2 * width, 2 * height
        canvas = np.full((2 * height, 2 * width, 3), FILL, dtype=np.uint8)
        point = random.randint(width // 2, width * 3 // 2), random.randint(height // 2, height * 3 // 2)
        labels, outlines = [], []
        for slot in range(4):
            image, rows, _, _, *extra = self.dataset.pull_item(self._rand_partner_index() if slot else index)
            (x1, y1, x2, y2), (left, top, right, bottom) = get_mosaic_coordinate(
                canvas, slot, *point, image.shape[1], image.shape[0], height, width
            )
            canvas[y1:y2, x1:x2] = image[top:bottom, left:right]
            offset = np.array([x1 - left, y1 - top])
            rows, kept = warp_boxes(rows, np.eye(2), offset, whole)
            labels.append(rows)
            if extra:  # outlines, a list of rings for each box
                rings = extra[0] or [[]] * len(kept)
                outlines += [[warp_outline(ring, np.eye(2), offset, whole) for ring in r] for r, keep in zip(rings, kept) if keep]

        matrix, offset = self._window(width, height)
        image = warp(canvas, matrix, offset, (width, height))
        labels, kept = warp_boxes(np.concatenate(labels), matrix, offset, (width, height))
        if extra:
            outlines = [[warp_outline(ring, matrix, offset, (width, height)) for ring in r] for r, keep in zip(outlines, kept) if keep]
            image, labels, outlines = self._apply_copy_paste(image, labels, outlines)
            image, labels, masks = self.preproc(image, labels, self.input_dim, outlines)
            return image, labels, (height, width), index, masks
        image, labels = self.preproc(image, labels, self.input_dim)
        if self.enable_mixup and random.random() < self.mixup_prob:
            image, labels = self._mixup(image, labels)
        return image, labels, (height, width), index

    def _window(self, width, height):
        """A scaled and moved view of the four images, on request also turned and sheared."""
        scale = random.uniform(*self.scale)
        turn, shear_x, shear_y = (math.radians(random.uniform(-a, a)) for a in (self.degrees, self.shear, self.shear))
        cos, sin = math.cos(turn), math.sin(turn)
        matrix = scale * np.array([[cos, -sin], [sin, cos]]) @ [[1, math.tan(shear_x)], [math.tan(shear_y), 1]]
        middle = []
        for side in (width, height):
            most = abs(side - side / (2 * scale))  # further, it would leave the four images
            middle.append(side + np.clip(random.uniform(-self.translate, self.translate) * side, -most, most))
        return matrix, np.array([width, height]) / 2 - matrix @ middle


class OBBTransform:
    """Turns, scales, moves and flips an image as a whole, so a rectangle stays one.

    Takes rows x1, y1, x2, y2, class, angle, where the corners are those of the box before
    it is turned. Returns rows of class, x, y, width, height and angle in pixels. Class -1
    is an empty row.
    """

    def __init__(self, max_labels, flip_prob, flipud, hsv_prob, degrees, translate, scale):
        self.max_labels = max_labels
        self.flip_prob, self.flipud, self.hsv_prob = flip_prob, flipud, hsv_prob
        self.degrees, self.translate, self.scale = degrees, translate, scale
        self.moving = True

    def __call__(self, image, targets, input_dim):
        height, width = input_dim
        image = image.copy()
        if random.random() < self.hsv_prob:
            augment_hsv(image)
        scale = min(height / image.shape[0], width / image.shape[1])
        turn, shift = 0.0, (0.0, 0.0)
        if self.moving:
            turn = math.radians(random.uniform(-self.degrees, self.degrees))
            scale *= random.uniform(*self.scale)
            shift = [random.uniform(-self.translate, self.translate) * side for side in (width, height)]
        flip_x, flip_y = random.random() < self.flip_prob, random.random() < self.flipud

        # From image to canvas: flip, turn and scale around the middle, then move
        cos, sin = math.cos(turn) * scale, math.sin(turn) * scale
        matrix = np.array([[cos, -sin], [sin, cos]]) @ np.diag([-1 if flip_x else 1, -1 if flip_y else 1])
        middle = np.array([image.shape[1], image.shape[0]]) / 2
        offset = np.array([width, height]) / 2 + shift - matrix @ middle
        image = warp(image, matrix, offset, (width, height))

        rows = np.full((self.max_labels, 6), -1.0, dtype=np.float32)
        if len(targets):
            targets = np.asarray(targets, dtype=np.float64)
            centers = (targets[:, :2] + targets[:, 2:4]) / 2 @ matrix.T + offset
            sizes = (targets[:, 2:4] - targets[:, :2]) * scale
            angles = targets[:, 5] * (-1 if flip_x != flip_y else 1) + turn
            angles = (angles + math.pi / 2) % math.pi - math.pi / 2
            keep = ((centers >= 0) & (centers < [width, height])).all(1) & (sizes > MIN_SIDE).all(1)
            labels = np.column_stack([targets[:, 4], centers, sizes, angles])[keep][: self.max_labels]
            rows[: len(labels)] = labels
        image = image[:, :, ::-1].transpose(2, 0, 1)
        return np.ascontiguousarray(image, dtype=np.float32) / 255.0, rows


class OBBDataset:
    """Gives the shared trainer one transformed image at a time."""

    def __init__(self, dataset, img_size, preproc, **_):
        self.dataset, self.input_dim, self.preproc = dataset, img_size, preproc

    def __len__(self):
        return len(self.dataset)

    def close_mosaic(self):
        """The last epochs see images as they are, apart from flips and colors."""
        self.preproc.moving = False

    def __getitem__(self, index):
        image, targets, info, image_id = self.dataset.pull_item(index)
        return *self.preproc(image, targets, self.input_dim), info, image_id
