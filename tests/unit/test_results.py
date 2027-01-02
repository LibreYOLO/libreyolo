"""Unit tests for Results and Boxes classes."""

import json

import pytest
import torch
import numpy as np
from PIL import Image

from libreyolo.models.base.inference import InferenceRunner
from libreyolo.utils.results import (
    Boxes,
    DepthMap,
    Keypoints,
    Masks,
    OBB,
    Points,
    Probs,
    Results,
    SemanticMask,
)
from libreyolo.utils.drawing import (
    draw_depth_map,
    draw_obb,
    draw_points,
    draw_semantic_mask,
)

pytestmark = pytest.mark.unit


class TestBoxes:
    """Tests for the Boxes wrapper class."""

    def test_empty_boxes(self):
        boxes = Boxes(
            torch.zeros((0, 4)),
            torch.zeros((0,)),
            torch.zeros((0,)),
        )
        assert len(boxes) == 0
        assert boxes.xyxy.shape == (0, 4)
        assert boxes.conf.shape == (0,)
        assert boxes.cls.shape == (0,)

    def test_populated_boxes(self):
        b = torch.tensor([[10.0, 20.0, 50.0, 60.0], [100.0, 200.0, 300.0, 400.0]])
        c = torch.tensor([0.9, 0.8])
        cl = torch.tensor([0.0, 5.0])
        boxes = Boxes(b, c, cl)

        assert len(boxes) == 2
        assert torch.equal(boxes.xyxy, b)
        assert torch.equal(boxes.conf, c)
        assert torch.equal(boxes.cls, cl)

    def test_xywh(self):
        b = torch.tensor([[10.0, 20.0, 50.0, 60.0]])
        boxes = Boxes(b, torch.tensor([0.9]), torch.tensor([0.0]))

        xywh = boxes.xywh
        assert xywh.shape == (1, 4)
        assert xywh[0, 0].item() == pytest.approx(30.0)  # cx = (10+50)/2
        assert xywh[0, 1].item() == pytest.approx(40.0)  # cy = (20+60)/2
        assert xywh[0, 2].item() == pytest.approx(40.0)  # w = 50-10
        assert xywh[0, 3].item() == pytest.approx(40.0)  # h = 60-20

    def test_data(self):
        b = torch.tensor([[10.0, 20.0, 50.0, 60.0]])
        c = torch.tensor([0.9])
        cl = torch.tensor([3.0])
        boxes = Boxes(b, c, cl)

        data = boxes.data
        assert data.shape == (1, 6)
        assert data[0, 4].item() == pytest.approx(0.9)
        assert data[0, 5].item() == pytest.approx(3.0)

    def test_tracking_id_data(self):
        boxes = Boxes(
            torch.tensor([[10.0, 20.0, 50.0, 60.0]]),
            torch.tensor([0.9]),
            torch.tensor([3.0]),
            id=torch.tensor([7]),
        )

        assert boxes.is_track
        assert boxes.id.tolist() == [7]
        assert boxes.data.shape == (1, 7)
        assert boxes.data[0, 4].item() == 7
        assert boxes.data[0, 5].item() == pytest.approx(0.9)
        assert boxes.data[0, 6].item() == pytest.approx(3.0)

    def test_normalized_boxes_require_orig_shape(self):
        boxes = Boxes(
            torch.tensor([[10.0, 20.0, 50.0, 60.0]]),
            torch.tensor([0.9]),
            torch.tensor([3.0]),
            orig_shape=(100, 200),
        )

        assert boxes.xyxyn[0, 0].item() == pytest.approx(0.05)
        assert boxes.xywhn[0, 2].item() == pytest.approx(0.2)

    def test_cpu(self):
        b = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
        boxes = Boxes(b, torch.tensor([0.5]), torch.tensor([1.0]))
        cpu_boxes = boxes.cpu()
        assert cpu_boxes.xyxy.device.type == "cpu"
        assert len(cpu_boxes) == 1

    def test_numpy(self):
        b = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
        boxes = Boxes(b, torch.tensor([0.5]), torch.tensor([1.0]))
        np_boxes = boxes.numpy()
        assert isinstance(np_boxes.xyxy, np.ndarray)
        assert isinstance(np_boxes.conf, np.ndarray)
        assert isinstance(np_boxes.cls, np.ndarray)

    def test_repr(self):
        b = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
        boxes = Boxes(b, torch.tensor([0.5]), torch.tensor([1.0]))
        r = repr(boxes)
        assert "Boxes" in r
        assert "n=1" in r


class TestPoints:
    """Tests for point-localization result rows."""

    def test_points_accessors_and_normalization(self):
        points = Points(
            torch.tensor([[20.0, 10.0, 2.0, 0.75]]),
            orig_shape=(100, 200),
        )

        assert len(points) == 1
        assert points.xy.tolist() == [[20.0, 10.0]]
        assert points.cls.tolist() == [2.0]
        assert points.conf.tolist() == [0.75]
        torch.testing.assert_close(points.xyn, torch.tensor([[0.1, 0.1]]))

    def test_points_validate_row_shape(self):
        with pytest.raises(ValueError, match="x, y, class, confidence"):
            Points(torch.zeros((1, 3)))


class TestResults:
    """Tests for the Results class."""

    def _make_results(self, n=3):
        b = torch.rand(n, 4) * 100
        c = torch.rand(n)
        cl = torch.randint(0, 5, (n,)).float()
        boxes = Boxes(b, c, cl)
        return Results(
            boxes=boxes,
            orig_shape=(480, 640),
            path="/tmp/test.jpg",
            names={0: "cat", 1: "dog", 2: "bird", 3: "fish", 4: "horse"},
        )

    def test_empty_results(self):
        boxes = Boxes(
            torch.zeros((0, 4)),
            torch.zeros((0,)),
            torch.zeros((0,)),
        )
        result = Results(boxes=boxes, orig_shape=(480, 640))
        assert len(result) == 0
        assert result.path is None
        assert result.names == {}
        assert result.masks is None
        assert result.keypoints is None
        assert result.points is None
        assert result.probs is None
        assert result.obb is None
        assert result.speed == {}

    def test_populated_results(self):
        result = self._make_results(5)
        assert len(result) == 5
        assert result.path == "/tmp/test.jpg"
        assert result.orig_shape == (480, 640)
        assert result.names[0] == "cat"

    def test_cpu(self):
        result = self._make_results(2)
        cpu_result = result.cpu()
        assert cpu_result.boxes.xyxy.device.type == "cpu"
        assert cpu_result.path == result.path
        assert cpu_result.orig_shape == result.orig_shape

    def test_getitem_preserves_flat_payloads(self):
        result = self._make_results(3)
        result.track_id = torch.tensor([10, 11, 12])
        result.boxes._id = result.track_id

        sliced = result[[0, 2]]

        assert len(sliced) == 2
        assert sliced.boxes.is_track
        assert sliced.boxes.id.tolist() == [10, 12]

    def test_select_preserves_all_instance_payloads(self):
        result = self._make_results(3)
        result.masks = Masks(torch.ones((3, 480, 640), dtype=torch.uint8), result.orig_shape)
        result.keypoints = Keypoints(torch.ones((3, 2, 3)), result.orig_shape)
        result.obb = OBB(torch.ones((3, 7)), result.orig_shape)

        sliced = result._select([0, 2])

        assert len(sliced.boxes) == 2
        assert len(sliced.masks) == 2
        assert len(sliced.keypoints) == 2
        assert len(sliced.obb) == 2

    def test_update_mutates_flat_slots(self):
        result = self._make_results(1)
        new_boxes = Boxes(
            torch.tensor([[0.0, 0.0, 10.0, 10.0]]),
            torch.tensor([0.5]),
            torch.tensor([1.0]),
        )

        returned = result.update(boxes=new_boxes, track_id=torch.tensor([42]))

        assert returned is result
        assert result.boxes.id.tolist() == [42]
        assert result.track_id.tolist() == [42]

    def test_summary_and_json(self):
        result = self._make_results(1)

        rows = result.summary()
        payload = result.to_json()

        assert rows[0]["class"] == int(result.boxes.cls[0])
        assert "confidence" in rows[0]
        assert isinstance(payload, str)

    def test_classify_probs_result(self):
        probs = Probs(torch.tensor([0.1, 0.7, 0.2]))
        result = Results(
            boxes=None,
            orig_shape=(1, 1),
            probs=probs,
            names={0: "a", 1: "b", 2: "c"},
        )

        assert len(result) == 1
        assert result.probs.top1 == 1
        assert result.probs.top5 == [1, 2, 0]
        assert result.probs.top1conf.item() == pytest.approx(0.7)
        assert result.probs.top5conf.tolist() == pytest.approx([0.7, 0.2, 0.1])
        assert result.summary()[0]["name"] == "b"

    def test_classify_probs_survive_result_indexing(self):
        # Regression: indexing a classification Results (the universal
        # ``results[0]`` idiom, and what predict() of a single image invites)
        # must NOT slice the whole-image probs vector down to one class.
        probs = Probs(torch.tensor([0.1, 0.7, 0.2]))
        result = Results(
            boxes=None,
            orig_shape=(1, 1),
            probs=probs,
            names={0: "a", 1: "b", 2: "c"},
        )

        indexed = result[0]

        assert indexed.probs.data.shape == (3,)
        assert indexed.probs.top1 == 1
        assert indexed.probs.top1conf.item() == pytest.approx(0.7)
        # Probs payload indexing is itself a no-op (mirrors SemanticMask/DepthMap).
        assert probs[0].data.shape == (3,)

    def test_depth_map_result_ignores_nonfinite_summary_values(self):
        depth = DepthMap(torch.tensor([[1.0, float("nan")], [float("inf"), 3.0]]))
        result = Results(
            boxes=None,
            orig_shape=(2, 2),
            depth_map=depth,
            names={0: "depth"},
        )

        assert len(result) == 1
        row = result.summary()[0]
        assert row["name"] == "depth_map"
        assert row["min"] == pytest.approx(1.0)
        assert row["max"] == pytest.approx(3.0)
        assert row["mean"] == pytest.approx(2.0)
        assert torch.isfinite(depth.normalized()).all()

    def test_draw_depth_map_handles_nonfinite_values(self):
        img = Image.new("RGB", (2, 2), color=(0, 0, 0))
        depth = np.array([[1.0, np.nan], [np.inf, 3.0]], dtype=np.float32)

        rendered = draw_depth_map(img, depth)

        assert rendered.size == img.size
        assert rendered.mode == "RGB"

    def test_keypoints_and_obb_accessors(self):
        keypoints = Keypoints(torch.tensor([[[10.0, 20.0, 0.9]]]), (100, 200))
        obb = OBB(torch.tensor([[10.0, 20.0, 30.0, 40.0, 0.0, 0.8, 2.0]]), (100, 200))

        assert keypoints.xy.shape == (1, 1, 2)
        assert keypoints.xyn[0, 0, 0].item() == pytest.approx(0.05)
        assert keypoints.conf[0, 0].item() == pytest.approx(0.9)
        assert keypoints.has_visible[0, 0].item() is True
        assert obb.xywhr.shape == (1, 5)
        assert obb.conf[0].item() == pytest.approx(0.8)
        assert obb.cls[0].item() == pytest.approx(2.0)
        assert obb.id is None
        assert obb.is_track is False
        assert obb.xyxyxyxy.shape == (1, 4, 2)
        assert obb.xyxy.shape == (1, 4)
        assert obb.xyxyxyxyn[0, 0, 0].item() == pytest.approx(-0.025)

    def test_point_result_summary_and_json(self):
        points = Points(torch.tensor([[20.0, 10.0, 1.0, 0.9]]))
        result = Results(
            boxes=None,
            points=points,
            orig_shape=(100, 200),
            names={1: "person"},
        )

        assert len(result) == 1
        assert result.points.orig_shape == (100, 200)

        row = result.summary(normalize=True, decimals=3)[0]

        assert row == {
            "name": "person",
            "class": 1,
            "confidence": 0.9,
            "point": {"x": 0.1, "y": 0.1},
        }
        assert '"point"' in result.to_json()

    def test_summary_includes_obb_payload(self):
        boxes = Boxes(
            torch.tensor([[5.0, 10.0, 35.0, 30.0]]),
            torch.tensor([0.8]),
            torch.tensor([2.0]),
        )
        obb = OBB(torch.tensor([[20.0, 20.0, 30.0, 10.0, 0.5, 0.8, 2.0]]), (100, 200))
        result = Results(
            boxes=boxes,
            obb=obb,
            orig_shape=(100, 200),
            names={2: "ship"},
        )

        row = result.summary(normalize=True, decimals=4)[0]

        assert row["name"] == "ship"
        assert row["obb"]["x_center"] == pytest.approx(0.1)
        assert row["obb"]["y_center"] == pytest.approx(0.2)
        assert row["obb"]["width"] == pytest.approx(0.15)
        assert row["obb"]["height"] == pytest.approx(0.1)
        assert row["obb"]["rotation"] == pytest.approx(0.5)
        assert len(row["corners"]["x"]) == 4

    @pytest.mark.parametrize("as_numpy", [False, True])
    @pytest.mark.parametrize(
        ("normalize", "first", "second"),
        [
            (False, {"x": [10.0, 30.0], "y": [20.0, 40.0]}, {"x": [60.0, 0.0], "y": [80.0, 0.0]}),
            (True, {"x": [0.05, 0.15], "y": [0.2, 0.4]}, {"x": [0.3, 0.0], "y": [0.8, 0.0]}),
        ],
    )
    def test_summary_includes_keypoints(self, normalize, first, second, as_numpy):
        keypoints = torch.tensor(
            [
                [[10.0, 20.0, 0.91234], [30.0, 40.0, 0.5]],
                [[60.0, 80.0, 0.75], [0.0, 0.0, 0.0]],
            ]
        )
        result = Results(
            boxes=Boxes(torch.zeros(2, 4), torch.ones(2), torch.zeros(2)),
            orig_shape=(100, 200),
            names={0: "person"},
            keypoints=Keypoints(keypoints, (100, 200)),
        )
        if as_numpy:
            result = result.numpy()

        rows = result.summary(normalize=normalize, decimals=3)

        # A point that was not found keeps its place, with visible 0.
        assert rows[0]["keypoints"] == {**first, "visible": [0.912, 0.5]}
        assert rows[1]["keypoints"] == {**second, "visible": [0.75, 0.0]}
        assert json.loads(result.to_json(normalize=normalize, decimals=3)) == rows

    def test_summary_leaves_out_visible_without_keypoint_confidence(self):
        result = Results(
            boxes=Boxes(torch.zeros(1, 4), torch.ones(1), torch.zeros(1)),
            orig_shape=(100, 200),
            keypoints=Keypoints(torch.tensor([[[10.0, 20.0], [30.0, 40.0]]]), (100, 200)),
        )

        assert result.summary()[0]["keypoints"] == {"x": [10.0, 30.0], "y": [20.0, 40.0]}

    def test_obb_tracking_and_shape_validation(self):
        obb = OBB(
            torch.tensor([[10.0, 20.0, 30.0, 40.0, 0.0, 99.0, 0.8, 2.0]]),
            (100, 200),
        )

        assert obb.is_track is True
        assert obb.id.tolist() == [99.0]
        assert obb.conf.tolist() == pytest.approx([0.8])
        assert obb.cls.tolist() == pytest.approx([2.0])

        with pytest.raises(ValueError, match="expected 7 or 8 OBB values"):
            OBB(torch.zeros((1, 6)), (100, 200))

    def test_repr(self):
        result = self._make_results(2)
        r = repr(result)
        assert "Results" in r
        assert "test.jpg" in r


def test_draw_obb_marks_image_pixels():
    img = Image.new("RGB", (80, 80), "white")

    out = draw_obb(
        img,
        [[40.0, 40.0, 30.0, 12.0, 0.5]],
        [0.9],
        [0],
        class_names={0: "ship"},
    )

    assert out.size == img.size
    assert np.asarray(out).sum() < np.asarray(img).sum()


def test_draw_points_marks_image_pixels():
    img = Image.new("RGB", (80, 80), "white")

    out = draw_points(img, [[40.0, 40.0]], [0.9], [0], class_names={0: "person"})

    assert out.size == img.size
    assert np.asarray(out).sum() < np.asarray(img).sum()


class TestClassesFilter:
    """Tests for the classes filter in Results wrapping."""

    def test_filter_reduces_detections(self):
        b = torch.tensor(
            [[0, 0, 10, 10], [20, 20, 30, 30], [40, 40, 50, 50]], dtype=torch.float32
        )
        c = torch.tensor([0.9, 0.8, 0.7])
        cl = torch.tensor([0.0, 1.0, 0.0])
        boxes = Boxes(b, c, cl)
        Results(boxes=boxes, orig_shape=(100, 100))

        # Manually apply filter (same logic as base_model._apply_classes_filter)
        mask = cl == 0.0
        filtered = Boxes(b[mask], c[mask], cl[mask])
        assert len(filtered) == 2

    def test_filter_empty(self):
        b = torch.tensor([[0, 0, 10, 10]], dtype=torch.float32)
        c = torch.tensor([0.9])
        cl = torch.tensor([5.0])

        mask = cl == 0.0
        filtered = Boxes(b[mask], c[mask], cl[mask])
        assert len(filtered) == 0

    def test_inference_runner_filter_preserves_obb_alignment(self):
        class DummyModel:
            names = {0: "car", 1: "truck"}

        runner = InferenceRunner(DummyModel())
        detections = {
            "boxes": [[0.0, 0.0, 10.0, 10.0], [20.0, 20.0, 40.0, 40.0]],
            "scores": [0.9, 0.8],
            "classes": [0, 1],
            "obb": [
                [5.0, 5.0, 10.0, 10.0, 0.1, 0.9, 0.0],
                [30.0, 30.0, 20.0, 20.0, 0.2, 0.8, 1.0],
            ],
            "num_detections": 2,
        }

        result = runner._wrap_results(
            detections,
            original_size=(100, 80),
            image_path=None,
            classes=[1],
        )

        assert len(result.boxes) == 1
        assert result.obb is not None
        assert result.boxes.cls.tolist() == [1.0]
        assert result.obb.cls.tolist() == [1.0]
        torch.testing.assert_close(
            result.obb.xywhr,
            torch.tensor([[30.0, 30.0, 20.0, 20.0, 0.2]]),
        )

    def test_inference_runner_wraps_points_and_filters_classes(self):
        class DummyModel:
            names = {0: "cat", 1: "dog"}

        runner = InferenceRunner(DummyModel())
        detections = {
            "points": [[5.0, 6.0, 0.0, 0.7], [15.0, 16.0, 1.0, 0.8]],
            "num_detections": 2,
        }

        result = runner._wrap_results(
            detections,
            original_size=(100, 80),
            image_path=None,
            classes=[1],
        )

        assert result.boxes is None
        assert result.points is not None
        assert len(result) == 1
        torch.testing.assert_close(
            result.points.data,
            torch.tensor([[15.0, 16.0, 1.0, 0.8]]),
        )

    def test_inference_runner_rejects_point_task_augment_before_tta(self):
        class DummyPointModel:
            task = "point"
            TTA_ENABLED = True

            def _predict_augment(self, *args, **kwargs):
                raise AssertionError("point task should not enter box TTA")

        runner = InferenceRunner(DummyPointModel())

        with pytest.raises(ValueError, match="point-task models"):
            runner(None, augment=True)

    def test_inference_runner_rejects_box_payload_for_point_task(self):
        class DummyPointModel:
            task = "point"
            names = {0: "person"}

        runner = InferenceRunner(DummyPointModel())

        with pytest.raises(ValueError, match="must return a 'points' payload"):
            runner._wrap_results(
                {
                    "boxes": [[0.0, 0.0, 10.0, 10.0]],
                    "scores": [0.9],
                    "classes": [0],
                    "num_detections": 1,
                },
                original_size=(100, 80),
                image_path=None,
                classes=None,
            )


class TestSemanticMask:
    """Tests for the SemanticMask payload and Results wiring."""

    def _mask(self):
        data = torch.full((8, 10), 255, dtype=torch.uint8)
        data[:4, :] = 0
        data[4:, :5] = 2
        return SemanticMask(data)

    def test_construction_and_classes(self):
        mask = self._mask()
        assert mask.orig_shape == (8, 10)
        assert mask.classes == [0, 2]

    def test_rejects_non_2d_data(self):
        with pytest.raises(ValueError, match=r"\(H, W\)"):
            SemanticMask(torch.zeros((2, 8, 10)))

    def test_class_mask_selects_pixels(self):
        mask = self._mask()
        selected = mask.class_mask(2)
        assert bool(selected[5, 0])
        assert not bool(selected[0, 0])
        assert int(selected.sum()) == 4 * 5

    def test_numpy_round_trip(self):
        mask = self._mask().numpy()
        assert isinstance(mask.data, np.ndarray)
        assert mask.classes == [0, 2]

    def test_indexing_keeps_dense_map_intact(self):
        mask = self._mask()
        sliced = mask[0]
        assert sliced.data.shape == (8, 10)

    def test_results_wiring(self):
        mask = self._mask()
        result = Results(
            boxes=None,
            orig_shape=(8, 10),
            names={0: "road", 2: "sky"},
            semantic_mask=mask,
        )
        assert result.semantic_mask is mask
        assert len(result) == 1
        assert "semantic_mask" in repr(result)

        moved = result.cpu()
        assert moved.semantic_mask.data.shape == (8, 10)

        indexed = result[0]
        assert indexed.semantic_mask.data.shape == (8, 10)

    def test_results_summary_reports_pixel_fractions(self):
        result = Results(
            boxes=None,
            orig_shape=(8, 10),
            names={0: "road", 2: "sky"},
            semantic_mask=self._mask(),
        )
        rows = result.summary()
        assert [row["class"] for row in rows] == [0, 2]
        assert rows[0]["name"] == "road"
        assert rows[0]["pixel_count"] == 40
        assert rows[0]["pixel_fraction"] == 0.5
        assert rows[1]["pixel_count"] == 20

    def test_results_update_accepts_semantic_mask(self):
        result = Results(boxes=None, orig_shape=(8, 10))
        assert result.semantic_mask is None
        result.update(semantic_mask=self._mask())
        assert result.semantic_mask is not None


class TestResultsV13PositionalCompat:
    """v1.4 added panoptic/matte/ocr/restore_scale to Results.

    Those parameters must stay after the complete v1.3 signature: v1.3-era
    positional calls (e.g. passing depth_map at its old slot) must keep
    binding to the same parameters. This was a v1.4.0 release blocker —
    panoptic was inserted before depth_map, silently swallowing it.
    """

    @staticmethod
    def _v13_payloads():
        from libreyolo.utils.results import Gaze, RestoredImage

        shape = (48, 64)
        return {
            "boxes": Boxes(
                torch.tensor([[1.0, 2.0, 10.0, 20.0]]),
                torch.tensor([0.9]),
                torch.tensor([0.0]),
            ),
            "orig_shape": shape,
            "masks": Masks(torch.zeros(1, *shape), shape),
            "keypoints": Keypoints(torch.zeros(1, 5, 3), shape),
            "probs": Probs(torch.tensor([0.1, 0.9])),
            "obb": OBB(torch.zeros(1, 7), shape),
            "gaze": Gaze(torch.zeros(1, 2), shape),
            "points": Points(torch.zeros(1, 4), shape),
            "semantic_mask": SemanticMask(torch.zeros(shape, dtype=torch.long), shape),
            "depth_map": DepthMap(torch.zeros(shape), shape),
            "restored": RestoredImage(torch.zeros(*shape, 3, dtype=torch.uint8), shape),
        }

    def test_init_v13_positional_order(self):
        p = self._v13_payloads()
        speed = {"inference": 1.0}
        track_id = torch.tensor([7])

        # Exact v1.3.x positional argument order — must keep working verbatim.
        result = Results(
            p["boxes"],
            p["orig_shape"],
            "img.jpg",
            {0: "thing"},
            p["masks"],
            p["keypoints"],
            p["probs"],
            p["obb"],
            p["gaze"],
            p["points"],
            p["semantic_mask"],
            p["depth_map"],
            p["restored"],
            speed,
            track_id,
            3,
        )

        assert result.path == "img.jpg"
        assert result.names == {0: "thing"}
        assert result.masks is p["masks"]
        assert result.keypoints is p["keypoints"]
        assert result.probs is p["probs"]
        assert result.obb is p["obb"]
        assert result.gaze is p["gaze"]
        assert result.points is p["points"]
        assert result.semantic_mask is p["semantic_mask"]
        assert result.depth_map is p["depth_map"]
        assert result.restored is p["restored"]
        assert result.speed == speed
        assert torch.equal(result.track_id, track_id)
        assert result.frame_idx == 3
        # v1.4-only slots must stay at their defaults.
        assert result.panoptic is None
        assert result.matte is None
        assert result.ocr is None
        assert result.restore_scale == 1
        # summary() was the reported crash when depth_map bound to panoptic.
        result.summary()

    def test_update_v13_positional_order(self):
        p = self._v13_payloads()
        track_id = torch.tensor([7])

        result = Results(boxes=None, orig_shape=p["orig_shape"])
        # Exact v1.3.x positional argument order for update().
        result.update(
            p["boxes"],
            p["masks"],
            p["probs"],
            p["keypoints"],
            p["obb"],
            p["gaze"],
            p["points"],
            p["semantic_mask"],
            p["depth_map"],
            p["restored"],
            track_id,
        )

        assert result.masks is p["masks"]
        assert result.probs is p["probs"]
        assert result.keypoints is p["keypoints"]
        assert result.obb is p["obb"]
        assert result.gaze is p["gaze"]
        assert result.points is p["points"]
        assert result.semantic_mask is p["semantic_mask"]
        assert result.depth_map is p["depth_map"]
        assert result.restored is p["restored"]
        assert torch.equal(result.track_id, track_id)
        assert result.panoptic is None
        assert result.matte is None
        assert result.ocr is None


def test_draw_semantic_mask_paints_classes_and_skips_ignore():
    img = Image.new("RGB", (10, 8), color=(0, 0, 0))
    mask = np.full((8, 10), 255, dtype=np.uint8)
    mask[:, :5] = 1

    drawn = draw_semantic_mask(img, mask, alpha=1.0)
    pixels = np.asarray(drawn)

    assert pixels[0, 0].any()  # class-1 half painted
    assert not pixels[0, 9].any()  # ignore half untouched (still black)


@pytest.mark.parametrize(("normalize", "scale"), [(False, 1.0), (True, 0.1)])
def test_summary_traces_the_mask_outlines_once(monkeypatch, normalize, scale):
    traced = []
    trace = Masks._masks_to_contours

    def counting_trace(self, **kwargs):
        traced.append(kwargs)
        return trace(self, **kwargs)

    monkeypatch.setattr(Masks, "_masks_to_contours", counting_trace)
    masks = torch.zeros(3, 10, 10)
    for i in range(3):
        masks[i, i : i + 3, i : i + 3] = 1
    result = Results(
        boxes=Boxes(torch.zeros(3, 4), torch.ones(3), torch.zeros(3)),
        orig_shape=(10, 10),
        masks=Masks(masks, (10, 10)),
    )

    rows = result.summary(normalize=normalize)

    assert len(traced) == 1
    for i, row in enumerate(rows):
        assert min(row["segments"]["x"]) == pytest.approx(i * scale)
        assert max(row["segments"]["y"]) == pytest.approx((i + 2) * scale)


def _detect_result(orig_img=None, path=None):
    return Results(
        boxes=Boxes(
            torch.tensor([[8.0, 10.0, 40.0, 44.0], [30.0, 5.0, 60.0, 30.0]]),
            torch.tensor([0.9, 0.6]),
            torch.tensor([0.0, 2.0]),
        ),
        orig_shape=(48, 64),
        path=path,
        names={0: "person", 1: "bicycle", 2: "car"},
        orig_img=orig_img,
    )


def _source_rgb():
    return np.random.default_rng(0).integers(0, 256, (48, 64, 3), dtype=np.uint8)


class TestResultsPlot:
    def test_detect_plot_returns_bgr_array_matching_saved_render(self, tmp_path):
        from libreyolo.utils.drawing import draw_results

        rgb = _source_rgb()
        result = _detect_result(orig_img=Image.fromarray(rgb))

        plotted = result.plot()

        expected = np.asarray(draw_results(result, Image.fromarray(rgb)))[..., ::-1]
        assert plotted.dtype == np.uint8 and plotted.shape == (48, 64, 3)
        np.testing.assert_array_equal(plotted, expected)
        assert not np.array_equal(plotted, rgb[..., ::-1])  # boxes were drawn

        # predict(save=True) goes through the same renderer.
        saved = tmp_path / "saved.png"
        InferenceRunner._save_annotated_image(None, result, Image.fromarray(rgb), saved)
        np.testing.assert_array_equal(
            np.asarray(Image.open(saved).convert("RGB"))[..., ::-1], plotted
        )

    def test_plot_pil_and_source_image_options(self):
        rgb = _source_rgb()
        result = _detect_result(orig_img=Image.fromarray(rgb))
        default = result.plot()

        as_pil = result.plot(pil=True)
        assert isinstance(as_pil, Image.Image)
        np.testing.assert_array_equal(np.asarray(as_pil)[..., ::-1], default)

        bare = _detect_result()
        np.testing.assert_array_equal(bare.plot(img=rgb[..., ::-1].copy()), default)
        np.testing.assert_array_equal(bare.plot(Image.fromarray(rgb)), default)

    def test_plot_toggles_and_save(self, tmp_path):
        rgb = _source_rgb()
        result = _detect_result(orig_img=Image.fromarray(rgb))
        default = result.plot()

        assert not np.array_equal(result.plot(conf=False, labels=False), default)
        np.testing.assert_array_equal(result.plot(boxes=False), rgb[..., ::-1])

        out = tmp_path / "sub" / "plot.png"
        result.plot(filename=str(out))
        assert out.exists()

    def test_plot_without_source_image_says_how_to_fix(self):
        with pytest.raises(ValueError, match="img="):
            _detect_result().plot()

    def test_orig_img_is_bgr_and_survives_slicing(self):
        rgb = _source_rgb()
        result = _detect_result(orig_img=Image.fromarray(rgb))

        np.testing.assert_array_equal(result.orig_img, rgb[..., ::-1])
        np.testing.assert_array_equal(result[:1].orig_img, rgb[..., ::-1])

    def test_orig_img_loads_from_path_when_not_kept(self, tmp_path):
        rgb = _source_rgb()
        path = tmp_path / "img.png"
        Image.fromarray(rgb).save(path)
        result = _detect_result(path=str(path))

        np.testing.assert_array_equal(result.orig_img, rgb[..., ::-1])
        assert result.orig_img is result.orig_img  # decoded once, then cached
        np.testing.assert_array_equal(result[:1].orig_img, rgb[..., ::-1])

    def test_orig_img_is_none_without_a_readable_path(self, tmp_path):
        assert _detect_result().orig_img is None
        assert _detect_result(path=str(tmp_path / "missing.jpg")).orig_img is None
        not_image = tmp_path / "notes.txt"
        not_image.write_text("not an image")
        assert _detect_result(path=str(not_image)).orig_img is None

    def test_classify_plot_writes_top5(self):
        rgb = np.full((48, 64, 3), 200, dtype=np.uint8)
        result = Results(
            boxes=None,
            orig_shape=(48, 64),
            names={0: "cat", 1: "dog"},
            probs=Probs(torch.tensor([0.2, 0.8])),
            orig_img=Image.fromarray(rgb),
        )

        assert not np.array_equal(result.plot(), rgb)
        np.testing.assert_array_equal(result.plot(probs=False), rgb)


class TestResultsPlotFollowUps:
    def test_plot_with_video_path_and_no_frame_says_how_to_fix(self, tmp_path):
        clip = tmp_path / "clip.mp4"
        clip.write_bytes(b"not an image")

        with pytest.raises(ValueError, match="img="):
            _detect_result(path=str(clip)).plot()

    def test_tracked_plot_draws_track_ids(self):
        from libreyolo.utils.drawing import draw_boxes

        rgb = _source_rgb()
        result = _detect_result(orig_img=Image.fromarray(rgb))
        result.boxes = result.boxes.with_id(torch.tensor([7.0, 9.0]))

        expected = draw_boxes(
            Image.fromarray(rgb),
            result.boxes.xyxy.tolist(),
            result.boxes.conf.tolist(),
            result.boxes.cls.tolist(),
            class_names=result.names,
            track_ids=[7.0, 9.0],
        )
        np.testing.assert_array_equal(result.plot(pil=True), np.asarray(expected))

    def test_tracked_obb_label_options(self):
        rgb = Image.fromarray(_source_rgb())
        args = ([[30.0, 24.0, 20.0, 10.0, 0.3]], [0.8], [1.0])
        full = np.asarray(draw_obb(rgb, *args, track_ids=[3]))
        no_conf = np.asarray(draw_obb(rgb, *args, track_ids=[3], conf=False))
        no_label = np.asarray(draw_obb(rgb, *args, track_ids=[3], labels=False))

        assert not np.array_equal(full, no_conf)
        assert not np.array_equal(full, no_label)
        assert not np.array_equal(no_conf, no_label)

    def test_classify_save_matches_plot(self, tmp_path):
        rgb = np.full((48, 64, 3), 200, dtype=np.uint8)
        result = Results(
            boxes=None,
            orig_shape=(48, 64),
            names={0: "cat", 1: "dog"},
            probs=Probs(torch.tensor([0.2, 0.8])),
            orig_img=Image.fromarray(rgb),
        )
        saved = tmp_path / "cls.png"
        InferenceRunner._save_annotated_image(None, result, Image.fromarray(rgb), saved)

        np.testing.assert_array_equal(
            np.asarray(Image.open(saved).convert("RGB"))[..., ::-1], result.plot()
        )


class TestKeepSource:
    def test_local_files_are_reopened_not_kept(self, tmp_path):
        from libreyolo.utils.results import keep_source

        rgb = _source_rgb()
        path = tmp_path / "img.png"
        Image.fromarray(rgb).save(path)

        on_disk = keep_source(_detect_result(path=str(path)), Image.fromarray(rgb), str(path))
        in_memory = keep_source(_detect_result(), Image.fromarray(rgb), None)
        url = keep_source(_detect_result(), Image.fromarray(rgb), "https://x.test/a.jpg")

        assert on_disk._orig_img is None  # not held in memory
        assert in_memory.orig_img is not None and url.orig_img is not None
        np.testing.assert_array_equal(on_disk.plot(), in_memory.plot())
        assert on_disk._orig_img is None  # plot() reopens without caching
        np.testing.assert_array_equal(on_disk.orig_img, in_memory.orig_img)

    def test_signed_url_longer_than_path_max_keeps_pixels(self):
        from libreyolo.utils.results import keep_source

        # Longer than PATH_MAX on Linux (4096) and macOS (1024): stat() raises
        # ENAMETOOLONG instead of reporting a missing file.
        url = "https://bucket.test/frame.jpg?X-Amz-Signature=" + "a" * 5000
        rgb = _source_rgb()

        result = keep_source(_detect_result(), Image.fromarray(rgb), url)

        assert result.orig_img is not None

    def test_video_frame_lookup_ignores_overlong_path(self):
        result = _detect_result(path="https://bucket.test/clip.mp4?sig=" + "a" * 5000)
        result.frame_idx = 0

        assert result._video_frame_rgb() is None

    def test_gif_frame_plots_on_its_own_frame(self, tmp_path):
        frames = [
            Image.fromarray(np.full((48, 64, 3), 40 * k, dtype=np.uint8)) for k in range(4)
        ]
        gif = tmp_path / "anim.gif"
        frames[0].save(gif, save_all=True, append_images=frames[1:], loop=0)
        result = _detect_result(path=str(gif))
        result.frame_idx = 2

        decoded = np.asarray(result._video_frame_rgb())
        np.testing.assert_array_equal(result.plot(), result.plot(Image.fromarray(decoded)))
        assert not np.array_equal(decoded, np.asarray(frames[0]))


def test_gaze_plot_draws_arrows_like_l2cs_save():
    from libreyolo.utils.drawing import draw_boxes, draw_gaze_arrows
    from libreyolo.utils.results import Gaze

    rgb = _source_rgb()
    result = _detect_result(orig_img=Image.fromarray(rgb))
    result.gaze = Gaze(torch.tensor([[0.2, -0.3], [-0.1, 0.4]]))

    boxes = result.boxes.xyxy.tolist()
    expected = draw_gaze_arrows(
        draw_boxes(
            Image.fromarray(rgb),
            boxes,
            result.boxes.conf.tolist(),
            result.boxes.cls.tolist(),
            class_names=result.names,
        ),
        boxes,
        np.array([0.2, -0.1], dtype=np.float32),
        np.array([-0.3, 0.4], dtype=np.float32),
    )
    np.testing.assert_array_equal(result.plot(pil=True), np.asarray(expected))
