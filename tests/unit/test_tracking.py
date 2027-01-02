"""Unit tests for the ByteTrack tracking module."""

import io
import warnings
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from libreyolo.models.base.inference import InferenceRunner
from libreyolo.models.base.model import BaseModel
from libreyolo.tracking.config import TrackConfig
from libreyolo.tracking.kalman_filter import KalmanFilterXYAH
from libreyolo.tracking.matching import (
    bbox_iou_batch,
    fuse_score,
    iou_distance,
    linear_assignment,
)
from libreyolo.tracking.strack import STrack, TrackState
from libreyolo.tracking.tracker import ByteTracker
from libreyolo.utils.image_loader import ImageLoader
from libreyolo.utils.results import Boxes, Masks, Results

pytestmark = pytest.mark.unit


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------


def _make_results(boxes_list, confs, classes, orig_shape=(480, 640)):
    """Build a Results object from raw lists for testing."""
    boxes = torch.tensor(boxes_list, dtype=torch.float32)
    conf = torch.tensor(confs, dtype=torch.float32)
    cls = torch.tensor(classes, dtype=torch.float32)
    return Results(
        boxes=Boxes(boxes, conf, cls),
        orig_shape=orig_shape,
    )


def test_obb_tracking_rejected_before_axis_aligned_tracker():
    model = type("OBBModel", (), {"task": "obb"})()

    with pytest.raises(NotImplementedError, match="oriented boxes"):
        next(BaseModel.track(model, "missing.mp4"))


# --------------------------------------------------------------------------
# TrackConfig
# --------------------------------------------------------------------------


class TestTrackConfig:
    def test_defaults(self):
        cfg = TrackConfig()
        assert cfg.track_high_thresh == 0.25
        assert cfg.track_low_thresh == 0.1
        assert cfg.new_track_thresh == 0.25
        assert cfg.match_thresh == 0.8
        assert cfg.track_buffer == 30
        assert cfg.frame_rate == 30
        assert cfg.fuse_score is True
        assert cfg.minimum_consecutive_frames == 1

    def test_custom_values(self):
        cfg = TrackConfig(track_high_thresh=0.5, track_buffer=60)
        assert cfg.track_high_thresh == 0.5
        assert cfg.track_buffer == 60

    def test_from_kwargs(self):
        cfg = TrackConfig.from_kwargs(track_high_thresh=0.3, unknown_key=42)
        assert cfg.track_high_thresh == 0.3

    def test_from_kwargs_warns_on_unknown(self):
        with pytest.warns(UserWarning, match="Unknown tracking config"):
            TrackConfig.from_kwargs(bogus=True)

    def test_rejects_zero_frame_rate(self):
        with pytest.raises(ValueError, match="frame_rate must be > 0"):
            TrackConfig(frame_rate=0)

    def test_rejects_negative_threshold(self):
        with pytest.raises(ValueError, match="track_high_thresh must be in"):
            TrackConfig(track_high_thresh=-0.5)

    def test_rejects_threshold_over_one(self):
        with pytest.raises(ValueError, match="track_low_thresh must be in"):
            TrackConfig(track_low_thresh=1.5)

    def test_rejects_high_below_low(self):
        with pytest.raises(
            ValueError, match="track_high_thresh .* must be >= track_low_thresh"
        ):
            TrackConfig(track_high_thresh=0.1, track_low_thresh=0.5)

    def test_rejects_negative_track_buffer(self):
        with pytest.raises(ValueError, match="track_buffer must be >= 0"):
            TrackConfig(track_buffer=-1)

    def test_rejects_zero_minimum_consecutive_frames(self):
        with pytest.raises(ValueError, match="minimum_consecutive_frames must be >= 1"):
            TrackConfig(minimum_consecutive_frames=0)


# --------------------------------------------------------------------------
# KalmanFilter
# --------------------------------------------------------------------------


class TestKalmanFilter:
    def test_initiate_shapes(self):
        kf = KalmanFilterXYAH()
        measurement = np.array([100.0, 200.0, 0.5, 80.0])
        mean, cov = kf.initiate(measurement)
        assert mean.shape == (8,)
        assert cov.shape == (8, 8)
        np.testing.assert_array_almost_equal(mean[:4], measurement)
        np.testing.assert_array_almost_equal(mean[4:], 0.0)

    def test_predict_advances_position(self):
        kf = KalmanFilterXYAH()
        mean = np.array([100.0, 200.0, 0.5, 80.0, 5.0, 10.0, 0.0, 2.0])
        cov = np.eye(8) * 1.0
        pred_mean, pred_cov = kf.predict(mean, cov)
        # Position should advance by velocity (dt=1).
        assert pred_mean[0] == pytest.approx(105.0)
        assert pred_mean[1] == pytest.approx(210.0)
        assert pred_mean[3] == pytest.approx(82.0)

    def test_update_corrects_state(self):
        kf = KalmanFilterXYAH()
        measurement = np.array([100.0, 200.0, 0.5, 80.0])
        mean, cov = kf.initiate(measurement)
        mean, cov = kf.predict(mean, cov)

        # Measurement slightly different from prediction.
        new_meas = np.array([102.0, 198.0, 0.5, 81.0])
        updated_mean, updated_cov = kf.update(mean, cov, new_meas)

        # Updated state should be between prediction and measurement.
        assert 100.0 < updated_mean[0] < 103.0
        assert 197.0 < updated_mean[1] < 201.0

    def test_multi_predict_matches_single(self):
        kf = KalmanFilterXYAH()
        m1 = np.array([100.0, 200.0, 0.5, 80.0])
        m2 = np.array([300.0, 400.0, 0.8, 120.0])
        mean1, cov1 = kf.initiate(m1)
        mean2, cov2 = kf.initiate(m2)

        # Single predictions.
        sp1, sc1 = kf.predict(mean1.copy(), cov1.copy())
        sp2, sc2 = kf.predict(mean2.copy(), cov2.copy())

        # Batch prediction.
        means = np.stack([mean1, mean2])
        covs = np.stack([cov1, cov2])
        bp, bc = kf.multi_predict(means, covs)

        np.testing.assert_array_almost_equal(bp[0], sp1)
        np.testing.assert_array_almost_equal(bp[1], sp2)
        np.testing.assert_array_almost_equal(bc[0], sc1)
        np.testing.assert_array_almost_equal(bc[1], sc2)


# --------------------------------------------------------------------------
# Matching
# --------------------------------------------------------------------------


class TestMatching:
    def test_iou_identical_boxes(self):
        a = np.array([[10, 20, 50, 60]], dtype=np.float64)
        iou = bbox_iou_batch(a, a)
        assert iou[0, 0] == pytest.approx(1.0)

    def test_iou_no_overlap(self):
        a = np.array([[0, 0, 10, 10]], dtype=np.float64)
        b = np.array([[20, 20, 30, 30]], dtype=np.float64)
        iou = bbox_iou_batch(a, b)
        assert iou[0, 0] == pytest.approx(0.0)

    def test_iou_partial_overlap(self):
        a = np.array([[0, 0, 10, 10]], dtype=np.float64)
        b = np.array([[5, 5, 15, 15]], dtype=np.float64)
        iou = bbox_iou_batch(a, b)
        # Intersection = 5*5=25, union = 100+100-25=175.
        assert iou[0, 0] == pytest.approx(25.0 / 175.0)

    def test_iou_distance_is_complement(self):
        tracks = [STrack(np.array([0, 0, 10, 10]), 0.9, 0, 0)]
        tracks[0].mean = np.array([5, 5, 1.0, 10, 0, 0, 0, 0], dtype=np.float64)
        dets = np.array([[0, 0, 10, 10]], dtype=np.float64)
        cost = iou_distance(tracks, dets)
        assert cost[0, 0] == pytest.approx(1.0 - 1.0)  # identical = IoU 1

    def test_fuse_score_formula(self):
        cost = np.array([[0.3]], dtype=np.float64)  # IoU sim = 0.7
        scores = np.array([0.9], dtype=np.float64)
        fused = fuse_score(cost, scores)
        expected = 1.0 - (0.7 * 0.9)
        assert fused[0, 0] == pytest.approx(expected)

    def test_linear_assignment_perfect_match(self):
        cost = np.array([[0.1, 0.9], [0.9, 0.1]], dtype=np.float64)
        matches, ua, ub = linear_assignment(cost, 0.5)
        assert len(matches) == 2
        assert len(ua) == 0
        assert len(ub) == 0

    def test_linear_assignment_threshold(self):
        cost = np.array([[0.8]], dtype=np.float64)
        matches, ua, ub = linear_assignment(cost, 0.5)
        assert len(matches) == 0
        assert len(ua) == 1
        assert len(ub) == 1

    def test_linear_assignment_empty(self):
        cost = np.empty((0, 0), dtype=np.float64)
        matches, ua, ub = linear_assignment(cost, 0.5)
        assert matches.shape == (0, 2)
        assert len(ua) == 0
        assert len(ub) == 0


# --------------------------------------------------------------------------
# STrack
# --------------------------------------------------------------------------


class TestSTrack:
    def test_activate_sets_tracked(self):
        kf = KalmanFilterXYAH()
        st = STrack(np.array([10, 20, 50, 60]), 0.9, 0, 0)
        st.activate(kf, frame_id=1, track_id=1)
        assert st.state == TrackState.Tracked
        assert st.is_activated is True
        assert st.track_id == 1

    def test_xyxy_to_xyah_and_back(self):
        xyxy = np.array([10.0, 20.0, 50.0, 80.0])
        xyah = STrack.xyxy_to_xyah(xyxy)
        # cx=30, cy=50, a=40/60, h=60
        assert xyah[0] == pytest.approx(30.0)
        assert xyah[1] == pytest.approx(50.0)
        assert xyah[2] == pytest.approx(40.0 / 60.0)
        assert xyah[3] == pytest.approx(60.0)

    def test_mark_lost_and_removed(self):
        st = STrack(np.array([0, 0, 10, 10]), 0.9, 0, 0)
        st.state = TrackState.Tracked
        st.mark_lost()
        assert st.state == TrackState.Lost
        st.mark_removed()
        assert st.state == TrackState.Removed


# --------------------------------------------------------------------------
# ByteTracker
# --------------------------------------------------------------------------


class TestByteTracker:
    def test_empty_results(self):
        tracker = ByteTracker()
        result = _make_results([], [], [])
        tracked = tracker.update(result)
        assert len(tracked) == 0
        assert tracked.track_id is not None
        assert len(tracked.track_id) == 0

    def test_single_detection_gets_id(self):
        tracker = ByteTracker()
        r1 = _make_results([[100, 100, 200, 200]], [0.9], [0])
        t1 = tracker.update(r1)
        assert len(t1) == 1
        assert t1.track_id is not None
        id1 = t1.track_id[0].item()

        # Same object, slightly moved.
        r2 = _make_results([[105, 105, 205, 205]], [0.9], [0])
        t2 = tracker.update(r2)
        assert len(t2) == 1
        assert t2.track_id[0].item() == id1

    def test_two_detections_different_ids(self):
        tracker = ByteTracker()
        r = _make_results(
            [[100, 100, 200, 200], [400, 400, 500, 500]],
            [0.9, 0.8],
            [0, 0],
        )
        t = tracker.update(r)
        assert len(t) == 2
        assert t.track_id[0].item() != t.track_id[1].item()

    def test_lost_track_recovery(self):
        tracker = ByteTracker(track_buffer=10)

        # Frame 1: object appears.
        r1 = _make_results([[100, 100, 200, 200]], [0.9], [0])
        t1 = tracker.update(r1)
        id1 = t1.track_id[0].item()

        # Frames 2-4: object disappears.
        for _ in range(3):
            tracker.update(_make_results([], [], []))

        # Frame 5: object reappears at similar position.
        r5 = _make_results([[105, 105, 205, 205]], [0.9], [0])
        t5 = tracker.update(r5)
        assert len(t5) == 1
        assert t5.track_id[0].item() == id1

    def test_low_confidence_recovery(self):
        tracker = ByteTracker(track_high_thresh=0.5, track_low_thresh=0.1)

        # Frame 1: high confidence.
        r1 = _make_results([[100, 100, 200, 200]], [0.9], [0])
        t1 = tracker.update(r1)
        id1 = t1.track_id[0].item()

        # Frame 2: same object, but low confidence (occluded).
        r2 = _make_results([[103, 103, 203, 203]], [0.3], [0])
        t2 = tracker.update(r2)
        assert len(t2) == 1
        assert t2.track_id[0].item() == id1

    def test_minimum_consecutive_frames(self):
        tracker = ByteTracker(minimum_consecutive_frames=3)

        # Frame 1: new detection — should NOT be output yet.
        r1 = _make_results([[100, 100, 200, 200]], [0.9], [0])
        t1 = tracker.update(r1)
        assert len(t1) == 0

        # Frame 2: matched — still not enough frames.
        r2 = _make_results([[102, 102, 202, 202]], [0.9], [0])
        t2 = tracker.update(r2)
        assert len(t2) == 0

        # Frame 3: third consecutive match — now confirmed.
        r3 = _make_results([[104, 104, 204, 204]], [0.9], [0])
        t3 = tracker.update(r3)
        assert len(t3) == 1

    def test_reset_clears_state(self):
        tracker = ByteTracker()
        r = _make_results([[100, 100, 200, 200]], [0.9], [0])
        tracker.update(r)

        tracker.reset()

        t2 = tracker.update(r)
        id2 = t2.track_id[0].item()
        # After reset, IDs start from 1 again.
        assert id2 == 1

    def test_track_id_tensor_on_results(self):
        tracker = ByteTracker()
        r = _make_results([[100, 100, 200, 200]], [0.9], [0])
        t = tracker.update(r)
        assert isinstance(t.track_id, torch.Tensor)
        assert t.track_id.dtype == torch.int64
        assert t.track_id.shape == (1,)

    def test_per_instance_id_counter(self):
        t1 = ByteTracker()
        t2 = ByteTracker()

        r = _make_results([[100, 100, 200, 200]], [0.9], [0])
        res1 = t1.update(r)
        res2 = t2.update(r)

        # Both should start from 1 independently.
        assert res1.track_id[0].item() == 1
        assert res2.track_id[0].item() == 1

    def test_results_backward_compatible(self):
        """Results without track_id should still work."""
        r = Results(
            boxes=Boxes(torch.rand(2, 4), torch.rand(2), torch.rand(2)),
            orig_shape=(480, 640),
        )
        assert r.track_id is None
        assert "track_ids" not in repr(r)

    def test_results_cpu_with_track_id(self):
        r = Results(
            boxes=Boxes(torch.rand(2, 4), torch.rand(2), torch.rand(2)),
            orig_shape=(480, 640),
            track_id=torch.tensor([1, 2]),
        )
        cpu_r = r.cpu()
        assert cpu_r.track_id is not None
        assert cpu_r.track_id.device.type == "cpu"
        assert torch.equal(cpu_r.track_id, torch.tensor([1, 2]))

    def test_update_accepts_numpy_results(self):
        tracker = ByteTracker()
        r = _make_results([[100, 100, 200, 200]], [0.9], [0]).numpy()

        tracked = tracker.update(r)

        assert isinstance(tracked.track_id, np.ndarray)
        assert tracked.track_id.dtype == np.int64
        assert tracked.boxes.id is tracked.track_id
        assert tracked.track_id.tolist() == [1]


def _make_results_with_masks(boxes_list, confs, classes, orig_shape=(480, 640)):
    """Build a Results object with fake instance masks for testing."""
    n = len(boxes_list)
    h, w = orig_shape
    boxes = torch.tensor(boxes_list, dtype=torch.float32)
    conf = torch.tensor(confs, dtype=torch.float32)
    cls = torch.tensor(classes, dtype=torch.float32)
    # One binary mask per detection, each a simple filled rectangle
    mask_data = torch.zeros((n, h, w), dtype=torch.uint8)
    for i, (x1, y1, x2, y2) in enumerate(boxes_list):
        mask_data[i, int(y1) : int(y2), int(x1) : int(x2)] = 1
    return Results(
        boxes=Boxes(boxes, conf, cls),
        orig_shape=orig_shape,
        masks=Masks(mask_data, orig_shape),
    )


class TestByteTrackerMasks:
    """Verify that segmentation masks survive through ByteTracker.update()."""

    def test_masks_preserved_through_tracking(self):
        """Tracked results should carry masks sliced to matched detections."""
        tracker = ByteTracker()
        r = _make_results_with_masks(
            [[100, 100, 200, 200], [400, 400, 480, 480]],
            [0.9, 0.8],
            [0, 1],
        )
        tracked = tracker.update(r)

        assert tracked.masks is not None, "Masks should survive tracking"
        assert len(tracked.masks) == len(tracked), "One mask per tracked detection"
        # Masks should be actual filled regions, not empty
        for i in range(len(tracked.masks)):
            assert tracked.masks.data[i].sum() > 0

    def test_masks_sliced_to_correct_detections(self):
        """When tracker drops a detection, its mask should also be dropped."""
        tracker = ByteTracker(track_high_thresh=0.5, track_low_thresh=0.1)

        # Frame 1: two objects
        r1 = _make_results_with_masks(
            [[100, 100, 200, 200], [400, 400, 480, 480]],
            [0.9, 0.8],
            [0, 1],
        )
        t1 = tracker.update(r1)
        assert t1.masks is not None
        assert len(t1.masks) == len(t1)

        # Frame 2: only first object remains (second disappears)
        r2 = _make_results_with_masks(
            [[105, 105, 205, 205]],
            [0.9],
            [0],
        )
        t2 = tracker.update(r2)
        assert t2.masks is not None
        assert len(t2.masks) == len(t2)
        # The surviving mask should cover the first object's region
        assert t2.masks.data[0, 150, 150] == 1  # center of first box

    def test_no_masks_when_input_has_none(self):
        """Detection-only results should not gain masks through tracking."""
        tracker = ByteTracker()
        r = _make_results([[100, 100, 200, 200]], [0.9], [0])
        tracked = tracker.update(r)
        assert tracked.masks is None

    def test_empty_frame_with_seg_model(self):
        """Empty tracked output from a seg model should have no masks."""
        tracker = ByteTracker(minimum_consecutive_frames=5)
        r = _make_results_with_masks(
            [[100, 100, 200, 200]],
            [0.9],
            [0],
        )
        tracked = tracker.update(r)
        # With min_consecutive_frames=5, first frame yields nothing
        assert len(tracked) == 0


class TestDrawBoxesWithTrackIds:
    """Tests for draw_boxes() with the track_ids parameter."""

    def _draw(self, **kwargs):
        from libreyolo.utils.drawing import draw_boxes

        img = Image.new("RGB", (200, 200), (255, 255, 255))
        boxes = [[10, 10, 90, 90], [110, 110, 190, 190]]
        scores = [0.9, 0.8]
        classes = [0, 1]
        return draw_boxes(img, boxes, scores, classes, **kwargs)

    def test_without_track_ids(self):
        result = self._draw()
        assert isinstance(result, Image.Image)
        assert result.size == (200, 200)

    def test_with_track_ids(self):
        result = self._draw(track_ids=[1, 2])
        assert isinstance(result, Image.Image)
        # Tracked image should differ from non-tracked (different label text)
        arr_tracked = np.array(result)
        arr_plain = np.array(self._draw())
        assert not np.array_equal(arr_tracked, arr_plain)

    def test_track_ids_color_by_id(self):
        """Two boxes with same class but different track IDs get different colors."""
        from libreyolo.utils.drawing import draw_boxes

        img = Image.new("RGB", (300, 100), (255, 255, 255))
        # Same class (0) for both, but different track IDs
        r1 = draw_boxes(img, [[10, 10, 90, 90]], [0.9], [0], track_ids=[1])
        r2 = draw_boxes(img, [[10, 10, 90, 90]], [0.9], [0], track_ids=[2])
        # Different track IDs → different box colors → different images
        assert not np.array_equal(np.array(r1), np.array(r2))

    def test_does_not_modify_original(self):
        img = Image.new("RGB", (200, 200), (128, 128, 128))
        original_arr = np.array(img).copy()
        from libreyolo.utils.drawing import draw_boxes

        draw_boxes(img, [[10, 10, 90, 90]], [0.9], [0], track_ids=[1])
        assert np.array_equal(np.array(img), original_arr)


# --------------------------------------------------------------------------
# track() over image sequences, not just video files
# --------------------------------------------------------------------------


class _StubTrackModel:
    """Minimal stand-in for a BaseModel driving BaseModel.track().

    Always reports one fixed-position detection, which is enough for
    ByteTrack to assign and keep a single, stable track_id across frames.
    """

    task = "detect"
    names = {0: "thing"}
    device = torch.device("cpu")

    def __init__(self, box=(1.0, 1.0, 5.0, 5.0), score=0.9):
        self._box = list(box)
        self._score = score

    def _get_input_size(self):
        return 32

    def _get_model_name(self):
        return "stub"

    def _preprocess(self, image, color_format="auto", input_size=None):
        pil = ImageLoader.load(image, color_format=color_format)
        return torch.zeros(1, 3, 32, 32), pil, pil.size, 1.0

    def _forward(self, tensor):
        return tensor

    def _postprocess(
        self,
        output,
        conf,
        iou,
        original_size,
        max_det=300,
        ratio=1.0,
        classes=None,
        **kwargs,
    ):
        return {
            "boxes": [self._box],
            "scores": [self._score],
            "classes": [0],
            "num_detections": 1,
        }

    @property
    def _runner(self):
        if getattr(self, "_runner_instance", None) is None:
            self._runner_instance = InferenceRunner(self)
        return self._runner_instance


def _make_frames(n, size=(20, 16), color=(50, 50, 50)):
    return [Image.new("RGB", size, color) for _ in range(n)]


class TestTrackImageSequences:
    def test_tracks_a_list_of_pil_images(self):
        model = _StubTrackModel()

        results = list(BaseModel.track(model, _make_frames(4)))

        assert len(results) == 4
        assert [r.frame_idx for r in results] == [0, 1, 2, 3]
        assert all(r.path is None for r in results)
        # The fixed-position detection matches itself frame over frame, so
        # ByteTrack keeps assigning it the same identity.
        assert [int(r.track_id[0]) for r in results] == [1, 1, 1, 1]

    def test_tracks_a_directory_of_images_in_sorted_order(self, tmp_path):
        for i in range(3):
            Image.new("RGB", (20, 16), (i * 40, 0, 0)).save(tmp_path / f"{i:03d}.png")
        model = _StubTrackModel()

        results = list(BaseModel.track(model, tmp_path))

        assert len(results) == 3
        assert [Path(r.path).name for r in results] == [
            "000.png",
            "001.png",
            "002.png",
        ]

    def test_tracks_a_lazy_generator_without_materializing_it(self):
        model = _StubTrackModel()
        pulled = []

        def frames():
            for i in range(1000):
                pulled.append(i)
                yield Image.new("RGB", (20, 16))

        gen = BaseModel.track(model, frames())
        first_three = [next(gen) for _ in range(3)]

        assert len(first_three) == 3
        # Only as many source frames were pulled as were actually consumed
        # from the tracking generator -- the iterator must stay lazy.
        assert len(pulled) == 3

    def test_tracks_a_single_image_as_a_one_frame_sequence(self):
        model = _StubTrackModel()

        results = list(BaseModel.track(model, Image.new("RGB", (20, 16))))

        assert len(results) == 1

    def test_tracks_a_single_bytesio_image(self):
        buffer = io.BytesIO()
        Image.new("RGB", (20, 16)).save(buffer, format="PNG")
        buffer.seek(0)
        model = _StubTrackModel()

        results = list(BaseModel.track(model, buffer))

        assert len(results) == 1

    def test_bgr_numpy_frames_reach_the_model_as_rgb(self):
        model = _StubTrackModel()
        seen_pixels = []
        original_preprocess = model._preprocess

        def capture_preprocess(image, color_format="auto", input_size=None):
            seen_pixels.append(np.asarray(image)[0, 0].tolist())
            return original_preprocess(
                image, color_format=color_format, input_size=input_size
            )

        model._preprocess = capture_preprocess
        frame_bgr = np.zeros((16, 20, 3), dtype=np.uint8)
        frame_bgr[:] = [0, 0, 255]

        list(BaseModel.track(model, [frame_bgr], color_format="bgr"))

        assert seen_pixels == [[255, 0, 0]]

    def test_empty_directory_yields_no_results(self, tmp_path):
        model = _StubTrackModel()

        assert list(BaseModel.track(model, tmp_path)) == []

    def test_live_stream_sources_are_not_yet_supported(self):
        model = _StubTrackModel()

        with pytest.raises(NotImplementedError, match="stream"):
            next(BaseModel.track(model, 0))

    def test_save_writes_output_video_for_an_image_list(self, tmp_path):
        pytest.importorskip("cv2", reason="opencv-python required for video tests")
        model = _StubTrackModel()
        output_path = tmp_path / "tracked.mp4"

        results = list(
            BaseModel.track(
                model, _make_frames(3), save=True, output_path=str(output_path)
            )
        )

        assert len(results) == 3
        assert output_path.exists()

    @pytest.mark.parametrize("task", ["detect", "segment", "pose"])
    def test_saved_frames_match_plot(self, tmp_path, monkeypatch, task):
        """The saved video shows what plot() shows, the skeleton included."""
        pytest.importorskip("cv2", reason="opencv-python required for video tests")
        from libreyolo.utils.results import Keypoints
        from libreyolo.utils.video import VideoWriter

        def predict(image, **kwargs):
            result = _make_results([[10, 10, 50, 50]], [0.9], [0])
            result.orig_shape = (64, 64)
            if task == "segment":
                masks = torch.zeros(1, 64, 64)
                masks[0, 20:40, 20:40] = 1
                result.masks = Masks(masks, (64, 64))
            if task == "pose":
                keypoints = torch.full((1, 17, 3), 30.0)
                keypoints[0, 5, :2] = 15.0
                result.keypoints = Keypoints(keypoints, (64, 64))
            result.orig_img = image
            return result

        frames = []
        monkeypatch.setattr(
            VideoWriter, "write_frame", lambda self, frame: frames.append(frame)
        )
        model = _StubTrackModel()
        model._runner_instance = predict

        results = list(
            BaseModel.track(
                model,
                _make_frames(2, size=(64, 64)),
                save=True,
                output_path=str(tmp_path / "tracked.mp4"),
            )
        )

        assert len(frames) == 2
        for frame, result in zip(frames, results):
            np.testing.assert_array_equal(frame, result.plot())

    def test_save_rejects_images_with_changed_dimensions(self, tmp_path):
        pytest.importorskip("cv2", reason="opencv-python required for video tests")
        model = _StubTrackModel()
        output_path = tmp_path / "tracked.mp4"
        frames = [
            Image.new("RGB", (20, 16)),
            Image.new("RGB", (30, 24)),
        ]

        with pytest.raises(ValueError, match="frame size changed"):
            list(
                BaseModel.track(model, frames, save=True, output_path=str(output_path))
            )

    @pytest.mark.parametrize("fps", [0, -1, np.nan, np.inf])
    def test_rejects_invalid_image_sequence_fps(self, fps):
        model = _StubTrackModel()

        with pytest.raises(ValueError, match="fps must be a finite value > 0"):
            list(BaseModel.track(model, _make_frames(1), fps=fps))

    def test_fps_seeds_bytetrack_frame_rate_for_image_sequences(self, monkeypatch):
        captured = {}
        original = TrackConfig.from_kwargs.__func__

        def spy(cls, **kwargs):
            captured.update(kwargs)
            return original(cls, **kwargs)

        monkeypatch.setattr(TrackConfig, "from_kwargs", classmethod(spy))
        model = _StubTrackModel()

        list(BaseModel.track(model, _make_frames(2), fps=12.0))

        assert captured["frame_rate"] == 12

    def test_fps_seeds_frame_rate_at_the_retained_frame_cadence(self, monkeypatch):
        # tracker.update() only ever sees retained frames, so frame_rate
        # must be scaled by vid_stride -- not the raw fps -- or a lost
        # track's real-world expiry stretches out by vid_stride times.
        captured = {}
        original = TrackConfig.from_kwargs.__func__

        def spy(cls, **kwargs):
            captured.update(kwargs)
            return original(cls, **kwargs)

        monkeypatch.setattr(TrackConfig, "from_kwargs", classmethod(spy))
        model = _StubTrackModel()

        list(BaseModel.track(model, _make_frames(6), fps=30.0, vid_stride=3))

        assert captured["frame_rate"] == 10

    def test_fps_is_not_pre_rounded_before_reaching_track_config(self, monkeypatch):
        # tracker.py truncates (int()) frame_rate itself; pre-rounding here
        # too would double-round and can shift max_time_lost by a frame at
        # the boundary (e.g. an exact 6.6 cadence: round()->7, int()->6).
        captured = {}
        original = TrackConfig.from_kwargs.__func__

        def spy(cls, **kwargs):
            captured.update(kwargs)
            return original(cls, **kwargs)

        monkeypatch.setattr(TrackConfig, "from_kwargs", classmethod(spy))
        model = _StubTrackModel()

        list(BaseModel.track(model, _make_frames(6), fps=33.0, vid_stride=5))

        assert captured["frame_rate"] == pytest.approx(6.6)

    def test_explicit_frame_rate_kwarg_overrides_fps(self, monkeypatch):
        captured = {}
        original = TrackConfig.from_kwargs.__func__

        def spy(cls, **kwargs):
            captured.update(kwargs)
            return original(cls, **kwargs)

        monkeypatch.setattr(TrackConfig, "from_kwargs", classmethod(spy))
        model = _StubTrackModel()

        list(BaseModel.track(model, _make_frames(2), fps=12.0, frame_rate=5))

        assert captured["frame_rate"] == 5

    def test_fps_does_not_seed_frame_rate_for_video_sources(
        self, tmp_path, monkeypatch
    ):
        cv2 = pytest.importorskip(
            "cv2", reason="opencv-python required for video tests"
        )
        path = str(tmp_path / "clip.mp4")
        writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (20, 16))
        for _ in range(2):
            writer.write(np.zeros((16, 20, 3), dtype=np.uint8))
        writer.release()

        captured = {}
        original = TrackConfig.from_kwargs.__func__

        def spy(cls, **kwargs):
            captured.update(kwargs)
            return original(cls, **kwargs)

        monkeypatch.setattr(TrackConfig, "from_kwargs", classmethod(spy))
        model = _StubTrackModel()

        list(BaseModel.track(model, path, fps=12.0))

        assert "frame_rate" not in captured

    def test_fps_does_not_leak_into_ocsort_config(self):
        # OCSortConfig has no frame_rate field; passing it through would
        # otherwise trigger a spurious "unknown config key" warning.
        model = _StubTrackModel()

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            list(BaseModel.track(model, _make_frames(2), fps=12.0, tracker="ocsort"))

    def test_mismatched_typed_tracker_config_frame_rate_warns(self):
        # tracker_config is never silently overwritten (same contract as
        # track_conf), but its frame_rate silently governs lost-track
        # timing for this sequence, so a mismatch must not stay quiet.
        model = _StubTrackModel()
        config = TrackConfig()  # frame_rate=30, left at the class default

        with pytest.warns(UserWarning, match="frame_rate"):
            list(
                BaseModel.track(
                    model,
                    _make_frames(6),
                    fps=30.0,
                    vid_stride=3,  # retained rate is 10, not config's 30
                    tracker_config=config,
                )
            )

        # tracker_config itself is never mutated.
        assert config.frame_rate == 30

    def test_typed_tracker_config_frame_rate_already_matching_is_quiet(self):
        model = _StubTrackModel()
        config = TrackConfig(frame_rate=10)  # caller already did the math

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            list(
                BaseModel.track(
                    model,
                    _make_frames(6),
                    fps=30.0,
                    vid_stride=3,
                    tracker_config=config,
                )
            )


@pytest.mark.parametrize(
    "name",
    [
        "cam.mts",
        "cam.m2ts",
        "cam.flv",
        "cam.3gp",
        "cam.h264",
        "cam.dav",
        "cam.bin",
        "cam",
    ],
)
def test_tracks_video_files_with_uncommon_or_missing_extensions(tmp_path, name):
    cv2 = pytest.importorskip("cv2", reason="opencv-python required for video tests")
    clip = tmp_path / "clip.mp4"
    writer = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (20, 16))
    for _ in range(3):
        writer.write(np.zeros((16, 20, 3), dtype=np.uint8))
    writer.release()
    source = clip.rename(tmp_path / name)

    results = list(BaseModel.track(_StubTrackModel(), str(source)))

    assert [r.frame_idx for r in results] == [0, 1, 2]


_NEAR_BOX = (1.0, 1.0, 5.0, 5.0)
_FAR_BOX = (12.0, 9.0, 18.0, 15.0)


def _ids_per_call(model, boxes, **kwargs):
    """One single-frame track() call per box, as in a per-frame loop."""
    ids = []
    for box in boxes:
        model._box = list(box)
        (result,) = list(BaseModel.track(model, _make_frames(1), **kwargs))
        ids.append(result.track_id.tolist())
    return ids


@pytest.mark.parametrize(
    "tracker", ["bytetrack.yaml", "botsort.yaml", "ocsort.yml", "ByteTrack.YAML"]
)
def test_builtin_tracker_accepts_the_yaml_spelling(tracker, tmp_path, monkeypatch):
    """The ecosystem names its trackers bytetrack.yaml / botsort.yaml; those
    raised 'Unknown tracker'."""
    monkeypatch.chdir(tmp_path)
    (result,) = list(
        BaseModel.track(_StubTrackModel(), _make_frames(1), tracker=tracker)
    )
    assert result.track_id.tolist() == [1]


def test_tracker_yaml_that_is_a_local_file_is_not_silently_ignored(
    tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "bytetrack.yaml").write_text("track_buffer: 60\n")
    with pytest.raises(ValueError, match="does not read tracker yaml files"):
        next(
            BaseModel.track(
                _StubTrackModel(), _make_frames(1), tracker="bytetrack.yaml"
            )
        )


class TestTrackPersist:
    def test_persist_keeps_the_tracker_across_calls(self):
        boxes = [_NEAR_BOX, _FAR_BOX, _NEAR_BOX]

        # A fresh tracker per call numbers every first sighting 1 ...
        assert _ids_per_call(_StubTrackModel(), boxes) == [[1], [1], [1]]
        # ... while a kept tracker opens a second track for the far box and
        # recovers the first one when it reappears.
        assert _ids_per_call(_StubTrackModel(), boxes, persist=True) == [
            [1],
            [2],
            [1],
        ]

    def test_persist_is_not_forwarded_as_a_tracker_config_key(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            _ids_per_call(_StubTrackModel(), [_NEAR_BOX], persist=True)
        assert not [w for w in caught if "Unknown tracking config" in str(w.message)]

    def test_persist_false_starts_fresh_and_drops_the_kept_tracker(self):
        model = _StubTrackModel()
        _ids_per_call(model, [_NEAR_BOX], persist=True)

        assert _ids_per_call(model, [_FAR_BOX]) == [[1]]
        assert _ids_per_call(model, [_NEAR_BOX], persist=True) == [[1]]
        assert _ids_per_call(model, [_FAR_BOX], persist=True) == [[2]]

    def test_persist_resets_on_a_new_tracker_config(self):
        model = _StubTrackModel()
        _ids_per_call(model, [_NEAR_BOX], persist=True)

        assert _ids_per_call(model, [_FAR_BOX], persist=True, track_buffer=10) == [[1]]

    def test_persist_resets_on_a_new_directory_source(self, tmp_path):
        first, second = tmp_path / "a", tmp_path / "b"
        for folder in (first, second):
            folder.mkdir()
            Image.new("RGB", (20, 16)).save(folder / "000.png")
        model = _StubTrackModel()

        def track_dir(folder, box):
            model._box = list(box)
            (result,) = list(BaseModel.track(model, folder, persist=True))
            return result.track_id.tolist()

        assert track_dir(first, _NEAR_BOX) == [1]
        assert track_dir(first, _FAR_BOX) == [2]
        assert track_dir(second, _FAR_BOX) == [1]

    def test_persist_does_not_reset_a_custom_tracker(self):
        tracker = _CustomTracker()
        model = _StubTrackModel()

        list(BaseModel.track(model, _make_frames(1), tracker=tracker, persist=True))
        list(BaseModel.track(model, _make_frames(1), tracker=tracker, persist=True))
        assert tracker.resets == 1
        assert len(tracker.images) == 2

        list(BaseModel.track(model, _make_frames(1), tracker=tracker))
        assert tracker.resets == 2


class _CustomTracker:
    def __init__(self):
        self.resets = 0
        self.images = []

    def reset(self):
        self.resets += 1
        self.images.clear()

    def update(self, results, image=None):
        self.images.append(image)
        results.track_id = torch.full(
            (len(results),), 42, dtype=torch.int64, device=results.boxes.xyxy.device
        )
        return results


class TestCustomTracker:
    def test_lifecycle_images_ids_and_reuse(self):
        tracker = _CustomTracker()
        run = BaseModel.track(_StubTrackModel(), iter(_make_frames(3)), tracker=tracker)
        assert tracker.resets == 0  # The generator has not started.
        results = list(run)
        assert tracker.resets == 1
        assert len(tracker.images) == 3
        assert all(image.mode == "RGB" for image in tracker.images)
        assert [r.track_id.tolist() for r in results] == [[42]] * 3
        assert all(r.boxes.id is r.track_id for r in results)
        assert [r.frame_idx for r in results] == [0, 1, 2]
        list(BaseModel.track(_StubTrackModel(), _make_frames(1), tracker=tracker))
        assert tracker.resets == 2
        assert len(tracker.images) == 1

    def test_detector_threshold_and_empty_frames(self):
        model = _StubTrackModel()
        seen = []

        def predict(image, **kwargs):
            seen.append(kwargs["conf"])
            return _make_results([], [], [])

        model._runner_instance = predict
        tracker = _CustomTracker()
        results = list(
            BaseModel.track(model, _make_frames(2), tracker=tracker, track_conf=0.07)
        )
        assert seen == [0.07, 0.07]
        assert len(tracker.images) == 2
        assert all(r.track_id.shape == (0,) for r in results)

    def test_stride_only_updates_retained_frames(self):
        tracker = _CustomTracker()
        results = list(
            BaseModel.track(
                _StubTrackModel(), _make_frames(5), tracker=tracker, vid_stride=2
            )
        )
        assert len(tracker.images) == len(results) == 3

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"tracker_config": TrackConfig()},
            {"track_buffer": 10},
        ],
    )
    def test_conflicting_configuration_rejected(self, kwargs):
        tracker = _CustomTracker()
        with pytest.raises(ValueError, match="Configure a custom tracker"):
            next(
                BaseModel.track(
                    _StubTrackModel(), _make_frames(1), tracker=tracker, **kwargs
                )
            )
        assert tracker.resets == 0

    @pytest.mark.parametrize("tracker", [object(), _CustomTracker, 123])
    def test_invalid_tracker_rejected(self, tracker):
        with pytest.raises(TypeError, match="instance with"):
            next(BaseModel.track(_StubTrackModel(), _make_frames(1), tracker=tracker))

    @pytest.mark.parametrize("conf", [-0.1, 1.1, float("nan"), float("inf")])
    def test_invalid_confidence_rejected(self, conf):
        with pytest.raises(ValueError, match="track_conf"):
            next(
                BaseModel.track(
                    _StubTrackModel(),
                    _make_frames(1),
                    tracker=_CustomTracker(),
                    track_conf=conf,
                )
            )

    @pytest.mark.parametrize(
        "ids",
        [None, [1], torch.tensor([[1]]), torch.tensor([1, 2]), torch.tensor([1.5])],
    )
    def test_invalid_ids_rejected(self, ids):
        class BadIDs(_CustomTracker):
            def update(self, results, image=None):
                results.track_id = ids
                return results

        with pytest.raises(ValueError, match="track_id"):
            next(BaseModel.track(_StubTrackModel(), _make_frames(1), tracker=BadIDs()))

    def test_invalid_result_rejected(self):
        class BadResult(_CustomTracker):
            def update(self, results, image=None):
                return None

        with pytest.raises(TypeError, match="must return Results"):
            next(
                BaseModel.track(_StubTrackModel(), _make_frames(1), tracker=BadResult())
            )

    @pytest.mark.parametrize("numpy_output", [False, True])
    def test_selected_masks_keypoints_and_ids_stay_aligned(self, numpy_output):
        from libreyolo.utils.results import Keypoints

        incoming = _make_results([[1, 1, 5, 5], [8, 8, 12, 12]], [0.9, 0.8], [0, 1])
        incoming.masks = Masks(
            torch.stack([torch.zeros(16, 20), torch.ones(16, 20)]), (16, 20)
        )
        incoming.keypoints = Keypoints(
            torch.tensor([[[1.0, 2.0, 1.0]], [[8.0, 9.0, 1.0]]]), (16, 20)
        )
        model = _StubTrackModel()
        model._runner_instance = lambda *args, **kwargs: incoming

        class SelectingTracker(_CustomTracker):
            def update(self, results, image=None):
                selected = results[[1, 0]]
                selected.track_id = torch.tensor([22, 11])
                return selected.numpy() if numpy_output else selected

        result = next(
            BaseModel.track(model, _make_frames(1), tracker=SelectingTracker())
        )
        assert result.track_id.tolist() == [22, 11]
        assert result.boxes.id.tolist() == [22, 11]
        assert result.boxes.cls.tolist() == [1, 0]
        assert result.masks.data[0].sum() == 320
        assert result.keypoints.data[:, 0, 0].tolist() == [8, 1]

    def test_custom_tracker_on_video(self, tmp_path, monkeypatch):
        path = tmp_path / "input.avi"
        path.touch()

        def video_frames(source, predict_fn, **kwargs):
            assert source == path
            for frame in _make_frames(3):
                yield predict_fn(frame)

        monkeypatch.setattr("libreyolo.utils.video.run_video_inference", video_frames)
        tracker = _CustomTracker()
        results = list(BaseModel.track(_StubTrackModel(), path, tracker=tracker))
        assert len(results) == len(tracker.images) == 3
        assert tracker.resets == 1

    def test_mixed_result_backends_rejected(self):
        class MixedTracker(_CustomTracker):
            def update(self, results, image=None):
                results.track_id = np.array([1], dtype=np.int64)
                return results

        with pytest.raises(ValueError, match="same backend"):
            next(
                BaseModel.track(
                    _StubTrackModel(), _make_frames(1), tracker=MixedTracker()
                )
            )

    def test_flagship_models_expose_custom_entry(self):
        pytest.importorskip("transformers")
        from libreyolo.models.rfdetr.model import LibreRFDETR
        from libreyolo.models.yolo9.model import LibreYOLO9

        for model_class in (LibreYOLO9, LibreRFDETR):
            result = next(
                model_class.track(
                    _StubTrackModel(), _make_frames(1), tracker=_CustomTracker()
                )
            )
            assert result.boxes.id.tolist() == [42]

    def test_save_annotated_custom_results(self, tmp_path, monkeypatch):
        from unittest.mock import Mock

        output = tmp_path / "tracked.mp4"
        writer = Mock()
        writer_factory = Mock(return_value=writer)
        monkeypatch.setattr("libreyolo.utils.video.VideoWriter", writer_factory)
        results = list(
            BaseModel.track(
                _StubTrackModel(),
                _make_frames(3, size=(64, 64)),
                tracker=_CustomTracker(),
                save=True,
                output_path=str(output),
            )
        )
        assert len(results) == 3
        writer_factory.assert_called_once()
        assert writer.write_frame.call_count == 3
        for call in writer.write_frame.call_args_list:
            frame = call.args[0]
            assert frame.shape == (64, 64, 3)
            assert frame.dtype == np.uint8
            assert np.any(frame != 50)  # Boxes and IDs were drawn.
        writer.release.assert_called_once()

    def test_public_tracker_annotation_resolves_at_runtime(self):
        from typing import get_type_hints

        from libreyolo.tracking import Tracker

        assert get_type_hints(BaseModel.track)["tracker"] == str | Tracker


class TestTrackDetectionConf:
    """track(conf=...) is the ecosystem's detection threshold, shared with predict."""

    class _Stub(_StubTrackModel):
        def _postprocess(self, output, conf, iou, original_size, **kwargs):
            self.seen_conf.append(conf)
            keep = self._score >= conf
            return {
                "boxes": [self._box] if keep else [],
                "scores": [self._score] if keep else [],
                "classes": [0] if keep else [],
                "num_detections": int(keep),
            }

    def _run(self, **kwargs):
        model = self._Stub(score=0.3)
        model.seen_conf = []
        with warnings.catch_warnings():
            warnings.simplefilter("error")  # no "Unknown tracking config keys"
            results = list(BaseModel.track(model, _make_frames(1), **kwargs))
        return model.seen_conf, results

    def test_conf_sets_the_detection_threshold(self):
        """conf=0.5 was warned about and ignored; detection stayed at 0.1."""
        seen, results = self._run(conf=0.5)
        assert seen == [0.5]
        assert len(results[0]) == 0  # the 0.3 detection is below conf

    def test_default_keeps_the_tracker_low_threshold(self):
        seen, results = self._run()
        assert seen == [0.1]
        assert results[0].track_id.tolist() == [1]

    def test_conf_out_of_range_is_rejected(self):
        with pytest.raises(ValueError, match="conf must be"):
            self._run(conf=1.5)


# --------------------------------------------------------------------------
# track() on exported backends (issue #1029)
# --------------------------------------------------------------------------

_TINY_IMGSZ = 160


def _tiny_native_detector():
    """A weight-free YOLO9-t whose random head yields a few spread-out boxes.

    The stock init makes activations vanish, so every anchor gets the same
    score; re-initialising the convs (seeded, without touching the global RNG)
    and giving class 0 a usable bias produces ordinary, tie-free detections.
    """
    from libreyolo import LibreYOLO9

    model = LibreYOLO9(model_path=None, size="t", device="cpu")
    model.model.eval()
    with torch.random.fork_rng(), torch.no_grad():
        torch.manual_seed(0)
        for module in model.model.modules():
            if isinstance(module, torch.nn.Conv2d) and module.weight.shape[1] > 1:
                torch.nn.init.kaiming_normal_(module.weight, nonlinearity="relu")
        for head_conv in model.model.head.class_convs:
            head_conv[2].weight.mul_(30.0)
            head_conv[2].bias.fill_(-30.0)
            head_conv[2].bias[0] = -1.0
    return model


@pytest.fixture(scope="module")
def tiny_native_and_onnx(tmp_path_factory):
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    from libreyolo import LibreYOLO

    native = _tiny_native_detector()
    path = tmp_path_factory.mktemp("tiny_onnx") / "tiny.onnx"
    native.export(format="onnx", imgsz=_TINY_IMGSZ, simplify=False, output_path=str(path))
    return native, LibreYOLO(str(path), device="cpu")


def _moving_clip(n=6):
    """A red square drifting across a grey frame, next to a static green one."""
    frames = []
    for i in range(n):
        pixels = np.full((_TINY_IMGSZ, _TINY_IMGSZ, 3), 60, np.uint8)
        pixels[30 + 2 * i : 90 + 2 * i, 20 + 3 * i : 70 + 3 * i] = (220, 40, 40)
        pixels[100:150, 100:150] = (40, 200, 40)
        frames.append(Image.fromarray(pixels))
    return frames


def _track_ids(results):
    return [r.track_id.tolist() for r in results]


class TestExportedBackendTrack:
    @pytest.mark.parametrize("tracker", ["bytetrack", "botsort"])
    def test_onnx_track_matches_native_ids(self, tiny_native_and_onnx, tracker):
        native, onnx_model = tiny_native_and_onnx
        clip = _moving_clip()

        native_ids = _track_ids(native.track(clip, imgsz=_TINY_IMGSZ, tracker=tracker))
        onnx_ids = _track_ids(
            onnx_model.track(clip, imgsz=_TINY_IMGSZ, tracker=tracker)
        )

        assert len(onnx_ids) == len(clip)
        assert any(onnx_ids), "the fixture model should produce tracks"
        assert onnx_ids == native_ids

    def test_onnx_persist_continues_ids_across_calls(self, tiny_native_and_onnx):
        _, onnx_model = tiny_native_and_onnx
        clip = _moving_clip()

        whole = _track_ids(onnx_model.track(clip, imgsz=_TINY_IMGSZ))
        per_frame = [
            _track_ids(onnx_model.track(frame, imgsz=_TINY_IMGSZ, persist=True))[0]
            for frame in clip
        ]
        fresh = [
            _track_ids(onnx_model.track(frame, imgsz=_TINY_IMGSZ))[0] for frame in clip
        ]

        assert per_frame == whole
        # Without persist every call starts a new tracker; first-frame IDs
        # only, so the later frames differ from a continuous run.
        assert fresh != whole
        assert onnx_model._track_state is None

    def test_onnx_track_results_carry_box_ids(self, tiny_native_and_onnx):
        _, onnx_model = tiny_native_and_onnx
        result = next(onnx_model.track(_moving_clip(1), imgsz=_TINY_IMGSZ))
        assert result.boxes.id is not None
        assert result.boxes.id.tolist() == result.track_id.tolist()

    def test_onnx_track_accepts_single_int_class(self, tiny_native_and_onnx):
        native, onnx_model = tiny_native_and_onnx
        clip = _moving_clip(3)
        cls = int(next(native.track(clip, imgsz=_TINY_IMGSZ)).boxes.cls[0])

        as_int = list(onnx_model.track(clip, imgsz=_TINY_IMGSZ, classes=cls))
        as_list = list(onnx_model.track(clip, imgsz=_TINY_IMGSZ, classes=[cls]))

        assert _track_ids(as_int) == _track_ids(as_list)
        assert all(set(r.boxes.cls.tolist()) <= {cls} for r in as_int)

    @pytest.mark.parametrize("device", ["cuda", "cuda:0", "mps"])
    def test_backend_reid_device_falls_back_when_torch_cannot_use_it(
        self, tiny_native_and_onnx, monkeypatch, device
    ):
        import torch
        import libreyolo.tracking.run as run_mod

        _, onnx_model = tiny_native_and_onnx
        seen = {}

        def fake_run_track(*args, reid_device, **kwargs):
            seen["device"] = reid_device()
            return iter(())

        monkeypatch.setattr(run_mod, "run_track", fake_run_track)
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
        monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
        monkeypatch.setattr(onnx_model, "device", device)

        list(onnx_model.track(_moving_clip(1)))
        assert seen["device"] is None

    def test_onnx_track_custom_tracker(self, tiny_native_and_onnx):
        _, onnx_model = tiny_native_and_onnx
        tracker = _CustomTracker()
        results = list(onnx_model.track(_moving_clip(2), tracker=tracker))
        assert tracker.resets == 1
        assert len(tracker.images) == 2
        assert all(set(r.track_id.tolist()) <= {42} for r in results)

    def test_onnx_track_saves_to_runs_track(
        self, tiny_native_and_onnx, tmp_path, monkeypatch
    ):
        from unittest.mock import Mock

        monkeypatch.chdir(tmp_path)
        writer = Mock()
        writer_factory = Mock(return_value=writer)
        monkeypatch.setattr("libreyolo.utils.video.VideoWriter", writer_factory)
        _, onnx_model = tiny_native_and_onnx
        list(onnx_model.track(_moving_clip(2), imgsz=_TINY_IMGSZ, save=True))
        assert Path(writer_factory.call_args.args[0]) == Path("runs/track/sequence.mp4")
        assert writer.write_frame.call_count == 2

    def test_backend_track_rejects_augment(self, tiny_native_and_onnx):
        _, onnx_model = tiny_native_and_onnx
        with pytest.raises(ValueError, match="augmentation"):
            next(onnx_model.track(_moving_clip(1), augment=True))


@pytest.mark.parametrize("task", ["classify", "obb", "embed", "matte"])
def test_backend_track_rejects_untrackable_tasks(task):
    from libreyolo.backends.base import BaseBackend

    backend = type("Backend", (), {"task": task, "names": {0: "x"}, "device": "cpu"})()
    with pytest.raises(NotImplementedError, match="Tracking does not support"):
        next(BaseBackend.track(backend, _make_frames(1)))
