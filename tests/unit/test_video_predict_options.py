"""``tiling`` and ``augment`` apply to every frame of a video (#1125)."""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from libreyolo.utils.video import VideoSource
from tests.unit.test_tracking import _tiny_native_detector

cv2 = pytest.importorskip("cv2")

pytestmark = pytest.mark.unit

_IMGSZ = 160
_FRAMES = 3
_OPTIONS = [{"tiling": True}, {"tiling": True, "overlap_ratio": 0.5}, {"augment": True}]


@pytest.fixture(scope="module")
def model():
    return _tiny_native_detector()


@pytest.fixture(scope="module")
def video(tmp_path_factory):
    """Three frames, wider than the model input so that tiling applies."""
    path = tmp_path_factory.mktemp("video") / "clip.mp4"
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (2 * _IMGSZ, _IMGSZ)
    )
    for i in range(_FRAMES):
        frame = np.full((_IMGSZ, 2 * _IMGSZ, 3), 60, np.uint8)
        frame[30:90, 20 + 30 * i : 70 + 30 * i] = (40, 40, 220)
        frame[90:150, 220:280] = (40, 200, 40)
        writer.write(frame)
    writer.release()
    return str(path)


@pytest.fixture
def frames(video):
    with VideoSource(video) as source:
        return [Image.fromarray(frame[..., ::-1]) for frame, _ in source]


def _rows(results):
    return [r.boxes.data.tolist() for r in results]


def _predict(model, source, **kwargs):
    return model.predict(source, imgsz=_IMGSZ, **kwargs)


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("options", _OPTIONS, ids=["tiling", "overlap", "augment"])
def test_video_frames_match_the_same_frames_as_images(
    model, video, frames, options, stream
):
    expected = _rows(_predict(model, frames, **options))
    assert expected != _rows(_predict(model, frames)), "the option must matter here"

    results = list(_predict(model, video, stream=stream, **options))

    assert _rows(results) == expected
    assert [r.frame_idx for r in results] == list(range(_FRAMES))
    assert {r.path for r in results} == {video}


def test_tiled_video_is_saved_as_one_video(model, video, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    output = tmp_path / "out.mp4"

    _predict(model, video, tiling=True, save=True, output_path=str(output))

    with VideoSource(output) as saved:
        assert len(list(saved)) == _FRAMES
    assert [p.name for p in tmp_path.iterdir()] == ["out.mp4"]


@pytest.mark.parametrize(
    "task", ["segment", "pose", "panoptic", "restore", "matte", "ocr"]
)
def test_task_without_tiling_raises(model, video, frames, monkeypatch, task):
    monkeypatch.setattr(model, "task", task)
    for source in (video, frames[0]):
        with pytest.raises(ValueError, match=f"does not support {task}"):
            _predict(model, source, tiling=True)


def test_screen_stream_applies_tiling(model, frames, monkeypatch):
    class _Screen:
        fps, total_frames, save_name = 10.0, 1, "screen"

        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            pass

        def __iter__(self):
            yield np.array(frames[0])[..., ::-1], 0

    monkeypatch.setattr("libreyolo.models.base.inference.ScreenSource", _Screen)

    results = list(_predict(model, "screen", stream=True, tiling=True))

    assert _rows(results) == _rows([_predict(model, frames[0], tiling=True)])
    assert results[0].path == "screen"


@pytest.mark.parametrize(
    "options, saved",
    [
        ({"tiling": True}, "screen_*/final_image.jpg"),
        ({"augment": True}, "screen*.jpg"),
    ],
    ids=["tiling", "augment"],
)
def test_single_screen_capture_applies_the_option(
    model, frames, tmp_path, monkeypatch, options, saved
):
    monkeypatch.setattr(
        "libreyolo.models.base.inference.grab_screen", lambda _: np.array(frames[0])
    )

    result = _predict(model, "screen", save=True, output_path=str(tmp_path), **options)

    assert _rows([result]) == _rows([_predict(model, frames[0], **options)])
    assert result.path == "screen"
    assert len(list(tmp_path.glob(saved))) == 1


def test_track_applies_augment(model, video, frames):
    seen = []

    class _Tracker:
        def reset(self):
            pass

        def update(self, results, image=None):
            seen.extend(_rows([results]))
            results.track_id = results.boxes.cls.long()
            return results

    options = {"imgsz": _IMGSZ, "augment": True}
    list(model.track(video, tracker=_Tracker(), track_conf=0.25, **options))

    assert seen == _rows(model.predict(frames, **options))
