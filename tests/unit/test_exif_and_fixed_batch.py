"""Phone photos with an EXIF rotation, and exported files that take a fixed number of images."""

import io

import numpy as np
import pytest
from PIL import Image

from libreyolo import LibreYOLO26
from libreyolo.backends.base import BaseBackend
from libreyolo.data.dataset import YOLODataset
from libreyolo.utils.image_loader import ImageLoader
from libreyolo.utils.results import Boxes, Results


pytestmark = pytest.mark.unit


@pytest.fixture
def photo(tmp_path):
    """A photo of 40x20 with a red top left corner, and a function that stores it turned."""
    upright = np.zeros((20, 40, 3), np.uint8)
    upright[:10, :10] = (255, 0, 0)
    # How to store the upright photo so that the tag turns it back
    stored = {
        1: upright,
        2: upright[:, ::-1],
        3: upright[::-1, ::-1],
        4: upright[::-1],
        5: upright.transpose(1, 0, 2),
        6: np.rot90(upright, 1),
        7: upright[::-1, ::-1].transpose(1, 0, 2),
        8: np.rot90(upright, -1),
    }

    def save(orientation):
        exif = Image.Exif()
        exif[0x0112] = orientation
        path = tmp_path / f"{orientation}.png"
        Image.fromarray(np.ascontiguousarray(stored[orientation])).save(path, exif=exif)
        return path

    return upright, save


@pytest.mark.parametrize("orientation", range(1, 9))
def test_photos_are_read_upright(photo, orientation):
    upright, save = photo
    path = save(orientation)
    data = path.read_bytes()
    for source in (path, str(path), data, io.BytesIO(data), Image.open(path)):
        assert np.array_equal(np.asarray(ImageLoader.load(source)), upright)
    # Reading a loaded photo again does not turn it a second time
    assert np.array_equal(np.asarray(ImageLoader.load(ImageLoader.load(path))), upright)


def test_urls_are_read_upright(photo, monkeypatch):
    upright, save = photo
    response = type("Response", (), {"content": save(6).read_bytes(), "raise_for_status": lambda self: None})()
    monkeypatch.setattr("requests.get", lambda *args, **kwargs: response)
    assert np.array_equal(np.asarray(ImageLoader.load("https://example.com/photo.png")), upright)


def test_datasets_read_the_stored_pixels(photo):
    _, save = photo
    assert ImageLoader.load_stored(save(6)).size == (20, 40)


def test_augmented_validation_reads_the_stored_pixels(photo, tmp_path, monkeypatch):
    _, save = photo
    for folder in ("images", "labels"):
        (tmp_path / folder).mkdir()
    save(6).rename(tmp_path / "images" / "photo.png")
    (tmp_path / "labels" / "photo.txt").write_text("0 0.5 0.5 0.2 0.2")
    data = tmp_path / "data.yaml"
    data.write_text(f"path: {tmp_path.as_posix()}\ntrain: images\nval: images\nnames: [thing]\n")
    model, sizes = LibreYOLO26(size="n", device="cpu", nb_classes=1), []
    predict = model._predict_augment
    monkeypatch.setattr(model, "_predict_augment", lambda im, **kw: sizes.append(im.size) or predict(im, **kw))
    model.val(data=str(data), augment=True, imgsz=64, batch=1, workers=0, plots=False)
    assert sizes == [(20, 40)]


def test_training_warns_about_turned_photos(photo, tmp_path, caplog):
    _, save = photo
    label = tmp_path / "label.txt"
    label.write_text("0 0.5 0.5 0.2 0.2")
    with caplog.at_level("WARNING", logger="libreyolo"):
        YOLODataset(img_files=[save(1)], label_files=[label], img_size=(32, 32))
        assert "EXIF" not in caplog.text
        dataset = YOLODataset(img_files=[save(1), save(6)], label_files=[label, label], img_size=(32, 32))
    assert "1 images" in caplog.text and "6.png" in caplog.text and "libreyolo doctor" in caplog.text
    assert dataset.annotations[1][1] == (40, 20)  # still the stored height and width


def test_results_draw_on_the_photo_they_describe(photo):
    upright, save = photo
    path = save(6)
    boxes = Boxes(np.zeros((0, 4)), np.zeros(0), np.zeros(0))
    assert np.array_equal(Results(boxes, orig_shape=(20, 40), path=str(path))._path_rgb(), upright)
    assert Results(boxes, orig_shape=(40, 20), path=str(path))._path_rgb().shape == (40, 20, 3)


@pytest.mark.parametrize("images", [1, 3, 4, 6, 8])
def test_a_file_for_four_images_takes_any_number(images):
    seen = []

    def run(blob):
        seen.append(len(blob))
        return [blob * 2, blob.sum(axis=1)]

    backend = type("Backend", (), {"_fixed_batch": 4})()
    blob = np.arange(images * 3, dtype=np.float32).reshape(images, 3)
    double, total = BaseBackend._in_fixed_batches(backend, run, blob)
    assert set(seen) == {4}
    assert np.array_equal(double, blob * 2)
    assert np.array_equal(total, blob.sum(axis=1))
