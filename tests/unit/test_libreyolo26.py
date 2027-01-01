"""LibreYOLO26 on random weights and synthetic data. No downloads."""

from __future__ import annotations

import copy
import math
import weakref

import cv2
import numpy as np
import pytest
import torch
import yaml

from libreyolo import LibreYOLO, LibreYOLO26
from libreyolo.data.obb import xywhr_iou
from libreyolo.models.libreyolo26 import loss, obb_loss, optim, pose_loss
from libreyolo.models.libreyolo26.nn import SCALES, LibreYOLO26Model, fuse
from libreyolo.models.libreyolo26.optim import MuAdamW, orthogonalize, parameter_groups
from libreyolo.models.libreyolo26.config import LibreYOLO26Config
from libreyolo.models.libreyolo26.trainer import LibreYOLO26Trainer
from libreyolo.models.libreyolo26.transforms import ColorTransform, Mosaic, OBBTransform
from libreyolo.models.libreyolo26.validation_loss import DetectionValidationLoss
from libreyolo.postprocess.libreyolo26 import QUALITY_WEIGHT, _rotated_nms, postprocess
from libreyolo.postprocess.obb_ops import rotated_nms_keep_indices, xywhr_to_corners
from libreyolo.preprocess.libreyolo26 import letterbox_shape, preprocess_numpy, rectangle
from libreyolo.utils.serialization import wrap_libreyolo_checkpoint

pytestmark = [pytest.mark.unit, pytest.mark.libreyolo26]

SUFFIX = {"detect": "", "segment": "-seg", "pose": "-pose", "obb": "-obb", "classify": "-cls"}
CLASSES = {"detect": 80, "segment": 80, "pose": 1, "obb": 15, "classify": 1000}
# Parameters of the released models, in millions, after merging the layers
PARAMETERS = {
    "detect": (3.38, 9.18, 12.37, 31.39, 55.18),
    "segment": (3.61, 9.74, 13.41, 33.13, 57.46),
    "pose": (4.39, 11.72, 16.69, 36.28, 59.99),
    "obb": (3.50, 9.49, 12.74, 32.13, 55.99),
    "classify": (2.87, 3.21, 7.55, 15.58, 35.33),
}


@pytest.fixture(autouse=True)
def _seed():
    torch.manual_seed(0)
    np.random.seed(0)


def _checkpoint(tmp_path, task, size="n", nc=None):
    """A checkpoint with random weights that finds something in every image."""
    model = LibreYOLO26(size=size, task=task, device="cpu", nb_classes=nc or CLASSES[task])
    if task != "classify":
        for pred in model.model.head.cls_preds:
            torch.nn.init.constant_(pred.bias, -1.0)
    names = {i: f"c{i}" for i in range(model.nb_classes)}
    path = tmp_path / f"LibreYOLO26{size}{SUFFIX[task]}.pt"
    torch.save(
        wrap_libreyolo_checkpoint(
            model.model.state_dict(), model_family="libreyolo26", size=size, task=task,
            nc=model.nb_classes, names=names, imgsz=model.input_size,
        ),
        path,
    )
    return path


@pytest.fixture
def image(tmp_path):
    path = tmp_path / "image.png"
    cv2.imwrite(str(path), np.random.randint(0, 255, (240, 400, 3), np.uint8))
    return path


# Recognizing files


@pytest.mark.parametrize("task", SUFFIX)
@pytest.mark.parametrize("size", SCALES)
def test_names_and_download_links(size, task):
    name = f"LibreYOLO26{size}{SUFFIX[task]}"
    assert LibreYOLO26.detect_size_from_filename(f"{name}.pt") == size
    assert (LibreYOLO26.detect_task_from_filename(f"{name}.pt") or "detect") == task
    assert LibreYOLO26.get_download_url(f"{name}.pt").endswith(f"LibreYOLO/{name}/resolve/main/{name}.pt")


def test_objects365_weights_have_their_own_link():
    assert LibreYOLO26.get_download_url("LibreYOLO26m-obj365.pt").endswith("LibreYOLO26m-obj365.pt")


@pytest.mark.parametrize("task", SUFFIX)
@pytest.mark.parametrize("position,size", enumerate(SCALES))
def test_architecture(position, size, task):
    with torch.device("meta"):
        model = LibreYOLO26._init_model(
            type("Wrapper", (), dict(task=task, size=size, nb_classes=CLASSES[task], num_keypoints=17))
        )
    state = model.state_dict()
    assert LibreYOLO26.can_load(state)
    assert LibreYOLO26.detect_size(state) == size
    assert LibreYOLO26.detect_checkpoint_task(state) == task
    assert LibreYOLO26.detect_nb_classes(state) == CLASSES[task]
    helpers = ("sem_aux", "kpt_hm_aux", "kpt_proxy", "sigma_fc")
    kept = [(name, m) for name, m in model.named_modules() if not any(h in name for h in helpers)]
    count = sum(p.numel() for _, m in kept for p in m.parameters(recurse=False))
    # Merging turns the two numbers per channel of a normalization into one bias
    norms = torch.nn.modules.batchnorm._BatchNorm
    count -= sum(m.num_features for _, m in kept if isinstance(m, norms))
    assert count / 1e6 == pytest.approx(PARAMETERS[task][position], abs=0.02)


def test_other_families_do_not_claim_it():
    from libreyolo.models.base import BaseModel

    with torch.device("meta"):
        state = LibreYOLO26Model("n").state_dict()
    assert [c.FAMILY for c in BaseModel._registry if c.can_load(state)] == ["libreyolo26"]


# Prediction and export


@pytest.mark.parametrize("task", SUFFIX)
def test_predict(tmp_path, image, task):
    result = LibreYOLO(str(_checkpoint(tmp_path, task)), device="cpu")(str(image), conf=0.01, max_det=20)
    result = result[0] if isinstance(result, list) else result
    if task == "classify":
        assert result.probs.data.sum() == pytest.approx(1, abs=1e-4)
        return
    assert 0 < len(result.boxes) <= 20
    assert (result.boxes.conf.diff() <= 0).all()
    assert result.boxes.xyxy.max() <= 400 and result.boxes.xyxy.min() >= 0
    if task == "segment":
        assert result.masks.data.shape == (len(result.boxes), 240, 400)
    if task == "pose":
        assert result.keypoints.data.shape == (len(result.boxes), 17, 3)
    if task == "obb":
        assert result.obb.data.shape == (len(result.boxes), 7)


@pytest.mark.parametrize("task", ["detect", "segment", "pose", "obb", "classify"])
def test_predict_without_model_path(tmp_path, image, task):
    model = LibreYOLO26(size="n", task=task, device="cpu")
    model.predict(str(image), imgsz=160)
    model.load_pretrained(_checkpoint(tmp_path, task))
    model.predict(str(image), imgsz=160)


@pytest.mark.parametrize("task", SUFFIX)
def test_merged_model_gives_the_same(task):
    import copy

    model = LibreYOLO26(size="n", task=task, device="cpu").model.eval()
    x = torch.rand(1, 3, 64, 64)
    with torch.no_grad():
        before, after = model(x), fuse(copy.deepcopy(model))(x)
    before, after = ((o,) if torch.is_tensor(o) else o for o in (before, after))
    for a, b in zip(before, after):
        torch.testing.assert_close(a, b, atol=1e-3, rtol=1e-3)


@pytest.mark.parametrize("task", SUFFIX)
def test_onnx_matches_pytorch(tmp_path, image, task):
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    model = LibreYOLO(str(_checkpoint(tmp_path, task)), device="cpu")
    size = 224 if task == "classify" else 320
    weights = {name: value.clone() for name, value in model.model.state_dict().items()}
    path = model.export(format="onnx", imgsz=size, output_path=str(tmp_path / "model.onnx"), simplify=False)
    assert all(torch.equal(value, weights[name]) for name, value in model.model.state_dict().items())
    results = [m(str(image), imgsz=size, conf=0.01, max_det=20) for m in (model, LibreYOLO(path, device="cpu"))]
    a, b = (r[0] if isinstance(r, list) else r for r in results)
    if task == "classify":
        torch.testing.assert_close(a.probs.data, torch.as_tensor(b.probs.data), atol=1e-4, rtol=1e-3)
        return
    assert len(a.boxes) == len(b.boxes) > 0
    torch.testing.assert_close(a.boxes.conf, b.boxes.conf, atol=1e-3, rtol=0)


@pytest.mark.parametrize("task", SUFFIX)
def test_onnx_takes_several_images(tmp_path, task):
    ort = pytest.importorskip("onnxruntime")
    model = LibreYOLO26(size="n", task=task, device="cpu")
    path = model.export(format="onnx", imgsz=64, dynamic=True, output_path=str(tmp_path / "model.onnx"))
    session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    x = np.random.rand(2, 3, 64, 64).astype(np.float32)
    together = session.run(None, {"images": x})
    alone = [session.run(None, {"images": x[i : i + 1]}) for i in range(2)]
    for k, output in enumerate(together):
        np.testing.assert_allclose(output, np.concatenate([a[k] for a in alone]), rtol=1e-3, atol=1e-3)


def test_nms_comes_before_the_border_also_after_export():
    from types import SimpleNamespace

    from libreyolo.backends.base import BaseBackend

    # Cut at the border of the image, the two boxes are the same
    boxes, scores = torch.tensor([[[-100.0, 0, 20, 20], [0, 0, 20, 20]]]), torch.tensor([[[0.9], [0.8]]])
    native = postprocess([boxes, scores], input_size=64, original_size=(64, 64))
    exported = BaseBackend._parse_libreyolo26(
        SimpleNamespace(task="detect"), [boxes.numpy(), scores.numpy()], 64, 64, 64, 0.25, 0.45, 300
    )
    assert native["boxes"].tolist() == exported[0].tolist() == [[0, 0, 20, 20]] * 2


def test_nonfinite_boxes_are_dropped_before_nms():
    from libreyolo.backends.base import BaseBackend

    class _DetectBackend(BaseBackend):
        def _run_inference(self, blob):
            raise NotImplementedError

    backend = _DetectBackend(
        model_path="dummy",
        nb_classes=1,
        device="cpu",
        imgsz=64,
        model_family="libreyolo26",
        names={0: "c"},
        task="detect",
    )

    # Two identical boxes collapse to one detection, before and after adding a non-finite one
    pair, scores = (
        torch.tensor([[[10.0, 10, 40, 40], [10.0, 10, 40, 40]]]),
        torch.tensor([[[0.9], [0.85]]]),
    )
    assert (
        len(postprocess([pair, scores], input_size=64, original_size=(64, 64))["boxes"])
        == 1
    )
    dirty = torch.tensor(
        [[[10.0, 10, 40, 40], [10.0, 10, 40, 40], [-float("inf"), 0, float("inf"), 20]]]
    )
    scores = torch.tensor([[[0.9], [0.85], [0.8]]])
    assert (
        len(
            postprocess([dirty, scores], input_size=64, original_size=(64, 64))["boxes"]
        )
        == 1
    )

    exported = BaseBackend._parse_libreyolo26(
        backend, [dirty.numpy(), scores.numpy()], 64, 64, 64, 0.25, 0.45, 300
    )
    assert len(exported[0]) == 1


@pytest.mark.parametrize("task,overlap", [("detect", 0.7), ("obb", 0.45)])
def test_exported_model_validates_like_pytorch(tmp_path, monkeypatch, task, overlap):
    pytest.importorskip("onnxruntime")
    from libreyolo.validation import DetectionValidator, OBBValidator

    used = []

    def stop(self, model, config):
        used.append(config.iou_thres)
        raise StopIteration

    monkeypatch.setattr(DetectionValidator, "__init__", stop)
    monkeypatch.setattr(OBBValidator, "__init__", stop)
    model = LibreYOLO26(size="n", task=task, device="cpu")
    path = model.export(format="onnx", imgsz=64, output_path=str(tmp_path / "model.onnx"))
    for m in (model, LibreYOLO(path, device="cpu")):
        with pytest.raises(StopIteration):
            m.val(data="coco8.yaml")
    assert used == [overlap, overlap]


@pytest.mark.parametrize("shape", [(480, 640), (641, 427), (100, 3000), (640, 640)])
def test_letterbox_round_trip(shape):
    ratio, new_h, new_w, left, top = letterbox_shape(*shape, 640, 640)
    assert max(new_h, new_w) == 640
    chw, _ = preprocess_numpy(np.zeros((*shape, 3), np.uint8), 640)
    assert chw.shape == (3, 640, 640)
    assert (chw[:, top + new_h // 2, left + new_w // 2] == 0).all()
    box = torch.tensor([[10.0, 20.0, 60.0, 90.0]]) * ratio + torch.tensor([left, top, left, top])
    result = postprocess(
        (box[None], torch.tensor([[[0.9]]])), input_size=640, original_size=(shape[1], shape[0])
    )
    torch.testing.assert_close(result["boxes"], torch.tensor([[10.0, 20.0, 60.0, 90.0]]), atol=1e-3, rtol=0)


def test_quality_changes_the_order_but_not_what_nms_keeps():
    boxes = torch.tensor([[[0.0, 0, 10, 10], [50, 50, 60, 60]]])
    scores, quality = torch.tensor([[[0.9], [0.8]]]), torch.tensor([[[0.3], [0.9]]])
    coefficients, protos = torch.ones(1, 2, 4), torch.ones(1, 4, 16, 16)
    result = postprocess(
        (boxes, scores, coefficients, protos, quality), task="segment", size="m", input_size=64, conf_thres=0.1
    )
    weight = QUALITY_WEIGHT["segment"]["m"]
    torch.testing.assert_close(result["scores"][0].item(), 0.8 ** (1 - weight) * 0.9**weight)
    assert result["boxes"][0, 0] == 50


def test_rotated_nms_matches_the_shared_one():
    boxes = torch.cat((torch.rand(150, 2) * 100, torch.rand(150, 2) * 30 + 2, torch.rand(150, 1) * 3), dim=1)
    scores, classes = torch.rand(150), torch.randint(0, 3, (150,))
    shared = rotated_nms_keep_indices(boxes, scores, classes, 0.3, 300)
    assert _rotated_nms(boxes, scores, classes, 0.3).tolist() == shared.tolist()


# Losses


def test_overlap_of_turned_boxes_matches_opencv():
    a, b = (torch.cat((torch.rand(200, 2) * 20, torch.rand(200, 2) * 20 + 1, torch.rand(200, 1) * 3), 1) for _ in "ab")
    as_vector = lambda x: torch.cat((x[:, :4], x[:, 4:].cos(), x[:, 4:].sin()), dim=1)  # noqa: E731
    ours = obb_loss.exact_iou(as_vector(a), as_vector(b))
    theirs = torch.tensor([xywhr_iou(x, y) for x, y in zip(a.numpy(), b.numpy())])
    torch.testing.assert_close(ours, theirs.float(), atol=2e-3, rtol=0)


def _raw_for(boxes, classes, nc=3, size=64):
    """Outputs of a network that is sure about these boxes."""
    raw = {"boxes": [], "scores": []}
    for stride in (8, 16, 32):
        cells = size // stride
        y, x = torch.meshgrid(*[torch.arange(cells) + 0.5] * 2, indexing="ij")
        distances, scores = torch.zeros(1, 4, cells, cells), torch.full((1, nc, cells, cells), -8.0)
        for box, c in zip(boxes / stride, classes):
            inside = (x > box[0]) & (x < box[2]) & (y > box[1]) & (y < box[3])
            sides = torch.stack((x - box[0], y - box[1], box[2] - x, box[3] - y))
            distances[0][:, inside], scores[0, c][inside] = sides[:, inside], 8.0
        raw["boxes"].append(distances.requires_grad_())
        raw["scores"].append(scores.requires_grad_())
    return raw


def test_detection_loss_is_small_for_a_good_answer():
    boxes = torch.tensor([[4.0, 4, 28, 30], [36, 30, 60, 62]])
    rows = torch.full((1, 5, 5), -1.0)
    rows[0, :2, 0], rows[0, :2, 1:] = torch.tensor([0.0, 2]), boxes / 64
    targets = loss.Targets.from_batch(rows, 64, 64)
    criterion = loss.DetectionLoss((8, 16, 32))
    good = criterion(_raw_for(boxes, [0, 2]), targets)
    bad = criterion(_raw_for(boxes + 6, [1, 0]), targets)
    assert good["box"] < 1e-3 and good["l1"] < 1e-3
    assert sum(bad.values()) > 5 * sum(good.values())


def test_validation_loss_is_the_training_loss():
    model = LibreYOLO26Model("n", num_classes=5).eval()
    x = torch.rand(2, 3, 96, 160)
    labels = torch.tensor([[[10.0, 20, 60, 70, 3], [90, 10, 150, 80, 0]], [[5, 5, 9, 9, 1], [0, 0, 0, 0, 0]]])
    with torch.no_grad():
        p2, *feats = model.backbone(x)
        raw, _ = model.head.raw(model.neck(*feats), p2)
        want = loss.DetectionLoss(model.head.strides)(
            raw, loss.Targets(labels[..., 4].long(), labels[..., :4], labels[..., 2] > 0)
        )
        got = DetectionValidationLoss(model.head.strides, 5, 300)(model(x), labels, image_size=(96, 160))
    assert got["loss"] == pytest.approx(float(sum(want.values())), rel=1e-4)
    assert {name: float(got[f"loss/{name}"]) for name in want} == pytest.approx(
        {name: float(value) for name, value in want.items()}, rel=1e-3
    )
    with pytest.raises(ValueError, match="class"):
        DetectionValidationLoss(model.head.strides, 2, 300)(model(x), labels, image_size=(96, 160))


def test_every_object_gets_a_cell_even_a_tiny_one():
    rows = torch.full((1, 3, 5), -1.0)
    rows[0, :, 0] = 0
    rows[0, :, 1:] = torch.tensor([[8.0, 8, 10, 10], [30, 30, 33, 32], [5, 5, 60, 60]]) / 64
    targets = loss.Targets.from_batch(rows, 64, 64)
    centers, strides = loss.cell_centers([(8, 8), (4, 4), (2, 2)], (8, 16, 32))
    match = loss.assign(
        torch.zeros(1, 84, 3), torch.rand(1, 84, 4) * 64, centers * strides, strides, targets
    )
    assert set(match.index[match.positive].tolist()) == {0, 1, 2}


@pytest.mark.parametrize("task", ["detect", "segment", "pose", "obb"])
@pytest.mark.parametrize("empty", [False, True])
def test_every_weight_learns(task, empty):
    """A step with and without objects reaches all layers, as training on several GPUs needs."""
    model = LibreYOLO26Model("n", 3, task, 5).train()
    raw = model(torch.rand(2, 3, 64, 64))
    strides = model.head.strides
    if task == "obb":
        rows = torch.tensor([[1.0, 30, 30, 20, 9, 0.4]]).expand(2, 1, 6).clone()
        rows[..., 0] = -1 if empty else 1
        parts = obb_loss.OBBLoss(strides)(raw, rows)
    elif task == "pose":
        row = torch.tensor([1.0, 30, 30, 40, 40] + [25.0, 30, 2] * 5) * (0 if empty else 1)
        parts = pose_loss.PoseLoss(strides, [0.05] * 5)(
            raw, pose_loss.PoseTargets.from_batch(row.expand(2, 1, -1)), model.head.dcc
        )
    else:
        rows = torch.tensor([[-1.0 if empty else 1, 0.2, 0.2, 0.8, 0.8]]).expand(2, 1, 5)
        targets = loss.Targets.from_batch(rows, 64, 64)
        if task == "detect":
            parts = loss.DetectionLoss(strides)(raw, targets)
        else:
            masks = torch.zeros(2, 1, 32, 32, dtype=torch.uint8)
            masks[:, :, 8:24, 8:24] = 0 if empty else 1
            parts = loss.SegmentationLoss(strides)(raw, targets, masks)
    total = sum(parts.values())
    assert torch.isfinite(total)
    total.backward()
    assert not [name for name, p in model.named_parameters() if p.grad is None]


# Training


def test_orthogonalized_update():
    x = orthogonalize(torch.randn(3, 8, 20))
    values = torch.linalg.svdvals(x)
    assert (values > 0.5).all() and (values < 1.3).all()


@pytest.mark.parametrize("name", ["muadamw", "adamw", "sgd", "adam"])
def test_every_optimizer_keeps_the_learning_rate_factors(name):
    model = LibreYOLO26(size="n", device="cpu").model
    trainer = object.__new__(LibreYOLO26Trainer)
    trainer.model = model
    trainer.config = LibreYOLO26Config(optimizer=name, backbone_lr_mult=0.0, neck_lr_mult=0.5)
    factor = {id(p): g["lr_mult"] for g in trainer._setup_optimizer().param_groups for p in g["params"]}
    expected = {"backbone": 0.0, "neck": 0.5}
    assert all(factor[id(p)] == expected.get(n.split(".")[0], 1.0) for n, p in model.named_parameters())


def test_exported_detection_limits_the_candidates(monkeypatch):
    from types import SimpleNamespace

    import libreyolo.backends.base as base

    rng = np.random.default_rng(0)
    corner = rng.uniform(0, 500, (1, 400, 2))
    boxes = np.concatenate((corner, corner + 60), axis=-1).astype(np.float32)
    scores = rng.random((1, 400, 80), dtype=np.float32)
    seen, nms = [], base._batched_nms_numpy
    monkeypatch.setattr(base, "_batched_nms_numpy", lambda b, s, *rest: seen.append(s) or nms(b, s, *rest))
    backend = SimpleNamespace(task="detect")
    base.BaseBackend._parse_libreyolo26(backend, (boxes, scores), 640, 640, 640, 0.001, 0.7, 300)
    assert len(seen[0]) == 10_000 and seen[0].min() >= np.sort(scores.ravel())[-10_000]


def test_optimizer_learns_and_resumes():
    model = torch.nn.Sequential(torch.nn.Linear(8, 16), torch.nn.ReLU(), torch.nn.Linear(16, 1))
    x = torch.randn(64, 8)
    y = x[:, :1] * 2
    groups = [{"params": [p for p in model.parameters() if p.ndim > 1], "use_muon": True},
              {"params": [p for p in model.parameters() if p.ndim == 1]}]
    optimizer = MuAdamW(groups, lr=1e-2)
    losses = []
    for _ in range(300):
        optimizer.zero_grad()
        error = (model(x) - y).square().mean()
        error.backward()
        optimizer.step()
        losses.append(error.item())
    assert losses[-1] < 0.3 * losses[0]
    other = MuAdamW([{**g, "params": g["params"]} for g in groups], lr=1e-2)
    other.load_state_dict(optimizer.state_dict())
    assert len(other.state) == len(optimizer.state)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_optimizer_updates_groups_together_as_one_by_one(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    torch.manual_seed(0)
    start = [torch.randn(shape, device=device) for shape in [(8, 4, 3, 3), (4, 32), (8, 36), (16, 8, 1, 1)]]
    rates = [1e-2, 1e-2, 1e-3, 1e-3]
    together, alone = ([torch.nn.Parameter(w.clone()) for w in start] for _ in range(2))
    groups = [{"params": together[:2], "lr": 1e-2, "use_muon": True}, {"params": together[2:], "lr": 1e-3, "use_muon": True}]
    optimizers = [MuAdamW(groups)] + [MuAdamW([{"params": [p], "lr": lr, "use_muon": True}]) for p, lr in zip(alone, rates)]
    for step in range(6):
        for a, b in zip(together, alone):
            a.grad = torch.randn_like(a)
            b.grad = a.grad.clone()
        if step >= 3:  # as when a layer is frozen, which needs a new recording
            together[1].grad = alone[1].grad = None
        for optimizer in optimizers:
            optimizer.step()
    for a, b, w in zip(together, alone, start):
        assert not torch.equal(a, w)
        torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-6)


def _plain_muon_step(p, grad, buffer, lr, decay):
    """One weight at a time, as the optimizer of 1.10.0 did it."""
    buffer.lerp_(grad, 0.05)
    update = grad.lerp(buffer, 0.95).flatten(1)
    wide = update.shape[0] <= update.shape[1]
    x = (update if wide else update.T)[None]
    x = x / (x.norm() + 1e-7)
    for _ in range(5):
        square = x @ x.mT
        x = 3.4445 * x + (-4.7750 * square + 2.0315 * square @ square) @ x
    size = lr * 0.2 * math.sqrt(max(update.shape))
    return p * (1 - lr * decay) - size * (x[0] if wide else x[0].T).reshape(p.shape)


@pytest.mark.parametrize("device, fails", [("cpu", False), ("cuda", False), ("cuda", True)])
def test_optimizer_keeps_the_plain_maths(monkeypatch, caplog, device, fails):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    if fails:
        def no_memory():
            raise torch.cuda.OutOfMemoryError("no memory for the graph")

        monkeypatch.setattr(torch.cuda, "CUDAGraph", no_memory)
    torch.manual_seed(0)
    weight = torch.nn.Parameter(torch.randn(8, 4, 3, 3, device=device))
    expected, buffer = weight.detach().clone(), torch.zeros_like(weight)
    optimizer = MuAdamW([{"params": [weight], "lr": 1e-2, "use_muon": True, "weight_decay": 0.05}])
    with caplog.at_level("WARNING", logger="libreyolo"):
        for _ in range(4):
            weight.grad = torch.randn_like(weight)
            expected = _plain_muon_step(expected, weight.grad, buffer, 1e-2, 0.05)
            optimizer.step()
    torch.testing.assert_close(weight.detach(), expected, rtol=1e-4, atol=1e-6)
    assert (optimizer._recorded is not None) == (device == "cuda" and not fails)
    assert caplog.text.count("without a CUDA graph") == int(fails)


@pytest.mark.parametrize("failing_call", [1, 2])  # the normal run before recording, and the recording
def test_optimizer_frees_a_recording_without_memory(monkeypatch, caplog, failing_call):
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    plain, calls, inputs = optim.orthogonalize_all, [], []

    def limited(updates):
        calls.append(1)
        result = plain(updates)
        if len(calls) == failing_call:
            inputs.append(weakref.ref(updates[0]))
            raise torch.cuda.OutOfMemoryError("no memory")
        return result

    monkeypatch.setattr(optim, "orthogonalize_all", limited)
    weight = torch.nn.Parameter(torch.randn(8, 16, device="cuda"))
    optimizer = MuAdamW([{"params": [weight], "use_muon": True}])
    stream = torch.cuda.current_stream()
    for _ in range(2):
        weight.grad = torch.randn_like(weight)
        optimizer.step()
    assert torch.cuda.current_stream() == stream and optimizer._recorded is None
    assert caplog.text.count("without a CUDA graph") == 1
    assert inputs[0]() is None  # although caplog keeps the log record


def test_optimizer_trains_weights_on_two_devices():
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    weights = [torch.nn.Parameter(torch.ones(8, 8, device=device)) for device in ("cuda", "cpu")]
    optimizer = MuAdamW([{"params": [weight], "use_muon": True, "weight_decay": 0.0} for weight in weights], lr=1e-2)
    grad = torch.randn(8, 8)
    for _ in range(3):
        for weight in weights:
            weight.grad = grad.to(weight.device)
        optimizer.step()
    assert not torch.equal(weights[1], torch.ones(8, 8))
    torch.testing.assert_close(weights[0].cpu(), weights[1], rtol=1e-4, atol=1e-6)


def test_training_on_the_cpu_warns(monkeypatch, caplog):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    monkeypatch.setattr(torch.version, "cuda", None)
    monkeypatch.setattr("sys.platform", "win32")
    trainer = object.__new__(LibreYOLO26Trainer)
    trainer.config, trainer.is_distributed = LibreYOLO26Config(), False
    with caplog.at_level("WARNING", logger="libreyolo"):
        assert trainer._setup_device().type == "cpu"
    assert "pytorch.org" in caplog.text


def test_every_weight_is_in_one_group():
    model = LibreYOLO26Model("n", 80, "pose")
    groups = parameter_groups(model, 1e-3, 0.05, {"backbone.": 0.1, "neck.": 0.5}, muon=True)
    ids = [id(p) for g in groups for p in g["params"]]
    assert len(ids) == len(set(ids)) == len(list(model.parameters()))
    assert all(p.ndim > 1 for g in groups if g["use_muon"] or g["weight_decay"] for p in g["params"])


class _Pictures:
    """Four pictures with a rectangle and its outline. Its class is its color, new every time."""

    colors = [(b, g, r) for b in (0, 255) for g in (0, 255) for r in (0, 255)]
    shown = 0

    def __len__(self):
        return 4

    def load_anno(self, index):
        return [index]

    def pull_item(self, index):
        height, width = [(480, 640), (640, 400), (640, 640), (300, 640)][index]
        image = np.full((height, width, 3), 114, np.uint8)
        x1, y1, x2, y2 = 40, 30, width - 90, height - 70
        self.shown = (self.shown + 1) % 8
        image[y1:y2, x1:x2] = self.colors[self.shown]
        outline = np.float32([[x1, y1], [x2, y1], [x2, y2], [x1, y2]])
        return image, np.float32([[x1, y1, x2, y2, self.shown]]), (height, width), index, [[outline]]


@pytest.mark.parametrize("turn", [0.0, 20.0])
def test_mosaic_labels_stay_on_their_object(turn):
    import random

    random.seed(0)
    transform = ColorTransform(hsv_prob=0.0, max_labels=9, flip_prob=0.5, letterbox_pad="center", mask_downsample_ratio=2)
    mosaic = Mosaic(_Pictures(), (640, 640), preproc=transform, degrees=turn, shear=turn / 4)
    checked = 0
    for i in range(40):
        image, rows, _, _, masks = mosaic[i % 4]
        for (color, *box), mask in zip(rows[rows[:, 0] >= 0], masks):
            x1, y1, x2, y2 = (round(v * 640) for v in box)
            around = 2 * (x2 - x1 + y2 - y1)
            bgr = image[::-1] * 255
            found = (np.abs(bgr - np.reshape(_Pictures.colors[int(color)], (3, 1, 1))) < 60).all(axis=0)
            found[:y1] = found[y2:] = found[:, :x1] = found[:, x2:] = False
            # Masks have half of the size, so they may be off by some pixels at the border
            shown = cv2.resize(mask, (640, 640), interpolation=cv2.INTER_NEAREST) > 0
            assert found.any() and (shown ^ found).sum() < 3 * around
            if not turn:
                assert (x2 - x1) * (y2 - y1) - found.sum() < around
            checked += 1
    assert checked > 40


@pytest.mark.parametrize("steps,settles_after", [(2, 50), (10, 150), (1000, 2000)])
def test_weight_average_follows_the_length_of_training(steps, settles_after):
    trainer = object.__new__(LibreYOLO26Trainer)
    trainer.config = LibreYOLO26Config()
    trainer.create_scheduler(steps)
    assert trainer.config.ema_tau == settles_after


def test_turned_labels_stay_on_their_object():
    image = np.zeros((300, 400, 3), np.uint8)
    box = torch.tensor([[220.0, 140, 90, 24, 0.5]])
    cv2.fillPoly(image, xywhr_to_corners(box).numpy().astype(np.int32), (255, 255, 255))
    x, y, w, h, a = box[0].tolist()
    row = np.array([[x - w / 2, y - h / 2, x + w / 2, y + h / 2, 3, a]])
    transform = OBBTransform(4, 0.5, 0.5, 0.0, 180, 0.05, (0.7, 1.2))
    for _ in range(20):
        chw, rows = transform(image, row, (320, 320))
        assert rows[0, 0] == 3 and (rows[1:, 0] == -1).all()
        expected = np.zeros((320, 320), np.uint8)
        cv2.fillPoly(expected, xywhr_to_corners(torch.tensor(rows[:1, 1:])).numpy().round().astype(np.int32), 1)
        found = chw[0] > 0.5
        assert (found & (expected > 0)).sum() / (found | (expected > 0)).sum() > 0.85


def _dataset(root, task):
    """Bright rectangles on a dark background."""
    for split in ("train", "val"):
        for kind in ("images", "labels"):
            (root / kind / split).mkdir(parents=True)
        for i in range(4):
            image = np.full((96, 96, 3), 20, np.uint8)
            image[24:72, 30:66] = 200
            cv2.imwrite(str(root / "images" / split / f"{i}.png"), image)
            x1, y1, x2, y2 = 30 / 96, 24 / 96, 66 / 96, 72 / 96
            corners = f"{x1} {y1} {x2} {y1} {x2} {y2} {x1} {y2}"
            label = {
                "detect": f"0 {(x1 + x2) / 2} {(y1 + y2) / 2} {x2 - x1} {y2 - y1}",
                "segment": f"0 {corners}",
                "obb": f"0 {corners}",
                "pose": f"0 {(x1 + x2) / 2} {(y1 + y2) / 2} {x2 - x1} {y2 - y1} {x1} {y1} 2 {x2} {y2} 2",
            }[task]
            (root / "labels" / split / f"{i}.txt").write_text(label)
    config = {"path": str(root), "train": "images/train", "val": "images/val", "nc": 1, "names": {0: "box"}}
    if task == "pose":
        config.update(kpt_shape=[2, 3], flip_idx=[0, 1])
    (root / "data.yaml").write_text(yaml.safe_dump(config))
    return str(root / "data.yaml")


@pytest.mark.parametrize("task", ["detect", "segment", "pose", "obb"])
def test_train_from_a_detector_then_resume(tmp_path, task):
    data = _dataset(tmp_path / "data", task)
    detector = _checkpoint(tmp_path, "detect")
    options = dict(data=data, batch=2, imgsz=96, workers=0, device="cpu", project=str(tmp_path), name="run")
    model = LibreYOLO26(size="n", task=task, device="cpu")
    results = model.train(pretrained=str(detector), epochs=1, no_aug_epochs=0, **options)
    assert math.isfinite(results["final_loss"])
    assert model.names == {0: "box"}
    last = tmp_path / "run" / "weights" / "last.pt"
    again = LibreYOLO(str(last), device="cpu")
    assert (again.task, again.size, again.nb_classes) == (task, "n", 1)
    if task == "pose":
        assert again.num_keypoints == 2
    results = again.train(data=data, resume=True, epochs=2, device="cpu")
    assert math.isfinite(results["final_loss"])


def test_a_detector_gives_pose_its_last_two_levels():
    detector, pose = LibreYOLO26(size="n", device="cpu"), LibreYOLO26(size="n", task="pose", device="cpu")
    state = LibreYOLO26._without_finest_level(detector.model.state_dict())
    for level in (0, 1):
        name = "head.box_towers.{}.0.conv.weight"
        assert torch.equal(state[name.format(level)], detector.model.state_dict()[name.format(level + 1)])
        assert state[name.format(level)].shape == pose.model.state_dict()[name.format(level)].shape


@pytest.mark.parametrize("source,target", [("detect", "classify"), ("classify", "detect")])
def test_backbone_moves_between_detector_and_classifier(tmp_path, source, target):
    path = _checkpoint(tmp_path, source)
    model = LibreYOLO26(size="n", task=target, device="cpu")
    model.load_pretrained(path)
    trained = torch.load(path, weights_only=False)["model"]
    old, new = [{"detect": "backbone.net.", "classify": "backbone."}[task] for task in (source, target)]
    moved = {k: v for k, v in model.model.state_dict().items() if k.startswith(new)}
    assert len(moved) > 200
    assert all(torch.equal(v, trained[old + k[len(new) :]]) for k, v in moved.items())


def test_another_backbone_is_refused(tmp_path):
    model = LibreYOLO26(size="s", task="classify", device="cpu")
    with pytest.raises(ValueError, match="another backbone"):
        model.load_pretrained(_checkpoint(tmp_path, "detect", size="s"))
    assert model._random_weights


def test_other_schedules_are_ignored_with_a_warning(caplog):
    trainer = object.__new__(LibreYOLO26Trainer)
    for name, warned in (("cos", False), ("yoloxwarmcos", False), ("linear", True)):
        caplog.clear()
        trainer.config = LibreYOLO26Config(scheduler=name)
        with caplog.at_level("WARNING", logger="libreyolo"):
            trainer.create_scheduler(10)
        assert ("ignores scheduler" in caplog.text) == warned


def test_keypoints_are_normalised_with_synchronised_batch_norm():
    plain = LibreYOLO26(size="n", task="pose", device="cpu").model.head.dcc
    synced = torch.nn.SyncBatchNorm.convert_sync_batchnorm(copy.deepcopy(plain))
    assert isinstance(synced.pose_to_kpts_bn, torch.nn.SyncBatchNorm)
    poses = torch.rand(6, plain.pose_to_kpts_fc.in_features)
    boxes, centers = torch.tensor([[10.0, 10, 50, 90]]).expand(6, 4), torch.full((6, 2), 40.0)
    for training in (True, False):
        plain.train(training), synced.train(training)
        assert torch.equal(plain(poses, boxes, centers), synced(poses, boxes, centers))
    assert synced.pose_to_kpts_bn.running_mean.abs().sum() > 0


def test_wrong_size_is_refused(tmp_path):
    with pytest.raises(ValueError, match="another size"):
        LibreYOLO26(size="s", device="cpu").load_pretrained(_checkpoint(tmp_path, "detect"))


def _photos():
    rng = np.random.default_rng(0)
    return [rng.integers(0, 255, (h, w, 3), dtype=np.uint8) for h, w in ((96, 160), (160, 96), (128, 128), (50, 160))]


def _values(result):
    if result.probs is not None:
        return [result.probs.data]
    parts = [result.boxes.xyxy, result.boxes.conf, result.boxes.cls]
    parts += [getattr(result, k).data.float() for k in ("masks", "keypoints") if getattr(result, k) is not None]
    if result.obb is not None:  # a square box turned by 90 degrees is the same box
        parts += [result.obb.data[:, :4], torch.sin(2 * result.obb.data[:, 4]) ** 2]
    return parts


def _assert_same(left, right):
    for a, b in zip(_values(left), _values(right), strict=True):
        assert a.shape == b.shape
        assert torch.allclose(a, b, atol=0.02)


@pytest.mark.parametrize("task", list(SUFFIX))
def test_predict_runs_merged_layers_and_keeps_the_weights(tmp_path, task):
    model = LibreYOLO(str(_checkpoint(tmp_path, task)), device="cpu")
    before = {k: v.clone() for k, v in model.model.state_dict().items()}
    merged = [model(p, imgsz=160, conf=0.2) for p in _photos()]
    assert not any(isinstance(m, torch.nn.BatchNorm2d) for m in model._merged[1].modules())
    after = model.model.state_dict()
    assert list(after) == list(before) and all(torch.equal(after[k], v) for k, v in before.items())
    model._forward_predict = model._forward
    for photo, result in zip(_photos(), merged):
        _assert_same(result, model(photo, imgsz=160, conf=0.2))


def test_merged_layers_follow_the_weights(tmp_path):
    model = LibreYOLO(str(_checkpoint(tmp_path, "detect")), device="cpu")
    photo = _photos()[0]
    assert len(model(photo, imgsz=160, conf=0.2).boxes)
    with torch.no_grad():
        for pred in model.model.head.cls_preds:
            pred.bias.fill_(-20.0)
    assert not len(model(photo, imgsz=160, conf=0.2).boxes)
    seen = []
    model.model.neck.register_forward_hook(lambda *args: seen.append(1))
    model(photo, imgsz=160)
    assert seen == [1]


def test_rectangle_is_the_smallest_input():
    assert rectangle(480, 640, 640) == (480, 640)
    assert rectangle(1080, 1920, 640) == (384, 640)
    assert rectangle(1920, 1080, 640) == (640, 384)
    assert rectangle(500, 500, 640) == (640, 640)
    assert rectangle(10, 4000, 640) == (32, 640)


@pytest.mark.parametrize("task", ["detect", "segment", "pose", "obb"])
def test_predict_shapes(tmp_path, task):
    model = LibreYOLO(str(_checkpoint(tmp_path, task)), device="cpu")
    shapes, forward = [], model._forward_predict
    model._forward_predict = lambda x: shapes.append(tuple(x.shape)) or forward(x)
    photos = _photos()
    wide = [model(photos[0], imgsz=160, conf=0.2), *model([photos[0], photos[3]], imgsz=160, conf=0.2, batch=2)]
    assert shapes == [(1, 3, 96, 160), (2, 3, 96, 160)]
    _assert_same(wide[0], wide[1])

    # Photos of different shapes share one input, and (height, width) is taken as it is
    shapes.clear()
    batch = model(photos, imgsz=160, conf=0.2, batch=4)
    square = [model(p, imgsz=(160, 160), conf=0.2) for p in photos]
    assert set(s[2:] for s in shapes) == {(160, 160)}
    for a, b in zip(batch, square):
        _assert_same(a, b)


@pytest.mark.parametrize("limit", [5, 1000])
def test_rotated_nms_measures_less_and_keeps_the_same(limit, monkeypatch):
    rng = np.random.default_rng(3)
    middle, size = rng.uniform(100, 160, (600, 2)), rng.uniform(5, 60, (600, 2))
    boxes = torch.tensor(np.concatenate((middle, size, rng.uniform(-2, 2, (600, 1))), axis=1), dtype=torch.float32)
    scores, classes = torch.tensor(rng.permutation(600) / 600), torch.tensor(rng.integers(0, 2, 600))
    measured, overlap = [], cv2.rotatedRectangleIntersection
    monkeypatch.setattr(cv2, "rotatedRectangleIntersection", lambda a, b: measured.append(1) or overlap(a, b))
    keep = _rotated_nms(boxes, scores, classes, 0.45, limit)
    fast = len(measured)
    expected = rotated_nms_keep_indices(boxes, scores, classes, 0.45, limit)
    assert keep.tolist() == expected.tolist()
    assert fast < (len(measured) - fast) / 2


@pytest.mark.parametrize("imgsz", [96, (64, 96)])
def test_a_model_keeps_its_training_size(tmp_path, imgsz):
    data = _dataset(tmp_path / "data", "detect")
    options = dict(data=data, epochs=1, batch=2, workers=0, no_aug_epochs=0, device="cpu", project=str(tmp_path))
    model = LibreYOLO(str(_checkpoint(tmp_path, "detect")), device="cpu")
    assert model.input_size == 640  # a checkpoint of ours
    model.train(imgsz=imgsz, name="run", **options)
    assert model.input_size == imgsz
    weights = tmp_path / "run" / "weights"
    for name in ("best.pt", "last.pt"):
        again = LibreYOLO(str(weights / name), device="cpu")
        assert again.input_size == imgsz
    shapes, forward = [], again._forward_predict
    again._forward_predict = lambda x: shapes.append(tuple(x.shape[2:])) or forward(x)
    again(np.zeros((96, 96, 3), np.uint8))
    assert shapes == [(96, 96) if imgsz == 96 else imgsz]
    again.val(data=data, batch=1, workers=0)
    # torch.jit.trace is gone in PyTorch 2.16; TorchScript export is not available there.
    if hasattr(torch.jit, "trace"):
        assert LibreYOLO(again.export(format="torchscript", output_path=str(tmp_path / "e.torchscript"))).imgsz == imgsz
    again.train(name="more", **options)
    assert LibreYOLO(str(tmp_path / "more" / "weights" / "last.pt"), device="cpu").input_size == imgsz
    fresh = LibreYOLO(str(_checkpoint(tmp_path, "detect", nc=1)), device="cpu")
    fresh.train(data=data, resume=str(weights / "last.pt"), epochs=2, device="cpu", workers=0)
    assert fresh.input_size == imgsz


def test_checkpoints_without_a_size_open_at_the_default(tmp_path):
    path = _checkpoint(tmp_path, "obb")
    checkpoint = torch.load(path, weights_only=False)
    del checkpoint["imgsz"]
    torch.save(checkpoint, path)
    assert LibreYOLO(str(path), device="cpu").input_size == 1024


def test_training_without_weights_warns(tmp_path, monkeypatch, caplog):
    class Stop(Exception):
        pass

    def stop(*args, **kwargs):
        raise Stop

    monkeypatch.setattr(LibreYOLO26, "_adapt_to_dataset", stop)

    def warns(model, **kwargs):
        caplog.clear()
        with caplog.at_level("WARNING", logger="libreyolo"), pytest.raises(Stop):
            model.train(data="data.yaml", device="cpu", **kwargs)
        return [r.getMessage() for r in caplog.records if "random weights" in r.getMessage()]

    def fresh():
        return LibreYOLO26(size="n", task="obb", device="cpu")

    (message,) = warns(fresh())
    assert "LibreYOLO26n-obb.pt" in message and "LibreYOLO26n-obj365.pt" in message
    detector = str(_checkpoint(tmp_path, "detect"))
    assert not warns(fresh(), pretrained=detector)
    assert not warns(fresh(), pretrained=False)
    assert not warns(LibreYOLO(str(_checkpoint(tmp_path, "obb")), device="cpu"))
    assert not warns(LibreYOLO26(fresh().model.state_dict(), size="n", task="obb", device="cpu"))
    started = fresh()
    started.load_pretrained(detector)
    assert not warns(started)
    # With several GPUs the check runs before the workers start
    caplog.clear()
    with caplog.at_level("WARNING", logger="libreyolo"):
        fresh()._ddp_prepare_train_kwargs({"pretrained": None, "resume": False})
    assert "random weights" in caplog.text


def test_scales_are_complete():
    assert list(SCALES) == ["n", "s", "m", "l", "xl"]
    assert all(set(weights) == set(SCALES) for weights in QUALITY_WEIGHT.values())


@pytest.mark.parametrize("exported", [False, True])
def test_a_photo_without_people_gives_empty_keypoints(tmp_path, exported):
    model = LibreYOLO(str(_checkpoint(tmp_path, "pose")), device="cpu")
    points = model.num_keypoints
    if exported:
        pytest.importorskip("onnxruntime")
        path = model.export(format="onnx", imgsz=64, output_path=str(tmp_path / "model.onnx"))
        model = LibreYOLO(path, device="cpu")
    result = model(np.zeros((64, 64, 3), np.uint8), conf=0.99)
    assert len(result) == 0 and result.masks is None
    assert result.keypoints.xy.shape == (0, points, 2) and result.keypoints.conf.shape == (0, points)
    assert result.plot() is not None and result.summary() == []
