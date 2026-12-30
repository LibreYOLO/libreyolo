"""LibreYOLO26: one YOLO family for detection, segmentation, pose, oriented boxes and classification."""

from __future__ import annotations

import contextlib
import copy
import inspect
import logging
import random
from pathlib import Path

import numpy as np
import torch

from ...postprocess.libreyolo26 import VAL_IOU, postprocess
from ...preprocess.libreyolo26 import FILL, letterbox, preprocess_image, preprocess_numpy, rectangle
from ...tasks import normalize_task, task_to_suffix
from ...training.ddp_spawn import ddp_aware
from ...utils.image_loader import ImageLoader
from ...utils.serialization import load_untrusted_torch_file
from ...validation.preprocessors import LibreYOLO26ValPreprocessor
from ..base import BaseModel
from .config import CONFIGS, LibreYOLO26Config
from .nn import SCALES, LibreYOLO26Classifier, LibreYOLO26Model, fuse, weights_version

logger = logging.getLogger(__name__)

SIZE_FROM_NECK = {64: "n", 128: "s", 192: "m", 256: "l", 304: "xl"}
SIZE_FROM_BACKBONE = {128: "n", 192: "s", 256: "m", 384: "l", 512: "xl"}
NECK_KEY = "neck.lat3.conv.weight"
CLASSIFIER_KEY = "backbone.stages_3.blocks.0.layers.0.conv1.conv.weight"


@contextlib.contextmanager
def _prediction_eval_mode(model):
    module_modes = [(module, module.training) for module in model.modules()]
    if not any(was_training for _, was_training in module_modes):
        yield
        return
    try:
        model.eval()
        yield
    finally:
        for module, was_training in module_modes:
            module.training = was_training


def _prediction_stream_in_eval(model, stream):
    while True:
        with _prediction_eval_mode(model):
            try:
                result = next(stream)
            except StopIteration:
                return
        yield result


class LibreYOLO26(BaseModel):
    """LibreYOLO26 in five sizes, ``n``, ``s``, ``m``, ``l`` and ``xl``.

    Examples::

        >>> model = LibreYOLO("LibreYOLO26m.pt")
        >>> model.predict("image.jpg", save=True)
        >>> model.train(data="dataset.yaml", epochs=100)

    A task can also start from the weights of a detector::

        >>> model = LibreYOLO26(size="m", task="obb")
        >>> model.train(data="aerial.yaml", pretrained="LibreYOLO26m-obj365.pt")
    """

    FAMILY = "libreyolo26"
    RECT_PREDICT = True
    RESTORES_SQUARE_INPUT_SIZE = True
    _merged = None
    FILENAME_PREFIX = "LibreYOLO26"
    INPUT_SIZES = dict.fromkeys(SCALES, 640)
    SUPPORTED_TASKS = ("detect", "segment", "pose", "obb", "classify")
    TASK_INPUT_SIZES = {
        "detect": INPUT_SIZES,
        "segment": INPUT_SIZES,
        "pose": INPUT_SIZES,
        "obb": dict.fromkeys(SCALES, 1024),
        "classify": dict.fromkeys(SCALES, 224),
    }
    WEIGHT_VARIANTS = ("obj365",)
    TRAIN_CONFIG = LibreYOLO26Config
    RESUME_RESTORES_TRAIN_ARGS = True
    IMGSZ_STRIDE = 32
    val_preprocessor_class = LibreYOLO26ValPreprocessor

    @classmethod
    def train_config_for_task(cls, task):
        return CONFIGS.get(task, LibreYOLO26Config)

    # Recognizing checkpoints

    @classmethod
    def can_load(cls, weights_dict: dict) -> bool:
        detector = NECK_KEY in weights_dict and "neck.p5_ctx.qkv_proj.conv.weight" in weights_dict
        return detector or (CLASSIFIER_KEY in weights_dict and "head.fc.weight" in weights_dict)

    @classmethod
    def detect_size(cls, weights_dict: dict) -> str | None:
        if NECK_KEY in weights_dict:
            return SIZE_FROM_NECK.get(weights_dict[NECK_KEY].shape[0])
        if CLASSIFIER_KEY in weights_dict:
            return SIZE_FROM_BACKBONE.get(weights_dict[CLASSIFIER_KEY].shape[0])
        return None

    @classmethod
    def detect_nb_classes(cls, weights_dict: dict) -> int | None:
        for key in ("head.cls_preds.0.weight", "head.fc.weight"):
            if key in weights_dict:
                return int(weights_dict[key].shape[0])
        return None

    @classmethod
    def detect_checkpoint_task(cls, weights_dict: dict) -> str | None:
        for key, task in {
            "head.fc.weight": "classify",
            "head.dcc.x_base": "pose",
            "head.proto.p3_lat.conv.weight": "segment",
            "head.angle_preds.0.weight": "obb",
            NECK_KEY: "detect",
        }.items():
            if key in weights_dict:
                return task
        return None

    # Building the network

    def __init__(self, model_path=None, size: str = "m", nb_classes: int | None = None, device="auto", task=None, **kwargs):
        task = normalize_task(task) if task else None
        if task is None and isinstance(model_path, dict):
            task = self.detect_checkpoint_task(model_path)
        self.num_keypoints, self.keypoint_dim = 17, 3
        if isinstance(model_path, dict):
            nb_classes = self.detect_nb_classes(model_path) or nb_classes
            self._read_keypoints(model_path)
            model_path = self._prepare_state_dict(model_path) or None  # empty: random weights
        if nb_classes is None:
            nb_classes = {"classify": 1000, "pose": 1, "obb": 15}.get(task, 80)
        super().__init__(model_path, size=size, nb_classes=nb_classes, device=device, task=task, **kwargs)
        self._random_weights = model_path is None
        self.TRAIN_CONFIG = self.train_config_for_task(self.task)
        if self.task == "pose" and nb_classes == 1:
            self.names = {0: "person"}
        if self.task == "classify":
            self.crop_pct, self.interpolation = 0.875, "bicubic"
        if isinstance(model_path, str):
            self._load_weights(model_path)

    def _init_model(self):
        if self.task == "classify":
            return LibreYOLO26Classifier(self.size, self.nb_classes)
        return LibreYOLO26Model(self.size, self.nb_classes, self.task, self.num_keypoints)

    def _get_available_layers(self) -> dict:
        return {name: module for name, module in self.model.named_children()}

    def _prepare_state_dict(self, state_dict: dict) -> dict:
        """Drops the activation bias of the pretraining, which had faded to zero by its end."""
        return {key: value for key, value in state_dict.items() if ".lab." not in key}

    def _read_keypoints(self, state_dict: dict) -> None:
        weight = state_dict.get("head.kpt_vis_preds.0.weight")
        if weight is not None:
            self.num_keypoints = int(weight.shape[0])

    def _prepare_model_for_state_dict(self, state_dict: dict) -> None:
        current = self.num_keypoints
        self._read_keypoints(state_dict)
        if self.num_keypoints != current:
            self._rebuild_keeping_names(self.nb_classes)

    def _rebuild_keeping_names(self, nb_classes: int) -> None:
        names = self.names
        self._rebuild_for_new_classes(nb_classes)
        self.names = names

    # Prediction

    def __call__(self, source=None, **kwargs):
        """Run the complete prediction in eval mode and restore every module's mode."""
        with _prediction_eval_mode(self.model):
            result = super().__call__(source, **kwargs)
        if inspect.isgenerator(result):
            return _prediction_stream_in_eval(self.model, result)
        return result

    def track(self, source, **kwargs):
        """Run every tracking frame in eval mode and restore every module's mode."""
        return _prediction_stream_in_eval(self.model, super().track(source, **kwargs))

    def _get_preprocess_numpy(self):
        if self.task != "classify":
            return preprocess_numpy
        from functools import partial

        from ..mobilenetv4.utils import preprocess_numpy as classify_numpy

        return partial(classify_numpy, crop_pct=self.crop_pct, interpolation=self.interpolation)

    def _preprocess(self, image, color_format: str = "auto", input_size=None):
        input_size = input_size or self.input_size
        if self.task != "classify":
            return preprocess_image(image, input_size, color_format)
        from ..mobilenetv4.utils import preprocess_image as classify_image

        return classify_image(
            image, input_size, self.crop_pct, color_format=color_format, interpolation=self.interpolation
        )

    def _preprocess_predict(self, image, color_format: str = "auto", input_size=None, **kwargs):
        """Pads to a rectangle instead of a square. A size given as (height, width) is kept."""
        side = input_size or self.input_size
        special = getattr(self, "input_profile", None) or getattr(self, "input_channels", 3) != 3
        if self.task == "classify" or special or not isinstance(side, int):
            return super()._preprocess_predict(image, color_format, input_size, **kwargs)
        image = ImageLoader.load(image, color_format=color_format)
        # A captured graph has one fixed shape
        shape = (side, side) if self._cuda_graph_mode else rectangle(image.height, image.width, side)
        # Bytes are a quarter of the size of floats, so they reach the GPU sooner
        pixels = torch.from_numpy(letterbox(np.asarray(image), shape)).to(self.device)
        return pixels.permute(2, 0, 1)[None].contiguous().float() / 255.0, image.copy(), image.size, 1.0

    def _align_predict_batch(self, tensors: list) -> list:
        """Pads the images of a batch to one shape, as if they had been letterboxed to it."""
        height, width = (max(t.shape[i] for t in tensors) for i in (-2, -1))
        padded = []
        for t in tensors:
            x, y = (width - t.shape[-1]) // 2, (height - t.shape[-2]) // 2
            padded.append(torch.nn.functional.pad(t, (x, x, y, y), value=FILL / 255.0) if x or y else t)
        return padded

    def _forward(self, input_tensor):
        return self.model(input_tensor)

    def _forward_predict(self, input_tensor):
        """Runs a copy with merged layers, so training, validation and export keep the original."""
        model = self.model
        plain = isinstance(model, (LibreYOLO26Model, LibreYOLO26Classifier)) and not getattr(self, "_quant_manifest", None)
        version = None if model.training or not plain else weights_version(model)
        if version is None:
            with _prediction_eval_mode(model):
                return model(input_tensor)
        if self._merged is None or self._merged[0] != version:
            self._merged = version, fuse(copy.deepcopy(model))
        return self._merged[1](input_tensor)

    @torch.no_grad()
    def _postprocess(self, output, conf_thres, iou_thres, original_size, max_det: int = 300, **kwargs) -> dict:
        if self.task == "classify":
            return {"probs": output[0].float().softmax(dim=-1)}
        return postprocess(
            output,
            task=self.task,
            size=self.size,
            conf_thres=conf_thres,
            iou_thres=iou_thres,
            input_size=kwargs.get("input_size") or self.input_size,
            original_size=original_size,
            max_det=max_det,
            decode_keypoints=self._decode_keypoints if self.task == "pose" else None,
        )

    def _decode_keypoints(self, poses, boxes, centers):
        # Half precision cannot hold positions, so this small layer always runs in FP32
        return self.model.head.dcc.float()(poses, boxes, centers)

    def val(self, data=None, batch: int = 16, imgsz=None, conf: float = 0.001, iou: float | None = None, **kwargs) -> dict:
        """Score the model. ``iou`` defaults to the value behind the published scores."""
        iou = VAL_IOU[self.task] if iou is None else iou
        return super().val(data, batch=batch, imgsz=imgsz, conf=conf, iou=iou, **kwargs)

    # Training

    def load_pretrained(self, weights: str | Path) -> int:
        """Start from the weights of another task or number of classes, where they fit."""
        path = Path(self._resolve_weights_path(str(weights)))
        if not path.exists():
            from ...utils.download import download_weights

            download_weights(str(path), self.size)
        loaded = load_untrusted_torch_file(str(path), map_location="cpu", context="pretrained weights")
        family = loaded.get("model_family")
        if family and family != self.FAMILY:
            raise ValueError(f"{path.name} holds a {family} model, not {self.FAMILY}.")
        source = self._prepare_state_dict(self._strip_ddp_prefix(loaded.get("model", loaded)))
        if self.detect_size(source) != self.size:
            raise ValueError(f"{path.name} has another size than this model, which is {self.size!r}.")
        if self.task == "pose" and "head.box_towers.2.0.conv.weight" in source:
            source = self._without_finest_level(source)
        target = self.model.state_dict()
        # A classifier keeps its backbone one level higher than the other tasks
        inner = "backbone." if self.task == "classify" else "backbone.net."
        source = {
            inner + k.removeprefix("backbone.").removeprefix("net.") if k.startswith("backbone.") else k: v
            for k, v in source.items()
        }
        fitting = {k: v for k, v in source.items() if k in target and v.shape == target[k].shape}
        backbone = [k for k in target if k.startswith("backbone.")]
        if sum(k in fitting for k in backbone) < len(backbone) / 2:
            raise ValueError(f"{path.name} has another backbone than this {self.task} model.")
        self.model.load_state_dict(fitting, strict=False)
        self.model.eval()
        self._merged = None
        self._random_weights = False
        logger.info("Took %d of %d tensors from %s", len(fitting), len(target), path.name)
        return len(fitting)

    @staticmethod
    def _without_finest_level(source: dict) -> dict:
        """A pose head works at strides 16 and 32, so it uses the last two levels of a detector."""
        shifted = {k: v for k, v in source.items() if not k.startswith("head.")}
        for branch in ("box_towers", "cls_stems", "cls_preds"):
            for level in (1, 2):
                old, new = f"head.{branch}.{level}.", f"head.{branch}.{level - 1}."
                shifted.update({new + k[len(old) :]: v for k, v in source.items() if k.startswith(old)})
        return shifted

    def _adapt_to_dataset(self, data: str, kwargs: dict) -> str:
        """Give the model the classes and keypoints of the dataset."""
        from ...data import load_data_config

        config = load_data_config(data, autodownload=True, single_cls=bool(kwargs.get("single_cls", False)))
        names = config.get("names")
        nc = config.get("nc") or (len(names) if names else self.nb_classes)
        if self.task == "pose":
            shape = config.get("kpt_shape")
            if not shape:
                raise ValueError("Pose training needs 'kpt_shape: [keypoints, 2 or 3]' in the dataset file.")
            keypoints = int(shape[0])
            self.keypoint_dim = int(shape[1]) if len(shape) > 1 else 3
            kwargs.update(num_keypoints=keypoints, keypoint_dim=self.keypoint_dim)
            if keypoints != self.num_keypoints:
                self.num_keypoints = keypoints
                self._rebuild_keeping_names(self.nb_classes)
        if int(nc) != self.nb_classes:
            self._rebuild_for_new_classes(int(nc))
        if names:
            names = names if isinstance(names, dict) else dict(enumerate(names))
            self.names = self._sanitize_names(names, self.nb_classes)
        return config.get("yaml_file", data)

    def _warn_if_random(self, pretrained, resume) -> None:
        """``pretrained=False`` asks for random weights, so only a missing choice is reported."""
        if pretrained is not None or resume or self._training_from_scratch:
            return
        if self._random_weights and self.model_path is None:
            name = f"{self.FILENAME_PREFIX}{self.size}"
            suffix = task_to_suffix(self.task)
            own = f"{name}-{suffix}.pt" if suffix else f"{name}.pt"
            logger.warning(
                "No weights are loaded, so training starts from random weights. To fine-tune, load "
                'LibreYOLO("%s") or pass pretrained="%s-obj365.pt" to train().',
                own,
                name,
            )

    def _ddp_prepare_train_kwargs(self, train_kw: dict) -> dict:
        # The workers load a temporary file, so only this process knows the weights and their size
        self._warn_if_random(train_kw.get("pretrained"), train_kw.get("resume"))
        return {**train_kw, "imgsz": train_kw.get("imgsz") or self.input_size}

    @ddp_aware()
    def train(
        self,
        data: str,
        *,
        epochs: int | None = None,
        batch: int | None = None,
        imgsz: int | tuple[int, int] | None = None,
        lr0: float | None = None,
        device: str = "",
        seed: int = 0,
        resume: bool | str | Path = False,
        pretrained: str | Path | None = None,
        callbacks=None,
        loggers=None,
        **kwargs,
    ) -> dict:
        """Fine-tune on your own data.

        Args:
            data: Dataset file (YAML), or for classification a folder with ``train`` and
                ``val``, each with one folder per class.
            epochs: Default 100, for classification 50.
            batch: Images per step over all GPUs. Default 16, for classification 64.
            imgsz: Image size. Default the one of the loaded weights, which is 640 for ours,
                for oriented boxes 1024, for classification 224.
            lr0: Learning rate of the head. Default 4e-4, for classification 5e-4.
            device: For example ``"0"``, ``"0,1"`` or ``"cpu"``.
            resume: True continues the loaded checkpoint, a path continues that one.
            pretrained: Weights to start from, also of another task, such as
                ``"LibreYOLO26m-obj365.pt"``. Without it, the loaded weights are used.
                False starts from random weights.
            kwargs: Any field of ``LibreYOLO26Config``.
        """
        from .trainer import TRAINERS

        self._warn_if_random(pretrained, resume)
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if self.task != "classify":
            data = self._adapt_to_dataset(data, kwargs)
        if pretrained and not resume:
            self.load_pretrained(pretrained)

        given = {"epochs": epochs, "batch": batch, "lr0": lr0}
        kwargs.update({name: value for name, value in given.items() if value is not None})
        trainer = TRAINERS[self.task](
            model=self.model,
            wrapper_model=self,
            size=self.size,
            num_classes=self.nb_classes,
            data=data,
            imgsz=imgsz or self.input_size,
            device=device or "auto",
            seed=seed,
            resume=bool(resume),
            callbacks=callbacks,
            loggers=loggers,
            **kwargs,
        )
        if resume:
            trainer.setup()
            trainer.resume(self._resume_checkpoint(resume))
        results = trainer.train()
        best = results.get("best_checkpoint")
        if best and Path(best).exists():
            self.model_path = best
            self._load_weights(best)
        return results
