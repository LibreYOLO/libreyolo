"""Image size of the semantic families that train on crops and validate whole frames."""

from __future__ import annotations

from ...utils.image_size import imgsz_to_hw


class SemanticCanvasMixin:
    """An explicit ``train(imgsz=...)`` is the size for training, validation and inference.

    Without one the source recipe applies: it trains on ``train_crop`` and runs whole
    frames at the larger native ``INPUT_SIZES`` canvas.
    """

    def _recipe_train_crop(self) -> tuple[int, int]:
        raise NotImplementedError

    def _resume_train_args(self, resume, given):
        restored = super()._resume_train_args(resume, given)
        # Only an explicit imgsz should replace the saved validation size.
        if "imgsz" in restored:
            restored["_resume_crop"] = restored.pop("imgsz")
        return restored

    @property
    def semantic_train_imgsz(self) -> tuple[int, int]:
        """Default training crop: the recipe's, or the size the model was fine-tuned at."""
        canvas = self.semantic_val_imgsz
        return self._recipe_train_crop() if canvas == self.INPUT_SIZES[self.size] else canvas

    @property
    def semantic_val_imgsz(self) -> tuple[int, int]:
        """Whole-frame size for validation and inference."""
        return imgsz_to_hw(self.input_size)

    def _restore_checkpoint_input_size(self, loaded: dict) -> None:
        super()._restore_checkpoint_input_size(loaded)
        # Always a pair, so save() also records a square size
        self.input_size = imgsz_to_hw(self.input_size)


class SemanticCanvasTrainerMixin:
    """Keeps the whole-frame size in checkpoints and restores it on resume."""

    def __init__(self, *args, resume_imgsz=None, **kwargs):
        self._resume_imgsz = resume_imgsz
        super().__init__(*args, **kwargs)

    def _checkpoint_extra_metadata(self) -> dict:
        height, width = self.wrapper_model.semantic_val_imgsz
        train_h, train_w = imgsz_to_hw(self.config.imgsz)
        return {
            **super()._checkpoint_extra_metadata(),
            "imgsz": max(height, width),
            "imgsz_h": height,
            "imgsz_w": width,
            "train_imgsz_h": train_h,
            "train_imgsz_w": train_w,
        }

    def upgrade_resume_checkpoint(self, checkpoint):
        self.wrapper_model._restore_checkpoint_input_size(checkpoint)
        if self._resume_imgsz is not None:
            self.wrapper_model.input_size = imgsz_to_hw(self._resume_imgsz)
        return super().upgrade_resume_checkpoint(checkpoint)
