"""Behavior tests for the train command.

These verify observable CLI behavior (dry-run config resolution).
Real training is covered in e2e/test_rf1_training.py.
"""

import json

import pytest
import typer
from typer.testing import CliRunner

from libreyolo.cli.commands.train import train_cmd
from libreyolo.cli.parsing import KeyValueCommand

pytestmark = pytest.mark.unit

runner = CliRunner()


def _make_app() -> typer.Typer:
    app = typer.Typer()
    app.command("train", cls=KeyValueCommand)(train_cmd)
    return app


def test_train_dry_run_uses_rtdetr_defaults():
    """Dry-run shows correct family-specific defaults for RT-DETR."""
    app = _make_app()
    result = runner.invoke(
        app,
        [
            "data=coco8.yaml",
            "model=rtdetr-r18",
            "--dry-run",
            "--json",
        ],
    )

    assert result.exit_code == 0
    data = json.loads(result.stdout)
    assert data["model_family"] == "rtdetr"
    assert data["resolved_config"]["epochs"] == 72
    assert data["resolved_config"]["batch"] == 4
    assert data["resolved_config"]["optimizer"] == "adamw"
    assert data["resolved_config"]["lr0"] == 0.0001
    assert data["resolved_config"]["scheduler"] == "constant"


def test_train_dry_run_uses_rtdetr_defaults_for_weight_filename():
    """Dry-run detects family defaults from supported weight filenames."""
    app = _make_app()
    result = runner.invoke(
        app,
        [
            "data=coco8.yaml",
            "model=LibreRTDETRr18.pt",
            "--dry-run",
            "--json",
        ],
    )

    assert result.exit_code == 0
    data = json.loads(result.stdout)
    assert data["model_family"] == "rtdetr"
    assert data["resolved_config"]["epochs"] == 72
    assert data["resolved_config"]["batch"] == 4
    assert data["resolved_config"]["optimizer"] == "adamw"
    assert data["resolved_config"]["lr0"] == 0.0001
    assert data["resolved_config"]["scheduler"] == "constant"


def test_train_dry_run_uses_rfdetr_defaults():
    """Dry-run shows native RF-DETR defaults instead of generic YOLO defaults."""
    app = _make_app()
    result = runner.invoke(
        app,
        [
            "data=coco8.yaml",
            "model=rfdetr-m",
            "--dry-run",
            "--json",
        ],
    )

    assert result.exit_code == 0
    data = json.loads(result.stdout)
    assert data["model_family"] == "rfdetr"
    cfg = data["resolved_config"]
    assert cfg["epochs"] == 100
    assert cfg["batch"] == 4
    assert cfg["lr0"] == 0.0001
    assert cfg["workers"] == 0
    assert cfg["weight_decay"] == 0.0001
    assert cfg["eval_interval"] == 1
    assert cfg["warmup_epochs"] == 0
    assert cfg["lr_drop"] == 100
    assert cfg["ema_decay"] == 0.993
    assert cfg["amp_dtype"] == "float16"
    assert cfg["max_det"] == 300
    assert "eval_max_det" not in cfg
    from libreyolo.models.rfdetr.config import RFDETRConfig

    assert RFDETRConfig().ema_tau == 100
    assert "optimizer" not in cfg
    assert "scheduler" not in cfg


def test_train_dry_run_rfdetr_user_override_wins():
    app = _make_app()
    result = runner.invoke(
        app,
        [
            "data=coco8.yaml",
            "model=LibreRFDETRm.pt",
            "epochs=3",
            "batch=2",
            "lr0=0.001",
            "lr_drop=7",
            "amp_dtype=bf16",
            "max_det=500",
            "eval_max_det=500",
            "--dry-run",
            "--json",
        ],
    )

    assert result.exit_code == 0
    data = json.loads(result.stdout)
    cfg = data["resolved_config"]
    assert cfg["epochs"] == 3
    assert cfg["batch"] == 2
    assert cfg["lr0"] == 0.001
    assert cfg["lr_drop"] == 7
    assert cfg["amp_dtype"] == "bfloat16"
    assert cfg["max_det"] == 500
    assert cfg["eval_max_det"] == 500


def test_train_dry_run_rejects_invalid_max_det():
    app = _make_app()
    result = runner.invoke(
        app,
        [
            "data=coco8.yaml",
            "model=LibreYOLO9t.pt",
            "max_det=0",
            "--dry-run",
            "--json",
        ],
    )

    assert result.exit_code == 2
    data = json.loads(result.stdout)
    assert data["error"] == "config_type_error"
    assert "max_det must be >= 1" in data["message"]


def test_train_dry_run_rejects_invalid_eval_max_det():
    app = _make_app()
    result = runner.invoke(
        app,
        [
            "data=coco8.yaml",
            "model=LibreYOLO9t.pt",
            "eval_max_det=0",
            "--dry-run",
            "--json",
        ],
    )

    assert result.exit_code == 2
    data = json.loads(result.stdout)
    assert data["error"] == "config_type_error"
    assert "eval_max_det must be >= 1" in data["message"]


def test_train_dry_run_rfdetr_lora_flag_is_visible():
    app = _make_app()
    result = runner.invoke(
        app,
        [
            "data=coco8.yaml",
            "model=LibreRFDETRm.pt",
            "--lora",
            "--dry-run",
            "--json",
        ],
    )

    assert result.exit_code == 0
    data = json.loads(result.stdout)
    assert data["model_family"] == "rfdetr"
    assert data["resolved_config"]["lora"] is True


@pytest.mark.parametrize("model", ["LibreYOLO9t.pt", "LibreRFDETRn.pt"])
def test_train_dry_run_single_cls_is_visible_for_g0_detectors(model):
    app = _make_app()
    result = runner.invoke(
        app,
        [
            "data=coco8.yaml",
            f"model={model}",
            "single_cls=true",
            "--dry-run",
            "--json",
        ],
    )

    assert result.exit_code == 0
    data = json.loads(result.stdout)
    assert data["resolved_config"]["single_cls"] is True


@pytest.mark.parametrize(
    "args",
    [
        # Unsupported family (G2), detect task.
        ["model=LibreYOLOXn.pt", "single_cls=true"],
        # Supported family, unsupported task. Uses a published checkpoint plus
        # an explicit task so the PR gate never needs to fetch weights.
        ["model=LibreRFDETRm.pt", "task=segment", "single_cls=true"],
    ],
)
def test_train_dry_run_rejects_single_cls_outside_g0_g1_detection(args):
    app = _make_app()
    result = runner.invoke(
        app,
        ["data=coco8.yaml", *args, "--dry-run", "--json"],
    )

    assert result.exit_code == 2
    data = json.loads(result.stdout)
    assert data["error"] == "config_unsupported"
    assert "G0/G1 detection" in data["message"]


@pytest.mark.parametrize("model", ["LibreYOLO9t.pt", "LibreRFDETRn.pt"])
def test_train_dry_run_classes_is_visible_for_g0_detectors(model):
    app = _make_app()
    result = runner.invoke(
        app,
        [
            "data=coco8.yaml",
            f"model={model}",
            "classes=0,3,5",
            "--dry-run",
            "--json",
        ],
    )

    assert result.exit_code == 0
    data = json.loads(result.stdout)
    assert data["resolved_config"]["classes"] == "0,3,5"


@pytest.mark.parametrize(
    "args",
    [
        # Unsupported family (G2), detect task.
        ["model=LibreYOLOXn.pt", "classes=0,1"],
        # Supported family, unsupported task. Uses a published checkpoint plus
        # an explicit task so the PR gate never needs to fetch weights.
        ["model=LibreRFDETRm.pt", "task=segment", "classes=0,1"],
    ],
)
def test_train_dry_run_rejects_classes_outside_g0_g1_detection(args):
    app = _make_app()
    result = runner.invoke(
        app,
        ["data=coco8.yaml", *args, "--dry-run", "--json"],
    )

    assert result.exit_code == 2
    data = json.loads(result.stdout)
    assert data["error"] == "config_unsupported"
    assert "G0/G1 detection" in data["message"]


def test_train_dry_run_rfdetr_freeze_flag_is_visible():
    app = _make_app()
    result = runner.invoke(
        app,
        [
            "data=coco8.yaml",
            "model=LibreRFDETRm.pt",
            "--freeze",
            "backbone",
            "--dry-run",
            "--json",
        ],
    )

    assert result.exit_code == 0
    data = json.loads(result.stdout)
    assert data["model_family"] == "rfdetr"
    assert data["resolved_config"]["freeze"] == "backbone"


def test_train_dry_run_rejects_ambiguous_freeze_true():
    app = _make_app()
    result = runner.invoke(
        app,
        [
            "data=coco8.yaml",
            "model=LibreYOLO9t.pt",
            "--freeze",
            "true",
            "--dry-run",
            "--json",
        ],
    )

    assert result.exit_code == 2
    data = json.loads(result.stdout)
    assert data["error"] == "config_type_error"
    assert "freeze=True is ambiguous" in data["message"]


@pytest.mark.parametrize("model_name", ["LibreDFINEs.pt"])
def test_train_dry_run_rejects_class_balanced_on_custom_loaders(model_name):
    app = _make_app()
    result = runner.invoke(
        app,
        [
            "data=coco8.yaml",
            f"model={model_name}",
            "class_balanced=true",
            "--dry-run",
            "--json",
        ],
    )
    assert result.exit_code == 2, result.stdout
    data = json.loads(result.stdout)
    assert data["error"] == "config_unsupported"
    assert "class_balanced" in data["message"]


def test_train_dry_run_accepts_class_balanced_for_rfdetr_detection(monkeypatch):
    monkeypatch.setattr(
        "libreyolo.cli.commands.train._create_explicit_task_train_model",
        lambda **_kwargs: None,
    )
    app = _make_app()
    result = runner.invoke(
        app,
        [
            "data=coco8.yaml",
            "model=rfdetr-n",
            "task=detect",
            "class_balanced=true",
            "--dry-run",
            "--json",
        ],
    )
    assert result.exit_code == 0, result.stdout
    config = json.loads(result.stdout)["resolved_config"]
    assert config["class_balanced"] is True


def test_train_dry_run_optin_helpers_both_grammars():
    """New #768 knobs parse in both CLI grammars and stay off by default."""
    app = _make_app()

    default = runner.invoke(
        app,
        ["data=coco8.yaml", "model=LibreYOLO9t.pt", "--dry-run", "--json"],
    )
    assert default.exit_code == 0, default.stdout
    default_cfg = json.loads(default.stdout)["resolved_config"]
    assert default_cfg["class_balanced"] is False
    assert default_cfg["average_best"] == 0
    assert default_cfg["export_check"] is False
    assert default_cfg["precise_bn"] == 0

    kv = runner.invoke(
        app,
        [
            "data=coco8.yaml",
            "model=LibreYOLO9t.pt",
            "class_balanced=true",
            "average_best=5",
            "export_check=true",
            "precise_bn=128",
            "--dry-run",
            "--json",
        ],
    )
    assert kv.exit_code == 0, kv.stdout
    kv_cfg = json.loads(kv.stdout)["resolved_config"]
    assert kv_cfg["class_balanced"] is True
    assert kv_cfg["average_best"] == 5
    assert kv_cfg["export_check"] is True
    assert kv_cfg["precise_bn"] == 128

    dashed = runner.invoke(
        app,
        [
            "data=coco8.yaml",
            "model=LibreYOLO9t.pt",
            "--class-balanced",
            "--average-best",
            "5",
            "--export-check",
            "--precise-bn",
            "128",
            "--dry-run",
            "--json",
        ],
    )
    assert dashed.exit_code == 0, dashed.stdout
    dashed_cfg = json.loads(dashed.stdout)["resolved_config"]
    assert dashed_cfg["class_balanced"] is True
    assert dashed_cfg["average_best"] == 5
    assert dashed_cfg["export_check"] is True
    assert dashed_cfg["precise_bn"] == 128


def test_train_dry_run_distill_model_is_visible():
    """A distillation teacher resolves into the config without error."""
    app = _make_app()
    result = runner.invoke(
        app,
        [
            "data=coco8.yaml",
            "model=LibreYOLO9t.pt",
            "distill_model=LibreYOLO9m.pt",
            "dis=2.0",
            "--dry-run",
            "--json",
        ],
    )

    assert result.exit_code == 0
    data = json.loads(result.stdout)
    assert data["resolved_config"]["distill_model"] == "LibreYOLO9m.pt"
    assert data["resolved_config"]["dis"] == 2.0


def test_train_dry_run_accepts_lora_for_dfine_and_deim():
    app = _make_app()
    for model_name, family in (
        ("LibreDFINEs.pt", "dfine"),
        ("LibreDEIMs.pt", "deim"),
        ("LibreDEIMv2s.pt", "deimv2"),
        ("LibreRTDETRr18.pt", "rtdetr"),
        ("LibreRTDETRv2r18.pt", "rtdetrv2"),
        ("LibreRTDETRv4s.pt", "rtdetrv4"),
        ("LibreECs.pt", "ec"),
    ):
        result = runner.invoke(
            app,
            [
                "data=coco8.yaml",
                f"model={model_name}",
                "--lora",
                "--dry-run",
                "--json",
            ],
        )

        assert result.exit_code == 0, result.stdout
        data = json.loads(result.stdout)
        assert data["model_family"] == family
        assert data["resolved_config"]["lora"] is True


def test_train_dry_run_rejects_lora_for_unsupported_family():
    app = _make_app()
    result = runner.invoke(
        app,
        [
            "data=coco8.yaml",
            "model=LibreYOLO9t.pt",
            "--lora",
            "--dry-run",
            "--json",
        ],
    )

    assert result.exit_code == 2
    data = json.loads(result.stdout)
    assert data["error"] == "config_unsupported"
    assert "not supported for yolo9" in data["message"]


def test_train_rfdetr_actual_call_uses_reported_defaults(monkeypatch, tmp_path):
    """RF-DETR train should receive the same defaults shown by dry-run."""
    app = _make_app()
    captured = {}

    class _RFDETRLike:
        FAMILY = "rfdetr"
        device = "cpu"

        def train(self, data, **kwargs):
            captured["data"] = data
            captured["kwargs"] = kwargs
            return {"output_dir": str(tmp_path / "rfdetr_exp")}

    monkeypatch.setattr(
        "libreyolo.cli.commands.train.load_model_or_exit",
        lambda out, model, model_path, device: _RFDETRLike(),
    )

    result = runner.invoke(
        app,
        [
            "data=dummy.yaml",
            "model=LibreRFDETRm.pt",
            f"project={tmp_path}",
            "exist_ok=true",
            "save_plots=true",
            "--json",
        ],
    )

    assert result.exit_code == 0
    assert captured["data"] == "dummy.yaml"
    kwargs = captured["kwargs"]
    assert kwargs["epochs"] == 100
    assert kwargs["batch"] == 4
    assert kwargs["lr0"] == 0.0001
    assert kwargs["num_workers"] == 0
    assert kwargs["weight_decay"] == 0.0001
    assert kwargs["eval_interval"] == 1
    assert kwargs["warmup_epochs"] == 0
    assert kwargs["scheduler"] == "step"
    assert kwargs["lr_drop"] == 100
    assert kwargs["use_ema"] is True
    assert kwargs["ema_decay"] == 0.993
    assert kwargs["amp_dtype"] == "float16"
    assert kwargs["max_det"] == 300
    assert kwargs["eval_max_det"] is None
    assert kwargs["save_plots"] is True
    assert kwargs["early_stopping"] is False

    data = json.loads(result.stdout)
    assert data["model_family"] == "rfdetr"
    assert data["epochs_completed"] == 100


@pytest.mark.parametrize(
    "metric_name,expected",
    [
        ("metrics/mIoU", "  mIoU: 0.7000"),
        ("metrics/accuracy_top1", "  accuracy_top1: 0.7000"),
        ("metrics/mAP50-95", "  mAP50: 0.8000  mAP50-95: 0.7000"),
        ("loss/val", "  mAP50: 0.8000  mAP50-95: 0.7000"),
        (None, "  mAP50: 0.8000  mAP50-95: 0.7000"),
    ],
)
def test_train_summary_names_the_selection_metric(
    monkeypatch, tmp_path, metric_name, expected
):
    """Semantic, classify, depth and restore runs report their own metric."""

    class _Model:
        FAMILY = "rfdetr"
        device = "cpu"

        def train(self, data, **kwargs):
            return {
                "best_mAP50": 0.8,
                "best_mAP50_95": 0.7,
                "best_metric_name": metric_name,
                "best_epoch": 3,
                "output_dir": str(tmp_path),
            }

    monkeypatch.setattr(
        "libreyolo.cli.commands.train.load_model_or_exit",
        lambda out, model, model_path, device: _Model(),
    )
    result = runner.invoke(
        _make_app(),
        ["data=dummy.yaml", "model=LibreRFDETRm.pt", f"project={tmp_path}"],
    )
    assert result.exit_code == 0, result.output
    assert f"Best results at epoch 3:\n{expected}\n" in result.output


def test_train_rfdetr_scheduler_override_reaches_trainer(monkeypatch, tmp_path):
    app = _make_app()
    captured = {}

    class _RFDETRLike:
        FAMILY = "rfdetr"
        device = "cpu"

        def train(self, data, **kwargs):
            captured["kwargs"] = kwargs
            return {"output_dir": str(tmp_path / "rfdetr_exp")}

    monkeypatch.setattr(
        "libreyolo.cli.commands.train.load_model_or_exit",
        lambda out, model, model_path, device: _RFDETRLike(),
    )

    result = runner.invoke(
        app,
        [
            "data=dummy.yaml",
            "model=LibreRFDETRm.pt",
            "scheduler=cosine",
            f"project={tmp_path}",
            "exist_ok=true",
            "--json",
        ],
    )

    assert result.exit_code == 0
    assert captured["kwargs"]["scheduler"] == "cosine"
    assert "ignores these parameters" not in result.output


@pytest.mark.parametrize("val_args", [["val=false"], ["--no-val"]])
def test_train_rfdetr_val_false_disables_validation(monkeypatch, tmp_path, val_args):
    """RF-DETR's trainer honours eval_interval=0; the CLI used to drop
    val=false for it while the Python API applied it."""
    captured = {}

    class _RFDETRLike:
        FAMILY = "rfdetr"
        device = "cpu"

        def train(self, data, **kwargs):
            captured["kwargs"] = kwargs
            return {"output_dir": str(tmp_path / "rfdetr_exp")}

    monkeypatch.setattr(
        "libreyolo.cli.commands.train.load_model_or_exit",
        lambda out, model, model_path, device: _RFDETRLike(),
    )

    result = runner.invoke(
        _make_app(),
        ["data=dummy.yaml", "model=LibreRFDETRm.pt", f"project={tmp_path}",
         "exist_ok=true", *val_args, "--json"],
    )

    assert result.exit_code == 0, result.output
    assert captured["kwargs"]["eval_interval"] == 0
    assert "does not support disabling validation" not in result.output


def test_train_rfdetr_lora_flag_reaches_trainer(monkeypatch, tmp_path):
    app = _make_app()
    captured = {}

    class _RFDETRLike:
        FAMILY = "rfdetr"
        device = "cpu"

        def train(self, data, **kwargs):
            captured["kwargs"] = kwargs
            return {"output_dir": str(tmp_path / "rfdetr_exp")}

    monkeypatch.setattr(
        "libreyolo.cli.commands.train.load_model_or_exit",
        lambda out, model, model_path, device: _RFDETRLike(),
    )

    result = runner.invoke(
        app,
        [
            "data=dummy.yaml",
            "model=LibreRFDETRm.pt",
            "--lora",
            f"project={tmp_path}",
            "exist_ok=true",
            "--json",
        ],
    )

    assert result.exit_code == 0
    assert captured["kwargs"]["lora"] is True
    assert "ignores these parameters" not in result.output


def test_train_rfdetr_single_cls_reaches_trainer(monkeypatch, tmp_path):
    app = _make_app()
    captured = {}

    class _RFDETRLike:
        FAMILY = "rfdetr"
        DEFAULT_TASK = "detect"
        device = "cpu"

        @classmethod
        def detect_task_from_filename(cls, filename):
            return None

        def train(self, data, **kwargs):
            captured["kwargs"] = kwargs
            return {"output_dir": str(tmp_path / "rfdetr_exp")}

    monkeypatch.setattr(
        "libreyolo.cli.commands.train.load_model_or_exit",
        lambda out, model, model_path, device: _RFDETRLike(),
    )

    result = runner.invoke(
        app,
        [
            "data=dummy.yaml",
            "model=LibreRFDETRm.pt",
            "single_cls=true",
            f"project={tmp_path}",
            "exist_ok=true",
            "--json",
        ],
    )

    assert result.exit_code == 0
    assert captured["kwargs"]["single_cls"] is True


def test_train_rfdetr_classes_reaches_trainer(monkeypatch, tmp_path):
    app = _make_app()
    captured = {}

    class _RFDETRLike:
        FAMILY = "rfdetr"
        DEFAULT_TASK = "detect"
        device = "cpu"

        @classmethod
        def detect_task_from_filename(cls, filename):
            return None

        def train(self, data, **kwargs):
            captured["kwargs"] = kwargs
            return {"output_dir": str(tmp_path / "rfdetr_exp")}

    monkeypatch.setattr(
        "libreyolo.cli.commands.train.load_model_or_exit",
        lambda out, model, model_path, device: _RFDETRLike(),
    )

    result = runner.invoke(
        app,
        [
            "data=dummy.yaml",
            "model=LibreRFDETRm.pt",
            "classes=0,3,5",
            f"project={tmp_path}",
            "exist_ok=true",
            "--json",
        ],
    )

    assert result.exit_code == 0
    assert captured["kwargs"]["classes"] == "0,3,5"


def test_train_rfdetr_lr_drop_override_reaches_trainer(monkeypatch, tmp_path):
    app = _make_app()
    captured = {}

    class _RFDETRLike:
        FAMILY = "rfdetr"
        device = "cpu"

        def train(self, data, **kwargs):
            captured["kwargs"] = kwargs
            return {"output_dir": str(tmp_path / "rfdetr_exp")}

    monkeypatch.setattr(
        "libreyolo.cli.commands.train.load_model_or_exit",
        lambda out, model, model_path, device: _RFDETRLike(),
    )

    result = runner.invoke(
        app,
        [
            "data=dummy.yaml",
            "model=LibreRFDETRm.pt",
            "lr_drop=12",
            f"project={tmp_path}",
            "exist_ok=true",
            "--json",
        ],
    )

    assert result.exit_code == 0
    assert captured["kwargs"]["lr_drop"] == 12
    assert "ignores these parameters" not in result.output


def test_train_rfdetr_obb_uses_task_architecture_without_generic_load(
    monkeypatch, tmp_path
):
    app = _make_app()
    captured = {}

    class _RFDETROBBLike:
        FAMILY = "rfdetr"
        device = "cpu"

        def __init__(
            self,
            model_path=None,
            size=None,
            task=None,
            device="auto",
            allow_detect_to_obb_transfer=False,
        ):
            captured["init"] = {
                "model_path": model_path,
                "size": size,
                "task": task,
                "device": device,
                "allow_detect_to_obb_transfer": allow_detect_to_obb_transfer,
            }
            self.size = size
            self.task = task
            self.device = device

        @classmethod
        def detect_task_from_filename(cls, filename):
            return "obb" if filename.lower().endswith("-obb.pt") else None

        @classmethod
        def detect_size_from_filename(cls, filename):
            return "n" if "rfdetrn" in filename.lower() else None

        def train(self, data, **kwargs):
            captured["data"] = data
            captured["kwargs"] = kwargs
            return {"output_dir": str(tmp_path / "rfdetr_obb_exp")}

    def fail_load(*_args, **_kwargs):
        raise AssertionError(
            "RF-DETR OBB training should instantiate the task architecture"
        )

    import libreyolo.models.rfdetr.model as rfdetr_model

    monkeypatch.setattr("libreyolo.cli.commands.train.load_model_or_exit", fail_load)
    monkeypatch.setattr(
        "libreyolo.cli.commands.train._model_ref_exists", lambda _: False
    )
    monkeypatch.setattr(rfdetr_model, "LibreRFDETR", _RFDETROBBLike)

    result = runner.invoke(
        app,
        [
            "data=uav-obb.yaml",
            "model=LibreRFDETRn.pt",
            "task=obb",
            "epochs=1",
            "pretrained=true",
            f"project={tmp_path}",
            "exist_ok=true",
            "--json",
        ],
    )

    assert result.exit_code == 0
    assert captured["init"] == {
        "model_path": None,
        "size": "n",
        "task": "obb",
        "device": "auto",
        "allow_detect_to_obb_transfer": True,
    }
    assert captured["data"] == "uav-obb.yaml"
    assert "pretrained" not in captured["kwargs"]
    data = json.loads(result.stdout)
    assert data["model_family"] == "rfdetr"
    assert data["epochs_completed"] == 1


def test_train_rfdetr_pose_uses_explicit_detect_transfer_flag(monkeypatch, tmp_path):
    app = _make_app()
    captured = {}

    class _RFDETRPoseLike:
        FAMILY = "rfdetr"
        device = "cpu"

        def __init__(
            self,
            model_path=None,
            size=None,
            task=None,
            device="auto",
            allow_detect_to_obb_transfer=False,
            allow_detect_to_pose_transfer=False,
        ):
            captured["init"] = {
                "model_path": model_path,
                "size": size,
                "task": task,
                "device": device,
                "allow_detect_to_obb_transfer": allow_detect_to_obb_transfer,
                "allow_detect_to_pose_transfer": allow_detect_to_pose_transfer,
            }
            self.size = size
            self.task = task
            self.device = device

        @classmethod
        def detect_task_from_filename(cls, filename):
            return "pose" if filename.lower().endswith("-pose.pt") else None

        @classmethod
        def detect_size_from_filename(cls, filename):
            return "n" if "rfdetrn" in filename.lower() else None

        def train(self, data, **kwargs):
            captured["data"] = data
            captured["kwargs"] = kwargs
            return {"output_dir": str(tmp_path / "rfdetr_pose_exp")}

    def fail_load(*_args, **_kwargs):
        raise AssertionError(
            "RF-DETR pose training should instantiate the task architecture"
        )

    import libreyolo.models.rfdetr.model as rfdetr_model

    monkeypatch.setattr("libreyolo.cli.commands.train.load_model_or_exit", fail_load)
    monkeypatch.setattr(
        "libreyolo.cli.commands.train._model_ref_exists", lambda _: True
    )
    monkeypatch.setattr(rfdetr_model, "LibreRFDETR", _RFDETRPoseLike)

    result = runner.invoke(
        app,
        [
            "data=coco-pose.yaml",
            "model=LibreRFDETRn.pt",
            "task=pose",
            "epochs=1",
            "pretrained=true",
            f"project={tmp_path}",
            "exist_ok=true",
            "--json",
        ],
    )

    assert result.exit_code == 0
    assert captured["init"] == {
        "model_path": "LibreRFDETRn.pt",
        "size": "n",
        "task": "pose",
        "device": "auto",
        "allow_detect_to_obb_transfer": False,
        "allow_detect_to_pose_transfer": True,
    }
    assert captured["data"] == "coco-pose.yaml"
    assert "pretrained" not in captured["kwargs"]
    data = json.loads(result.stdout)
    assert data["model_family"] == "rfdetr"
    assert data["epochs_completed"] == 1


def test_train_rfdetr_detect_checkpoint_switches_to_obb_architecture(
    monkeypatch, tmp_path
):
    app = _make_app()
    detect_path = tmp_path / "custom-rfdetr.pt"
    detect_path.write_bytes(b"placeholder")
    captured = {}

    class _LoadedRFDETRDetect:
        FAMILY = "rfdetr"
        task = "detect"
        size = "n"
        device = "cpu"

    class _RFDETROBBLike:
        FAMILY = "rfdetr"
        device = "cpu"

        def __init__(
            self,
            model_path=None,
            size=None,
            task=None,
            device="auto",
            allow_detect_to_obb_transfer=False,
        ):
            captured["init"] = {
                "model_path": model_path,
                "size": size,
                "task": task,
                "device": device,
                "allow_detect_to_obb_transfer": allow_detect_to_obb_transfer,
            }
            self.size = size
            self.task = task
            self.device = device

        def train(self, data, **kwargs):
            captured["data"] = data
            captured["kwargs"] = kwargs
            return {"output_dir": str(tmp_path / "rfdetr_obb_custom_transfer")}

    import libreyolo.models.rfdetr.model as rfdetr_model

    monkeypatch.setattr(
        "libreyolo.cli.commands.train.load_model_or_exit",
        lambda out, model, model_path, device: _LoadedRFDETRDetect(),
    )
    monkeypatch.setattr(rfdetr_model, "LibreRFDETR", _RFDETROBBLike)

    result = runner.invoke(
        app,
        [
            "data=uav-obb.yaml",
            f"model={detect_path}",
            "task=obb",
            "epochs=1",
            "pretrained=true",
            f"project={tmp_path}",
            "exist_ok=true",
            "--json",
        ],
    )

    assert result.exit_code == 0
    assert captured["init"] == {
        "model_path": str(detect_path),
        "size": "n",
        "task": "obb",
        "device": "auto",
        "allow_detect_to_obb_transfer": True,
    }
    assert captured["data"] == "uav-obb.yaml"
    assert "pretrained" not in captured["kwargs"]
    data = json.loads(result.stdout)
    assert data["model_family"] == "rfdetr"
    assert data["epochs_completed"] == 1


@pytest.mark.parametrize(
    "option",
    [
        ["class_weights=true"],
        ["--class-weights"],
        ["class_weights=false"],
        ["--no-class-weights"],
    ],
)
@pytest.mark.parametrize("model", ["LibreResNet18-cls.pt", "LibreDINOv2s-cls.pt"])
def test_class_weights_cli_grammars(option, model):
    result = runner.invoke(
        _make_app(),
        [f"model={model}", "data=unused", *option, "--dry-run", "--json", "--quiet"],
    )
    assert result.exit_code == 0, result.output
    cfg = json.loads(result.stdout)["resolved_config"]
    assert cfg["class_weights"] is (
        option[0] in ("class_weights=true", "--class-weights")
    )


def test_class_weights_help_json():
    result = runner.invoke(_make_app(), ["--help-json"])
    assert result.exit_code == 0, result.output
    assert "class_weights" in result.stdout or "class-weights" in result.stdout


@pytest.mark.parametrize(
    "option,value",
    [([], 0.0), (["cls_pw=0.5"], 0.5), (["--cls-pw", "0.5"], 0.5), (["cls_pw=1"], 1.0)],
)
@pytest.mark.parametrize("model", ["LibreResNet18-cls.pt", "LibreDINOv2s-cls.pt"])
def test_cls_pw_cli_grammars_and_default(option, value, model):
    result = runner.invoke(
        _make_app(),
        [f"model={model}", "data=unused", *option, "--dry-run", "--json", "--quiet"],
    )
    assert result.exit_code == 0, result.output
    cfg = json.loads(result.stdout)["resolved_config"]
    assert cfg["cls_pw"] == value
    assert cfg["class_weights"] is False


@pytest.mark.parametrize("value", ["-0.1", "1.1", "nan", "inf", "-inf", "true"])
def test_cls_pw_cli_rejects_invalid_values(value):
    from click import unstyle

    result = runner.invoke(
        _make_app(),
        [
            "model=LibreResNet18-cls.pt",
            "data=unused",
            f"cls_pw={value}",
            "--dry-run",
            "--json",
        ],
        color=True,
    )
    assert result.exit_code != 0
    output = unstyle(result.output)
    assert "cls_pw" in output or "cls-pw" in output
    assert "Traceback" not in result.output


def test_cls_pw_cli_rejects_enabled_legacy_conflict():
    result = runner.invoke(
        _make_app(),
        [
            "model=LibreResNet18-cls.pt",
            "data=unused",
            "cls_pw=0.5",
            "class_weights=true",
            "--dry-run",
            "--json",
        ],
    )
    assert result.exit_code != 0
    assert "not both" in result.output


@pytest.mark.parametrize(
    "family,model",
    [("resnet", "LibreResNet18-cls.pt"), ("dinov2", "LibreDINOv2s-cls.pt")],
)
@pytest.mark.parametrize("option", [["cls_pw=0.5"], ["--cls-pw", "0.5"]])
def test_cls_pw_cli_forwards_numeric_strength(
    monkeypatch, tmp_path, family, model, option
):
    captured = {}

    class Classifier:
        FAMILY = family
        device = "cpu"
        task = "classify"

        def train(self, data, **kwargs):
            captured.update(kwargs)
            return {"output_dir": str(tmp_path)}

    monkeypatch.setattr(
        "libreyolo.cli.commands.train.load_model_or_exit",
        lambda *args, **kwargs: Classifier(),
    )
    result = runner.invoke(
        _make_app(), [f"model={model}", "data=unused", *option, "--json", "--quiet"]
    )
    assert result.exit_code == 0, result.output
    assert captured["cls_pw"] == 0.5
    assert captured["class_weights"] is False


def test_cls_pw_help_json_exposes_numeric_default():
    result = runner.invoke(_make_app(), ["--help-json"])
    assert result.exit_code == 0, result.output
    schema = json.loads(result.stdout)
    assert "cls_pw" in result.stdout

    parameter = next(p for p in schema["parameters"] if p["name"] == "cls_pw")
    assert parameter["default"] == 0.0


# ---------------------------------------------------------------------------
# Classification augmentation pack on the CLI (#870)
# ---------------------------------------------------------------------------


class _ClassifyLike:
    """Minimal classification model capturing the kwargs the CLI forwards."""

    FAMILY = "convnext"
    device = "cpu"

    def __init__(self, captured, tmp_path):
        self._captured = captured
        self._tmp_path = tmp_path

    def train(self, data, **kwargs):
        self._captured["kwargs"] = kwargs
        return {"output_dir": str(self._tmp_path / "classify_exp")}


def _run_classify_train(monkeypatch, tmp_path, extra_args):
    app = _make_app()
    captured = {}
    monkeypatch.setattr(
        "libreyolo.cli.commands.train.load_model_or_exit",
        lambda out, model, model_path, device: _ClassifyLike(captured, tmp_path),
    )
    result = runner.invoke(
        app,
        [
            "data=imagenette",
            "model=LibreConvNeXtt-cls.pt",
            *extra_args,
            f"project={tmp_path}",
            "exist_ok=true",
            "--json",
        ],
    )
    return result, captured


@pytest.mark.parametrize(
    "args",
    [
        ["auto_augment=randaugment"],
        ["--auto-augment", "randaugment"],
    ],
    ids=["key_value", "flag"],
)
def test_auto_augment_reaches_trainer_in_both_grammars(
    monkeypatch, tmp_path, args
):
    result, captured = _run_classify_train(monkeypatch, tmp_path, args)
    assert result.exit_code == 0
    assert captured["kwargs"]["auto_augment"] == "randaugment"


def test_erasing_reaches_trainer(monkeypatch, tmp_path):
    result, captured = _run_classify_train(monkeypatch, tmp_path, ["erasing=0.25"])
    assert result.exit_code == 0
    assert captured["kwargs"]["erasing"] == pytest.approx(0.25)


def test_classification_pack_defaults_are_unchanged(monkeypatch, tmp_path):
    """Not passing the knobs must leave training behavior exactly as before."""
    result, captured = _run_classify_train(monkeypatch, tmp_path, [])
    assert result.exit_code == 0
    assert captured["kwargs"]["auto_augment"] is None
    assert captured["kwargs"]["erasing"] == pytest.approx(0.0)


def test_auto_augment_is_case_insensitive(monkeypatch, tmp_path):
    result, captured = _run_classify_train(
        monkeypatch, tmp_path, ["auto_augment=RandAugment"]
    )
    assert result.exit_code == 0
    assert captured["kwargs"]["auto_augment"] == "randaugment"


def test_invalid_auto_augment_is_a_clean_error(monkeypatch, tmp_path):
    result, captured = _run_classify_train(
        monkeypatch, tmp_path, ["auto_augment=nope"]
    )
    assert result.exit_code != 0
    assert "kwargs" not in captured
    assert "randaugment" in result.output
    assert "Traceback" not in result.output


def test_invalid_erasing_is_a_clean_error(monkeypatch, tmp_path):
    result, captured = _run_classify_train(monkeypatch, tmp_path, ["erasing=1.5"])
    assert result.exit_code != 0
    assert "kwargs" not in captured
    assert "Traceback" not in result.output


def test_auto_augment_appears_in_help_json():
    """--help-json is generated from the declared Typer parameters."""
    app = _make_app()
    result = runner.invoke(app, ["--help-json"])
    assert result.exit_code == 0
    params = json.loads(result.stdout)["parameters"]
    by_name = {p["name"]: p for p in params}
    assert "auto_augment" in by_name
    assert by_name["auto_augment"].get("default") is None
    assert by_name["erasing"]["default"] == pytest.approx(0.0)


@pytest.mark.parametrize(
    "args,expected",
    [
        (["scale=0.9"], (0.9, 1.0)),
        (["--scale", "0.9"], (0.9, 1.0)),
        (["scale=(0.3,0.8)"], (0.3, 0.8)),
    ],
    ids=["key_value", "flag", "explicit_pair"],
)
def test_crop_scale_reaches_trainer(monkeypatch, tmp_path, args, expected):
    result, captured = _run_classify_train(monkeypatch, tmp_path, args)
    assert result.exit_code == 0
    assert tuple(captured["kwargs"]["scale"]) == expected


def test_crop_pct_reaches_trainer(monkeypatch, tmp_path):
    result, captured = _run_classify_train(monkeypatch, tmp_path, ["crop_pct=1.0"])
    assert result.exit_code == 0
    assert captured["kwargs"]["crop_pct"] == pytest.approx(1.0)


def test_crop_defaults_are_unchanged(monkeypatch, tmp_path):
    result, captured = _run_classify_train(monkeypatch, tmp_path, [])
    assert result.exit_code == 0
    assert tuple(captured["kwargs"]["scale"]) == (0.5, 1.0)
    assert captured["kwargs"]["crop_pct"] is None


@pytest.mark.parametrize("bad", ["scale=2.0", "scale=(0.8,0.3)", "crop_pct=0"])
def test_invalid_crop_args_are_clean_errors(monkeypatch, tmp_path, bad):
    result, captured = _run_classify_train(monkeypatch, tmp_path, [bad])
    assert result.exit_code != 0
    assert "kwargs" not in captured
    assert "Traceback" not in result.output


def test_detection_family_warns_that_crop_knobs_are_ignored(caplog):
    """Accepted-and-silently-ignored is the failure mode this guards."""
    import logging

    with caplog.at_level(logging.INFO):
        result = runner.invoke(
            _make_app(),
            ["data=coco8.yaml", "model=LibreYOLO9t.pt", "scale=0.9", "--dry-run"],
        )
    assert result.exit_code == 0
    assert "ignores these parameters" in caplog.text
    assert "scale" in caplog.text


# ---------------------------------------------------------------------------
# Classification augmentation base: ecosystem names, task-aware mixup, cutmix
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "args,expected",
    [
        (["fliplr=0.3"], 0.3),
        (["--fliplr", "0.3"], 0.3),
        (["flip_prob=0.2"], 0.2),
        (["fliplr=0.1", "flip_prob=0.9"], 0.1),
    ],
    ids=["fliplr_kv", "fliplr_flag", "flip_prob", "fliplr_wins"],
)
def test_flip_knobs_reach_classification_training(monkeypatch, tmp_path, args, expected):
    result, captured = _run_classify_train(monkeypatch, tmp_path, args)
    assert result.exit_code == 0, result.output
    assert captured["kwargs"]["flip_prob"] == pytest.approx(expected)


def test_flipud_reaches_classification_training(monkeypatch, tmp_path):
    result, captured = _run_classify_train(monkeypatch, tmp_path, ["flipud=0.25"])
    assert result.exit_code == 0, result.output
    assert captured["kwargs"]["flipud"] == pytest.approx(0.25)


def test_classification_mixup_defaults_off_despite_the_detection_default(
    monkeypatch, tmp_path
):
    """The Typer default for --mixup is the detection 1.0; a classifier must
    not inherit it as its batch-MixUp probability."""
    result, captured = _run_classify_train(monkeypatch, tmp_path, [])
    assert result.exit_code == 0, result.output
    kwargs = captured["kwargs"]
    assert kwargs["mixup"] == pytest.approx(0.0)
    assert kwargs["cutmix"] == pytest.approx(0.0)
    assert "mixup_prob" not in kwargs


def test_classification_mixup_and_cutmix_reach_the_classification_fields(
    monkeypatch, tmp_path, caplog
):
    import logging

    with caplog.at_level(logging.INFO):
        result, captured = _run_classify_train(
            monkeypatch, tmp_path, ["mixup=0.4", "cutmix=0.3"]
        )
    assert result.exit_code == 0, result.output
    assert captured["kwargs"]["mixup"] == pytest.approx(0.4)
    assert captured["kwargs"]["cutmix"] == pytest.approx(0.3)
    assert "mixup_prob" not in captured["kwargs"]
    assert "ignores these parameters" not in caplog.text


def test_detection_mixup_still_maps_to_mixup_prob():
    from libreyolo.cli.config import build_train_kwargs

    params = {"mixup": 0.4, "cutmix": 0.3, "flip_prob": 0.2, "flipud": 0.1}
    det = build_train_kwargs(params)
    assert det["mixup_prob"] == 0.4 and "mixup" not in det
    assert det["cutmix"] == 0.3 and det["flipud"] == 0.1
    cls = build_train_kwargs(params, task="classify")
    assert cls["mixup"] == 0.4 and "mixup_prob" not in cls


def test_detection_family_warns_that_cutmix_is_ignored(caplog):
    import logging

    with caplog.at_level(logging.INFO):
        result = runner.invoke(
            _make_app(),
            ["data=coco8.yaml", "model=LibreYOLO9t.pt", "cutmix=0.3", "--dry-run"],
        )
    assert result.exit_code == 0, result.output
    assert "ignores these parameters" in caplog.text
    assert "cutmix" in caplog.text


def test_detection_family_does_not_warn_for_flipud(caplog):
    """YOLO9 honours flipud, so exposing it on the CLI must not trip the warning."""
    import logging

    with caplog.at_level(logging.INFO):
        result = runner.invoke(
            _make_app(),
            ["data=coco8.yaml", "model=LibreYOLO9t.pt", "flipud=0.2", "--dry-run"],
        )
    assert result.exit_code == 0, result.output
    assert "flipud" not in caplog.text


@pytest.mark.parametrize("arg", ["cutmix=1.5", "flipud=-0.1", "fliplr=2"])
def test_invalid_flip_and_cutmix_values_are_clean_errors(monkeypatch, tmp_path, arg):
    result, captured = _run_classify_train(monkeypatch, tmp_path, [arg])
    assert result.exit_code != 0
    assert "kwargs" not in captured
    assert "Traceback" not in result.output


def test_classification_mix_sum_above_one_is_a_clean_error(monkeypatch, tmp_path):
    result, captured = _run_classify_train(
        monkeypatch, tmp_path, ["mixup=0.8", "cutmix=0.5"]
    )
    assert result.exit_code != 0
    assert "kwargs" not in captured
    assert "mixup + cutmix" in result.output
    assert "Traceback" not in result.output


def test_detection_model_is_not_subject_to_the_classification_mix_sum(caplog):
    """On detection --mixup is mixup_prob (default 1.0); cutmix is merely ignored."""
    result = runner.invoke(
        _make_app(),
        ["data=coco8.yaml", "model=LibreYOLO9t.pt", "cutmix=0.5", "--dry-run"],
    )
    assert result.exit_code == 0, result.output


def test_auto_augment_none_spelling_is_accepted(monkeypatch, tmp_path):
    result, captured = _run_classify_train(monkeypatch, tmp_path, ["auto_augment=none"])
    assert result.exit_code == 0, result.output
    assert captured["kwargs"]["auto_augment"] is None


def test_new_knobs_appear_in_help_json():
    result = runner.invoke(_make_app(), ["--help-json"])
    assert result.exit_code == 0
    by_name = {p["name"]: p for p in json.loads(result.stdout)["parameters"]}
    assert by_name["fliplr"].get("default") is None
    assert by_name["flipud"]["default"] == pytest.approx(0.0)
    assert by_name["cutmix"]["default"] == pytest.approx(0.0)


@pytest.mark.parametrize('syntax', ['key_value', 'flags'])
@pytest.mark.parametrize('resume_kind', ['true', 'false', 'path'])
def test_gtr_resume_reaches_training(monkeypatch, tmp_path, syntax, resume_kind):
    captured = {}

    class GTRLike:
        FAMILY = 'gtr'
        task = 'detect'
        device = 'cpu'

        def train(self, data, **kwargs):
            captured.update(kwargs)
            return {'save_dir': str(tmp_path)}

    if resume_kind == 'path':
        ckpt = tmp_path / 'gtr-last.pt'
        ckpt.write_bytes(b'')
        resume = str(ckpt)
        expected: object = str(ckpt)
    elif resume_kind == 'true':
        resume = 'true'
        expected = 'LibreGTRs.pt'
    else:
        resume = 'false'
        expected = False

    monkeypatch.setattr('libreyolo.cli.commands.train.load_model_or_exit',
                        lambda **kwargs: GTRLike())
    args = ['model=LibreGTRs.pt', 'data=dummy.yaml', '--json']
    args += [f'resume={resume}'] if syntax == 'key_value' else ['--resume', resume]
    result = runner.invoke(_make_app(), args)
    assert result.exit_code == 0, result.output
    assert captured['resume'] == expected
    # Unspecified Typer defaults must not override saved resume settings.
    assert not {'imgsz', 'batch', 'lr0', 'weight_decay', 'ema'} & captured.keys()


@pytest.mark.parametrize('syntax', ['key_value', 'flags'])
def test_yolo9_resume_forwards_only_user_options(monkeypatch, tmp_path, syntax):
    """Typer defaults (pretrained=True, epochs, imgsz, ...) must not reach a
    resume: pretrained=True was rejected with resume, and the rest overrode
    the run's saved arguments."""
    captured = {}
    last = tmp_path / 'run' / 'weights' / 'last.pt'
    last.parent.mkdir(parents=True)
    last.write_bytes(b'')

    class YOLO9Like:
        FAMILY = 'yolo9'
        task = 'detect'
        device = 'cpu'

        def train(self, data, **kwargs):
            captured.update(kwargs, data=data)
            return {'save_dir': str(last.parent.parent), 'epoch_losses': [1.0]}

    monkeypatch.setattr('libreyolo.cli.commands.train.load_model_or_exit',
                        lambda *args, **kwargs: YOLO9Like())
    options = {'model': str(last), 'data': 'coco8.yaml', 'resume': 'true', 'epochs': '2'}
    if syntax == 'key_value':
        args = [f'{key}={value}' for key, value in options.items()]
    else:
        args = [part for key, value in options.items() for part in (f'--{key}', value)]
    result = runner.invoke(_make_app(), args + ['--json'])

    assert result.exit_code == 0, result.output
    assert (captured['resume'], captured['epochs']) == (True, 2)
    assert not {'pretrained', 'imgsz', 'batch', 'lr0', 'optimizer', 'project',
                'name', 'val', 'eval_interval'} & captured.keys()

    # An explicit val=true reaches train(), so it can turn validation back on
    # for a run saved with val=false.
    captured.clear()
    extra = ['val=true'] if syntax == 'key_value' else ['--val']
    result = runner.invoke(_make_app(), args + extra + ['--json'])
    assert result.exit_code == 0, result.output
    assert captured['val'] is True and 'eval_interval' not in captured


@pytest.mark.parametrize('syntax', ['key_value', 'flags'])
def test_dinov2_resume_forwards_only_user_options(monkeypatch, tmp_path, syntax):
    """The CLI sent its defaults (epochs 100, batch 4, lr0, imgsz 640, project,
    name) on a DINOv2 resume, so the loaded run was not continued and its
    saved settings were overridden."""
    captured = {}
    last = tmp_path / 'runs' / 'train' / 'dinov2_exp2' / 'weights' / 'last.pt'
    last.parent.mkdir(parents=True)
    last.write_bytes(b'')

    class DINOv2Like:
        FAMILY = 'dinov2'
        task = 'semantic'
        device = 'cpu'

        def train(self, data, **kwargs):
            captured.update(kwargs, data=data)
            return {'save_dir': str(last.parent.parent)}

    monkeypatch.setattr('libreyolo.cli.commands.train.load_model_or_exit',
                        lambda *args, **kwargs: DINOv2Like())
    options = {'model': str(last), 'data': 'seg.yaml', 'resume': 'true', 'workers': '0'}
    if syntax == 'key_value':
        args = [f'{key}={value}' for key, value in options.items()]
    else:
        args = [part for key, value in options.items() for part in (f'--{key}', value)]
    result = runner.invoke(_make_app(), args + ['--json'])

    assert result.exit_code == 0, result.output
    assert (captured['resume'], captured['workers'], captured['data']) == (True, 0, 'seg.yaml')
    assert not {'epochs', 'imgsz', 'batch', 'lr0', 'project', 'name',
                'exist_ok'} & captured.keys()


@pytest.mark.parametrize(
    "model,args,expected",
    [
        ("LibreYOLO9t.pt", ["compile=true"], "default"),
        ("LibreYOLO9t.pt", ["--compile", "max-autotune-no-cudagraphs"], "max-autotune-no-cudagraphs"),
        ("LibreRFDETRn.pt", ["compile=reduce-overhead"], "reduce-overhead"),
        ("LibreRFDETRn.pt", [], False),
    ],
)
def test_train_dry_run_resolves_compile(model, args, expected):
    result = runner.invoke(
        _make_app(),
        ["data=coco8.yaml", f"model={model}", *args, "--dry-run", "--json"],
    )

    assert result.exit_code == 0, result.stdout
    assert json.loads(result.stdout)["resolved_config"]["compile"] == expected


def test_train_dry_run_rejects_unknown_compile_mode():
    result = runner.invoke(
        _make_app(),
        ["data=coco8.yaml", "model=LibreYOLO9t.pt", "compile=fast", "--dry-run", "--json"],
    )

    assert result.exit_code == 2
    data = json.loads(result.stdout)
    assert data["error"] == "config_type_error"
    assert "compile must be" in data["message"]


@pytest.mark.parametrize(
    "grammar", [["aux_weight=0"], ["--aux-weight", "0"]], ids=["key=value", "--flag"]
)
def test_train_aux_weight_reaches_yolo9_train(monkeypatch, tmp_path, grammar):
    app = _make_app()
    captured = {}

    class _YOLO9Like:
        FAMILY = "yolo9"
        device = "cpu"

        def train(self, data, **kwargs):
            captured["kwargs"] = kwargs
            return {"save_dir": str(tmp_path / "exp")}

    monkeypatch.setattr(
        "libreyolo.cli.commands.train.load_model_or_exit",
        lambda **_kwargs: _YOLO9Like(),
    )
    result = runner.invoke(
        app,
        ["data=dummy.yaml", "model=LibreYOLO9t.pt", f"project={tmp_path}", *grammar, "--json"],
    )
    assert result.exit_code == 0, result.stdout
    assert captured["kwargs"]["aux_weight"] == 0.0


def test_train_aux_weight_rejected_outside_yolo9(monkeypatch, tmp_path):
    app = _make_app()

    class _YOLOXLike:
        FAMILY = "yolox"
        device = "cpu"

        def train(self, data, **kwargs):  # pragma: no cover - must not run
            raise AssertionError("train() must not be reached")

    monkeypatch.setattr(
        "libreyolo.cli.commands.train.load_model_or_exit",
        lambda **_kwargs: _YOLOXLike(),
    )
    result = runner.invoke(
        app,
        ["data=dummy.yaml", "model=LibreYOLOXs.pt", f"project={tmp_path}", "aux_weight=0", "--json"],
    )
    assert result.exit_code != 0
    data = json.loads(result.stdout)
    assert data["error"] == "config_unsupported"
    assert "aux_weight" in data["message"]


@pytest.mark.parametrize(
    "grammar",
    [["clip_max_norm=0"], ["--clip-max-norm", "0"]],
    ids=["key=value", "--flag"],
)
def test_train_clip_max_norm_reaches_yolo9_train(monkeypatch, tmp_path, grammar):
    app = _make_app()
    captured = {}

    class _YOLO9Like:
        FAMILY = "yolo9"
        device = "cpu"

        def train(self, data, **kwargs):
            captured["kwargs"] = kwargs
            return {"save_dir": str(tmp_path / "exp")}

    monkeypatch.setattr(
        "libreyolo.cli.commands.train.load_model_or_exit",
        lambda **_kwargs: _YOLO9Like(),
    )
    result = runner.invoke(
        app,
        ["data=dummy.yaml", "model=LibreYOLO9t.pt", f"project={tmp_path}", *grammar, "--json"],
    )
    assert result.exit_code == 0, result.stdout
    assert captured["kwargs"]["clip_max_norm"] == 0.0


def test_train_without_clip_max_norm_keeps_the_family_default(monkeypatch, tmp_path):
    app = _make_app()
    captured = {}

    class _YOLO9Like:
        FAMILY = "yolo9"
        device = "cpu"

        def train(self, data, **kwargs):
            captured["kwargs"] = kwargs
            return {"save_dir": str(tmp_path / "exp")}

    monkeypatch.setattr(
        "libreyolo.cli.commands.train.load_model_or_exit",
        lambda **_kwargs: _YOLO9Like(),
    )
    result = runner.invoke(
        app, ["data=dummy.yaml", "model=LibreYOLO9t.pt", f"project={tmp_path}", "--json"]
    )
    assert result.exit_code == 0, result.stdout
    assert "clip_max_norm" not in captured["kwargs"]


def test_train_dry_run_reports_clip_max_norm():
    result = runner.invoke(
        _make_app(),
        ["data=coco8.yaml", "model=LibreYOLO9t.pt", "clip_max_norm=5", "--dry-run", "--json"],
    )
    assert result.exit_code == 0, result.stdout
    assert json.loads(result.stdout)["resolved_config"]["clip_max_norm"] == 5.0


def test_train_clip_max_norm_rejects_negative_values():
    result = runner.invoke(
        _make_app(),
        ["data=coco8.yaml", "model=LibreYOLO9t.pt", "clip_max_norm=-1", "--dry-run", "--json"],
    )
    assert result.exit_code != 0
    data = json.loads(result.stdout)
    assert data["error"] == "config_type_error"
    assert "clip_max_norm" in data["message"]


def test_train_clip_max_norm_rejected_for_family_without_clipping(monkeypatch, tmp_path):
    app = _make_app()

    class _YOLOXLike:
        FAMILY = "yolox"
        device = "cpu"

        def train(self, data, **kwargs):  # pragma: no cover - must not run
            raise AssertionError("train() must not be reached")

    monkeypatch.setattr(
        "libreyolo.cli.commands.train.load_model_or_exit",
        lambda **_kwargs: _YOLOXLike(),
    )
    result = runner.invoke(
        app,
        ["data=dummy.yaml", "model=LibreYOLOXs.pt", f"project={tmp_path}", "clip_max_norm=1", "--json"],
    )
    assert result.exit_code != 0
    data = json.loads(result.stdout)
    assert data["error"] == "config_unsupported"
    assert "clip_max_norm" in data["message"]


def test_train_lr_multipliers_reach_libreyolo26_train(monkeypatch, tmp_path):
    app = _make_app()
    captured = {}

    class _LibreYOLO26Like:
        FAMILY = "libreyolo26"
        device = "cpu"

        def train(self, data, **kwargs):
            captured.update(kwargs)
            return {"save_dir": str(tmp_path / "exp")}

    monkeypatch.setattr(
        "libreyolo.cli.commands.train.load_model_or_exit",
        lambda **_kwargs: _LibreYOLO26Like(),
    )
    base = ["data=dummy.yaml", "model=LibreYOLO26n.pt", f"project={tmp_path}", "--json"]
    result = runner.invoke(app, [*base, "backbone_lr_mult=0.05", "--neck-lr-mult", "0.3"])
    assert result.exit_code == 0, result.stdout
    assert (captured["backbone_lr_mult"], captured["neck_lr_mult"]) == (0.05, 0.3)

    captured.clear()
    result = runner.invoke(app, base)
    assert result.exit_code == 0, result.stdout
    assert not {"backbone_lr_mult", "neck_lr_mult"} & set(captured)


@pytest.mark.parametrize(
    "model, option, error",
    [
        ("LibreYOLO26n.pt", "backbone_lr_mult=-1", "config_type_error"),
        ("LibreYOLO9t.pt", "backbone_lr_mult=0.1", "config_unsupported"),
        ("LibreRFDETRn.pt", "neck_lr_mult=0.1", "config_unsupported"),
    ],
)
def test_train_lr_multipliers_are_checked(model, option, error):
    result = runner.invoke(
        _make_app(), ["data=coco8.yaml", f"model={model}", option, "--dry-run", "--json"]
    )
    assert result.exit_code != 0
    data = json.loads(result.stdout)
    assert data["error"] == error
    assert option.split("=")[0] in data["message"]


def test_gtr_semantic_cli_train_accepts_the_pretrained_flag(monkeypatch, tmp_path):
    """The CLI always forwards ``pretrained``; GTR semantic must not reject it."""
    from libreyolo import LibreGTR

    captured = {}

    class _FakeSemTrainer:
        def __init__(self, **kwargs):
            captured.update(kwargs)

        def train(self):
            return {"save_dir": str(tmp_path / "sem")}

    monkeypatch.setattr(
        "libreyolo.models.gtr.sem_trainer.GTRSemTrainer", _FakeSemTrainer
    )
    model = LibreGTR(None, size="s", nb_classes=2, device="cpu", task="semantic")
    monkeypatch.setattr(
        "libreyolo.cli.commands.train.load_model_or_exit", lambda **_kwargs: model
    )
    result = runner.invoke(
        _make_app(),
        ["model=LibreGTRs-sem.pt", "data=dummy.yaml", "epochs=1", "--json"],
    )
    assert result.exit_code == 0, result.output
    assert captured["data"] == "dummy.yaml"
    assert captured["epochs"] == 1
    assert "pretrained" not in captured


@pytest.mark.parametrize(
    "args,expected_imgsz",
    [
        ([], (768, 768)),
        (["imgsz=512x1024"], (512, 1024)),
        (["--imgsz", "512x1024"], (512, 1024)),
    ],
    ids=["default", "key_value", "flag"],
)
def test_ppliteseg_cli_train_keeps_the_size_aware_recipe(
    monkeypatch, tmp_path, args, expected_imgsz
):
    """t75 trains on its 768x768 crop unless imgsz is passed; no Typer defaults leak."""
    from libreyolo.models.ppliteseg.model import LibrePPLiteSeg

    captured = {}

    class _FakeTrainer:
        def __init__(self, **kwargs):
            captured.update(kwargs)

        def train(self):
            return {"save_dir": str(tmp_path / "pp")}

    monkeypatch.setattr(
        "libreyolo.models.ppliteseg.trainer.PPLiteSegTrainer", _FakeTrainer
    )
    model = LibrePPLiteSeg(size="t75", device="cpu")
    monkeypatch.setattr(
        "libreyolo.cli.commands.train.load_model_or_exit", lambda **_kwargs: model
    )
    result = runner.invoke(
        _make_app(),
        ["model=LibrePPLiteSegt75-sem.pt", "data=dummy.yaml", *args, "--json"],
    )
    assert result.exit_code == 0, result.output
    assert captured["imgsz"] == expected_imgsz
    assert (captured["epochs"], captured["batch"], captured["amp"]) == (800, 8, False)
    # The recipe's poly schedule, momentum and augmentation come from
    # PPLiteSegConfig, not from the generic CLI defaults.
    leaked = {"scheduler", "optimizer", "lr0", "momentum", "warmup_epochs", "mosaic_prob"}
    assert not leaked & captured.keys()


@pytest.mark.parametrize(
    "args,expected",
    [
        ([], {"optimizer": "AdamW", "lr0": 5e-5, "amp": False, "epochs": 100}),
        (
            ["lr0=0.001", "amp=true", "optimizer=sgd"],
            {"optimizer": "sgd", "lr0": 0.001, "amp": True, "epochs": 100},
        ),
        (
            ["--lr0", "0.001", "--amp", "--optimizer", "sgd"],
            {"optimizer": "sgd", "lr0": 0.001, "amp": True, "epochs": 100},
        ),
    ],
    ids=["default", "key_value", "flag"],
)
def test_yolonas_obb_cli_train_keeps_the_obb_recipe(monkeypatch, args, expected):
    """Generic CLI defaults (SGD, lr0=0.01, AMP) must not replace the OBB recipe."""
    from libreyolo import LibreYOLONAS

    captured = {}

    def _capture_train_obb(self, data, **kwargs):
        captured.update(kwargs)
        return {"save_dir": "runs/train/yolonas_obb_exp"}

    monkeypatch.setattr(LibreYOLONAS, "_train_obb", _capture_train_obb)
    model = LibreYOLONAS(None, size="s", device="cpu", task="obb")
    monkeypatch.setattr(
        "libreyolo.cli.commands.train.load_model_or_exit", lambda **_kwargs: model
    )
    result = runner.invoke(
        _make_app(),
        ["model=LibreYOLONASs-obb.pt", "data=dummy.yaml", *args, "--json"],
    )
    assert result.exit_code == 0, result.output
    assert {key: captured[key] for key in expected} == expected
    assert captured["name"] == "yolonas_obb_exp"
    # Weight decay, schedule, warmup and augmentation come from YOLONASOBBConfig.
    leaked = {"momentum", "weight_decay", "scheduler", "warmup_epochs", "mosaic_prob"}
    assert not leaked & captured.keys()


@pytest.mark.parametrize(
    "content",
    [b"train: [x\n", b"names: {0: a\n", b"- a\n- b\n", b"\xff\xd8\xff\xe0jpeg"],
    ids=["flow-list", "flow-map", "top-level-list", "binary"],
)
def test_train_unreadable_data_yaml_reports_data_not_found(monkeypatch, tmp_path, content):
    """A malformed dataset YAML reaches the loader's data error, not a traceback."""
    data = tmp_path / "bad.yaml"
    data.write_bytes(content)

    class _YOLO9Like:
        FAMILY = "yolo9"
        device = "cpu"

        def train(self, data, **kwargs):
            raise FileNotFoundError(f"Failed to load dataset config '{data}': bad")

    monkeypatch.setattr(
        "libreyolo.cli.commands.train._create_explicit_task_train_model",
        lambda **_kwargs: None,
    )
    monkeypatch.setattr(
        "libreyolo.cli.commands.train.load_model_or_exit",
        lambda **_kwargs: _YOLO9Like(),
    )
    result = runner.invoke(
        _make_app(),
        [f"data={data}", "model=LibreYOLO9t.pt", f"project={tmp_path}", "epochs=1", "--json"],
    )
    assert result.exit_code == 3, result.output
    payload = json.loads(result.stdout)
    assert payload["error"] == "data_not_found"
    assert payload["suggestion"]


@pytest.mark.parametrize(
    "content",
    [b"train: [x\n", b"- a\n- b\n", b"\xff\xd8\xff\xe0jpeg"],
    ids=["flow-list", "top-level-list", "binary"],
)
def test_histogram_training_prep_leaves_unreadable_yaml_to_the_loader(tmp_path, content):
    """The early histogram check must not preempt the family's dataset error."""
    from types import SimpleNamespace

    from libreyolo.data.event_histogram import prepare_histogram_training

    data = tmp_path / "bad.yaml"
    data.write_bytes(content)
    wrapper = SimpleNamespace(FAMILY="yolo9", task="detect", input_profile=None)
    assert prepare_histogram_training(wrapper, (), {"data": str(data)}) is None


@pytest.mark.parametrize(
    "exc,code,exit_code",
    [
        (ValueError("lr0 must be positive"), "config_type_error", 2),
        (TypeError("train() got an unexpected keyword argument 'foo'"), "config_unknown_key", 2),
        (TypeError("Unsupported GTR semantic training arguments: ['foo']"), "config_unknown_key", 2),
        (TypeError("freeze must be None, an int, or a list"), "config_type_error", 2),
        (NotImplementedError("Rectangular training is not supported"), "config_unsupported", 2),
        (
            NotImplementedError(
                "The operator 'aten::foo' is not currently implemented for the MPS device."
            ),
            "device_not_available",
            1,
        ),
        (OSError("No space left on device"), "io_error", 1),
        (RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB"), "cuda_oom", 1),
    ],
    ids=["value", "kwarg", "unsupported-args", "type", "unsupported", "device", "os", "oom"],
)
def test_train_failures_report_their_error_type(monkeypatch, tmp_path, exc, code, exit_code):
    class _Failing:
        FAMILY = "yolo9"
        device = "cpu"

        def train(self, data, **kwargs):
            raise exc

    monkeypatch.setattr(
        "libreyolo.cli.commands.train.load_model_or_exit",
        lambda *a, **k: _Failing(),
    )
    result = runner.invoke(
        _make_app(),
        ["data=dummy.yaml", "model=LibreYOLO9t.pt", f"project={tmp_path}", "--json"],
    )

    assert result.exit_code == exit_code, result.output
    data = json.loads(result.stdout)
    assert data["error"] == code
    assert str(exc) in data["message"]


@pytest.mark.parametrize('device', ['0,1', '[0,1]'])
def test_multi_gpu_device_builds_the_model_on_one_device(monkeypatch, tmp_path, device):
    """`libreyolo train ... device=0,1` (shown in the docs) failed with
    "Invalid device string: '0,1'" because the model was built with the
    multi-GPU spec; train() is what launches the ranks."""
    captured = {}

    class YOLO9Like:
        FAMILY = 'yolo9'
        task = 'detect'
        device = 'cpu'

        def train(self, data, **kwargs):
            captured.update(kwargs)
            return {'save_dir': str(tmp_path)}

    def load(*args, **kwargs):
        captured['load_device'] = kwargs.get('device')
        return YOLO9Like()

    monkeypatch.setattr('libreyolo.cli.commands.train.load_model_or_exit', load)
    result = runner.invoke(
        _make_app(),
        ['model=LibreYOLO9t.pt', 'data=coco8.yaml', f'device={device}', 'epochs=1', '--json'],
    )

    assert result.exit_code == 0, result.output
    assert captured['load_device'] == 'cuda:0'
    # train() gets a spec its DDP launcher parses to both GPUs.
    assert captured['device'] == '0,1'
    from libreyolo.training.distributed import parse_device_arg

    assert parse_device_arg(captured['device']) == [0, 1]


class _StubRFDETR:
    """Stand-in for LibreRFDETR that records how the CLI built it."""

    FILENAME_PREFIX = "LibreRFDETR"
    WEIGHT_EXT = ".pt"

    def __init__(
        self, model_path=None, size=None, task=None, device=None, **kwargs
    ):
        self.model_path = model_path
        self.size = size
        self.task = task
        self.kwargs = kwargs


def _stub_rfdetr(monkeypatch, captured):
    """Replace LibreRFDETR's constructor, keeping its real filename parsing.

    The stub has to reuse the real ``detect_task_from_filename`` and
    ``detect_size_from_filename``: a published detection filename carries no
    task suffix, so a stub that invents its own parsing hides the case where
    the CLI hands a detection checkpoint to the segment architecture.
    """
    from libreyolo.models.rfdetr import model as rfdetr_model

    real = rfdetr_model.LibreRFDETR

    class _Stub(_StubRFDETR):
        FILENAME_PREFIX = real.FILENAME_PREFIX
        WEIGHT_EXT = real.WEIGHT_EXT
        detect_task_from_filename = real.detect_task_from_filename
        detect_size_from_filename = real.detect_size_from_filename

        def __init__(
            self, model_path=None, size=None, task=None, device=None, **kwargs
        ):
            super().__init__(model_path, size, task, device, **kwargs)
            captured["model_path"] = model_path
            captured["size"] = size
            captured["task"] = task

    monkeypatch.setattr(rfdetr_model, "LibreRFDETR", _Stub)


def test_train_rfdetr_segment_loads_the_segment_checkpoint(monkeypatch, tmp_path):
    """RF-DETR segment training loads the segment checkpoint, not a fresh model."""
    from libreyolo.cli.commands import train as train_mod

    captured = {}
    _stub_rfdetr(monkeypatch, captured)

    weights = tmp_path / "weights"
    weights.mkdir()
    checkpoint = weights / "LibreRFDETRn-seg.pt"
    checkpoint.write_bytes(b"stub")

    train_mod._create_explicit_task_train_model(
        family="rfdetr",
        model_path=str(checkpoint),
        task="segment",
        resume=False,
        device="cpu",
    )

    assert captured["model_path"] == str(checkpoint)
    assert captured["task"] == "segment"
    assert captured["size"] == "n"


def test_train_rfdetr_segment_rejects_a_missing_detect_checkpoint(
    monkeypatch, tmp_path
):
    """RF-DETR has no detect->segment transfer: a missing detection name fails
    before downloading weights that could not be used, instead of being
    swapped for other weights or trained with an untrained mask head."""
    from libreyolo.cli.commands import train as train_mod

    captured = {}
    _stub_rfdetr(monkeypatch, captured)

    def _no_download(*args, **kwargs):
        raise AssertionError("must not download")

    monkeypatch.setattr("libreyolo.utils.download.download_weights", _no_download)

    with pytest.raises(ValueError, match="LibreRFDETRn-seg.pt"):
        train_mod._create_explicit_task_train_model(
            family="rfdetr",
            model_path=str(tmp_path / "LibreRFDETRn.pt"),
            task="segment",
            resume=False,
            device="cpu",
        )

    assert captured == {}


def test_train_rfdetr_segment_lets_metadata_decide_for_an_existing_file(
    monkeypatch, tmp_path
):
    """An existing checkpoint goes to the loader whatever its filename: the
    metadata decides the task, so a renamed segment checkpoint still trains
    and a detection checkpoint is rejected by the loader."""
    from libreyolo.cli.commands import train as train_mod

    captured = {}
    _stub_rfdetr(monkeypatch, captured)

    checkpoint = tmp_path / "LibreRFDETRn.pt"
    checkpoint.write_bytes(b"stub")

    train_mod._create_explicit_task_train_model(
        family="rfdetr",
        model_path=str(checkpoint),
        task="segment",
        resume=False,
        device="cpu",
    )

    assert captured["model_path"] == str(checkpoint)
    assert captured["task"] == "segment"


def test_published_rfdetr_detection_filename_has_no_task_suffix():
    """A published detection filename carries no task suffix.

    The CLI reads the task off the filename, so a detection checkpoint must
    not be taken for a segment one (or the other way round).
    """
    from libreyolo.models.rfdetr.model import LibreRFDETR

    assert LibreRFDETR.detect_task_from_filename("LibreRFDETRn.pt") is None
    assert LibreRFDETR.detect_task_from_filename("LibreRFDETRn-seg.pt") == "segment"
    assert LibreRFDETR.detect_size_from_filename("LibreRFDETRn.pt") == "n"
    # A run checkpoint carries no family prefix, so it has no size either.
    assert LibreRFDETR.detect_size_from_filename("best.pt") is None


# ---------------------------------------------------------------------------
# Local checkpoints and explicit --resume paths must not download Hub weights (#1117)
# ---------------------------------------------------------------------------


def _save_stamped_checkpoint(model_cls, path, *, size, nc, fill_value):
    import torch

    model = model_cls._from_scratch(size=size, nb_classes=nc, device="cpu", seed=0)
    with torch.no_grad():
        next(model.model.parameters()).fill_(fill_value)
    path.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(path))
    return path


def _forbid_downloads(monkeypatch):
    def _fail(*args, **kwargs):
        raise AssertionError(f"download_weights must not be called: {args} {kwargs}")

    monkeypatch.setattr("libreyolo.utils.download.download_weights", _fail)
    monkeypatch.setattr("libreyolo.models.download_weights", _fail)


@pytest.mark.parametrize("syntax", ["flags", "key_value"])
def test_train_resume_path_with_model_alias_skips_default_download(
    monkeypatch, tmp_path, syntax
):
    """`--model yolo9-t --resume <last.pt>` loads <last.pt> directly without
    downloading weights/LibreYOLO9t.pt from Hugging Face."""
    from libreyolo.models.yolo9.model import LibreYOLO9

    monkeypatch.chdir(tmp_path)
    _forbid_downloads(monkeypatch)
    last = _save_stamped_checkpoint(
        LibreYOLO9,
        tmp_path / "run1" / "weights" / "last.pt",
        size="t",
        nc=3,
        fill_value=0.12345,
    )

    captured = {}

    def _fake_train(self, data, **kwargs):
        captured["model_path"] = self.model_path
        captured["nb_classes"] = self.nb_classes
        captured["data"] = data
        captured["kwargs"] = kwargs
        return {"save_dir": str(last.parent.parent)}

    monkeypatch.setattr(LibreYOLO9, "train", _fake_train)

    if syntax == "flags":
        args = [
            "--model",
            "yolo9-t",
            "--task",
            "detect",
            "--resume",
            str(last),
            "--data",
            "dummy.yaml",
            "--device",
            "cpu",
            "--json",
        ]
    else:
        args = [
            "model=yolo9-t",
            "task=detect",
            f"resume={last}",
            "data=dummy.yaml",
            "device=cpu",
            "--json",
        ]

    result = runner.invoke(_make_app(), args)

    assert result.exit_code == 0, result.output
    assert not (tmp_path / "weights").exists()
    assert captured["model_path"] == str(last)
    assert captured["nb_classes"] == 3
    assert captured["kwargs"]["resume"] == str(last)
    assert "pretrained" not in captured["kwargs"]


def test_train_resume_path_without_model_uses_checkpoint_family(
    monkeypatch, tmp_path
):
    """Omitting --model with --resume <last.pt> loads the checkpoint's own
    family instead of defaulting to yolox-s and downloading it."""
    from libreyolo.models.yolo9.model import LibreYOLO9

    monkeypatch.chdir(tmp_path)
    _forbid_downloads(monkeypatch)
    last = _save_stamped_checkpoint(
        LibreYOLO9,
        tmp_path / "run1" / "weights" / "last.pt",
        size="t",
        nc=3,
        fill_value=0.25,
    )

    captured = {}

    def _fake_train(self, data, **kwargs):
        captured["model_path"] = self.model_path
        captured["kwargs"] = kwargs
        return {"save_dir": str(last.parent.parent)}

    monkeypatch.setattr(LibreYOLO9, "train", _fake_train)

    result = runner.invoke(
        _make_app(),
        ["--resume", str(last), "--data", "dummy.yaml", "--device", "cpu", "--json"],
    )

    assert result.exit_code == 0, result.output
    payload = json.loads(result.stdout)
    assert payload["model_family"] == "yolo9"
    assert payload["model"] == str(last)
    assert captured["model_path"] == str(last)
    assert captured["kwargs"]["resume"] == str(last)
    assert "pretrained" not in captured["kwargs"]
    assert not (tmp_path / "weights").exists()


@pytest.mark.parametrize(
    "extra_args",
    [["--model", "yolo9-t"], []],
    ids=["with_model_alias", "without_model"],
)
def test_train_resume_missing_path_fails_without_downloading(
    monkeypatch, tmp_path, extra_args
):
    monkeypatch.chdir(tmp_path)
    _forbid_downloads(monkeypatch)
    missing = tmp_path / "missing" / "last.pt"

    result = runner.invoke(
        _make_app(),
        [*extra_args, "--resume", str(missing), "--data", "dummy.yaml", "--json"],
    )

    assert result.exit_code == 4, result.output
    payload = json.loads(result.stdout)
    assert payload["error"] == "checkpoint_not_found"
    assert not (tmp_path / "weights").exists()


def test_train_resume_path_rejects_mismatched_model_family(monkeypatch, tmp_path):
    from libreyolo.models.yolo9.model import LibreYOLO9

    monkeypatch.chdir(tmp_path)
    _forbid_downloads(monkeypatch)
    last = _save_stamped_checkpoint(
        LibreYOLO9,
        tmp_path / "run1" / "weights" / "last.pt",
        size="t",
        nc=3,
        fill_value=0.25,
    )

    result = runner.invoke(
        _make_app(),
        [
            "--model",
            "yolox-s",
            "--resume",
            str(last),
            "--data",
            "dummy.yaml",
            "--device",
            "cpu",
            "--json",
        ],
    )

    assert result.exit_code == 4, result.output
    payload = json.loads(result.stdout)
    assert payload["error"] == "model_family_mismatch"
    assert "yolo9" in payload["message"]
    assert "yolox" in payload["message"]
    assert not (tmp_path / "weights").exists()


@pytest.mark.parametrize(
    "extra_args",
    [[], ["--task", "detect"], ["--pretrained"]],
    ids=["default", "explicit_task_detect", "explicit_pretrained"],
)
def test_train_local_yolo9_checkpoint_keeps_weights_without_downloading(
    monkeypatch, tmp_path, extra_args
):
    """Fine-tuning a local YOLO9 checkpoint must neither download stock Hub
    weights nor overwrite the loaded weights with cached stock weights."""
    from libreyolo.models.yolo9.model import LibreYOLO9

    monkeypatch.chdir(tmp_path)
    _forbid_downloads(monkeypatch)

    best = _save_stamped_checkpoint(
        LibreYOLO9,
        tmp_path / "custom" / "best.pt",
        size="t",
        nc=3,
        fill_value=0.12345,
    )
    # Also place a stock-named checkpoint in weights/ with a different value to
    # catch silent weight overwrites even when no network download is needed.
    _save_stamped_checkpoint(
        LibreYOLO9,
        tmp_path / "weights" / "LibreYOLO9t.pt",
        size="t",
        nc=80,
        fill_value=0.99999,
    )

    seen = {}

    class _SpyTrainer:
        def __init__(self, model, **kwargs):
            seen["first_param_mean"] = float(
                next(model.parameters()).detach().mean().item()
            )
            seen["num_classes"] = kwargs["num_classes"]

        def train(self):
            return {"save_dir": str(tmp_path / "out")}

    monkeypatch.setattr(
        "libreyolo.data.load_data_config",
        lambda *args, **kwargs: {"nc": 3, "names": ["a", "b", "c"]},
    )
    monkeypatch.setattr(LibreYOLO9, "_trainer_class", lambda self: _SpyTrainer)
    monkeypatch.setattr(LibreYOLO9, "_restore_after_training", lambda self, res: None)

    result = runner.invoke(
        _make_app(),
        [
            "--model",
            str(best),
            "--data",
            "dummy.yaml",
            "--device",
            "cpu",
            "--epochs",
            "1",
            *extra_args,
            "--json",
        ],
    )

    assert result.exit_code == 0, result.output
    assert seen["num_classes"] == 3
    assert seen["first_param_mean"] == pytest.approx(0.12345, abs=1e-5)


def test_train_local_yolo9_p2_checkpoint_keeps_weights_without_downloading(
    monkeypatch, tmp_path
):
    from libreyolo.models.yolo9_p2.model import LibreYOLO9P2

    monkeypatch.chdir(tmp_path)
    _forbid_downloads(monkeypatch)
    best = _save_stamped_checkpoint(
        LibreYOLO9P2,
        tmp_path / "custom" / "best.pt",
        size="t",
        nc=3,
        fill_value=0.23456,
    )

    seen = {}

    class _SpyTrainer:
        def __init__(self, model, **kwargs):
            seen["first_param_mean"] = float(
                next(model.parameters()).detach().mean().item()
            )

        def train(self):
            return {"save_dir": str(tmp_path / "out")}

    monkeypatch.setattr(
        "libreyolo.data.load_data_config",
        lambda *args, **kwargs: {"nc": 3, "names": ["a", "b", "c"]},
    )
    monkeypatch.setattr(LibreYOLO9P2, "_trainer_class", lambda self: _SpyTrainer)
    monkeypatch.setattr(LibreYOLO9P2, "_restore_after_training", lambda self, res: None)

    result = runner.invoke(
        _make_app(),
        [
            "--model",
            str(best),
            "--data",
            "dummy.yaml",
            "--device",
            "cpu",
            "--epochs",
            "1",
            "--json",
        ],
    )

    assert result.exit_code == 0, result.output
    assert seen["first_param_mean"] == pytest.approx(0.23456, abs=1e-5)
    assert not (tmp_path / "weights").exists()


def test_train_local_yolo7_checkpoint_keeps_weights_without_downloading(
    monkeypatch, tmp_path
):
    import libreyolo.models.yolo7.trainer as yolo7_trainer_mod
    from libreyolo.models.yolo7.model import LibreYOLO7

    monkeypatch.chdir(tmp_path)
    _forbid_downloads(monkeypatch)
    best = _save_stamped_checkpoint(
        LibreYOLO7,
        tmp_path / "custom" / "best.pt",
        size="b",
        nc=3,
        fill_value=0.34567,
    )
    _save_stamped_checkpoint(
        LibreYOLO7,
        tmp_path / "weights" / "LibreYOLO7b.pt",
        size="b",
        nc=80,
        fill_value=0.88888,
    )

    seen = {}

    class _SpyTrainer:
        def __init__(self, model, **kwargs):
            seen["first_param_mean"] = float(
                next(model.parameters()).detach().mean().item()
            )

        def train(self):
            return {"save_dir": str(tmp_path / "out")}

    monkeypatch.setattr(
        "libreyolo.data.load_data_config",
        lambda *args, **kwargs: {"nc": 3, "names": ["a", "b", "c"]},
    )
    monkeypatch.setattr(yolo7_trainer_mod, "YOLOv7Trainer", _SpyTrainer)

    result = runner.invoke(
        _make_app(),
        [
            "--model",
            str(best),
            "--data",
            "dummy.yaml",
            "--device",
            "cpu",
            "--epochs",
            "1",
            "--json",
        ],
    )

    assert result.exit_code == 0, result.output
    assert seen["first_param_mean"] == pytest.approx(0.34567, abs=1e-5)


def test_train_local_checkpoint_with_no_pretrained_still_resets_to_scratch(
    monkeypatch, tmp_path
):
    from libreyolo.models.yolo9.model import LibreYOLO9

    monkeypatch.chdir(tmp_path)
    _forbid_downloads(monkeypatch)
    best = _save_stamped_checkpoint(
        LibreYOLO9,
        tmp_path / "custom" / "best.pt",
        size="t",
        nc=3,
        fill_value=0.77777,
    )

    seen = {}

    class _SpyTrainer:
        def __init__(self, model, **kwargs):
            seen["first_param_mean"] = float(
                next(model.parameters()).detach().mean().item()
            )
            seen["from_scratch"] = kwargs["wrapper_model"]._training_from_scratch

        def train(self):
            return {"save_dir": str(tmp_path / "out")}

    monkeypatch.setattr(
        "libreyolo.data.load_data_config",
        lambda *args, **kwargs: {"nc": 3, "names": ["a", "b", "c"]},
    )
    monkeypatch.setattr(LibreYOLO9, "_trainer_class", lambda self: _SpyTrainer)
    monkeypatch.setattr(LibreYOLO9, "_restore_after_training", lambda self, res: None)

    result = runner.invoke(
        _make_app(),
        [
            "--model",
            str(best),
            "--no-pretrained",
            "--data",
            "dummy.yaml",
            "--device",
            "cpu",
            "--epochs",
            "1",
            "--json",
        ],
    )

    assert result.exit_code == 0, result.output
    assert seen["from_scratch"] is True
    assert seen["first_param_mean"] != pytest.approx(0.77777, abs=1e-3)


def test_train_yolo9_explicit_task_detect_loads_through_factory(monkeypatch, tmp_path):
    """`--model yolo9-t --task detect` must load its checkpoint via the factory
    rather than constructing an uninitialized LibreYOLO9(None) and relying on
    pretrained=True to reload default weights."""
    loaded_calls = []

    class _YOLO9Like:
        FAMILY = "yolo9"
        task = "detect"
        device = "cpu"

        def train(self, data, **kwargs):
            loaded_calls.append(("train", kwargs))
            return {"save_dir": str(tmp_path)}

    def _spy_load(**kwargs):
        loaded_calls.append(("load", kwargs))
        return _YOLO9Like()

    monkeypatch.setattr("libreyolo.cli.commands.train.load_model_or_exit", _spy_load)

    result = runner.invoke(
        _make_app(),
        ["model=yolo9-t", "task=detect", "data=dummy.yaml", "epochs=1", "--json"],
    )

    assert result.exit_code == 0, result.output
    assert loaded_calls[0][0] == "load"
    assert loaded_calls[0][1]["model_path"] == "LibreYOLO9t.pt"
    assert loaded_calls[0][1]["task"] == "detect"
    assert "pretrained" not in loaded_calls[1][1]

    # Unsupported YOLO9 tasks must still fail before loading/downloading.
    loaded_calls.clear()
    bad = runner.invoke(
        _make_app(),
        ["model=yolo9-t", "task=segment", "data=dummy.yaml", "epochs=1", "--json"],
    )
    assert bad.exit_code == 2, bad.output
    assert json.loads(bad.stdout)["error"] == "config_unsupported"
    assert loaded_calls == []


def test_train_resume_with_explicit_pretrained_true_still_forwarded(
    monkeypatch, tmp_path
):
    captured = {}
    last = tmp_path / "run" / "weights" / "last.pt"
    last.parent.mkdir(parents=True)
    last.write_bytes(b"")

    class _YOLO9Like:
        FAMILY = "yolo9"
        task = "detect"
        device = "cpu"

        def train(self, data, **kwargs):
            captured.update(kwargs)
            return {"save_dir": str(last.parent.parent)}

    monkeypatch.setattr(
        "libreyolo.cli.commands.train.load_model_or_exit",
        lambda **kwargs: _YOLO9Like(),
    )

    result = runner.invoke(
        _make_app(),
        [
            f"model={last}",
            "resume=true",
            "pretrained=true",
            "data=dummy.yaml",
            "--json",
        ],
    )

    assert result.exit_code == 0, result.output
    assert captured["resume"] is True
    assert captured["pretrained"] is True


@pytest.mark.parametrize(
    "class_args,expected_key,expected_value",
    [
        (["--single-cls"], "single_cls", True),
        (["--classes", "0,1"], "classes", "0,1"),
    ],
    ids=["single_cls", "classes"],
)
def test_train_resume_path_without_model_allows_class_options_for_g0(
    monkeypatch, tmp_path, class_args, expected_key, expected_value
):
    """`--resume <last.pt> --single-cls` / `--classes` must inspect the local
    checkpoint family before the G0/G1 class-option gate runs."""
    from libreyolo.models.yolo9.model import LibreYOLO9

    monkeypatch.chdir(tmp_path)
    _forbid_downloads(monkeypatch)
    last = _save_stamped_checkpoint(
        LibreYOLO9,
        tmp_path / "run1" / "weights" / "last.pt",
        size="t",
        nc=3,
        fill_value=0.25,
    )

    captured = {}

    def _fake_train(self, data, **kwargs):
        captured.update(kwargs)
        return {"save_dir": str(last.parent.parent)}

    monkeypatch.setattr(LibreYOLO9, "train", _fake_train)

    result = runner.invoke(
        _make_app(),
        ["--resume", str(last), *class_args, "--data", "dummy.yaml", "--device", "cpu", "--json"],
    )

    assert result.exit_code == 0, result.output
    assert captured["resume"] == str(last)
    assert captured[expected_key] == expected_value
    assert not (tmp_path / "weights").exists()


def test_train_resume_path_without_model_rejects_single_cls_for_g2(
    monkeypatch, tmp_path
):
    from libreyolo.models.yolox.model import LibreYOLOX

    monkeypatch.chdir(tmp_path)
    _forbid_downloads(monkeypatch)
    last = _save_stamped_checkpoint(
        LibreYOLOX,
        tmp_path / "run1" / "weights" / "last.pt",
        size="n",
        nc=3,
        fill_value=0.25,
    )

    result = runner.invoke(
        _make_app(),
        ["--resume", str(last), "--single-cls", "--data", "dummy.yaml", "--device", "cpu", "--json"],
    )

    assert result.exit_code == 2, result.output
    payload = json.loads(result.stdout)
    assert payload["error"] == "config_unsupported"
    assert "yolox" in payload["message"]
    assert not (tmp_path / "weights").exists()


def test_train_resume_path_rejects_mismatched_local_model_checkpoint(
    monkeypatch, tmp_path
):
    """`--model custom/best.pt --resume other/last.pt` must still catch family
    mismatches when `--model` is a local checkpoint with a generic filename."""
    from libreyolo.models.yolo9.model import LibreYOLO9
    from libreyolo.models.yolox.model import LibreYOLOX

    monkeypatch.chdir(tmp_path)
    _forbid_downloads(monkeypatch)
    best_yolox = _save_stamped_checkpoint(
        LibreYOLOX,
        tmp_path / "custom" / "best.pt",
        size="n",
        nc=3,
        fill_value=0.1,
    )
    last_yolo9 = _save_stamped_checkpoint(
        LibreYOLO9,
        tmp_path / "other" / "last.pt",
        size="t",
        nc=3,
        fill_value=0.2,
    )

    result = runner.invoke(
        _make_app(),
        [
            "--model",
            str(best_yolox),
            "--resume",
            str(last_yolo9),
            "--data",
            "dummy.yaml",
            "--device",
            "cpu",
            "--json",
        ],
    )

    assert result.exit_code == 4, result.output
    payload = json.loads(result.stdout)
    assert payload["error"] == "model_family_mismatch"
    assert "yolo9" in payload["message"]
    assert "yolox" in payload["message"]
    assert not (tmp_path / "weights").exists()
