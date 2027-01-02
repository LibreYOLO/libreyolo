# Upgrading

What changes when you move between LibreYOLO versions, and what you have to do
about it. Only versions with user-visible migration work are listed.

The full list of changes for any release is in
[CHANGELOG.md](../CHANGELOG.md); this page carries only the parts that require
you to edit code or re-check numbers.

## v1.10.0 to v1.10.1

- **LibreYOLO26n is the new default (#1171).** Scripts that omit the model in
  `libreyolo predict`, `track` or `train` now use `libreyolo26-n`. To reproduce
  earlier runs, pass `model=yolox-s`. For `profile run` and `profile infer`,
  pass `--weights LibreYOLO9t.pt` to keep the previous model. Both commands
  read the size from the weights unless you specify `--size`. In the web UI
  and label suggestions, select `yolo9-t` to keep the previous model.

- **`train(imgsz=...)` also sets the validation and prediction size of U-Net, DDRNet and
  PP-LiteSeg (#1148).** These models kept validating and predicting at their Cityscapes
  size. If your script or config file passes `imgsz`, new runs measure mIoU at that
  size. Compare runs at the same validation resolution. Omit `imgsz` to train with
  the original recipe, or pass `imgsz` to `val()` and `predict()` to choose another size.

- **Empty pose results include keypoints (#1146).** The shared PyTorch and exported
  result builders return empty keypoints shaped `(0, K, 3)` when there are no detections.
  Check `len(result) == 0` for an empty frame. Code that checks only
  `result.keypoints is None` can miss it.

- **An `nc` in a dataset YAML without `names` must be a class count (#1145).**
  `load_data_config()` now raises `ValueError` for an `nc` that is not a whole number
  (such as `2.5` or `true`) even without `names`, and for `nc: 0` without `names`. Some
  families used to cast such an `nc` with `int()` and train on it. Write the real class
  count in `nc`, or remove `nc` and list the classes in `names`.

## v1.9.0 to v1.10.0

Nothing was removed, and `LibreYOLO26` is the only new name in
`libreyolo.__all__`.

- **`tiling=True` and `augment=True` apply to every frame of a video (#1125).**
  Both were ignored for video files, live streams and screen captures, so these
  calls are now slower and give other results. Leave the option out to get the
  behaviour of 1.9.0. Models whose task does not support an option raise the same
  error for a video as for an image, and `tiling=True` raises `ValueError` for
  panoptic, restore, matte, OCR and segmentation models.
- **`predict()` reads photos upright.** Photos with an EXIF rotation, as phones store
  them, were read sideways. Boxes and `orig_shape` now describe the upright photo. If
  you turned the results yourself, stop doing that. Training and `val()` still read the
  stored pixels, so check photos with that tag before you use predictions as labels, or
  bake the rotation in; `libreyolo doctor` lists them.

## v1.8.0 to v1.9.0

Nothing was removed from `libreyolo.__all__` (four names were added:
`LibreDDRNet`, `LibreDepthPro2`, `LibreLoopDVR`, and `QnnBackend`). One
internal serialization helper was removed, the core OpenCV wheel switched to
headless, checkpoint and dataset validation tightened, and several prediction,
validation, and export defaults move numbers.

### Code and environment changes you may need to make

- **Core OpenCV switched to `opencv-python-headless` (#1113).**
  LibreYOLO now depends on `opencv-python-headless>=4.11.0.86,<5.1` instead of
  `opencv-python`. When upgrading from an environment that installed
  `opencv-python`, upgrade in a fresh virtual environment: both wheels write to
  `cv2`, and uninstalling one can remove files needed by the other. Direct
  calls to `cv2.imshow` may stop working. For LibreYOLO's `show=True`, desktop
  previews run on the main thread via native Cocoa/Win32 OpenCV when available
  and otherwise fall back to Pillow + Tkinter (`python3-tk` on Debian/Ubuntu);
  see [desktop preview requirements](predict_sources.md#cli).
- **Safe `weights_only=True` checkpoint loading and removal of
  `load_trusted_torch_file` (#1088, #1092).**
  `libreyolo.utils.serialization.load_trusted_torch_file` has been removed, and
  every `.pt` load now enforces `weights_only=True`. Legacy training
  checkpoints whose saved config or metadata holds pickled NumPy scalars or
  custom Python objects now raise `CheckpointLoadError` (a
  `pickle.UnpicklingError`). Register trusted types explicitly with
  `torch.serialization.add_safe_globals([...])` if you need to open an older
  checkpoint. On PyTorch `< 2.10` or `2.14`, loading emits a once-per-process
  `RuntimeWarning` referencing PyTorch's `weights_only` CVEs (PyTorch 2.15+ is
  recommended).
- **Dataset YAMLs with invalid `nc`, `nc`/`names` mismatches, or non-contiguous
  `names` keys are rejected (#1083, #1098, #1099).**
  `load_data_config()` now raises `ValueError` before any download and before
  `single_cls` or `classes` apply when `nc` disagrees with `len(names)`, when
  `nc` is not a non-negative whole number, or when `names` dict keys are not
  contiguous `0..N-1` (valid decimal-digit string keys like `'0'` are accepted
  and normalized to `int`). `single_cls=True` no longer masks mismatches,
  resuming runs from mismatched YAMLs fails, and family `train()` wrappers now
  propagate `ValueError` instead of wrapping it as `FileNotFoundError`.
  LibreDoctor reports `config.invalid_nc` and `config.names_not_contiguous`.
- **Dense target paths replace only the last exact `images` directory (#1082).**
  Semantic masks, depth, edge, normal, and flow target mappers no longer
  rewrite prefix-matched folders like `images_v2/` -> `masks_v2/`. Use a real
  `images/` directory. A required target that resolves to the image file itself
  now raises `FileNotFoundError`; an optional validity mask that does is
  ignored.
- **`predict(tiling=True)` on pose models now raises `ValueError` (#1119).**
  Tile merging keeps only boxes, scores, and classes, so tiled pose inference
  previously returned `keypoints=None` silently. Use non-tiled inference for
  pose models.
- **LibreDoctor rejects COCO JSON datasets (#1060).**
  `libreyolo doctor` / `diagnose()` now exits with `DoctorError` (exit 3) when
  any split uses COCO JSON `annotations:`, instead of running YOLO `.txt`
  checks against it.
- **COCO JSON splits no longer populate `{split}_img_files` /
  `{split}_label_files` (#1078).**
  `load_data_config()` skips scanning the image directory for splits that carry
  a COCO JSON file. Callers reading those internal keys directly should read
  the COCO JSON or scan the split explicitly.
- **PyTorch 2.16+ TorchScript removal (`coreml` / `ncnn` extras and runtime guards).**
  PyTorch 2.16 removed `torch.jit.trace`, `torch.jit.script`, `torch.jit.load`,
  and `torch.jit.save`. `libreyolo[coreml]` and `libreyolo[ncnn]` (and
  therefore `libreyolo[all]`) now bound `torch<2.16` because CoreML and direct
  PNNX NCNN export rely on `torch.jit.trace` (NCNN falls back to ONNX->PNNX
  when direct PNNX is unavailable). TorchScript export/loading and CoreML
  export raise a `RuntimeError` naming `torch<2.16` when those APIs are absent,
  and RF-DETR / GTR loss and recurrence helpers fall back to eager execution
  when `torch.jit.script` is missing.

### Numbers and defaults that change

- **D-FINE instance segmentation (`task="segment"`) matches upstream
  D-FINE-seg (#1106).**
  D-FINE `-seg` switched from PIL bilinear resize to OpenCV `INTER_LINEAR` and
  rebuilds decoder anchors instead of loading EMA-drifted buffers. Scores and
  detection counts move on downscaled frames (scores by up to 0.15);
  `task="detect"` is unchanged.
- **Non-80-class D-FINE, DEIM, EC, and LoopDVR checkpoints load in eval mode
  (#1106).**
  Rebuilding the head for another class count previously left these models in
  `.train()` mode; predictions now run in `.eval()` mode.
- **Validation class count when YAML omits `nc` (#1100).**
  `DetectionValidator` and `PointValidator` now take `len(names)` when `nc` is
  omitted instead of falling back to the model's class count, changing
  confusion matrix dimensions and `results.box.maps` length. `FOMOValidator`
  and `FOMOYOLODataset` now filter out-of-range/malformed labels via the shared
  YOLO parser and ignore out-of-head classes in loss (`-100`) instead of
  raising `IndexError`.
- **CoreML `val()` and `predict()` preprocessing (#1059, #1067).**
  CoreML validation now rescales `[0, 1]` / BGR / ImageNet-normalized tensors
  back to RGB `[0, 255]` for YOLO9, YOLO9-P2, YOLO9-E2E, RT-DETR, YOLOX, and
  RF-DETR, and CoreML `predict()` uses OpenCV `INTER_LINEAR` for RT-DETR and
  RF-DETR.
- **Axelera Metis defaults (#1077).**
  `AxeleraBackend.predict()` now defaults to `batch=8` (`batch=None` resolves
  via `default_predict_batch`; pass `batch=1` to opt out, and `batch < 1` now
  raises `ValueError`). `export(format="axelera")` without `fraction=` now uses
  each size's measured `calibration_fraction` instead of `1.0`, and 7 existing
  sizes (`quicksrnet-m2`, `realesrgan-x4t`, `mobilenetv4-s`, `rtmdet-s`,
  `rtmdet-ins-s`, `ppyoloe-m`, `ppyoloe-x`) use improved quantization/rounding
  recipes by default.
- **Video files in source lists and live `vid_stride` FPS (#1084).**
  Saved videos from live sources with `vid_stride > 1` now write at
  `fps / vid_stride`, and local/countable HTTP(S) video files in a source list
  or `.streams` file now backpressure to keep every selected frame instead of
  dropping frames.
- **CLI `libreyolo train` multi-task defaults and local weights (#1106, #1118).**
  Multi-task CLI runs now apply the active task's `TrainConfig` defaults and
  print the actual selection metric (`best_metric_name`). Passing local custom
  weights or explicit `resume=<path>` no longer overwrites local checkpoints
  with default Hub weights.

## v1.7.0 to v1.7.1

No code changes are required. Three behaviours change:

- **A `train()` or `val()` call at the top level of a script runs instead of
  stopping.** On macOS and Windows, and with the `spawn` or `forkserver` start
  method anywhere, DataLoader workers re-run your script. In 1.7.0 a call
  outside `if __name__ == "__main__":` exited with one error line. In 1.7.1 it
  runs with `workers=0` and logs once:

  ```
  train() is called at the top level of your script, and DataLoader workers re-run that script on this platform, so it runs with workers=0. Put the call under `if __name__ == "__main__":` to load data in parallel.
  ```

  This overrides any `workers=` you pass, because a worker would re-run the
  call. Data then loads in the main process, which is slower; put the call
  under the guard to get parallel workers back. Guarded scripts, notebooks,
  the CLI and Linux `fork` are unchanged.
- **RF-DETR PyTorch boxes are clipped to the image**, as the exported backends
  already did. COCO mAP moves by under 0.0001; boxes on the image border move
  inside it.
- **YOLO9-E2E TFLite export needs onnx2tf 2.6.9 or newer**, and is refused with
  an upgrade hint on older versions, which change its predicted classes.

## v1.6.0 to v1.7.0

YOLOv9 checkpoints from 1.6.0 and earlier keep loading and keep the same
float predict/val boxes. What changes is training behaviour, the names
seen by code that reaches into the network, and a few validation and
predict contracts.

### What does not break

- Float, quantized and training checkpoints written by earlier releases
  load: legacy tensor names, and the module names stored in quantization
  manifests (`keep_high_precision`, `fp8_tensorwise_weights`), are renamed
  on load and on resume.
- Model inputs, outputs and export output names are unchanged.

### What does change

- **PGI default.** A fine-tune from weights without `aux.*` tensors, which
  includes the published `LibreYOLO9{t,s,m,c}.pt`, trains the main head
  only, as in 1.5. 1.6.0 attached a randomly initialised PGI branch at
  `aux_weight=0.25` to those runs. Weights that carry `aux.*` tensors and
  from-scratch runs still train with PGI. Pass `aux_weight=0.25` to attach a
  new branch anyway, or `aux_weight=0` to force it off.
- **YOLO9-m/c PGI branch.** When PGI is attached, yolo9-m and yolo9-c build
  the auxiliary branch of the MultimediaTechLab configs (`CBLinear` taps on
  the backbone, a second backbone fed with the image, `CBFuse` sums) instead
  of the yolo9-t/s top-down branch that 1.6.0 built for every size. Converted
  v9-m / v9-c files keep their auxiliary tensors (`aux.cblinear*`,
  `aux.conv*`, `aux.elan*`, `aux.down*`, `aux_head.*`), so fine-tunes from
  them train with PGI. The branch adds 12.8M (m) and 25.7M (c) training-only
  parameters at 80 classes, up from 7.5M and 10.2M, so PGI training of these
  sizes needs more memory and time per step. A 1.6.0 m/c training checkpoint
  (`aux.spp.*`, `aux.elan_a4.*`, `aux.elan_a3.*`) resumes and fine-tunes with
  the branch it was trained with. yolo9-t/s and inference are unchanged.
- **Gradient clipping.** YOLO9, YOLO9-E2E and YOLO9-P2 clip the gradient
  L2 norm at 10. `clip_max_norm=0` restores the 1.6.0 behaviour; on the
  CLI, `libreyolo train clip_max_norm=0` (or `--clip-max-norm 0`). The CLI
  key applies to families whose training config declares `clip_max_norm`:
  YOLO9, YOLO9-E2E and YOLO9-P2 (default 10), and D-FINE, DEIM, DEIMv2,
  DINOv2, DOME-DETR, GTR, RF-DETR, RT-DETR, RT-DETRv2, RT-DETRv4 and
  TinyFormer (default 0.1). Other families exit with `config_unsupported`,
  and a negative or non-finite value with `config_type_error`.
- **`perspective`.** A non-zero value now warps by corner displacement, so
  the same number gives a different warp in every family that uses the
  shared affine warp (YOLO9 and its E2E and P2 variants, YOLOX, YOLOv7,
  YOLO-NAS, PP-YOLOE, RTMDet, PicoDet, RT-DETR and RT-DETRv2), including runs
  resumed from a 1.6.0 checkpoint that set it; values of `0.002` and above
  saturate at the same maximum, and negative values raise `ValueError`.
  There is no setting that reproduces the 1.6.0 warp. `perspective=0`, the
  default, is unchanged.
- **Mixup ratio.** The YOLO9 mosaic pipeline draws the blend ratio from
  Beta(1, 1) instead of Beta(32, 32). Default YOLOv7 training changes,
  because YOLOv7 shares this pipeline and enables mixup by default. YOLO9,
  YOLO9-E2E, YOLO9-P2, RT-DETR and RT-DETRv2 are affected only when mixup is
  enabled. There is no setting for the old value.
- **CLI run folders.** `libreyolo train` without `name=` writes EC, D-FINE,
  SegFormer and LingBot-Vision runs to `runs/train/ec_exp`, `dfine_exp`,
  `segformer_exp` and `lingbotvision_exp` instead of `runs/train/exp`,
  V-JEPA 2 probes to `runs/train/train`, and YOLO9-P2 runs to
  `runs/train/yolo9_exp` (was `yolo9_p2_exp`). Pass `name=exp` for the old
  path, or `name=yolo9_p2_exp` for YOLO9-P2.
- **Internal names.** `DDetect` is `YOLO9Head` (`anchor_convs` /
  `class_convs`), `RepConvN` is `RepConv`, `RepNBottleneck` is `Bottleneck`,
  `DFL` is `Anchor2Vec` (`anchor2vec`), `nc` is `num_classes`, and block
  sublayers are `conv1`/`conv2`/`bottleneck`. In YOLO9-E2E, `YOLO9E2EDetect`
  is `YOLO9E2EHead` and `one2one_cv2` / `one2one_cv3` are
  `one_to_one_anchor_convs` / `one_to_one_class_convs`.
  `LibreYOLO9Model.fuse()`, `RepConvN.fuse_convs()`,
  `Conv.forward_without_bn()`, `Concat` and `yolo9.utils.decode_boxes` are
  removed. There are no aliases; CHANGELOG.md has the full list. ONNX node
  names follow the new module names; update Hailo end-node configs.
- **Checkpoints saved by 1.7.0 do not load in 1.6.x.** YOLO9, YOLO9-E2E
  and YOLO9-P2 checkpoints use the new tensor names; upgrade every
  environment that reads them. ONNX exports are unaffected.
- **`ConfusionMatrix`.** `libreyolo.validation.ConfusionMatrix` indexes
  `matrix[predicted, true]` (was `[actual, predicted]`) and counts at
  `conf_thres=0.25` (was 0.15); pass `conf_thres=0.15` for the old counts.
  `plots=True` writes counts to `confusion_matrix.png` and the normalized
  plot to `confusion_matrix_normalized.png`.
- **Errors instead of warnings.** `predict(agnostic_nms=True)` raises on
  tasks without boxes (`ValueError`) and on predict paths that do not
  implement it (`NotImplementedError`). An unknown classifier
  `interpolation` raises `ValueError`; use `bilinear`, `bicubic`, `nearest`
  or `bilinear_no_antialias`.

## v1.5.x to v1.6.0

Existing YOLOv9 checkpoints keep the same predict/val boxes after the
upgrade. Do not re-export or re-evaluate old weights expecting a silent
letterbox flip: there is none.

### What does not break

- Unmarked YOLOv9 `.pt` files (every LibreYOLO ≤1.5 fine-tune, and the
  already-published `LibreYOLO9{t,s,m,c}.pt` mirrors) keep **top-left**
  letterbox. Inference of those files is bit-identical to 1.5.
- The PGI auxiliary head is training-only. Old checkpoints load and infer
  as single-head models. Export graphs stay on the main head.
- Validation NMS defaults (`0.001` / `0.6` / `300`) are unchanged. Val
  numbers from 1.5 remain comparable.

### What does change (new training / new converts only)

- Newly converted official MultimediaTechLab weights stamp
  `letterbox_pad: center`; v9-t and v9-s conversions also keep the auxiliary
  PGI tensors (in 1.6.0 the v9-m and v9-c auxiliary branch, which has a
  different topology, is not converted; later releases convert it, see
  above). Fine-tunes that start from those files train with center-pad, and
  with PGI for t and s.
- New YOLOv9 training defaults: `max_labels=300`, SGD momentum warmup
  `0.8 → 0.937` over the existing 3-epoch LR warmup, and `aux_weight=0.25`
  on stock detect (not P2/E2E). Resume of a 1.5 checkpoint without `aux.*`
  keys stays single-head.
- To force center-pad on an unmarked checkpoint: `model.train(...,
  letterbox_pad="center")`. To disable PGI: `aux_weight=0`.

### What you should re-check

- If you compare val mAP of a **new** official convert (center-stamped)
  against a 1.5 number that used the same weights under top-left pad, the
  scores will move. That is the intended geometry match with upstream, not
  a silent default flip of your old files.

### Inputs, resume and validation

- NumPy image arrays are read as BGR, the OpenCV order; 1.5 read them as
  RGB unless `color_format="bgr"` was passed. Add `color_format="rgb"` where
  you pass an RGB array such as `np.asarray(pil_image)`. `cv2.imread()`
  output and video frames need no change.
- A 4-D NumPy array or tensor is a batch: `predict()` returns a list with one
  `Results` per image instead of using only the first image.
- `train(resume=True)` and `train(resume="<run>/weights/last.pt")` restore
  the run's saved training arguments and keep writing into that run's
  directory; arguments you pass explicitly win. Resuming released weights,
  or a run that already reached its `epochs`, raises a `ValueError` that
  says so.
- With validation on, the final epoch always validates, so runs shorter than
  `eval_interval` now report metrics and write `best.pt`. `train(val=False)`
  turns validation off entirely, final plots and precise-BN refresh
  included; such runs write no `best.pt`, only `last.pt` and the periodic
  `epoch_<n>.pt` files `save_period` asks for.
- Validation during training writes into `<run>/val` instead of `runs/val/`
  in the working directory.
- CLI `train` failures are classified by exception type (`config_type_error`,
  `config_unknown_key`, `config_unsupported`, `cuda_oom`, `io_error`)
  instead of always `io_error`, so configuration errors now exit with 2.

## v1.4.0 to v1.5.0

Nothing was removed from the public API surface: every class and function that
worked in v1.4.0 still imports and still works (`__all__` grew from 101 names
to 142 with zero removals). Four things need a code change, and three change
numbers you may be comparing against.

### Code changes you must make

#### `allow_experimental=True` no longer exists

The acknowledgement gate is gone, along with the
`ddp_aware(experimental_key=...)` mechanism behind it. EC, RTMDet, PicoDet and
FOMO training and export previously required the argument, so any script that
trains one of those families is affected.

```python
# v1.4.0
model.train(data="data.yaml", epochs=100, allow_experimental=True)

# v1.5.0: delete the argument
model.train(data="data.yaml", epochs=100)
```

The argument no longer has any effect. `train()` warns
`Unknown training config keys (ignored): ['allow_experimental']` and trains
normally; `export()` ignores it without a warning.

`BaseModel.EXPERIMENTAL_WEIGHT_FILENAMES` was removed with it. The
`get_download_notice()` hook survives and is still overridden by midas,
segformer and yolo9_p2; only the base implementation returns `None`.

#### The export support tier `"experimental"` no longer exists

```python
from libreyolo.export.support import Tier
# v1.4.0: Literal["validated", "experimental", "blocked"]
# v1.5.0: Literal["validated", "available", "blocked"]
```

If you branch on the tier string, replace `"experimental"` with `"available"`.
`BaseExporter` no longer emits a `RuntimeWarning` for those formats.

#### `pretrained=False` with `resume` is now rejected

The combination previously proceeded incoherently. It now raises:

```
ValueError: pretrained=False cannot be combined with resume.
```

Pick one. `pretrained=False` starts from a fresh seeded initialization;
`resume` continues an interrupted run from its checkpoint.

#### CLI `--imgsz` is a string, not an int

This one is narrower than it sounds. Both of these are unaffected:

```bash
libreyolo predict --model yolo9-t --source img.jpg --imgsz 640   # still fine
```

```python
model.predict("img.jpg", imgsz=640)   # still fine
```

Only code that calls the CLI *command functions* directly from Python needs to
change, because `predict`, `train` and `val` widened `--imgsz` from `int` to
`str` so it can accept rectangular sizes:

```python
from libreyolo.cli.commands.predict import predict_cmd

predict_cmd(..., imgsz=640)     # v1.4.0
predict_cmd(..., imgsz="640")   # v1.5.0, and "480x640" now works too
```

`train`'s default is now the string `"640"`. `export --imgsz` was already a
string, and `profile` is unchanged.

### Numbers that change

If you track metrics across versions, three changes move them at default
settings.

#### faster-coco-eval is the default COCO metrics backend

`val()` and per-epoch training validation now compute COCO metrics with the
faster-coco-eval C++ backend instead of pycocotools.

The switch was measured across all 100 RF100-VL test splits: 1381 of 1400
metric values bit-identical, maximum deviation 2.22e-16, headline deltas
exactly 0, at 15.6x faster overall and 56x on detection-dense datasets. In
practice your numbers should not move, but they are produced by a different
implementation, so this is worth knowing before you compare a v1.5.0 run
against a v1.4.0 one.

pycocotools remains the automatic fallback when faster-coco-eval is not
installed. To force it:

```bash
libreyolo val --model yolo9-t --data coco.yaml --no-faster-coco-eval
```

```python
model.val(data="coco.yaml", faster_coco_eval=False)
```

or set `LIBREYOLO_FASTER_COCO_EVAL=0`. The backend actually used is logged at
INFO, exposed as `model.last_eval_backend` after `val()`, and included as
`eval_backend` in the CLI JSON payload. Install the fast path with
`pip install "libreyolo[fast-eval]"`.

#### YOLOX checkpoints trained before v1.5.0 need an eps override to score faithfully

This one is a real trap, so read it if you have fine-tuned YOLOX.

YOLOX specifies BatchNorm `eps=1e-3` and `momentum=0.03`. Until v1.5.0 those
values were applied as a post-hoc fixup that did **not** survive the
class-count rebuild `train()` performs when your dataset's `nc` differs from
the checkpoint's. So such a fine-tune trained and reported in-training
validation at torch's default `eps=1e-5`, then reloaded for inference at
`1e-3`: the same tensors under different normalization.

Regular-conv sizes barely move. Depthwise `n` moves a lot, because its
per-channel `running_var` is small enough for eps to dominate. On RF100-VL
`ball`, the same nano checkpoint scores **0.566** mAP50-95 evaluated at its
trained eps and **0.151** after a stock reload.

A checkpoint trained before v1.5.0 carries eps=1e-5 semantics. To report
faithful numbers for it, either evaluate with BN eps overridden to 1e-5, or
fold `sqrt((var + 1e-3) / (var + 1e-5))` into the BN weights. Checkpoints
trained on v1.5.0 and later need neither.

#### D-FINE multi-scale training uses the upstream per-size recipe

`base_size_repeat` was hardcoded to 3 for every size; it now resolves per size
as upstream specifies: **n** trains at fixed size (multi-scale off), **s** 20,
**m** 6, **l** 4, **x** 3. Only x matched before, so n/s/m/l now see a
different scale distribution and converge to different metrics.

To restore the old behavior, set it explicitly:

```python
from libreyolo.training.config import DFINEConfig

config = DFINEConfig(base_size_repeat=3)
```

DEIM still uses the hardcoded 3.

### Worth knowing, but no action needed

- **Rectangular `imgsz` results changed because they were wrong before.** Box
  coordinates, RTMDet mask resizing, YOLO-NAS rescaling and validator
  ground-truth scaling now use per-axis height and width instead of one
  scalar. Square `imgsz` is bit-unchanged. If you ran rectangular inference or
  validation on v1.4.0, those numbers were mis-scaled. YOLO-NAS now rejects
  rectangular `imgsz` outright rather than silently producing wrong output.
- **Metrics dictionaries gained keys.** `max_det`, `ar_max_det` and
  `AR_max_det` from the COCO evaluator, and `metrics/loss` plus
  `metrics/loss/ce` from FOMO. Values at defaults are unchanged, but anything
  iterating metric keys (custom loggers, CSV headers) sees new columns.
- **Seeded YOLO9 runs that trigger a head rebuild** start from a different
  initialization, because the seed is now applied before the rebuild rather
  than after. A seeded v1.4.0 fine-tune onto a different class count is not
  reproducible bit-for-bit on v1.5.0.
- **`libreyolo[hub-kernels]` on CUDA now actually engages the native
  MS-deform-attn kernel.** v1.4.0 gated it behind a condition RF-DETR never
  took, so the kernel never ran. Predictions can now shift at float tolerance
  for RF-DETR and the other deformable-attention families. Stock installs are
  unaffected; `LIBREYOLO_HUB_KERNELS=0` disables it.
- **`libreyolo predict` drops unsupported options instead of raising.** The
  CLI filters kwargs against the model's `__call__` signature, so an option a
  family does not accept is now ignored rather than raising `TypeError`. A
  typo in a flag name will be silently ignored.
- **Live sources change the JSON output shape.** Webcams, RTSP streams and
  screen capture implicitly enable streaming, which emits one record per frame
  rather than one for the call. These sources are new in v1.5.0, so no v1.4.0
  script is affected.
- **Re-exporting `rfdetr-pose` or `yolonas-pose` to ONNX yields different
  output names.** v1.4.0 misread their multi-tensor pose heads as segmentation
  via an output-count heuristic. Existing `.onnx` files on disk are untouched.
- **On a torch-free install**, results hold numpy arrays rather than
  `torch.Tensor`, so `.boxes.data` returns a different type and NMS
  tie-breaking may differ. With torch installed, behavior is byte-for-byte
  unchanged.
- **Config objects validate more at construction.** `TrainConfig` gained a
  `__post_init__` where it had none, so a config that was already invalid now
  raises immediately instead of failing deep into a run.
- **Weight filenames for task-suffixed families resolve differently.**
  `segformer-b0` now resolves to `LibreSegformerb0-sem.pt`. This fixes
  auto-download 404s, but breaks any script that hardcoded the old
  unsuffixed filename.
- **The pytest marker `experimental_backend` is now `extended_backend`.**
  Only relevant if you run the test suite with `-m`.

### Checkpoints and datasets

Checkpoints written by v1.4.0 load unchanged. The schema gained
`imgsz_h`/`imgsz_w` for rectangular models, and still writes the scalar
`imgsz = max(h, w)` for older readers. ExecuTorch and MNN exports now require
a sidecar (`<program>.pte.json`, `<model>.mnn.json`), and HRNet exports carry
`pose_input: "person_crop"`. Dataset formats are unchanged.
