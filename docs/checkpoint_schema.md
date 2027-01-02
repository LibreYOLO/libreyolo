# LibreYOLO Checkpoint Metadata Schema

LibreYOLO `.pt` files are checkpoint wrapper dictionaries saved with
`torch.save()`. The top-level `model` key stores the PyTorch `state_dict`; the
other required top-level keys are metadata used to identify and load the
checkpoint without filename parsing or state-dict sniffing.

## Schema v1.0

Every official LibreYOLO `.pt` checkpoint must contain:

```python
{
    "model": state_dict,
    "schema_version": "1.0",
    "libreyolo_version": "0.x.y",
    "model_family": "libreyolo26",
    "size": "n",
    "task": "detect",
    "nc": 80,
    "names": {0: "cat", 1: "dog"},
    "imgsz": 640,
}
```

Required field meanings:

- `model`: PyTorch state dict for the model weights.
- `schema_version`: metadata contract version. v1.0 uses the string `"1.0"`.
- `libreyolo_version`: LibreYOLO version that produced the checkpoint.
- `model_family`: registered LibreYOLO family, such as `libreyolo26`, `rfdetr`,
  `dfine`, or `ec`.
- `size`: model variant within the family, such as `t`, `s`, `r18`, or `atto`.
- `task`: canonical task, one of `detect`, `segment`, `semantic`, `panoptic`,
  `pose`, `classify`, `gaze`, `obb`, `point`, `depth`, `edge`, `normal`, `albedo`, `restore`,
  `matte`, `ocr`, `embed`, `mesh`, `detect3d`, or `flow`. The `act` task has no
  schema-v1 `.pt` form; its checkpoints are directories (see "Optional
  LibreVLA runtime"). The `generate` and `generate3d` tasks have none
  either (see "Optional LibreGen runtime").
- `nc`: positive integer class count.
- `names`: `dict[int, str]` with keys in `0..nc-1`. Official checkpoints
  should write every key. Readers may pad missing keys with `class_i` labels for
  legacy sparse mappings, but out-of-range keys are invalid.
- `imgsz`: positive integer square input resolution or the legacy scalar for a
  rectangular family contract. Rectangular checkpoints keep a scalar here for
  legacy readers, set to `max(imgsz_h, imgsz_w)`, and additionally
  dual-write `imgsz_h` and `imgsz_w` with the real dimensions, mirroring the
  export-runtime convention below. Readers that understand the rectangular
  fields must prefer them over the scalar. Families with a fixed rectangular
  contract, such as HRNet pose, reject incompatible runtime sizes; otherwise
  inference sizing follows the family's documented predict and validation
  rules.

Optional family-specific geometry (not required by schema v1.0):

- `letterbox_pad`: `"topleft"` or `"center"`. YOLOv9 only. Official
  MultimediaTechLab conversions stamp `"center"`. Checkpoints written before
  this field existed, and every user fine-tune from LibreYOLO ≤1.5, are
  treated as `"topleft"`. Loaders must not assume a family-wide default other
  than that unmarked-means-topleft rule. YOLO-NAS is not this field: its
  official pipeline already pads bottom-right in `preprocess/yolonas.py`.

Optional grayscale input metadata:

- `channels`: `1` for models trained on a dataset with `channels: 1`. Readers
  replace the image-reading convolution with a one-channel one before loading
  the state dict. RGB checkpoints omit the key; absent means `3`. Exports write
  the same key as a string, and exported backends convert input images to gray
  when it is `"1"`.

Optional event-histogram input metadata (YOLO9/RF-DETR detection only):

- `input_profile`: the complete mapping from [Input profiles](input_profiles.md):
  `format`, `layout`, `polarity`, `encoding`, `scale`, `window_us`.
- `input_initialization`: required with the profile, either `random` or
  `rgb_mean`. Readers adapt the actual input convolution to two channels before
  loading its state dict. They must not infer the representation from weights.
- YOLO9 also preserves `letterbox_pad` as defined above.

The optional mapping describes one input contract, not nested family/task
identification. Absent metadata retains the existing RGB checkpoint contract.
Training, validation and resume require matching dataset metadata. ONNX stores
`input_profile` as JSON and the other fields as strings. The ONNX reader checks
the graph channel count and rejects a two-channel graph without the profile.

Optional classification preprocessing:

- `interpolation`: the model's resize filter, `"bilinear"`, `"bicubic"`,
  `"nearest"` or `"bilinear_no_antialias"`. `save()`, `best.pt` and `last.pt` write the model's
  `interpolation`, and loading restores it, so training, `val()`,
  `predict()`, INT8 calibration and export all keep the filter the checkpoint
  was saved with. Checkpoints without the key keep the family default. Any
  other value is invalid. The first three resize with Pillow, which filters
  (antialiases) when it downscales; `"bilinear_no_antialias"` is plain
  bilinear with half-pixel centers and no antialiasing (torch
  `F.interpolate(..., align_corners=False, antialias=False)` on the uint8
  pixels, rounded back to uint8). See
  [classification augmentation](classification_augmentation.md#resize-filter).

ConvNeXt V2 published classifiers also carry the optional flat
`weight_license`, `weight_license_url`, `weight_dataset`,
`weight_commercial_use`, `source`, `source_commit`, and `source_sha256` fields.
Its converter and raw importer identify official 224px ImageNet-1K EMA files
by SHA-256. Save, fine-tune, resume and DDP bootstrap preserve these fields;
explicit scratch initialization clears inherited weight provenance.

Pose checkpoints additionally include:

- `nc` / `names`: pose is usually single-class (`nc: 1`, `person`), but the
  YOLO-NAS, RF-DETR, and D-FINE pose heads also support multi-class pose over
  one `kpt_shape` skeleton; RF-DETR can give each class fewer of its keypoints
  (`num_keypoints_per_class`). `nc` and `names` then describe the classes as
  in detection. Anchor-based pose runtime exports (YOLO-NAS, RF-DETR) emit
  `scores` with shape `[batch, anchors, nc]`, while D-FINE pose exports emit
  `pred_logits`, `pred_boxes`, and `pred_keypoints` (decoded `keypoints`
  carries `x,y,presence` in source pixels).
- `num_keypoints`: positive integer keypoint count used by the pose head.
- `keypoint_dim`: pose label dimension from the dataset contract, either `2`
  for `x,y` labels or `3` for `x,y,visibility` labels. Model outputs expose
  keypoints as `(N, K, 3)` (third column is visibility, or keypoint presence
  probability for D-FINE pose).
- `oks_sigmas`: optional list of per-keypoint OKS sigmas. When omitted, loaders
  and validators use the task default for `num_keypoints`.
- `num_keypoints_per_class`: optional list of per-class keypoint counts for
  GroupPose-style heads whose exported keypoint tensor is padded by class. Use
  `0` for classes without keypoints. Runtime backends use this schema to select
  the active keypoints for the predicted class. LibreYOLO RF-DETR writes it as
  `[0, count_0, count_1, ...]`: slot 0 is an empty slot and class `j` is slot
  `j + 1`, so the head has `nc + 1` class columns. Predicted keypoints are
  reported `num_keypoints` rows wide, zero-padded past a class's count.

Mesh checkpoints use the task string `mesh`, `nc: 1`, and
`names: {0: "person"}`. Because parameter layouts differ between body models,
the dimensions are recorded rather than assumed, the same way pose records
`num_keypoints`:

- `body_model`: the parameterization the checkpoint predicts into, such as
  `mhr`. Required; consumers use it to interpret every field below and to pick
  a body-model decoder.
- `num_betas`: identity/shape coefficient count (45 for MHR).
- `num_body_pose`: width of the body-pose parameter block (130 for MHR). This
  is a flat parameter vector, not one triplet per joint, because rig joints
  carry different degrees of freedom.
- `num_vertices` / `num_joints`: geometry sizes the body-model decoder emits
  (18439 and 127 for MHR), recorded so a payload can be validated before the
  decoder is loaded.
- `rotation_format`: how rotations are encoded, such as `euler_zyx` for MHR or
  `axis_angle`. Never inferred from the tensor shape, since a 3-vector is
  ambiguous between the two.

Depth checkpoints use the task string `depth`, `nc: 1`, and
`names: {0: "depth"}`. The single class-like slot exists only for checkpoint
schema compatibility; depth predictions are dense float maps, not classes.

`depth_encoding` may name `inverse_depth` (the default), `depth` or `log_depth`.
Each is affine-relative in its named space. A family that uses non-default
encoding must preserve it in results and validation. See ADR 0025.

Albedo checkpoints use `task: "albedo"`, `nc: 1` and `names: {0: "albedo"}`.
Their output is dense float32 linear RGB, not an RGB preview or semantic class.

Marigold V2 checkpoints store inference trainables and fixed prompt tensors,
not the frozen Qwen base. They additionally require `variant`, `base_model`
and `base_revision`; the family rejects unrecognized base revisions and
variant/task mismatches. The `_marigold_variant` scalar and
`_marigold_prompt_embeds` / `_marigold_prompt_mask` entries in `model` provide
state-dict identification and the fixed conditioning. Variant IDs follow the
order recorded in `models/marigold_v2/config.py`; existing IDs must not be
reassigned. Omitted upstream training-only tensors are listed explicitly in
`omitted_training_tensors`.

Edge checkpoints use the task string `edge`, `nc: 1`, and
`names: {0: "edge"}`. The single class-like slot exists only for checkpoint
schema compatibility; edge predictions are dense float32 probability maps in
`[0, 1]`, not classes.

Restore checkpoints use the task string `restore`, `nc: 1`, and
`names: {0: "image"}`. The single class-like slot exists only for checkpoint
schema compatibility; restoration predictions are dense RGB images, not
classes. Restoration checkpoints may also include:

- `degradation`: optional short label for the corruption type, such as
  `deblur`, `denoise`, or `super-resolution`.
- `dataset`: optional dataset/provenance label, such as `GoPro` or `SIDD`.
- `scale`: optional positive integer output-to-input upscale factor for
  super-resolution checkpoints (for example `4` for Real-ESRGAN x4). Absent or
  `1` means the restored image keeps the input resolution (deblur/denoise). The
  runtime also derives this from the model family and size, so the field is
  provenance metadata rather than a load-time requirement.

OCR checkpoints use the task string `ocr`, `nc: 1`, and `names: {0: "text"}`.
The single class-like slot exists only for checkpoint schema compatibility;
OCR predictions are text quads with transcripts, not classes. The `ppocr`
family ships one composite checkpoint per tier whose `model` state dict holds
two submodels under the `det.*` (DB text detector) and `rec.*` (CTC text
recognizer) key namespaces. OCR checkpoints additionally include:

- `charset`: list of strings, the full CTC alphabet in output-index order
  (index 0 is the CTC blank, then the recognition dictionary, then the space
  character). Embedding it makes the `.pt` self-contained; loaders must read
  the charset from the checkpoint, never from a side file.
- `pipeline`: dict of pipeline defaults baked at conversion time
  (`det_limit_side_len`, `det_db_thresh`, `det_db_box_thresh`,
  `det_db_unclip_ratio`, `rec_image_shape`). Runtime arguments may override
  them per call.
- `components`: reserved dict for optional pipeline stages (document
  orientation classification, image unwarping, textline 0/180 rotation).
  Empty in v1; adding a component later must not break this schema.

U-Net semantic checkpoints keep the whole-frame evaluation size in
`imgsz` / `imgsz_h` / `imgsz_w` (2048 / 1024 / 2048). Training checkpoints
add `train_imgsz_h` / `train_imgsz_w` for the actual training crop.
After `train(imgsz=...)` both hold that size, and the model reloads at it. The
same goes for DDRNet and PP-LiteSeg.
Weight provenance uses optional flat `weight_license`, `weight_license_url`,
`weight_dataset`, and boolean `weight_commercial_use` fields. Raw imports of
the official Cityscapes artifact identify it by its pinned SHA-256 and write
its Apache-2.0 license terms and class names; an arbitrary U-Net tensor layout
does not establish a weight license. Fine-tunes and U-Net DDP bootstrap
checkpoints preserve these fields. Explicit scratch training clears inherited
weight terms. Other families retain their existing flat DDP bootstrap tensors.

DDRNet semantic checkpoints use the same geometry and weight-provenance fields.
Raw imports of the two official Cityscapes artifacts are identified by SHA-256
and get `weight_license: "MIT"`, the upstream license URL, `weight_dataset:
"Cityscapes"` and Cityscapes class names; `weight_commercial_use` is left unset
because the dataset terms are separate. Any other DDRNet tensor layout gets no
weight license. Fine-tunes and DDRNet DDP bootstrap checkpoints preserve these
fields, as for U-Net.

D-FINE semantic checkpoints use the same geometry fields: `imgsz` / `imgsz_h`
/ `imgsz_w` hold the whole-frame canvas (2048 / 1024 / 2048 for the Cityscapes
releases), and training checkpoints add `train_imgsz_h` / `train_imgsz_w`. A
model fine-tuned on another canvas reloads at that canvas.

The schema is intentionally flat. Existing LibreYOLO checkpoints and loaders
already use top-level keys such as `model_family`, `size`, `nc`, `names`, and
`task`; nesting the metadata would increase migration risk before release.
The top-level `model` value is deliberately a `state_dict`, matching existing
LibreYOLO behavior. Other checkpoint formats may differ.

## Export Runtime Metadata

Checkpoint and export runtime metadata use the same rectangular dual-write
convention. Exporters write `imgsz_h` and `imgsz_w` next to the legacy scalar
`imgsz`; readers that do not understand the rectangular fields must not
silently treat the scalar as a square runtime contract.

Backend support for rectangular runtime metadata is family- and format-scoped.
YOLO9-family, HRNet, NAFNet, QuickSRNet, Real-ESRGAN, PP-LiteSeg, U-Net,
DDRNet, GTR (`semantic`), and D-FINE (`semantic`) exports may use non-square
`imgsz_h/imgsz_w` in supported runtime formats; families or formats without
explicit rectangular support must reject the metadata instead of preprocessing
those artifacts as square inputs. HRNet exports are fixed, batch-one
person-crop heads. W32 accepts 256x192 and W48 accepts 384x288. QNN uses
FP16 or W8A16 for these heads. Other formats retain FP32. The native
Python runner owns person detection and crop geometry and is not embedded in
the exported graph.

NAFNet restore runtime exports use a fixed-resolution v1 contract. ONNX exports
emit one dense `restored` output tensor and force `dynamic=false`; backend
prediction pads images that fit inside the exported canvas without resizing,
then crops the restored RGB result back to the original image shape. Dynamic
spatial restore export and tiled exported-runtime inference are deferred for
NAFNet.

Real-ESRGAN and QuickSRNet restore exports support dynamic spatial dims: the
generators are fully convolutional, so ONNX exports may set dynamic
`height`/`width` axes on both `images` and `restored`. Backend prediction runs
at the native image resolution (reflect-padded only when a network requires a
divisibility factor) and crops the restored output to `scale` times the
original image shape. The backend derives `scale` from the model family and
size (Real-ESRGAN `x4`/`x4t` = 4 and `x2` = 2; QuickSRNet `m2` = 2).

SwinIR restore exports use a fixed-resolution v1 contract. ONNX exports emit
one dense `restored` tensor and force `dynamic=false` because shifted-window
attention masks are trace-shape-dependent. Backend prediction pads images that
fit inside the exported canvas, crops the output to four times the original
image shape, and reports `restore_scale = 4` for sizes `s`, `m`, and `l`.

Embedded-NMS runtime exports may also write these flat metadata keys:

- `nms`: string boolean. `"true"` means the exported graph includes an
  embedded post-processing output.
- `nms_conf`: confidence threshold baked into the embedded NMS graph output.
- `nms_iou`: IoU threshold baked into the embedded NMS graph output.
- `max_det`: maximum number of post-NMS detection rows emitted by the embedded
  graph output.
- `nms_raw_output`: string boolean. `"true"` means the exported graph also
  exposes an auxiliary raw detector output for LibreYOLO backend parsing.

Pose runtime exports may also write these flat metadata keys:

- `num_keypoints`: positive integer keypoint count used by the exported pose
  head.
- `keypoint_dim`: pose output dimension. Common values are `2` for xy-only
  exports and `3` for xy+visibility. GroupPose-style raw runtime exports may
  use larger values, such as `8`, when the tensor includes precision or
  class-logit fields consumed by LibreYOLO postprocessing.
- `num_keypoints_per_class`: optional JSON-encoded list of per-class keypoint
  counts for GroupPose-style heads. Readers must preserve zero-keypoint class
  slots because they define the class-to-keypoint schema.
- `pose_input`: optional input-stage contract. `"person_crop"` means the graph
  consumes one already-extracted person crop rather than a full image and does
  not contain a detector. HRNet runtime exports require this value.

Classification runtime exports write the family's eval pipeline as flat
metadata keys, so exported-backend `predict()` and `val()` reproduce the native
model's preprocessing and the logits stay bit-identical:

- `crop_pct`: float center-crop ratio. The pre-crop resize target is
  `floor(imgsz / crop_pct)`. Readers default to `0.875` when the key is absent.
- `interpolation`: the model's resize filter, as in the checkpoint key above
  (`"bilinear"`, `"bicubic"`, `"nearest"` or `"bilinear_no_antialias"`).
  Readers default to `"bilinear"` when the key is absent and reject other
  values.
- `norm_mean`, `norm_std`: optional JSON-encoded RGB lists in `[0, 1]` scale,
  written by families whose normalization is not ImageNet (CLIP, SigLIP2, PE,
  ViT). Readers default to the ImageNet statistics.
- `resize_mode`: optional `"center_crop"` (default) or `"stretch"` (square
  resize without a crop; SigLIP2, PE).

Exports written before `norm_mean` / `norm_std` / `resize_mode` existed keep
their family's native values through a reader-side fallback.

QNN exports embed an ONNX Runtime EPContext and flat metadata in the
`.onnx` file. The graph has a static input shape. The exporter writes
`format="qnn"`, `input_layout` (`nhwc` by default, or `nchw`), `qnn_target`
(canonical chip name), `qnn_soc_model`, `qnn_htp_arch` (empty for automatic
selection), and matching `precision` and `qnn_precision` values (`fp16`,
`w8a16` or `w8a8`). The loader uses the graph and metadata to distinguish these
files from portable ONNX exports. Renaming a file does not change its
backend. See [QNN export](qnn.md) for target names and precision rules.

W8A8 detection exports for YOLO9, YOLO9-E2E, YOLO-NAS, PP-YOLOE and PicoDet use the
[raw-head contract](adr/0034-npu-raw-head-export-contract.md). The flat ONNX
keys `output_layout`, `reg_max` and `grid_cell_offset` contain scalar strings.
`strides`, `output_names` and `output_windows` are JSON strings. The runtime
checks the layout against the family and task, orders tensors by name and
decodes before applying the normal detection parser. PP-YOLOE lists strides
in descending order. YOLO9-E2E exports the one-to-one head using the YOLO9
layout. RF-DETRn W8A8 retains its separate box and logit outputs.

ExecuTorch exports write the flat metadata to a required
`<program>.pte.json` sidecar. The v1 contract is CPU, FP32, batch 1, and a
fixed input canvas. It additionally requires:

- `executorch_version`: installed ExecuTorch package version used to export.
- `executorch_delegate`: `"xnnpack"`.
- `executorch_delegate_partitions`: positive number of XNNPACK delegate calls
  retained in the lowered edge program.

The loader rejects a sidecar that claims another delegate, dynamic shapes, or
non-FP32 precision. A `.pte` is backend-specific and is not a native PyTorch
checkpoint.

MNN exports write the flat metadata to a required `<model>.mnn.json` sidecar.
The v1 contract uses CPU, FP32 and a fixed NCHW input shape. LibreYOLO26
supports detection, segmentation, pose, oriented boxes and classification.
Its loader reads pose metadata and classification evaluation settings from the
sidecar. Other supported families remain detection-only. The sidecar also requires:

- `mnn_version`: installed MNN package version used to export.
- `mnn_backend`: `"cpu"`.
- `mnn_input_names`: ordered non-empty input-name list (one image input in v1).
- `mnn_output_names`: ordered non-empty output-name list.
- `mnn_input_shape`: four positive integers in `[batch, channels, height, width]`
  order.
- `mnn_batch`: fixed artifact batch, equal to `mnn_input_shape[0]`.

The loader rejects dynamic, non-FP32, unsupported task or family, or
inconsistent shape metadata. A `.mnn` artifact is backend-specific and is not
a native PyTorch checkpoint. DEIMv2 converts, reloads, runs, and preserves
public post-NMS detections in the MNN end-to-end test, but its shared ONNX
intermediate has incomplete query-level score parity.

For ONNX YOLO9 detection exports with `nms=true`, output `0` / `output` is the
standalone post-NMS tensor using the export-time `nms_conf`, `nms_iou`, and
`max_det` values. When `nms_raw_output=true`, output `1` / `raw` is reserved for
LibreYOLO backends so they can apply native original-canvas clipping and runtime
`predict(conf=..., iou=..., max_det=...)` semantics. Third-party consumers that
want graph-embedded NMS should use the first output.

YOLO9-family runtime exports also write the checkpoint's `letterbox_pad`
(`"topleft"` or `"center"`). LibreYOLO backends use it to letterbox inputs,
map boxes and keypoints back to the original canvas, and build validation
preprocessing; INT8 calibration and DeepStream `symmetric-padding` follow it
too. Artifacts without the key, including every export written before it
existed, use top-left. Backends reject any other value. Consumers of the
embedded-NMS output must undo the same pad.

## Quantized Checkpoints

Quantized models add one optional flat key, `quant`: a small manifest dict
(`schema`, `recipe`, `keep_high_precision`, `execution`, calibration
provenance, `module_count`, `state`). FP8 manifests may additionally carry
`fp8_tensorwise_weights`, an exact list of `QuantLinear` module names whose
weight scale is tensorwise rather than per-output-channel. Loaders that see
`quant` rebuild the quantized module structure and scaling policy before
`load_state_dict`. See `quantization.md`.

`state` distinguishes the two artifact forms:

- `"prepared"` (default): fp32 master weights plus `_q_*` scale buffers.
  Trainable (QAT/QAD). Readers without quantization support may ignore the
  `quant` key and load the masters as a float model.
- `"finalized"`: crystallized deployment form written by
  `export(format="pt")`. Masters are stripped; per quantized module the
  state dict instead carries:
  - int8: `weight_packed` (int8, original weight shape) and `_q_w_scale`
    (fp32 per-channel). Dequant: `weight_packed * scale`. Activation range
    buffers (`_q_act_lo`/`_q_act_hi`/`_q_calibrated`) are retained.
  - fp8: `weight_packed` (float8_e4m3fn, original weight shape) and
    `_q_w_scale` (fp32, one entry per output channel). Modules listed in
    `fp8_tensorwise_weights` repeat one tensorwise scale in every entry so the
    state-dict tensor shape remains stable. Dequant: `weight_packed * scale`.
  - w4a16 / w4a8: `weight_packed` (uint8, two 4-bit codes per byte, low
    nibble first; code = q + 8) and `_q_w_gscale` (fp32, [out, ngroups],
    group 128 along in_features). int2: four 2-bit codes per byte
    (code = q + 2), group 64.
  - nvfp4: `weight_packed` (uint8, [out, ceil(in/16)*8], two 4-bit codes
    per byte, low nibble first; code = sign<<3 | E2M1 level index),
    `weight_block_scale` (float8_e4m3fn, [out, ceil(in/16)]), and
    `_q_w_amax` (fp32 per-tensor amax). Effective block scale:
    `block_scale * amax / (448 * 6)`.
  - mxfp4: `weight_packed` as nvfp4 but 32-element blocks, and
    `weight_block_exp` (int8, [out, ceil(in/32)]) storing the power-of-two
    block exponent. Effective block scale: `2 ** exponent`.
  The manifest records `remainder` (`"fp16"` or `"fp32"`) for the
  non-quantized tensors. Unpacking reproduces the fake-quant simulation bit
  for bit, so finalized inference matches prepared inference exactly on the
  finalizing device. This layout is the stable contract for external
  exporters and runtimes.

## Loading Safety

LibreYOLO opens every `.pt` file with PyTorch's safe loader
(`torch.load(..., weights_only=True)`). The `LibreYOLO()` factory, the
model-family classes, `train(resume=...)` and its `best.pt`/`last.pt` reads,
the Hugging Face loader and the backbone loaders go through
`libreyolo.utils.serialization.load_untrusted_torch_file`. A few readers of
auxiliary weights (ReID, weight averaging, generation models, pretrained
backbone downloads) call `torch.load(..., weights_only=True)` directly.

A file can only hold tensors, plain containers and numbers, plus two inert
types real checkpoints carry: `argparse.Namespace` (upstream RF-DETR) and
`pathlib` paths (training checkpoints written before paths were saved as
text). `load_untrusted_torch_file` allows those two only for a file that
holds one, and only while it loads it; PyTorch's own safe-globals list is left
as it was, and an ordinary load never touches it. Anything else is refused, so
opening a file does not unpickle arbitrary objects from it.
Checkpoints write their config as plain data: paths as text, NumPy numbers and
arrays as Python numbers and lists, enum members as their value.

The loader raises `CheckpointLoadError` (a `pickle.UnpicklingError`). Callers
above it, such as the `LibreYOLO()` factory, may wrap it in a `RuntimeError`
that keeps it as the cause.

Limits:

- The protection is PyTorch's. PyTorch before 2.10, and 2.14, have known bugs
  that let a crafted file run code or read local files even in this mode
  (CVE-2025-32434, CVE-2026-24747, GHSA-v32g-mr63-3j83).
  `load_untrusted_torch_file` warns once per process on those versions. Use
  PyTorch 2.15 or newer for files you do not trust.
- A training checkpoint written by an earlier version is refused when its
  settings held NumPy values or other objects (for example
  `lr0=np.float64(0.001)`). If you trust the file, register the types it needs
  with `torch.serialization.add_safe_globals([...])` before loading it; new
  checkpoints do not need this.
- PyTorch's list of allowed types is one per process. While a file that needs
  the two inert types is loading, other `torch.load(weights_only=True)` calls
  in the same process accept them too, and a process forked at that moment
  keeps them allowed.
- A TorchScript export (`.torchscript`) is a program that `torch.jit.load`
  runs, and it has no safe mode. Only open TorchScript files you trust.
- Some families run code from what they load by design: VLMs that need
  `trust_remote_code` run the Python modules of a local model directory, and
  the external 3D runtimes (DetAny3D, MoOD3D, WildDet3D) hand their config
  and checkpoint files to the upstream project's own loader. Only point those
  at sources you trust.

A unit test opens a file that would run code when unpickled through the
`LibreYOLO()` factory and the main model-family classes, and an AST check
fails CI on any `torch.load` or `load_state_dict_from_url` call in
`libreyolo/` without `weights_only=True`.

## Training Checkpoints

Trainer checkpoints use the same required metadata core and may also contain
flat training/resume fields:

```python
{
    "model": state_dict,
    "...": "all required v1.0 metadata",
    "epoch": 42,
    "optimizer": optimizer_state_dict,
    "config": {...},
    "loss": 1.23,
    "best_metric_key": "metrics/mAP50-95",
    "best_metric_value": 0.51,
    "best_epoch": 39,
    "is_ema_weights": True,
    "train_model": raw_state_dict,
    "ema": ema_state_dict,
    "ema_updates": 12345,
}
```

`is_ema_weights` declares whether the top-level `model` is EMA-smoothed. When
EMA is enabled, `train_model`, `ema`, and `ema_updates` preserve resume state.
Published inference weights should be lean checkpoints and should not include
optimizer, epoch, config, loss, or EMA resume state unless intentionally
distributed as training checkpoints.

For release compatibility, readers accept legacy best-metric aliases such as
`best_mAP50_95`, `best_mAP50`, `best_metric`, and `best_metric_name`.

Custom-fitness training writes optional `fitness_source: "callback"` and
`best_metric_key: "fitness/custom"` in its training and averaged checkpoints.
`best_metric_value` and the legacy `best_mAP50_95` / `best_metric` aliases then
contain the custom score, while `best_mAP50` remains the validation mAP50 at
the selected epoch. The marker stores no callback code or state. Such files
can be loaded for inference or as weights for a new run, but cannot resume
training; neither can a default checkpoint resume with a custom scorer.
Absent `fitness_source` preserves the existing checkpoint/resume contract.

## External Snapshot Exception

The schema above governs LibreYOLO-authored `.pt` checkpoints. It does not
rename or wrap multi-file upstream snapshots used by separate model tiers.

LibreMODUS size `14b-a7b` is one such explicit exception. The alias
`libremodus-14b-a7b` resolves through `LibreVLM(...)` to a directory containing
the pinned upstream safetensors, configs, and tokenizer files. LibreYOLO neither
adds v1.0 metadata to that directory nor republishes it as a `.pt` file. A local
FP8 cache is an internal sharded safetensors derivative keyed by source and
recipe; it is not an official checkpoint and must not be uploaded.

Before dispatch, the LibreMODUS loader validates all required files and checks
that the rebuilt tokenizer length exactly matches the row count of
`language_model.model.embed_tokens.weight`. That tensor is authoritative
because the released `llm_config.json` retains the smaller base-vocabulary
value.

See [`nomenclature.md`](nomenclature.md) and
[`libremodus.md`](libremodus.md).

## Legacy And Foreign Weights

New LibreYOLO writers validate strictly and must emit v1.0 metadata.

When metadata is missing or incomplete:

- Legacy LibreYOLO-looking checkpoints load through the compatibility path with
  a warning and conversion instructions.
- Foreign upstream checkpoints are not loaded by `LibreYOLO(...)` as LibreYOLO
  checkpoints. Convert them with the appropriate `weights/convert_*.py` script
  before loading.

### RF-DETR COCO normalization

Upstream RF-DETR checkpoints expose a 91-output `class_embed` head
(`raw_nc = 90`, COCO's 90 classes + background). Auto-conversion normalizes a
*COCO* RF-DETR to LibreYOLO's COCO-80 convention (`nc = 80`, with the COCO
remap applied at post-process). A checkpoint is treated as COCO when it:

- carries exactly 80 names, **or**
- declares an explicit class count of 80 (`nc` / `args.num_classes`), **or**
- has a `coco` dataset hint, **or**
- has **no** class or dataset metadata at all — a bare upstream state-dict is
  the canonical Roboflow COCO-pretrained checkpoint (the only metadata-less
  91-output RF-DETR in distribution).

A genuine custom 90-class RF-DETR is preserved as `nc = 90`. It is identified
by a `names`/`class_names` list, an explicit non-80 class count, or a non-COCO
dataset hint (e.g. `args.dataset_file`), so the bare-checkpoint COCO fallback
does not fire for it. Empty dataset placeholders (`""`, `{}`, `[]`) are ignored
when deciding whether a dataset hint is present.

An empty class-name container alone does not establish COCO identity: an
otherwise ambiguous 90-class checkpoint retains `nc = 90`. After resolving
the class count, empty top-level names can use nested `args.class_names` or
`hyper_parameters.class_names` only when their length matches that count.
Nested fallback labels cannot establish a different class space. When metadata
establishes COCO identity but names are empty, wrapping supplies COCO-80 labels.

Schema helpers live in `libreyolo/utils/serialization.py`:

```python
wrap_libreyolo_checkpoint(...)
unwrap_libreyolo_checkpoint(...)
validate_checkpoint_metadata(...)
```

### Optional LibreGen runtime

The `generate` task reserves the suffix `-generate`. `LibreGen` weights are
pipeline directories, not schema-v1 `.pt` files: the upstream `diffusers`
folder with `model_index.json`, pinned to a Hub commit and never converted.
A local directory loads when the pipeline class in its `model_index.json`
matches a registered family. A LibreYOLO contract file for fine-tunes is not
defined yet. See `docs/libregen.md` and ADR 0030.

The `generate3d` task reserves the suffix `-generate3d`. Its first family,
Speridlabs Idol, loads the upstream snapshot directory unchanged:
`config.json` (with `image_encoders`, `denoiser`, `decoder` and
`decoder_gs`) next to `denoiser.safetensors`, `decoder.safetensors`,
`decoder_gs.safetensors` and `birefnet.safetensors`, pinned to a Hub commit.
TripoSplat loads its snapshot the same way, keeping the upstream folders:
`diffusion_models/triposplat_fp16.safetensors`,
`vae/triposplat_vae_decoder_fp16.safetensors` and
`background_removal/birefnet.safetensors`; its network configuration is
upstream's, fixed in code. TRELLIS loads upstream's layout too:
`pipeline.json`, then for each of the four networks it uses a
`ckpts/<name>.json` config next to `ckpts/<name>.safetensors`, plus
`birefnet.safetensors`. See ADR 0031.

LGM loads upstream's `model_fp16_fixrot.safetensors` unchanged, with
`birefnet.safetensors` next to it; its multi-view stage is upstream's
diffusers folder (`unet/`, `vae/`, `text_encoder/`, `tokenizer/`,
`image_encoder/`, `feature_extractor/`, `scheduler/`), from LibreYOLO's
mirror or an `imagedream/` subfolder. See ADR 0031.

### Optional LibreVLA runtime

The `act` task reserves the suffix `-act`. `LibreVLA` checkpoints are
directories, not schema-v1 `.pt` files: the upstream policy files, the saved
pre and post processor pipelines, and `libreyolo_vla.json` (schema 1) with
`family`, `size`, `base_repo`, `base_revision`, `data`, `fps`, `cameras`,
`action_names`, `state_names`, `chunk_size` and `libreyolo_version`. The
base snapshot is pinned to a Hub commit and never converted. Policies trained
without a base snapshot store null `base_repo` and `base_revision` and load
from the saved policy directory. See
`docs/librevla.md` and ADR 0028.

### Optional WildDet3D runtime

The `detect3d` task reserves the suffix `-detect3d`. The initial
`LibreWildDet3D` sibling adapter accepts an unchanged upstream full checkpoint,
either as a local path or from the pinned `LibreYOLO/LibreWildDet3D` mirror.
The mirrored artifact preserves the upstream filename and serialization and is
verified by SHA-256. It does not use schema-v1 metadata, attempt conversion, or
route through the LibreYOLO factory.

### Optional 3D-MOOD runtime

`Libre3DMOOD` likewise accepts unchanged upstream full checkpoints outside
schema v1. Canonical mirror names are `Libre3DMOODt.pt` and
`Libre3DMOODb.pt`; the content retains the upstream serialization and is
verified against a pinned SHA-256. The sibling API requires an explicit size
when a local upstream filename is supplied and never routes the raw checkpoint
through `LibreYOLO(...)` or metadata conversion.

### RF-DETR optimizer group migration

RF-DETR merges equivalent AdamW parameter groups. New training checkpoints may
include `_rfdetr_param_indices` inside optimizer `param_groups`; these are original
parameter positions used to restore moments when group layouts change. They do
not change model weight keys or the required checkpoint metadata. Legacy
single-parameter optimizer groups remain supported. An ambiguous migration is a
fatal resume error, rather than an implicit optimizer reset. See
[RF-DETR training](rfdetr_training.md).
