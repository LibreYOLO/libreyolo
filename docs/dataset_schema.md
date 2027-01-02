# Dataset Schema

This is the dataset-file contract for canonical tasks in `libreyolo/tasks.py`.

Clean-room rule: use public dataset-format docs and YAML examples only. Do not
use third-party source code, tests, or converters.

## Common YAML

Applies to `detect`, `segment`, `pose`, and `obb`.

- `path`: optional dataset root.
- `train`: required for training.
- `val`: required for validation.
- `test`: optional.
- `names`: required list or integer-keyed class mapping. The keys of a
  mapping are class ids, zero-indexed and contiguous (`0..N-1`, in any
  order); a key may be an int or a string of decimal digits (`'0'`), and the
  loaded config returns the mapping with int keys in id order. Missing or
  extra ids (`{0: a, 2: c}`, `{1: a, 2: b}`), a bool, float or other non-digit
  key (`true: a`), and two keys for one id (`0` and `'0'`) raise `ValueError`
  when any dataset YAML is loaded, before the `nc` check
  (`parse_names_keys` in `libreyolo/data/utils.py`, which LibreDoctor shares).
  `names: {}` is a valid empty project.
- `nc`: optional integer; must equal the number of `names` when both are
  present. Loading any dataset YAML, for any task, raises `ValueError` when
  the two disagree in either direction, before a download starts and before
  `single_cls` or `classes` apply. The check also reads `2.0` and `'2'` as 2;
  a bool, negative, fractional, inf or nan `nc`, or a string that is not
  decimal digits (such as `'-2'` or `'2.0'`), raises `ValueError` as not a
  whole number of classes (`parse_nc` in `libreyolo/data/utils.py`, which
  LibreDoctor shares). This holds with or without `names`; without `names`,
  `nc: 0` also raises `ValueError`, since nothing else gives a class.
  `nc: 0` with `names: []` still loads, as an empty LibreLabel project, but
  cannot be trained. `nc` itself is passed on as written.
- `download`: optional; Python download scripts require explicit opt-in.
- `annotations`: optional mapping of split names to native COCO JSON files for
  detection, instance segmentation, and OBB.
- `channels`: optional, `1` or `3` (default). `1` trains a grayscale model;
  see [Grayscale input](#grayscale-input). `2` is reserved for event
  histograms with an `input_profile`.

`train`, `val`, and `test` may be image directories, image-list `.txt` files,
or lists of those values. Label paths follow:

```text
images/.../image.jpg -> labels/.../image.txt
```

Only the last directory named exactly `images` is replaced, so a dataset may
itself sit under another `images/` directory.

For native COCO JSON detection/instance-segmentation/OBB datasets, `annotations`
maps a split to the JSON file and the split path gives the image root:

```yaml
path: dataset
train: images/train
val: images/val
annotations:
  train: annotations/train.json
  val: annotations/val.json
```

When `names` is present, native COCO JSON category names must match the YAML
class names; those names define the model label IDs. Without `names`, COCO
category IDs are sorted and mapped densely to `0..N-1`.

Do not require `task` in dataset YAML. Explicit model/task selection wins.

### Grayscale input

`channels: 1` is the same key Ultralytics uses. Images stay ordinary files,
colour or gray: every image is converted to luma when it is read, for
training, validation and prediction, so no separate grayscale copy of the
dataset is needed. The image caches hold the decoded colour image, so RGB and
grayscale runs can share a dataset folder.

The model's input convolution is replaced with a one-channel convolution.
Starting from pretrained weights, its weights are the RGB weights summed.
For families that only divide by 255 this gives exactly the RGB model's
response to a gray image; for families with per-channel mean and std it is
a close starting point that training adapts. The checkpoint stores
`channels: 1`; loading it restores the one-channel model, and `predict()`
converts every input image to gray. Exports trace with a one-channel input,
so the exported graph consumes `(N, 1, H, W)` and its metadata carries
`channels: 1`. Preprocessing is otherwise the family's usual one, applied to
the gray plane. Runtimes outside LibreYOLO feed the luma plane
(`0.299 R + 0.587 G + 0.114 B`) with the family's scaling. Families that
divide by 255 take `gray / 255`. Families with per-channel mean and std take
the average of the three normalized planes, which is one mean and std: for
ImageNet statistics, `(gray / 255 - 0.4488) / 0.2260`.

Supported on LibreYOLO26, YOLO9 (and YOLO9-E2E, YOLO9-P2), YOLO7, YOLOX, YOLO-NAS,
RTMDet, PP-YOLOE, PicoDet, D-FINE, DEIM, DEIMv2, RT-DETR, RT-DETRv2,
RT-DETRv4, RF-DETR, EC and FOMO, for every task, training mode and export
format each family already supports.
A dataset declaring `channels: 3` cannot train a grayscale model; omit the
key to keep the model's channels.

Common label rules:

- one `.txt` label file per image;
- missing or empty label file means no objects;
- `class_id` is an integer in `0..nc-1`;
- coordinates are finite normalized floats in `[0, 1]`;
- coordinates are relative to original image width and height;
- rows contain no confidence or track id.

## detect

Canonical row, exactly 5 fields:

```text
<class_id> <cx> <cy> <w> <h>
```

`cx cy w h` is a normalized axis-aligned box. `w` and `h` must be positive.

### Prepared event histograms

YOLO9 and RF-DETR detection also accept `.npy` count planes with a required
`input_profile` mapping. Labels retain the detection format above. Layout,
polarity, normalization, accumulation duration and supported workflows are
specified in [Input profiles](input_profiles.md). RGB datasets omit the profile.

## segment

Polygon row:

```text
<class_id> <x1> <y1> ... <xN> <yN>
```

`N >= 3`. Coordinate count after `class_id` must be even. The polygon must be
non-degenerate.

A 5-field detection row is also accepted and represents a rectangular segment.

## semantic

Semantic segmentation pairs each image with a dense single-channel mask
(lossless format, typically PNG) instead of a `.txt` label file:

```text
images/.../image.jpg -> <masks_dir>/.../image.png
```

Dense targets (semantic masks, depth, flow, edge and normal maps, and the edge
and normal validity masks) replace only the last directory named exactly
`images`: folders such as `images_v2/` and file names such as
`images_0001.png` are kept as they are. A required target that resolves to the
image file itself is an error; an optional validity mask that does is ignored.
The depth, flow, edge and normal sections below follow this rule.

Mask rules:

- single channel; palette-mode PNGs are read as palette indices;
- each pixel value is a class ID in `0..nc-1`;
- pixel value `255` means ignore and is excluded from loss and metrics;
- mask resolution must equal the paired image resolution.

YAML adds two optional keys on top of the common contract:

- `masks_dir`: mask directory name substituted for the last `images`
  directory in each image path (default `masks`).
- `label_mapping`: `{source_id: train_id}` remap applied to mask pixel
  values at load time; unmapped source values become ignore. Train IDs must
  fall in `0..nc-1`.

When `masks_dir` is omitted, masks are rasterized at load time from YOLO
`segment` polygon labels resolved through the standard
`images -> labels` convention, and a `background` class is appended after
the object classes (`nc` grows by one).

Canonical loader: `libreyolo.data.SemanticDataset`.

## panoptic

Panoptic segmentation pairs each image with a dense segment-id map and a
per-image list describing each segment. LibreYOLO adopts the **COCO-panoptic
format** verbatim (`Panoptic Segmentation`, Kirillov et al., CVPR 2019); no
LibreYOLO-specific panoptic format exists, and none is needed.

### Segment-id PNG

One RGB PNG per image, same resolution as the image, where each pixel's colour
encodes the id of the segment it belongs to:

```text
segment_id = R + 256 * G + 256 * 256 * B
```

Every pixel belongs to exactly one segment; segments never overlap. Segment id
`0` (RGB black) is **VOID**: unlabeled pixels, excluded from the metric.

### Annotations JSON

```json
{
  "images":      [{"id": 139, "file_name": "000000000139.jpg", ...}],
  "annotations": [{"image_id": 139, "file_name": "000000000139.png",
                   "segments_info": [
                     {"id": 3226956, "category_id": 1, "area": 2840,
                      "bbox": [413, 158, 53, 138], "iscrowd": 0}]}],
  "categories":  [{"id": 1, "name": "person", "isthing": 1, "supercategory": "person"}]
}
```

- `annotations[].file_name` names the segment-id PNG inside `panoptic_dir`.
- `segments_info[].id` matches a value in the PNG.
- `iscrowd` marks group regions: they are never false negatives, and a
  prediction mostly covering one is not a false positive.
- **thing-vs-stuff is a per-category property.** `isthing` lives on
  `categories`, never on `segments_info`. The prediction payload
  (`libreyolo.utils.results.PanopticSegmentation`) may denormalize `isthing`
  onto each predicted segment for convenience; the category metadata stays the
  source of truth.

### Class ids

COCO-panoptic `category_id`s are the dataset's raw ids and are typically
non-contiguous (COCO runs 1..200 with gaps). LibreYOLO models predict
contiguous `0..nc-1`. Raw ids are remapped through the YAML `names` **by
category name**, the same rule the native COCO-JSON detect loader follows: when
`names` is present, it defines the label ids. A JSON category absent from
`names` is an error, not a silent drop, because it would otherwise score as a
permanent false negative.

### YAML

```yaml
path: coco
val: images/val2017
annotations:
  val: annotations/panoptic_val2017.json
panoptic_dir:
  val: annotations/panoptic_val2017   # the segment-id PNGs
names: {0: person, 1: bicycle, ..., 132: rug-merged}
```

`annotations` and `panoptic_dir` accept either a single path or a per-split
mapping.

### Validation

Panoptic Quality (`PQ = SQ x RQ`), computed at the ground-truth resolution and
averaged over the categories that appear, then split into `PQ_things` /
`PQ_stuff`. Matching is unique: a predicted and a ground-truth segment of the
same category match iff IoU > 0.5. See
`libreyolo/validation/panoptic_quality.py`.

Canonical loader: `libreyolo.data.PanopticDataset`.

## depth

Depth estimation pairs each image with a dense single-channel depth map instead
of a `.txt` label file:

```text
images/.../image.jpg -> <depths_dir>/.../image.png
```

Depth rules:

- single channel PNG/TIF or `.npy`;
- map resolution must equal the paired image resolution;
- values are plain depth in a dataset-consistent unit;
- `0`, negative, NaN, and inf mark invalid pixels and are excluded from loss
  and metrics.

YAML adds two optional keys on top of the common contract:

- `depths_dir`: depth directory name substituted for the last `images`
  directory in each image path (default `depths`).
- `depth_stem_suffix`: optional suffix appended to the image stem before
  depth extension lookup. When omitted, both same-stem files and the common
  `_depth` suffix are tried.
- `depth_mask_suffix`: optional suffix appended to the resolved depth stem to
  find a validity mask (default `_mask`). If the mask exists, mask values
  `<= 0`, NaN, and inf invalidate the corresponding depth pixels.
- `depth_scale`: divisor for integer-typed depth maps (default `256.0`, the
  common 16-bit PNG convention where stored value / 256 is the depth).

Float `.npy` maps are used as-is and do not apply `depth_scale`.

Canonical loader: `libreyolo.data.DepthDataset`.

## flow

Optical flow pairs consecutive frames of a sequence with a dense two-channel
displacement field instead of a `.txt` label file. Frames live in one folder
per sequence and are ordered by file name. The flow stored for a frame points
from that frame to the next one, so the last frame of a sequence has no flow
file:

```text
images/<split>/<sequence>/frame_0001.png -> <flows_dir>/<split>/<sequence>/frame_0001.flo
```

Flow rules:

- Middlebury `.flo` (default), KITTI 16-bit PNG (`flow_format: kitti`, three
  channels: `dx` and `dy` stored as `value * 64 + 2^15`, plus a valid bit) or
  `.npy` `(H, W, 2)` float32, selected by `flow_format`;
- field resolution must equal the paired frame resolution;
- values are pixel displacements on the frame canvas, `+x` right, `+y` down;
- non-finite values, KITTI invalid bits and an optional `<stem>_valid.png`
  mask next to the flow file (zero means invalid) exclude pixels from loss
  and metrics.

YAML adds two optional keys on top of the common contract:

- `flows_dir`: flow directory name substituted for the last `images`
  directory in each frame path (default `flows`).
- `flow_format`: `flo` (default), `kitti` or `npy`.
- `flow_valid_suffix`: suffix of the optional validity mask stored next to
  each flow file as `<stem><suffix>.png` (default `_valid`).

Validation reports `metrics/epe` (mean end-point error), `metrics/px1` and
`metrics/px3` (fraction of valid pixels under 1 and 3 px of error) and
`metrics/fl_all` (KITTI outlier rate); fitness is `metrics/px1`. See ADR 0032.

Canonical loader: `libreyolo.data.FlowDataset`.

## edge

Edge detection pairs each RGB image with a same-stem, single-channel lossless
map and an optional validity mask:

```text
images/val/scene.jpg -> edges/val/scene.png
                      -> masks/val/scene.png    # optional
```

Edge-map rules:

- the map is single-channel PNG/TIF (not an RGB visualization);
- map resolution must equal the paired image resolution;
- integer maps are divided by their dtype maximum; float maps must already be
  finite and in `[0, 1]`;
- `0` means non-edge and `1` means edge;
- optional mask pixels are valid when nonzero;
- resize uses nearest-neighbor interpolation for targets and masks;
- padded pixels are invalid and do not contribute to validation.

YAML keys:

- `edges_dir`: edge-map directory substituted for the last `images` directory
  (default `edges`);
- `edge_stem_suffix`: optional suffix appended to image stems;
- `edge_extension`: lossless target extension (default `.png`);
- `edge_invert`: set `true` when source maps store black edges over white;
- `masks_dir`: optional validity-mask directory substituted for the last
  `images` directory (default `masks`).

```yaml
path: edge-dataset
train: images/train
val: images/val
edges_dir: edges
masks_dir: masks
nc: 1
names: {0: edge}
```

Validation thins continuous predictions with four-direction gradient
non-maximum suppression. It reports ODS and OIS F-measures over a configurable
threshold sweep. Predicted and ground-truth pixels are matched one-to-one
within `edge_max_dist * image_diagonal`; the default normalized tolerance is
`0.0075`.

Canonical loader: `libreyolo.data.EdgeDataset`.

The loader is format-only: it does not download or redistribute benchmark
data. BIPED/BIPEDv2 and Berkeley's BSDS data are published for non-commercial
use, with additional terms on their official download pages. Users must obtain
those datasets from their publishers and comply with the applicable terms;
this generic schema does not relicense them:

- BIPED/BIPEDv2: <https://www.kaggle.com/datasets/xavysp/biped>
- BSDS500: <https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/grouping/resources.html>

## normal

Surface-normal estimation pairs each image with a same-stem three-channel
16-bit PNG, plus an optional same-stem validity mask:

```text
images/val/room.jpg -> normals/val/room.png
                     -> masks/val/room.png    # optional
```

Normal-map rules:

- the PNG is exactly three-channel `uint16`, with channels stored as RGB;
- map resolution must equal the paired image resolution;
- decode with `n = png / 65535 * 2 - 1`, then renormalize each vector;
- decoded vectors use LibreYOLO's OpenCV camera frame (`+x` right, `+y` down,
  `+z` into the scene) and face the camera;
- the optional mask is a single-channel PNG where nonzero means valid;
- when no mask exists, every finite, nonzero decoded vector is valid;
- invalid and padded target pixels are represented internally by `(0, 0, 0)`;
- resizing interpolates the three vector components bilinearly and then
  renormalizes; validity masks use nearest-neighbor interpolation;
- a horizontal flip also negates the x component.

YAML adds two optional keys on top of the common split contract:

- `normals_dir`: normal-map directory name substituted for the last `images`
  directory (default `normals`).
- `masks_dir`: optional validity-mask directory name substituted for the last
  `images` directory (default `masks`). Missing same-stem mask files mean that
  sample has no explicit mask.

```yaml
path: normal-dataset
train: images/train
val: images/val
normals_dir: normals
masks_dir: masks
nc: 1
names: {0: normal}
```

Validation reports mean and median angular error in degrees and the percentage
of valid pixels within 11.25, 22.5, and 30 degrees. Canonical loader:
`libreyolo.data.NormalDataset`.

## restore

Image restoration pairs each degraded input image with a clean RGB target image
instead of a `.txt` label file:

```text
inputs/.../image.jpg -> targets/.../image.jpg
```

Restore rules:

- input and target images are RGB-compatible image files;
- input and target resolution must match exactly;
- validation keeps native resolution and pads only enough to stack a batch;
- metrics are computed on the original image canvas;
- training applies coupled crop, horizontal flip, vertical flip, and 90-degree
  rotation to the input/target pair.

YAML adds these optional keys on top of the common split contract:

- `input_dir`: degraded-input directory name used in split paths
  (default `inputs`).
- `target_dir`: clean-target directory name substituted for `input_dir`
  (default `targets`).
- `target_stem_suffix`: optional suffix appended to the input image stem before
  target extension lookup.
- `target_stem_suffixes`: list form of `target_stem_suffix`.
- `degradation`: optional metadata label such as `deblur` or `denoise`.
- `dataset`: optional dataset/provenance label such as `GoPro`.
- `mask_dir`: same-stem binary-mask directory required by LibreLaMa validation.
  It substitutes for the `input_dir` path component while preserving the
  split, subdirectories, and file stem. Each mask must share its source
  image's canvas; zero means preserve and every nonzero pixel means fill.

The class-like YAML fields are schema placeholders: use `nc: 1` and
`names: {0: image}`. Restore models expose `Results.restored`, not detections.

Canonical loader: `libreyolo.data.RestoreDataset`.

## matte

Background removal / dichotomous segmentation pairs each RGB image with a
single-channel ground-truth alpha matte (0 = background, 255 = foreground)
sharing the same stem:

```text
images/subject.jpg -> mattes/subject.png
```

Two layouts are accepted:

- **Directory**: a root containing `images/` and a matte directory, auto-detected
  among `mattes/`, `matte/`, `gt/`, `masks/`, `mask/`, `alpha/`. Pass the root as
  `data=`.
- **YAML**: `path` (root), plus per-split `val_images` / `val_mattes` (and
  optional `train_images` / `train_mattes` for a future fine-tune), each a
  directory relative to `path` or absolute.

Matte rules:

- the matte is grayscale; values are read as alpha in `[0, 1]` (`/255`);
- a matte is resized to the prediction canvas with bilinear interpolation when
  the shapes differ;
- metrics are MAE and S-measure (Fan et al., ICCV 2017), computed on the
  original image canvas; best-checkpoint fitness is S-measure.
- trimap-guided families may accept `trimap_dir=` at validation time, with one
  `0/128/255` guide per image stem. `LibreViTMatte.val(...,
  trimap_dir=path)` uses those guides. When the directory is omitted,
  `trimap_radius=15` is the default: alpha values >= 0.5 form a binary
  foreground, which is eroded and dilated by that fixed radius to derive the
  known-foreground, unknown, and known-background regions.

The class-like YAML fields are schema placeholders: use `nc: 1` and
`names: {0: matte}`. Matte models expose `Results.matte`, not detections.

Validation is inference-only in v1 (matte training/fine-tuning is a documented
follow-up). Canonical pair resolver: `libreyolo.data.matte_dataset.resolve_matte_pairs`.

## ocr

OCR pairs each image with located text regions and their transcripts. Labels
are one JSONL file per split, one JSON object per image:

```text
images/val/receipt.jpg -> labels/val.jsonl
```

```json
{"image": "receipt.jpg", "regions": [{"polygon": [[10, 12], [118, 14], [117, 40], [9, 38]], "text": "TOTAL 12.50"}]}
```

OCR rules:

- `polygon` is a 4-point quad `[[x, y] x 4]` in absolute pixel coordinates,
  ordered top-left, top-right, bottom-right, bottom-left;
- regions with unreadable text use `"text": "###"` (the ICDAR don't-care
  convention): they are excluded from recognition scoring, and predictions
  overlapping them are ignored (not penalized) in detection matching;
- metrics are detection hmean (IoU > 0.5 one-to-one polygon matching),
  end-to-end F1 (IoU > 0.5 AND exact transcript after NFKC normalization and
  whitespace removal; case-sensitive), and 1-NED (normalized edit distance)
  on matched pairs; best-checkpoint fitness is end-to-end F1.

Two layouts are accepted:

- **Directory**: a root containing `images/<split>/` and `labels/<split>.jsonl`.
  Pass the root as `data=`.
- **YAML**: `path` (root), plus optional `images` / `labels` directory names.

The class-like YAML fields are schema placeholders: use `nc: 1` and
`names: {0: text}`. OCR models expose `Results.ocr`, not detections.
Document models may also fill two prediction-side extras on `Results.ocr`:
`labels` (per-region layout category, `None` for line-level OCR) and
`markdown` (the whole page as text, `""` when absent; a page-text-only
prediction has zero regions). Validation scores regions only.

Validation is inference-only in v1 (OCR training is out of scope). Canonical
sample resolver: `libreyolo.data.ocr_dataset.resolve_ocr_samples`.

Predictions may carry two optional extras on `Results.ocr`: `labels`, one
layout class per region (for example `text`, `table`, `display_formula`), and
`markdown`, the page-level document the regions assemble into. Line-level OCR
families leave them as `None` and `""`. Validation ignores both; block-level
parsers are scored against ground truth whose regions are blocks.

## pose

YAML adds:

- `kpt_shape`: required, `[K, 2]` or `[K, 3]`;
- `flip_idx`: optional integer permutation of `0..K-1`;
- `kpt_names`: optional. A mapping keyed by class index or class name, each
  value a list of keypoint names. A listed class uses only the first
  `len(names)` keypoint rows, `[]` (or an empty value) declares a class without
  keypoints, and unlisted classes use all `K` rows. A class may be listed once,
  and a string key matches a class name before it is read as an index.
  Consumed by RF-DETR pose training, whose GroupPose head sizes a keypoint
  group per class. Rows are still `K` wide: pad unused keypoints with `0 0 0`.
  `flip_idx` stays one permutation of all `K` rows, so it must not swap a
  class's used rows with rows past its count. Multi-class pose needs `names`.
  Pose validation reports keypoint mAP, which skips instances without
  keypoints, so a class declared with `[]` is predicted but not scored, and
  does not influence `best.pt` selection.

Label row:

```text
<class_id> <cx> <cy> <w> <h> <k1x> <k1y> [<k1v>] ... <kKx> <kKy> [<kKv>]
```

Field count is exactly `5 + K * D`, where `D` is the second `kpt_shape` value.
Keypoint `x y` values are normalized. Visibility `v`, when present, is `0`,
`1`, or `2`. A row that does not match is skipped on its own, the rest of the
file is kept, and the loader warns with the label file, the line number and
the reason.

## obb

Row, exactly 9 fields:

```text
<class_id> <x1> <y1> <x2> <y2> <x3> <y3> <x4> <y4>
```

The four points are normalized image coordinates in `[0, 1]` and form a
non-degenerate oriented rectangle. No angle is stored in the label file.

The canonical parser is strict by default and rejects out-of-range
coordinates. Dataset and validation ingestion may clip coordinates to `[0, 1]`
for otherwise valid crop-boundary labels, then still reject degenerate boxes.

Parsing is task-aware: 9 fields mean `obb` only in `obb` mode; in `segment`
mode they may be a 4-point polygon.

Canonical row parser: `libreyolo.data.parse_yolo_obb_label_line`.

Internal OBB geometry: parse normalized corners and convert them to canonical
`xywhr`. The angle is in radians and represents rotation of the width side
around the box center. Model families may adapt that canonical geometry to
their own training tensors, but public results should expose OBB detections as
`xywhr, conf, cls` rows.

YOLO9 OBB currently uses a family-private training adapter that stores targets
as `class, x1, y1, x2, y2, angle`, where `xyxy` is a horizontal proxy box for
assignment and DFL, and `angle` is trained with a separate periodic loss. Do
not treat that proxy tensor as the general OBB contract for other families.

Native COCO JSON OBB loading accepts annotations in this priority order:

- `obb: [x1, y1, x2, y2, x3, y3, x4, y4]` pixel-space corners;
- `obb: [cx, cy, w, h, angle]`, with `angle` in radians;
- COCO `segmentation` polygon/RLE, refit to a minimum-area rectangle;
- COCO `bbox: [x, y, w, h]`, interpreted as an axis-aligned rectangle and
  canonicalized to LibreYOLO `xywhr`.

Mosaic and mixup are disabled for OBB training until corner-aware OBB
augmentation is implemented.

## classify

Classification uses an ImageFolder-style directory tree, not label files:

```text
dataset_root/
  train/
    class_a/*.jpg
    class_b/*.jpg
  val/
    class_a/*.jpg
    class_b/*.jpg
```

`train/` is required for training and defines the class-to-index mapping by
sorted folder name. `val/` is required for validation. `test/` may be present
but is not used by the default train/val commands. Non-training splits must
contain the same class folder names as the expected train/checkpoint class set.
Supported image extensions are defined in
`libreyolo.data.classify_dataset.IMAGE_EXTENSIONS`.

## gaze

No LibreYOLO training or validation dataset-file contract is implemented for
`gaze`.

## point

`point` is currently a model-output task, not a canonical dataset-label schema.
Point model families may adapt existing labels internally, for example by
deriving object centers from YOLO box rows, but a point-only text label format
is not defined in this document yet.

## 3D detection (inference-only integration)

`detect3d` currently has no LibreYOLO dataset loader, trainer, or validator.
Ordinary 2D YOLO labels do not encode 3D calibration or cuboids and must not
be treated as 3D ground truth. `LibreWildDet3D.val()` and
`Libre3DMOOD.val()` raise explicitly;
evaluation uses the upstream benchmark configurations and data terms.
Inference takes an RGB image, original-image 3x3 camera calibration, prompts,
and optionally a nonnegative depth array in metres with shape `(H, W)`.
No benchmark images or dataset auto-download routes are bundled.

`Libre3DMOOD` accepts text prompts only and predicts metric depth internally;
it does not take a user-supplied depth map. Its predicted depth is an output,
not 3D supervision or a validation target.

## Albedo

An albedo dataset pairs RGB photographs with floating-point linear-RGB diffuse
reflectance arrays. Use the standard split keys:

```yaml
path: /path/to/dataset
train: images/train
val: images/val
input_dir: images
albedo_dir: albedo
```

Each `images/<split>/<name>.<image extension>` pairs with
`albedo/<split>/<name>.npy`. The NPY array is `(H,W,3)`, floating-point, finite,
in `[0,1]`, and has the same dimensions as its image. Values are linear RGB;
8-bit preview PNGs and sRGB values are not accepted as quantitative targets.
The folder-name overrides must each be one directory component. No dataset
script or download runs unless the existing `allow_download_scripts` option
explicitly permits it.

Validation uses the selected square canvas and reports per-image linear-RGB
PSNR and SSIM. The first model family is Marigold V2; its initial integration
supports inference and validation, not training. See ADR 0026.
