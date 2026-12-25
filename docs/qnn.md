# Qualcomm QNN (Hexagon NPU) export

LibreYOLO can ahead-of-time (AOT) compile models into Qualcomm QNN `EPContext`
`.onnx` binaries via ONNX Runtime's plugin QNN Execution Provider
(`onnxruntime>=1.24.1` + `onnxruntime-qnn>=2.0.0`) and reload them directly
through `LibreYOLO(path)` (`QnnBackend`).

A Qualcomm device is not required to export or validate numerical parity:
`onnxruntime-qnn` ships Qualcomm's Hexagon HTP offline compiler and host
simulator on Linux and Windows x86_64, producing the exact precompiled context
binary that executes on-device on Snapdragon and Dragonwing Hexagon NPUs.

## Licensing boundary

LibreYOLO's QNN export and runtime integration is MIT. It was implemented
clean-room against LibreYOLO's exporter/backend contracts, Microsoft ONNX
Runtime's public QNN Execution Provider plugin documentation, and Qualcomm
QAIRT Hexagon HTP SoC reference documentation. No Ultralytics source code was
inspected or used.

`onnxruntime-qnn` is installed separately as an optional dependency via
`pip install "libreyolo[qnn]"` and is governed by its own package and Qualcomm
runtime license terms. LibreYOLO does not bundle or redistribute QNN libraries.

## Install and platform support

```bash
pip install "libreyolo[qnn]"
```

On slim Debian or Ubuntu images, install `libatomic1` if the QNN runtime
cannot load `libatomic.so.1`.

For RF-DETR export, install `libreyolo[qnn,rfdetr]`. You can inspect
`libreyolo formats --family rfdetr` before installing the model dependencies.

| Platform | Wheel availability | Capabilities |
| --- | --- | --- |
| Linux x86_64 (glibc >= 2.35, e.g. Ubuntu 22.04+) | `onnxruntime-qnn` PyPI wheel | AOT compile for all 13 targets + host HTP simulator inference (`QnnBackend`) |
| Windows x86_64 | `onnxruntime-qnn` PyPI wheel | AOT compile for all 13 targets + host HTP simulator inference (`QnnBackend`) |
| Windows ARM64 (Snapdragon X / X2) | `onnxruntime-qnn` PyPI wheel | AOT compile + native Hexagon HTP NPU execution |
| Linux ARM64 (Dragonwing IQ / RB3 Gen 2 / VENTUNO Q) | `onnxruntime-qnn` / QAIRT runtime | Native Hexagon HTP NPU execution |
| macOS | Not published upstream | Export and inference fail fast with a clear message |

`libreyolo[all]` intentionally excludes `qnn` because `onnxruntime-qnn` does
not publish macOS wheels and requires `manylinux_2_35` on Linux x86_64. Install
`libreyolo[qnn]` explicitly on supported platforms.

## Export and predict

Use Python 3.11+ on a supported platform. Choose the chip you will deploy to.
Without calibration arguments, targets with FP16 support use FP16.

```python
from libreyolo import LibreYOLO

model = LibreYOLO("LibreYOLO9t.pt")
artifact = model.export(format="qnn", name="Snapdragon 8 Elite")
results = LibreYOLO(artifact)("image.jpg")
```

```bash
libreyolo export model=LibreYOLO9t.pt format=qnn name=sm8750
libreyolo predict model=weights/LibreYOLO9t_79_fp16_qnn.onnx source=image.jpg
```

Automatic filenames include the canonical target and precision. Exporting for
a second chip preserves the first file. Use the returned path in Python or
read `output_path`, `target` and `precision` from CLI `--json` output.

### Calibrate a smaller model

Pass a dataset YAML with representative training images for W8A16. Keep
evaluation images separate. The following example uses a detector on a
Dragonwing RB3 Gen 2.

```python
model = LibreYOLO("LibreYOLO9t.pt")
artifact = model.export(
    format="qnn", name="qcs6490", quantize="w8a16", data="train.yaml",
    verify=True, verify_input="held-out.jpg",
)
metrics = LibreYOLO(artifact).val(data="validation.yaml", batch=1)
```

```bash
libreyolo export model=LibreYOLO9t.pt format=qnn name=qcs6490 quantize=w8a16 data=train.yaml verify=true verify_input=held-out.jpg
```

### Try 8-bit activations

For supported detectors, `quantize="w8a8"` or `quantize=8` selects signed
8-bit weights and unsigned 8-bit activations. The existing `int8=True`
shorthand still selects W8A16 when used alone. Start with FP16 or W8A16
when accuracy matters. Check W8A8 on your own held-out images before
deploying it.

```python
artifact = model.export(
    format="qnn", name="sm8750", quantize="w8a8", data="train.yaml",
    verify=True, verify_input="held-out.jpg",
)
runtime = LibreYOLO(artifact)
results = runtime("image.jpg")
```

```bash
libreyolo export model=LibreYOLO9t.pt format=qnn name=sm8750 quantize=w8a8 data=train.yaml verify=true verify_input=held-out.jpg
```

W8A8 detection is available for YOLO9 and YOLO9-E2E (t, s, m, c),
YOLO-NASs, PP-YOLOEs and PicoDet-l on HTP v68 and newer. RF-DETRn
requires HTP v69 or newer. For example, use `LibreYOLO9E2Es.pt` in the
same export call to select the one-to-one detection head.

The CNNs return two tensors per feature level, six tensors in total
or eight for PicoDet. The backend reconstructs boxes and class scores
on the host using the
[raw-head contract](adr/0034-npu-raw-head-export-contract.md). A single
8-bit scale for both pixel coordinates and probabilities would erase
confidence differences. RF-DETRn keeps its separate boxes and logits.

RF-DETRn W8A8 is mixed precision. The DINOv2 patch embedding, the
residual stream (residual adds, layer scales, LayerNorms and the output
norms), the decoder and the heads keep 16-bit activations. The backbone
linears, attention, MLPs, the projector and the query selection use 8-bit
activations. Convolution, linear and MatMul weights stay 8-bit. See
[W8A8 detection checks](#w8a8-detection-checks) for the measurements.

### Verify a detector before deployment

`verify=True` reloads the compiled file and runs the same image through the
native detector and QNN at confidence 0.25. It matches boxes one-to-one by
class and IoU of at least 0.5. At least 80% of the larger detection count
must match. If the native detector finds nothing, choose a local image
containing your classes with `verify_input`. The default is the bundled
sample image. A failed check leaves any previous export in place.

On x86 this runs on the HTP simulator. This single-image check can catch a
broken export. Measure accuracy separately with `.val()` on a held-out split
and test the artifact on the deployment hardware before shipping.

### Selecting the runtime execution device

`QnnBackend` defaults to the Hexagon HTP NPU (`device="auto"`, `"htp"`, or
`"npu"`). You can also select `"cpu"` or `"gpu"` when supported by your
`onnxruntime-qnn` build:

```python
qnn_model = LibreYOLO(artifact, device="htp")
```

`LibreYOLO(path)` also detects renamed QNN EPContext `.onnx` files (including
Qualcomm AI Hub `precompiled_qnn_onnx` downloads) by scanning for `EPContext`
and QNN markers without loading the full context binary into memory.

### Run the compiled context on Qualcomm AI Hub

With the optional `qai-hub` Python SDK configured, prepare a batch-one model
for a device with the matching chip. This example targets the Galaxy S25.

```python
from libreyolo import LibreYOLO

artifact = LibreYOLO("LibreYOLO9t.pt").export(format="qnn", name="sm8750")
runtime = LibreYOLO(artifact)
bundle, inputs = runtime.prepare_aihub("image.jpg", output_dir="workbench")
```

This step runs locally. It writes a new directory ending in `.onnx` that
contains `model.onnx` and `model.bin`. It preserves the exact compiled
context bytes and the original export. The bundle is for Workbench.
Continue to load the original file for LibreYOLO inference.

Only the following SDK call sends the model and image data to Qualcomm.
Submit inference directly to exercise the compiled context. Submitting a
compile job instead would test a different pipeline.

```python
import qai_hub as hub

job = hub.submit_inference_job(
    model=bundle,
    device=hub.Device("Samsung Galaxy S25 (Family)"),
    inputs=inputs,
    profile=False,
)
print(job.url)
```

After a successful job, pass the same image and the named outputs to the
original runtime to get a normal `Results` object. This step runs only
preprocessing and postprocessing. Use the same `color_format` for both
calls when working with arrays.

```python
outputs = job.download_output_data()
result = runtime.decode_aihub("image.jpg", outputs, conf=0.25)
```

To test several images in one job, pass a list to both calls. Keep the
same order so each prediction maps back to the right image dimensions.
The export still uses `batch=1`. Each image becomes a separate sample in
the input dictionary, and all samples share the compiled binary.

```python
images = ["landscape.jpg", "portrait.jpg"]
bundle, inputs = runtime.prepare_aihub(images, output_dir="workbench")
job = hub.submit_inference_job(
    model=bundle,
    device=hub.Device("Samsung Galaxy S25 (Family)"),
    inputs=inputs,
    profile=False,
)
results = runtime.decode_aihub(images, job.download_output_data())
for path, result in zip(images, results):
    print(path, len(result.boxes))
```

A single image returns one `Results` object. A nonempty list or tuple
returns a list, even for one image. Every named output must contain
exactly one sample per image.

The Python helper uses the same preprocessing and layout as local prediction.
Workbench can send integer data to a float graph input, which fails before
inference. The helper moves the leading scalar `QuantizeLinear` to the host
and applies the graph's scale and zero point to produce uint8 for W8A8
or uint16 for W8A16. The helper accepts a static,
batch-one float input and one embedded context binary. Several NPU
partitions can share that binary. Host operations stay in the ONNX graph,
so a successful run alone does not establish full NPU offload.

## Supported Qualcomm SoC targets

Run `libreyolo formats --family yolo9 --task detect` to see target names by
precision. Add `--json` for chip descriptions, the list of supported
`w8a8_sizes` (empty if unavailable) and physical device limits under
`w8a16_limits_by_size`. The original `w8a8_size` field still gives the
first supported size or null.

Use `name=` in the CLI or Python. Python also accepts `target=`. An optional
leading `v` (such as `v73` or `v79`) is also accepted. Default target is `73`
(Snapdragon 8 Gen 2, Hexagon HTP v73). Chip names such as
`Snapdragon 8 Elite`, `Snapdragon X Elite`, `Arduino VENTUNO Q` and `RB3 Gen 2`
accept spaces, hyphens or underscores, regardless of case.

The initial YOLO9t simulator sweep covered all 13 targets with W8A16 and all
11 FP16-capable targets with FP16. After changing W8A16 weight rounding, the
targeted detector tests were repeated on `68`, `qcs6490` and `79`.

| Target (`name=`) | Aliases | QAIRT `soc_model` | Hexagon `htp_arch` | FP16 | Platform / Chipset |
| --- | --- | --- | --- | --- | --- |
| `68` | `sm8350`, `888`, `v68` | `30` | `68` | No (integer only) | Snapdragon 888 |
| `69` | `sm8450`, `8gen1`, `v69` | `36` | `69` | Yes | Snapdragon 8 Gen 1 |
| `73` | `sm8550`, `8gen2`, `v73` | `43` | `73` | Yes | Snapdragon 8 Gen 2 (default) |
| `75` | `sm8650`, `8gen3`, `v75` | `57` | `75` | Yes | Snapdragon 8 Gen 3 |
| `79` | `sm8750`, `8elite`, `v79` | `69` | `79` | Yes | Snapdragon 8 Elite |
| `81` | `sm8850`, `8elitegen5`, `v81` | `87` | `81` | Yes | Snapdragon 8 Elite Gen 5 |
| `85` | `sm8950`, `sm8975`, `8elitegen6`, `v85` | `103` | *(auto from SoC)* | Yes | Snapdragon 8 Elite Gen 6 |
| `sc8380xp` | `x-elite`, `xelite` | `60` | `73` | Yes | Snapdragon X Elite (Windows ARM64) |
| `sc8480xp` | `x2-elite`, `x2elite` | `88` | `81` | Yes | Snapdragon X2 Elite (Windows ARM64) |
| `iq-8275` | `qcs8275`, `iq8275`, `ventuno-q`, `ventunoq` | `82` | `75` | Yes | Dragonwing IQ-8275 / Arduino VENTUNO Q |
| `iq-9075` | `qcs9075`, `iq9075` | `77` | `73` | Yes | Dragonwing IQ-9075 EVK |
| `qcs6490` | `rb3gen2`, `rb3-gen2` | `35` | `68` | No (integer only) | Dragonwing QCS6490 / RB3 Gen 2 |
| `sa8775p` | `ride-sa8775p` | `52` | `73` | Yes | Snapdragon Ride SA8775P (Automotive) |

Requesting `quantize="fp16"` on an HTP v68 target (`68`, `qcs6490`) fails fast
with an actionable error before tracing.

## How QNN compilation works

`QnnExporter` runs a three-step pipeline:

1. **Static NHWC FP32 ONNX trace (opset 20 default) + Hexagon HTP graph passes:**
   Wraps the PyTorch module with an NHWC input adapter so the Hexagon HTP
   receives its native channel-last layout (`input_layout="nhwc"` in ONNX
   metadata). `QnnBackend` automatically transposes preprocessed NCHW tensors
   to NHWC at inference time. During opset >= 16 QNN tracing, LibreYOLO also
   enables native ONNX `GridSample` emission for deformable-attention models
   (`dfine`, `dfine-seg`, `dfine-pose`, `deim`, `deimv2`, `rtdetrv4`, `ec`,
   `ec-seg`, `ec-pose`) instead of decomposing bilinear sampling into 4x
   `GatherElements`
   chains (**1.90x–4.65x faster** on real Qualcomm silicon), and computes OBB
   cross-attention trigonometry and rotation in pure 4D without 6D `Einsum`,
   `ScatterND`, or `Mod` ops (unlocking 100% single-subgraph NPU compilation on
   `rtdetrv2-obb` and `riodetrv2`). Immediately after tracing, LibreYOLO applies
   three bit-exact Hexagon HTP graph passes:
   - Rewrites zero-padded stride-1 2x2 `AveragePool` ops (such as YOLO9's
     `ADown` blocks) to mathematically identical constant-`0.25` depthwise 2x2
     `Conv` ops (`0.00e+00` max abs diff) so they run on the HTP convolution
     engine instead of a slow scalar HVX kernel — delivering **20.5x–46.2x faster
     W8A16** and **17%–29% faster FP16** on real Qualcomm silicon.
   - Folds degenerate dilated convolutions whose dilation exceeds the input
     spatial dimensions with symmetric zero-padding (such as DeepLabv3's
     `dilation=36` ASPP branch on a `33x33` feature map) to their exact
     center-tap `1x1` `Conv`, eliminating large-dilation HTP slow paths
     (**6,117x–10,785x** faster on physical silicon).
   - Folds `Unsqueeze(axis) -> Concat(axis) -> ReduceSum(axes=[axis], keepdims=0)`
     reduction stacks (such as EfficientDet's BiFPN weighted feature fusion)
     into mathematically identical binary `Add` chains (`0.00e+00` max abs diff),
     completely eliminating slow HTP `ReduceSum` kernels (`75.02 ms -> 0.00 ms`
     on Galaxy S25).
2. **Quantization (W8A16 and W8A8):** Runs ORT `quant_pre_process` (with automatic
   fallback from symbolic to static shape inference on transformer, window-attention,
   and deformable-attention graphs such as `swin`, `midas`, `deim`, `deimv2`,
   and `lwdetr`), strips intermediate `metadata_props` to work around an upstream
   `onnxruntime 1.32` `qnn_preprocess_model` bug, runs `qnn_preprocess_model`
   (falling back gracefully to the already shape-inferred graph if ORT's
   symbolic shape inference fails), and applies QNN QDQ quantization with
   per-channel `QInt8` weights and `QUInt16` or `QUInt8` activations (`per_channel=True` by
   default). RF-DETRn W8A8 keeps `QUInt16` activations on the nodes listed in
   [Try 8-bit activations](#try-8-bit-activations) and converts where the
   two widths meet. Calibration resizes aspect-preserving depth inputs to the static
   canvas. For restoration, it center-crops oversized dimensions and uses the
   runtime padding for smaller images to preserve texture and noise.
   FP16 mode skips this step and sets `enable_htp_fp16_precision="1"`.
3. **AOT EPContext compilation:** Compiles the graph with `QNNExecutionProvider`
   (`ep.context_enable="1"`, `ep.context_embed_mode="1"`,
   `htp_graph_finalization_optimization_mode=3`), embeds LibreYOLO metadata
   (`model_family`, `size`, `task`, `names`, `imgsz`, `format="qnn"`,
   `qnn_target`, `qnn_precision`, `input_layout="nhwc"`) and atomically writes
   `<stem>_<target>_<precision>_qnn.onnx`.

## Precision guidance

| Request | HTP v69 and newer | HTP v68 |
| --- | --- | --- |
| No precision or calibration arguments | FP16 | W8A16 if validated for v68 |
| `data=` or `fraction=` only | W8A16 if validated | W8A16 if validated for v68 |
| `quantize="fp16"`, `quantize=16` or `half=True` | FP16 without calibration | Unsupported |
| `quantize="w8a16"` or `int8=True` | W8A16 | W8A16 |
| `quantize="w8a8"` or `quantize=8` | [W8A8 detectors](#try-8-bit-activations) | Same list except RF-DETRn |

An implicit W8A16 request without simulator evidence for the target fails
before calibration. Explicit W8A16 requests for unvalidated combinations
warn about possible drift. Blocked model/task pairs remain blocked.
FP16 rejects calibration arguments. For either integer mode without `data=`, the COCO8
training split (four images) is an automatic smoke-test fallback. Always
supply representative calibration images for deployment.

For YOLO-NASs W8A8 on QCS6490, the four-image fallback gave 3/4 matches
on one export host and 4/4 on another. A score moved across the 0.25
threshold. The v68 regression test uses `data="coco128.yaml"` for this
model and checks the same held-out image at the same threshold.

- **W8A16 (`quantize="w8a16"`):** ~40–50% smaller artifacts than FP16,
  the default on HTP v68 hardware (`68`, `qcs6490` / RB3 Gen 2), and validated with
  parity tests across **79 `(family, task)` pairs spanning 14 vision tasks**:
  - **HTP v68+ (67 pairs):** `centernet`, `deformable_detr`, `deim`, `deimv2`,
    `detr`, `dfine`, `ec`, `efficientdet`, `fcos`, `loopdvr`, `lwdetr`, `picodet`,
    `ppyoloe`, `retinanet`, `rfdetr`, `rtdetr`, `rtdetrv2`, `rtdetrv4`, `ssd`,
    `tinyformer`, `yolo1`, `yolo2`, `yolo3`, `yolo4`, `yolo7`, `yolo9`,
    `yolo9_e2e`, `yolo9_p2`, `yolonas`, `yolox` (`detect`); `dfine`, `ec`,
    `loopdvr`, `rfdetr` (`segment`); `dekr`, `hrnet`, `loopdvr` (`pose`); `rfdetr`, `yolonas`
    (`obb`); `alexnet`, `clip`, `convnext`, `convnextv2`, `deit`, `efficientnetv2`,
    `resnet`, `swin`, `vgg`, `vit` (`classify`); `clip` (`embed`); `ddrnet`, `eomt`,
    `fcn`, `pidnet`, `ppliteseg` (`semantic`); `depth_anything`, `depth_anything3`,
    `midas`, `zipdepth` (`depth`); `moge2` (`normal`); `nafnet`, `quicksrnet`,
    `realesrgan`, `swinir` (`restore`); `fomo` (`point`); `teed` (`edge`); `l2cs`
    (`gaze`).
  - **HTP v69+ only (12 pairs):** `yolonas` (`pose`); `dinov2`, `pe`, `siglip2`
    (`classify`); `dinov2`, `pe`, `siglip2` (`embed`); `deeplabv3`, `segformer`
    (`semantic`); `moge3` (`normal`); `dexined` (`edge`); `ben2` (`matte`). On HTP
    v68 these either exceed the smaller VTCM budget or miss the parity gate.
- **FP16 (`quantize="fp16"`):** No calibration required. This is the default
  on HTP v69+ and the only validated precision for 14 pairs, including
  `rtmdet` detection and `unet` semantic segmentation.

## Validation record

The registry records simulator parity for **93 family/task pairs** across
**14 tasks**, including **79 W8A16 pairs**, with `onnxruntime==1.32.0` and
`onnxruntime-qnn==2.8.0`. These are selected weights, images and targets.
The tests include decoded predictions and task-specific tensor checks.
Some smoke tests reuse a calibration image. For a separate detection check,
run `pytest -m "" tests/e2e/test_qnn.py -k verified_detector_export`.
It evaluates YOLO9t, RF-DETRn and YOLO-NASs on an image outside COCO8.

### Device checks with LibreYOLO-compiled contexts

These checks used `tests/fixtures/dog.jpg` and the same context bytes on the
simulator and device. Workbench received an external `model.bin` and a host
quantized input for W8A16. The inference outputs were decoded with the
LibreYOLO backend and matched by class at confidence 0.25 and IoU 0.5.
Mean IoU covers matched boxes against native PyTorch. This single image
checks deployment plumbing. Use a labeled validation set to measure accuracy.

| Device | Model | Precision | Device vs simulator | Device vs PyTorch | Mean IoU |
| --- | --- | --- | --- | --- | --- |
| Galaxy S25 | YOLO9t | FP16 | 4/4 | 4/4 | 0.9966 |
| Galaxy S25 | YOLO9t | W8A16 | 4/4 | 4/4 | 0.9923 |
| Galaxy S25 | YOLO-NASs | W8A16 | 4/4 | 4/4 | 0.9845 |
| Galaxy S25 | RF-DETRn | FP16 | 5/5 | 5/5 | 0.9973 |
| Galaxy S25 | RF-DETRn | W8A16 | 5/5 | 4/5 | 0.9879 |
| Arduino VENTUNO Q | YOLO9t | FP16 | 4/4 | 4/4 | 0.9965 |
| Arduino VENTUNO Q | YOLO-NASs | W8A16 | 4/4 | 4/4 | 0.9845 |
| Dragonwing RB3 Gen 2 | YOLO9t | W8A16 | 4/4 | 4/4 | 0.9888 |

**RB3 Gen 2 limit.** RF-DETRn detection passed the v68 simulator but the
physical QCS6490 failed to load the W8A16 context with
`QNN_COMMON_ERROR_MEM_ALLOC` at 384, at 384 with a 1 MB VTCM setting and
at 320. Automatic precision selection rejects this combination. Explicit
`quantize="w8a16"` still allows testing with a warning. Use YOLO9t on this
board. This observation is specific to the nano detector.

The latency profiles in section 2 use a separate AI Hub compilation path.
Recompiling intermediate graphs can change predictions. On Galaxy S25,
18 of 18 FP16 detectors and 5 of 18 W8A16 detectors passed a one-image
check on that path. Twelve W8A16 runs matched zero detections despite
full NPU offload. Use `prepare_aihub()` for testing the compiled context.

### W8A8 detection checks

The same compiled contexts were run on the simulator and through AI Hub.
On the Galaxy S25, YOLO9t and YOLO-NASs each matched 4/4 PyTorch detections
on the fixture. The mixed-precision RF-DETRn graph matched 5/5 with mean
IoU 0.972. On the RB3 Gen 2, both CNNs matched
4/4. The CLI-exported YOLO9t also matched 4/4 on VENTUNO Q. The RB3 could
not allocate the RF-DETRn context (`QNN_COMMON_ERROR_MEM_ALLOC`) for
either the all-8-bit or the mixed graph, so RF-DETRn W8A8 is limited to
HTP v69 and newer. All six successful runs matched the simulator detections after
`decode_aihub()`. Test the simulator with
`pytest -m "" tests/e2e/test_qnn.py -k w8a8_detector_export`.

| Galaxy S25 | W8A16 graph | W8A8 graph |
| --- | ---: | ---: |
| YOLO9t | 2.455 ms | 0.983 ms |
| YOLO-NASs | 2.023 ms | 0.930 ms |
| RF-DETRn | 9.488 ms | 8.566 ms |

Times are [AI Hub estimated inference times](https://workbench.aihub.qualcomm.com/docs/hub/howitworks-inference.html)
for batch one, converted from microseconds. The W8A8 CNN graphs leave
box decoding to the host. Their timings exclude this work, image preprocessing
and NMS. The W8A16 CNN graphs include box decoding. These are different
graph boundaries, so measure end-to-end latency in the application.
The RF-DETRn W8A8 time is for the mixed-precision graph. An all-8-bit
RF-DETRn graph profiled at 6.973 ms.

With four COCO8 training images for calibration, the v79 simulator gave
the following mAP50–95 on the 120 COCO128 images outside COCO8. Batch size
was one, confidence 0.001 and IoU 0.6. FP16 and W8A16 values are from the
earlier runs on the same weights and split. These are small-sample results.

| Detector | FP16 | W8A16 | W8A8 |
| --- | ---: | ---: | ---: |
| YOLO9t | 46.39 | 45.07 | 41.10 |
| YOLO-NASs | 56.94 | 55.89 | 54.82 |
| RF-DETRn | 57.74 | 57.51 | 55.59 |

**RF-DETRn mixed precision.** With all activations at 8 bits, RF-DETRn
scored 39.46 on the simulator, 18.05 points below W8A16. The
RF-DETRn W8A8 graph now keeps the nodes listed in
[Try 8-bit activations](#try-8-bit-activations) at 16 bits.
The quantized ONNX graphs gave these
mAP50–95 values on the CPU execution provider before compilation. The
second sample is 400 COCO val2017 images.

| RF-DETRn graph | 120 COCO128 images | 400 COCO val2017 images | Galaxy S25 time |
| --- | ---: | ---: | ---: |
| All 8-bit activations | 40.33 | 35.14 | 6.973 ms |
| Mixed precision (W8A8 export) | 55.77 | 50.43 | 8.566 ms |
| All 16-bit activations (W8A16) | 57.39 | 52.43 | 9.488 ms |

Keeping the twelve backbone attention softmax outputs at 16 bits as well
raised the CPU score to 56.28 and the simulator score to 55.71, but took
10.792 ms on the Galaxy S25, slower than W8A16.

YOLO9t reached 41.75 in a second W8A8 run with 64 COCO val2017 calibration
images. Measure the effect of calibration on your own data.

### W8A16 rounding

For YOLO9t detection and D-FINEn instance segmentation with per-channel
weights, the exporter rounds 3×3
convolutions so each spatial kernel preserves its sum to the nearest
quantization unit. It keeps the original scales, zero points and graph
operators. This reduces accumulated error on constant input patches.

In a YOLO9t CPU check of the quantized ONNX graph before HTP compilation, mAP50–95
increased from 43.80 to 44.10 on the 120 COCO128 images outside COCO8 and
from 40.27 to 40.69 on a separate 256-image COCO val2017 sample. Both used
the COCO8 training split for calibration, batch one, confidence 0.001 and
IoU 0.6. These small samples measure the rounding change before compilation.
On the v79 HTP simulator the 120-image check gave 46.59 mAP50–95 with
native PyTorch, 46.39 with FP16, 44.72 with standard W8A16 rounding and
45.07 with balanced rounding. Accuracy on a custom model depends on the
weights and calibration data.

### 1. Local `onnxruntime-qnn` 2.8.0 AOT compilation + simulator parity

#### Object Detection (32 validated families: 30 W8A16+FP16, 2 FP16)

| Family | Model | Precision | Target | Size | Parity vs native PyTorch |
| --- | --- | --- | --- | --- | --- |
| `yolo9` | `LibreYOLO9t.pt` | `w8a16` / `fp16` | All 13 SoCs | 3.53–4.00 MB / 6.41–6.72 MB | Initial sweep before balanced rounding. W8A16 rechecked on v68 and v79 |
| `yolo9_e2e` | `LibreYOLO9E2Et.pt` | `w8a16` / `fp16` | `79`, `qcs6490` | 3.70–3.82 MB / 6.42 MB | 4/5 matched, mean IoU `0.9954` (W8A16) / `0.9986` (FP16) |
| `yolo9_p2` | `LibreYOLO9P2s-visdrone.pt` | `w8a16` / `fp16` | `79`, `qcs6490` | 10.69 MB / 21.81 MB | 1/1 IoU `0.9904` (W8A16 v68) / 1/1 IoU `0.9953` (FP16) |
| `ppyoloe` | `LibrePPYOLOEs.pt` | `w8a16` / `fp16` | `79`, `qcs6490` | 9.49 MB / 18.65 MB | 5/5 matched, mean IoU `0.9899` (W8A16) / `0.9953` (FP16) |
| `picodet` | `LibrePICODETs.pt` | `w8a16` / `fp16` | `79`, `qcs6490` | 2.38 MB / 3.63 MB | 14/14 matched, mean IoU `0.9960`, score MAE `0.0016` (FP16); W8A16 parity passes on v79 and v68 (DFL `ReduceSum` split, see note below) |
| `yolox` | `LibreYOLOXn.pt` | `w8a16` / `fp16` | `79`, `qcs6490` | 1.83 MB / 2.58 MB | 4/5 IoU `0.9575` (W8A16 v68) / 5/5 IoU `0.9836` (FP16) |
| `yolonas` | `LibreYOLONASs.pt` | `w8a16` / `fp16` | `79`, `qcs6490` | 13.70 MB / 26.52 MB | 5/5 matched, mean IoU `0.9923` (W8A16) / `0.9953` (FP16) |
| `yolo4` | `LibreYOLO4t.pt` | `w8a16` / `fp16` | `79`, `qcs6490` | 6.84 MB / 12.77 MB | 4/5 IoU `0.9095` (W8A16) / 4/5 IoU `0.9982` (FP16) |
| `yolo7` | `LibreYOLO7b.pt` | `w8a16` / `fp16` | `79`, `qcs6490` | 37.79–38.11 MB / 77.00 MB | 3/4 IoU `0.9940` (W8A16 v79) / `0.9944` (v68) / `0.9970` (FP16) |
| `ssd` | `LibreSSD300.pt` | `w8a16` / `fp16` | `79`, `qcs6490` | 35.61 MB / 70.68 MB | 5/5 IoU `0.9884` (W8A16 v68) / 5/5 (100%, FP16) |
| `centernet` | `LibreCenterNetresdcn18.pt` | `w8a16` / `fp16` | `79`, `qcs6490` | 14.94 MB / 29.63 MB | 4/4 IoU `0.9882` (W8A16 v68) / 4/4 IoU `0.9211` (FP16) |
| `lwdetr` | `LibreLWDETRt.pt` | `w8a16` / `fp16` | `79`, `qcs6490` | 16.97–18.41 MB / 21.01 MB | 7/7 IoU `0.9862` (v79) / `0.9849` (v68) / `0.9971` (FP16) |
| `retinanet` | `LibreRetinaNetr50.pt` | `w8a16` / `fp16` | `79`, `qcs6490` | 36.1 MB / 70.2 MB | Passes the 80% match gate in both W8A16 (v79, v68) and FP16 against the FP32 graph on the same fixed canvas (see note below) |
| `fcos` | `LibreFCOSr50.pt` | `w8a16` / `fp16` | `79`, `qcs6490` | 34.4 MB / 66.8 MB | 22/24 matched (FP16) against the FP32 graph on the same fixed canvas; raw HTP outputs cosine `1.0`, boxes within `0.85 px`; W8A16 passes on v79 and v68 |
| `rfdetr` | `LibreRFDETRn.pt` | `w8a16` / `fp16` | `79`, `qcs6490` | 64.83 MB | 5/5 matched, mean IoU `0.9963`, score MAE `0.0044` (FP16); 4/4 matched, mean IoU `0.994` (W8A16 v79, shared Concat qparams); W8A16 parity also passes on v68 (`qcs6490`) |
| `ec` | `LibreECs.pt` | `w8a16` / `fp16` | `79`, `qcs6490` | 27.51 MB | 4/4 matched, mean IoU `0.9894`, score MAE `0.0027` (FP16); 7/7 matched (W8A16 v79); W8A16 parity also passes on v68 |
| `deimv2` | `LibreDEIMv2pico.pt` | `w8a16` / `fp16` | `79`, `qcs6490` | 6.07 MB | 10/10 matched, mean IoU `0.9934`, score MAE `0.0067` (FP16); 8/9 matched (W8A16 v79); W8A16 parity test also passes on `79` and `qcs6490` (v68). |
| `dfine` | `LibreDFINEn.pt` | `w8a16` / `fp16` | `79`, `qcs6490` | 10.53 MB | 10/10 matched, mean IoU `0.9943`, score MAE `0.0030` (FP16); all PT detections matched (W8A16 v79); W8A16 parity test also passes on `79` and `qcs6490` (v68). |
| `rtmdet` | `LibreRTMDett.pt` | `fp16` | `79` | 12.50 MB | 8/8 matched, mean IoU `0.9404`, score MAE `0.0343`; W8A16 not offered (5/8 even on CPU QDQ: one CSPNeXt pointwise conv keeps 11 dB weight SQNR at 8 bits) |
| `deim` | `LibreDEIMn.pt` | `w8a16` / `fp16` | `79`, `qcs6490` | 11.15 MB | 9/9 matched, mean IoU `0.9954`, score MAE `0.0041` (FP16); 9/9 matched (W8A16 v79); W8A16 parity test also passes on `79` and `qcs6490` (v68). |
| `rtdetr` | `LibreRTDETRr18.pt` | `w8a16` / `fp16` | `79`, `qcs6490` | 44.18 MB | 8/9 matched, mean IoU `0.9822`, score MAE `0.0027` (FP16); 12/12 matched (W8A16 v79); W8A16 parity also passes on v68 (`qcs6490`) |
| `rtdetrv2` | `LibreRTDETRv2r18.pt` | `w8a16` / `fp16` | `79`, `qcs6490` | 43.20 MB | 12/12 matched, mean IoU `0.9843`, score MAE `0.0064` (FP16); 8/8 matched (W8A16 v79); W8A16 parity also passes on v68 (`qcs6490`) |
| `rtdetrv4` | `LibreRTDETRv4s.pt` | `w8a16` / `fp16` | `79`, `qcs6490` | 26.20 MB | 9/9 matched, mean IoU `0.9943`, score MAE `0.0084` (FP16); 8/8 matched (W8A16 v79); W8A16 parity also passes on v68 (`qcs6490`) |
| `efficientdet` | `LibreEfficientDetd0.pt` | `w8a16` / `fp16` | `79`, `qcs6490` | 13.24 MB | 5/5 matched, mean IoU `0.9952`, score MAE `0.0066` (FP16); W8A16 parity passes on v79 and v68 (padding max-pools folded, class ids rounded) |
| `tinyformer` | `LibreTinyFormers.pt` | `w8a16` / `fp16` | `79`, `qcs6490` | 31.06 MB | 5/5 matched, mean IoU `0.9967`, score MAE `0.0041` (FP16); 5/5 matched (W8A16 v79); W8A16 parity test also passes on `79` and `qcs6490` (v68). |
| `detr` | `LibreDETRr50.pt` | `w8a16` / `fp16` | `79`, `qcs6490` | 95.30 MB | 7/7 matched, mean IoU `0.9485`, score MAE `0.0047`; W8A16 parity test also passes on `79` and `qcs6490` (v68). |
| `deformable_detr` | `LibreDeformableDETRr50ss.pt` | `w8a16` / `fp16` | `79`, `qcs6490` | 76.84 MB | 3/3 matched, mean IoU `0.9959`, score MAE `0.0004`; W8A16 parity test also passes on `79` and `qcs6490` (v68). |
| `loopdvr` | `LibreLoopDVRs.pt` | `w8a16` / `fp16` | `79`, `qcs6490` | 16.5 MB | FP16 parity passes, single-subgraph `EP=1`; 6/6 matched, mean IoU `0.995` (W8A16 v79); W8A16 parity also passes on v68 |
| `gtr` | `LibreGTRs.pt` | `fp16` | `79` | 46.2 MB | 9/10 matched (all 9 PT detections matched), `EP=1`; W8A16 not offered (0/9 on HTP v79 although CPU QDQ matches 8/9) |
| `yolo1` | `LibreYOLO1b.pt` | `w8a16` / `fp16` | `79`, `qcs6490` | 621.26 MB | 2/2 matched, mean IoU `0.9974`, score MAE `0.0003`; W8A16 parity test also passes on `79` and `qcs6490` (v68). |
| `yolo2` | `LibreYOLO2t.pt` | `w8a16` / `fp16` | `79`, `qcs6490` | 22.96 MB | 3/3 matched, mean IoU `0.9973`, score MAE `0.0016` (FP16); W8A16 matches all 3 confident objects on v79 and v68 (3/5 and 3/4 overall: two native 0.23 to 0.245 candidates rise over `conf=0.25`, gate 60%) |
| `yolo3` | `LibreYOLO3t.pt` | `w8a16` / `fp16` | `79`, `qcs6490` | 18.34 MB | 3/3 matched, mean IoU `0.9964`, score MAE `0.0017` (FP16); W8A16 parity passes on v79 and v68 |

Note on `retinanet` and `fcos`: natively these models scale the shorter image side to
`imgsz` and keep the aspect ratio, but a static QNN graph fits the whole image into one
`imgsz` square (the same fixed-canvas contract as Axelera). The QNN artifact therefore
runs at a lower resolution than native PyTorch on non-square images, and its parity is
measured against the FP32 graph fed the same fixed-canvas input. That isolates what QNN
changes (compilation and HTP numerics) from the canvas difference.

Note on W8A16 graph rewrites: before quantization the exporter applies three exact
(bit-identical in FP32) rewrites. Darknet tiny and EfficientDet max-pools pad with a
`-3.4e38` sentinel; calibrated, that tensor spans the whole float range and every later
activation quantizes to zero, so a constant `Pad` of at most `-65504` that feeds only
`MaxPool` is folded into the `MaxPool` pads. Same-size `Resize` nodes are removed (HTP v68
rejects them at W8A16). `ReduceSum(keepdims=0)` becomes `ReduceSum(keepdims=1)` plus
`Squeeze`: HTP v68 computes the rank-dropping 16-bit form wrongly (cosine `0.78` against
CPU on a DFL integral), which is what kept `ec` and `picodet` off v68.

#### Instance Segmentation, Pose, and Oriented Boxes (15 validated pairs: 10 W8A16+FP16, 5 FP16)

The oriented-box tests compare all output heads. DETR queries can
change order, so one assignment is shared by the boxes, scores and any
separate angles. The YOLO-NAS FP16 test preserves anchor order and checks every class
probability within 0.01. These are tensor comparisons on a fixture image.
Use an in-domain labeled set to evaluate rotated detection accuracy.

| Task | Family | Model | Precision | Size | Parity vs native PyTorch |
| --- | --- | --- | --- | --- | --- |
| `segment` | `ec` | `LibreECs-seg.pt` | `w8a16` / `fp16` | 30.06 MB | 7/7 matched, box IoU `0.9957`, mask IoU `0.9966` (FP16); 6/6 matched (W8A16 v79); W8A16 parity also passes on v68 |
| `segment` | `dfine` | `LibreDFINEn-seg.pt` | `w8a16` / `fp16` | not recorded | Box and instance-mask parity on v79 and W8A16 on v68. W8A16 uses balanced rounding and COCO8 calibration with a separate evaluation image. |
| `segment` | `rfdetr` | `LibreRFDETRn-seg.pt` | `w8a16` / `fp16` | 68.96 MB | 6/6 matched, box IoU `0.9921`, mask IoU `0.9979` (FP16); 5/6 matched, union mask IoU `0.992` (W8A16 v79); W8A16 parity also passes on v68 |
| `segment` | `loopdvr` | `LibreLoopDVRs-seg.pt` | `w8a16` / `fp16` | 17.8 MB | FP16 parity passes, `EP=1`; 6/6 matched, union mask IoU `0.995` (W8A16 v79); W8A16 parity also passes on v68 |
| `pose` | `dfine` | `LibreDFINEs-pose.pt` | `fp16` | not recorded | Box matching ≥80% and keypoint error ≤2.5 px on v79. W8A16 matched 13/50 on v68 and failed to initialize a partition on v79. |
| `pose` | `hrnet` | `LibreHRNetw32-pose.pt` | `w8a16` / `fp16` | 27.82 MB / 57.72 MB | Heatmap cosine `0.9884` (v68) / `0.9971` (v79 W8A16) / `0.99998` (FP16) |
| `pose` | `dekr` | `LibreDEKRw32-pose.pt` | `w8a16` / `fp16` | 32.86–33.80 MB / 62.88 MB | 3/3 IoU `0.9840`, kp L2 `0.99 px` (v79) / `0.98 px` (v68) / `0.077 px` (FP16) |
| `pose` | `yolonas` | `LibreYOLONASs-pose.pt` | `w8a16` (v69+) / `fp16` | 17.4 MB / 34.63 MB | 3/3 matched, box IoU `0.9977`, keypoint L2 `0.18 px` (FP16); W8A16 v69+ only (v68 keypoint L2 `3.05 px` exceeds the `3.0 px` gate) |
| `pose` | `ec` | `LibreECs-pose.pt` | `fp16` | 34.17 MB | 34/38 matched, mean IoU `0.9488`, score MAE `0.0272`; W8A16 not offered (CPU QDQ keypoint error `27.9 px`: quantization reorders the TopK query selection) |
| `pose` | `loopdvr` | `LibreLoopDVRs-pose.pt` | `w8a16` / `fp16` | 27.12 MB | FP16 and W8A16 keypoint parity pass on v79 and v68 |
| `pose` | `gtr` | `LibreGTRs-pose.pt` | `fp16` | 47.48 MB | 13/13 (100%) matched, box IoU `0.9934`, kp L2 `0.41 px`, `EP=1` |
| `obb` | `rfdetr` | `LibreRFDETRn-obb.pt` | `w8a16` / `fp16` | not recorded | Box, class and angle cosine each at least `0.99` after query alignment on v79 and on v68 for W8A16 |
| `obb` | `yolonas` | `LibreYOLONASs-obb.pt` | `w8a16` / `fp16` | 14.3 MB / 28.55 MB | 11/11 detections, raw cosine `0.999999` (FP16) |
| `obb` | `rtdetrv2` | `LibreRTDETRv2n-obb.pt` | `fp16` | 14.42 MB | 74 vs 76 detections, raw cosine `0.999885` (pure-4D); W8A16 not offered (TopK query order changes under quantization, raw cosine `0.75`) |
| `obb` | `riodetrv2` | `LibreRiODETRv2n-obb.pt` | `fp16` | 15.70 MB | 3/3 detections, raw cosine `0.994993` (pure-4D, zero `Mod`) |

#### Classification and Embeddings (18 validated pairs: 17 W8A16+FP16, 1 FP16)

| Task | Family | Model | Precision | Size | Parity vs native PyTorch |
| --- | --- | --- | --- | --- | --- |
| `classify` | `vit` | `LibreViTti-cls.pt` | `w8a16` / `fp16` | 8.24 MB / 12.76 MB | Top-1 exact, probs cosine `0.999043` (W8A16) / `0.999597` (FP16) |
| `classify` | `convnextv2` | `LibreConvNeXtV2atto-cls.pt` | `w8a16` / `fp16` | 7.78 MB / 9.00 MB | Top-1 exact, probs cosine `0.999939` (W8A16 v68) / `0.999531` (FP16) |
| `classify` | `deit` | `LibreDeiTt-cls.pt` | `w8a16` / `fp16` | 7.53 MB / 12.82 MB | Top-1 exact, probs cosine `0.999823` (W8A16 v68) / `0.999047` (FP16) |
| `classify` | `efficientnetv2` | `LibreEfficientNetV2b0-cls.pt` | `w8a16` / `fp16` | 8.62 MB / 17.31 MB | Top-1 exact (v79), probs cosine `0.9941` (v79) / `0.9922` (v68) / `0.9993` (FP16) |
| `classify` | `resnet` | `LibreResNet18-cls.pt` | `w8a16` / `fp16` | 11.31 MB / 23.56 MB | Top-1 exact, probs cosine `0.9770` (W8A16 v68) / `0.999994` (FP16) |
| `classify` | `convnext` | `LibreConvNeXtt-cls.pt` | `w8a16` / `fp16` | 38.58 MB / 62.19 MB | Top-1 exact, probs cosine `0.999989` (W8A16 v68) / `1.000000` (FP16) |
| `classify` | `swin` | `LibreSwint-cls.pt` | `w8a16` / `fp16` | 34.27–34.99 MB / 59.77 MB | Top-1 exact, probs cosine `0.999957` (v79) / `0.999830` (v68) / `0.999963` (FP16) |
| `classify` | `alexnet` | `LibreAlexNetb-cls.pt` | `w8a16` / `fp16` | 58.56 MB / 122.64 MB | Top-1 exact, probs cosine `0.998963` (W8A16 v68) / `0.999999` (FP16) |
| `classify` | `vgg` | `LibreVGG16-cls.pt` | `w8a16` / `fp16` | 132.35 MB / 277.18 MB | Top-1 exact, probs cosine `0.999927` (W8A16 v68) / `0.999999` (FP16) |
| `classify` | `mobilenetv4` | `LibreMobileNetV4s-cls.pt` | `fp16` | 8.52 MB | Top-1 & Top-5 exact, probs cosine `0.999974`; W8A16 not offered (8-bit weight error spread over all 47 convs flips top-1 on CPU QDQ, cosine `0.94`) |
| `classify` / `embed` | `dinov2` | `LibreDINOv2` | `w8a16` (v69+) / `fp16` | 49.10 MB / 46.14 MB | Top-1 exact (`0.999997`) / embed cosine `0.999935` |
| `classify` / `embed` | `clip` | `LibreCLIPb32` | `w8a16` / `fp16` | 178.54 MB / 178.51 MB | Top-1 exact (`0.999890`) / embed cosine `0.999695` |
| `classify` / `embed` | `siglip2` | `LibreSigLIP2b16` | `w8a16` (v69+) / `fp16` | 187.32 MB / 187.27 MB | Top-1 exact (`0.999999`) / embed cosine `0.999762` |
| `classify` / `embed` | `pe` | `LibrePE` (`t16`, `384x384`) | `w8a16` (v69+) / `fp16` | 38.4 MB / 38.4 MB | Top-1 exact / embed cosine `0.9999+` |

#### Dense Prediction, Surface Normals, Restoration, Point, Edge, Gaze, and Matting (28 validated pairs: 22 W8A16+FP16, 6 FP16)

| Task | Family | Model | Precision | Size | Parity vs native PyTorch |
| --- | --- | --- | --- | --- | --- |
| `semantic` | `dfine` | `LibreDFINEn-sem.pt` | `fp16` | not recorded | ≥99% pixel agreement on v79 at 1024×2048. W8A16 missed 95% on v68 (94.47%) and v79 (94.45%). |
| `semantic` | `ppliteseg` | `LibrePPLiteSegt50-sem.pt` | `w8a16` / `fp16` | 8.65 MB / 17.42 MB | Pixel agree `98.51%` (W8A16 v68) / `99.82%` (FP16) |
| `semantic` | `pidnet` | `LibrePIDNets-sem.pt` | `w8a16` / `fp16` | 8.61 MB / 16.92 MB | Pixel agree `98.48%` (W8A16 v68) / `93.46%` (FP16) |
| `semantic` | `ddrnet` | `LibreDDRNets-sem.pt` | `w8a16` / `fp16` | 7.18 MB / 13.17 MB | Pixel agree `96.21%` (W8A16 v68) / `89.59%` (FP16) |
| `semantic` | `fcn` | `LibreFCNr50.pt` | `w8a16` / `fp16` | 33.04–36.82 MB / 66.60 MB | Pixel agree `99.82%` (v79) / `99.81%` (v68) / `99.96%` (FP16) |
| `semantic` | `unet` | `LibreUNets-sem.pt` (`512x512`) | `fp16` | 56.50 MB | Raw logit cosine `0.999999` (W8A16 not validated: HTP pixel agreement `48.7%` on v79 and v68, also with one shared range per skip `Concat`) |
| `semantic` | `deeplabv3` | `LibreDeepLabv3mv3-sem.pt` | `w8a16` (v69+) / `fp16` | 10.42 MB / 35.17 MB | Pixel agree `98.68%` (W8A16 v79) / `99.94%` (FP16) |
| `semantic` | `segformer` | `LibreSegformerb0-sem.pt` | `w8a16` (v69+) / `fp16` | 6.26 MB / 8.63 MB | Pixel agree `98.43%` (W8A16 v79) / `99.90%` (FP16) |
| `semantic` | `dinov2` | `LibreDINOv2` (`n`, `semantic`) | `fp16` | 51.11 MB | Raw logit cosine `0.999984` |
| `semantic` | `eomt` | `LibreEoMT` (`s`, `semantic`) | `w8a16` / `fp16` | 71.10 MB | Raw logit cosine `0.999998` (FP16); W8A16 parity passes on v79 and v68 |
| `semantic` | `lingbotvision` | `LibreLingBotVision` (`s`, `semantic`) | `fp16` | 44.76 MB | Raw logit cosine `1.000000` |
| `semantic` | `gtr` | `LibreGTRs-sem.pt` (`512x512`) | `fp16` | 26.39 MB | Pixel agree `99.74%`, identical predicted classes, `EP=1`; W8A16 not offered (HTP v79 pixel agreement `46.9%`) |
| `depth` | `zipdepth` | `LibreZipDepthb-depth.pt` | `w8a16` / `fp16` | 6.67 MB / 13.27 MB | Cosine `0.9961` (W8A16 v68) / `0.9991` (FP16, pure-4D fix) |
| `depth` | `depth_anything` | `LibreDepthAnythingV2s-depth.pt` | `w8a16` / `fp16` | 33.61–35.81 MB / 52.35 MB | Cosine `0.999970` (v79) / `0.999952` (v68) / `0.998985` (FP16) |
| `depth` | `midas` | `LibreMiDaSs-depth.pt` | `w8a16` / `fp16` | 19.05–27.10 MB / 37.46 MB | Cosine `0.999401` (v79) / `0.999387` (v68) / `0.994025` (FP16) |
| `depth` | `depth_anything3` | `LibreDepthAnything3` (`l`, `280x280`) | `w8a16` / `fp16` | 645.11 MB | Raw depth cosine `0.999905` (FP16); W8A16 parity passes on v79 and v68 |
| `depth` | `gtr` | `LibreGTRs-depth.pt` | `fp16` | 41.07 MB | Depth cosine `0.999961`, MAE `0.0054`, `EP=1`; W8A16 not offered (HTP v79 depth cosine `0.85`) |
| `normal` | `moge2` | `LibreMoGe2` (`s`, `224x224`) | `w8a16` / `fp16` | 62.14 MB | Raw unit-normal cosine `1.000000` (FP16); W8A16 passes on v79 and v68 (the same-size encoder `Resize` is removed) |
| `normal` | `moge3` | `LibreMoGe3l-normal.pt` (`l`, `420x420`) | `w8a16` (v69+) / `fp16` | 63.4 MB | Unit-normal cosine `0.999906`, mean angular error `0.585 deg` (FP16); W8A16 passes on v79 (the v68 compile did not finish within 5 h on the emulator) |
| `restore` | `quicksrnet` | `LibreQuickSRNetm2-restore.pt` | `w8a16` / `fp16` | 0.12 MB / 0.19 MB | PSNR `32.68 dB` (W8A16 v68) / `57.46 dB` (FP16) |
| `restore` | `realesrgan` | `LibreRealESRGANx4t-restore.pt` | `w8a16` / `fp16` | 1.47 MB / 2.63 MB | PSNR `37.41 dB` (W8A16 v68) / `61.13 dB` (FP16) |
| `restore` | `nafnet` | `LibreNAFNetl-restore-sidd.pt` | `w8a16` / `fp16` | 212.65 MB | PSNR `29.44 dB` (FP16); W8A16 passes the `25 dB` gate on v79 and v68 |
| `restore` | `swinir` | `LibreSwinIRs-restore.pt` | `w8a16` / `fp16` | 25.4 MB | Pure-4D `WindowAttention` + patch split/merge, `EP=1`; W8A16 passes the `30 dB` gate on v79 and v68 |
| `point` | `fomo` | `LibreFOMO` (`s`, 160x160) | `w8a16` / `fp16` | 0.17 MB / 0.23 MB | Heatmap cosine `0.999999` (W8A16 v68) / `1.000000` (FP16) |
| `edge` | `teed` | `LibreTEED` | `w8a16` / `fp16` | 0.83 MB / 0.89 MB | Edge map cosine `0.999989` (W8A16 v68) / `0.999979` (FP16) |
| `edge` | `dexined` | `LibreDexiNed` | `w8a16` (v69+) / `fp16` | 35.8 MB / 71.48 MB | Edge map cosine `0.925359` (FP16); W8A16 v69+ only (v68 cosine `0.80`) |
| `gaze` | `l2cs` | `LibreL2CS` (`r18`, 448x448) | `w8a16` / `fp16` | 10.94 MB / 22.71 MB | Yaw/pitch cos `0.9854`/`0.9845` (v68), `0.9965`/`0.9977` (v79), `1.0000` (FP16) |
| `matte` | `ben2` | `LibreBEN2b-matte.pt` (`1024x1024`) | `w8a16` (v69+) / `fp16` | not recorded | Raw matte-logit cosine above `0.99` (FP16) and `0.98` (W8A16 v79) on the parity image; on v68 the W8A16 context fails to load (QNN memory allocation error) |

### 2. Real-silicon Qualcomm AI Hub (`precompiled_qnn_onnx`) benchmarks

Measured on physical Qualcomm hardware via Qualcomm AI Hub (`precompiled_qnn_onnx`
runtime, standard model input resolution). Every single one of the **242 profiled
model/device combinations** across **9 physical Qualcomm devices** and **11 vision
tasks** executed with **100.0% Hexagon NPU offload** (zero CPU fallback ops):

#### Hexagon HTP graph optimizations (bit-exact, verified on physical silicon)

1. **`AveragePool(k=2, s=1) -> DepthwiseConv`** (`LibreYOLO9`, `0.00e+00` max abs diff):

| Model | Device | Chipset / HTP | Precision | Before (`AveragePool`) | After (`DepthwiseConv`) | Speedup | Peak Memory | NPU Offload |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `LibreYOLO9t` | Samsung Galaxy S26 | Snapdragon 8 Elite Gen 5 (v81) | FP16 | 3.62 ms | **2.99 ms** | **1.21x (-17%)** | 157.9 MB | 100.0% (750/750) |
| `LibreYOLO9t` | Samsung Galaxy S25 | Snapdragon 8 Elite (v79) | W8A16 | 133.04 ms | **3.44 ms** | **38.7x** | 117.0 MB | 100.0% (810/810) |
| `LibreYOLO9t` | Samsung Galaxy S25 | Snapdragon 8 Elite (v79) | FP16 | 4.28 ms | **3.57 ms** | **1.20x (-17%)** | 117.3 MB | 100.0% (750/750) |
| `LibreYOLO9m` | Samsung Galaxy S25 | Snapdragon 8 Elite (v79) | FP16 | 11.79 ms | **8.65 ms** | **1.36x (-27%)** | 150.5 MB | 100.0% (536/536) |
| `LibreYOLO9t` | Arduino VENTUNO Q | Dragonwing IQ-8275 (v75) | W8A16 | 291.76 ms | **6.31 ms** | **46.2x** | 20.5 MB | 100.0% (810/810) |
| `LibreYOLO9t` | Arduino VENTUNO Q | Dragonwing IQ-8275 (v75) | FP16 | 10.19 ms | **7.22 ms** | **1.41x (-29%)** | 26.8 MB | 100.0% (750/750) |
| `LibreYOLO9t` | Dragonwing RB3 Gen 2 | QCS6490 (v68) | W8A16 | 441.62 ms | **21.51 ms** | **20.5x** | 24.3 MB | 100.0% (747/747) |

2. **Degenerate dilated `Conv -> 1x1 Conv`** (`LibreDeepLabv3mv3-sem`, ASPP `dilation=36` on `33x33` feature map, `6.7e-6` FP32 max abs diff):

| Device | Chipset / HTP | Precision | Before (`dilation=36`) | After (`1x1 Conv`) | Speedup | Peak Memory | NPU Offload |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Samsung Galaxy S25 | Snapdragon 8 Elite (v79) | W8A16 | 38,174.00 ms *(FP16)* | **4.17 ms** | **9,154x** | 135.4 MB | 100.0% (144/144) |
| Samsung Galaxy S25 | Snapdragon 8 Elite (v79) | FP16 | 38,174.00 ms | **5.82 ms** | **6,559x** | 157.1 MB | 100.0% (158/158) |
| Arduino VENTUNO Q | Dragonwing IQ-8275 (v75) | W8A16 | 83,257.05 ms *(FP16)* | **7.72 ms** | **10,785x** | 38.1 MB | 100.0% (144/144) |
| Arduino VENTUNO Q | Dragonwing IQ-8275 (v75) | FP16 | 83,257.05 ms | **13.61 ms** | **6,117x** | 62.8 MB | 100.0% (158/158) |

3. **`Unsqueeze -> Concat -> ReduceSum` -> binary `Add` chain** (`LibreEfficientDetd0` BiFPN fusion, `0.00e+00` max abs diff):
   Completely eliminated all **75.02 ms** of BiFPN `ReduceSum` latency on Galaxy S25 (`75.02 ms -> 0.00 ms`, graph ops reduced `739 -> 666`, 100.0% NPU offload; backbone+BiFPN+heads now run in `~8.5 ms`, with only the export wrapper's 4.4M-element `/TopK` remaining in total wall-clock `238.50 ms` on S25 / `321.86 ms` on VENTUNO Q).

4. **Native Hexagon HTP `GridSample` for deformable attention** (`dfine`, `dfine-seg`, `deim`, `deimv2`, `rtdetrv4`, `ec`, `ec-seg`, `ec-pose`; replaces 4x `GatherElements` manual bilinear gather during opset >= 16 QNN tracing with zero accuracy loss):

| Model | Task | Device | Chipset / HTP | Before (4x `GatherElements`) | After (Native `GridSample`) | Speedup | Op Reduction | NPU Offload |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `LibreECs-pose` | `pose` | Samsung Galaxy S25 | Snapdragon 8 Elite (v79) | 216.61 ms | **46.59 ms** | **4.65x** | 2310 -> 1448 | 100.0% |
| `LibreECs-pose` | `pose` | Snapdragon X Elite CRD | SC8380XP (v73) | 376.77 ms | **86.32 ms** | **4.36x** | 2310 -> 1448 | 100.0% |
| `LibreECs-pose` | `pose` | Arduino VENTUNO Q | Dragonwing IQ-8275 (v75) | 332.32 ms | **82.85 ms** | **4.01x** | 2310 -> 1448 | 100.0% |
| `LibreDFINEn` | `detect` | Samsung Galaxy S25 | Snapdragon 8 Elite (v79) | 29.88 ms | **8.06 ms** (`6.75 ms` S26) | **3.71x** | 1283 -> 769 | 100.0% |
| `LibreDEIMv2pico` | `detect` | Samsung Galaxy S25 | Snapdragon 8 Elite (v79) | 16.11 ms | **5.92 ms** (`5.09 ms` S26) | **2.72x** | 1186 -> 672 | 100.0% |
| `LibreECs` | `detect` | Samsung Galaxy S25 | Snapdragon 8 Elite (v79) | 84.59 ms | **32.88 ms** | **2.57x** | 2502 -> 1473 | 100.0% |
| `LibreECs` | `detect` | Snapdragon X Elite CRD | SC8380XP (v73) | 153.68 ms | **63.34 ms** | **2.43x** | 2502 -> 1473 | 100.0% |
| `LibreECs` | `detect` | Arduino VENTUNO Q | Dragonwing IQ-8275 (v75) | 146.69 ms | **60.99 ms** | **2.41x** | 2502 -> 1473 | 100.0% |
| `LibreECs-seg` | `segment` | Samsung Galaxy S25 | Snapdragon 8 Elite (v79) | 88.07 ms | **36.67 ms** | **2.40x** | 2529 -> 1500 | 100.0% |
| `LibreECs-seg` | `segment` | Arduino VENTUNO Q | Dragonwing IQ-8275 (v75) | 151.31 ms | **67.23 ms** | **2.25x** | 2529 -> 1500 | 100.0% |
| `LibreDFINEn-seg` | `segment` | Samsung Galaxy S25 | Snapdragon 8 Elite (v79) | 43.47 ms | **22.87 ms** | **1.90x** | 1317 -> 803 | 100.0% |
| `LibreDFINEn-seg` | `segment` | Arduino VENTUNO Q | Dragonwing IQ-8275 (v75) | 73.63 ms | **43.22 ms** | **1.70x** | 1317 -> 803 | 100.0% |

5. **Pure-4D OBB deformable cross-attention + zero `Einsum` / `ScatterND` / `Mod`** (`LibreRTDETRv2n-obb`, `LibreRiODETRv2n-obb`):
   Refactored OBB rotation trigonometry from 6D `Einsum` and 5D `Cos`/`Sin` to pure-4D algebra (cutting trig ops by `32x`, max abs diff `<= 2.4e-7`), replaced in-place `head_angle_offset` slice assignment with a constant tensor (zero `ScatterND`), and replaced `torch.fmod + where` in `wrap_angle_01` with `angle - torch.floor(angle)` (zero ONNX `Mod` ops). Unlocked **100.0% single-subgraph Hexagon NPU compilation** across all 5 profiled Qualcomm SoCs (`X2 Elite`, `S26`, `S25`, `X Elite`, `VENTUNO Q`), delivering **`10.44 / 11.12 / 13.41 / 28.00 / 28.52 ms`** (`643/643` NPU) for `LibreRTDETRv2n-obb` and **`15.97 / 15.81 / 19.78 / 38.16 / 36.18 ms`** (`1047/1047` NPU) for `LibreRiODETRv2n-obb`.

#### Cross-chip scaling (`LibreYOLO9` family across 9 physical Qualcomm devices)

| Model | Device | Chipset / HTP | Precision | Inference Latency | Peak Memory | NPU Offload |
| --- | --- | --- | --- | --- | --- | --- |
| `LibreYOLO9t` | Samsung Galaxy S26 | Snapdragon 8 Elite Gen 5 (v81) | FP16 | **2.99 ms** | 157.9 MB | 100.0% (750/750 ops) |
| `LibreYOLO9t` | Samsung Galaxy S25 | Snapdragon 8 Elite (v79) | W8A16 | **3.44 ms** | 117.0 MB | 100.0% (810/810 ops) |
| `LibreYOLO9t` | Samsung Galaxy S25 | Snapdragon 8 Elite (v79) | FP16 | **3.57 ms** | 117.3 MB | 100.0% (750/750 ops) |
| `LibreYOLO9t` | Snapdragon X2 Elite CRD | SC8480XP (v81) | FP16 | **3.73 ms** | 45.7 MB | 100.0% (750/750 ops) |
| `LibreYOLO9t` | Snapdragon 8 Elite Gen 6 QRD | SM8950 (v85) | FP16 | **4.23 ms** | 145.6 MB | 100.0% (750/750 ops) |
| `LibreYOLO9t` | Arduino VENTUNO Q | Dragonwing IQ-8275 (v75) | W8A16 | **6.31 ms** | 20.5 MB | 100.0% (810/810 ops) |
| `LibreYOLO9t` | Arduino VENTUNO Q | Dragonwing IQ-8275 (v75) | FP16 | **7.22 ms** | 26.8 MB | 100.0% (750/750 ops) |
| `LibreYOLO9t` | Snapdragon X Elite CRD | SC8380XP (v73) | FP16 | **9.47 ms** | 43.2 MB | 100.0% (750/750 ops) |
| `LibreYOLO9t` | SA8775P ADP | Snapdragon Ride SA8775P (v73) | FP16 | **11.21 ms** | 98.2 MB | 100.0% (750/750 ops) |
| `LibreYOLO9t` | Dragonwing IQ-9075 EVK | Dragonwing IQ-9075 (v73) | FP16 | **11.58 ms** | 29.2 MB | 100.0% (750/750 ops) |
| `LibreYOLO9t` | Dragonwing RB3 Gen 2 | QCS6490 (v68) | W8A16 | **21.51 ms** | 24.3 MB | 100.0% (747/747 ops) |
| `LibreYOLO9E2Et` | S26 / X2 Elite / IQ-9075 / SA8775P | v81 / v81 / v73 / v73 | FP16 | **3.00** / **3.31** / **7.45** / **8.06 ms** | 29.8–151.1 MB | 100.0% (750/750 ops) |
| `LibreYOLO9s` | Samsung Galaxy S26 / X2 Elite | v81 / SC8480XP (v81) | FP16 | **3.63 ms** / **4.33 ms** | 151.1 / 43.9 MB | 100.0% (750/750 ops) |
| `LibreYOLO9s` | IQ-9075 EVK / SA8775P ADP | v73 / v73 | FP16 | **10.81 ms** / **11.21 ms** | 29.3 / 94.6 MB | 100.0% (750/750 ops) |
| `LibreYOLO9m` | S26 / X2E / S25 / XE / SA8775P / IQ-9075 / VQ | v81–v73 | FP16 | **6.50** / **7.79** / **8.65** / **15.46** / **22.83** / **23.39** / **24.95 ms** | 23.8–156.3 MB | 100.0% (536/536 ops) |
| `LibreYOLO9c` | S26 / X2E / S25 / XE / SA8775P / IQ-9075 / VQ | v81–v73 | FP16 | **7.22** / **9.15** / **10.12** / **18.26** / **26.29** / **26.51** / **29.77 ms** | 23.8–158.2 MB | 100.0% (569/569 ops) |

#### Cross-chip W8A16 real-silicon latency (v79 / v75 / v68, 100.0% NPU offload)

| Model | Task | Galaxy S25 (v79) | Arduino VENTUNO Q (v75) | Dragonwing RB3 Gen 2 (v68) | NPU Ops |
| --- | --- | --- | --- | --- | --- |
| `LibreMobileNetV4s-cls` | `classify` | **0.17 ms** | **0.29 ms** | **1.12 ms** | 74/74 (100%) |
| `LibreQuickSRNetm2` | `restore` | **0.18 ms** | **0.34 ms** | **1.07 ms** | 19/19 (100%) |
| `LibreResNet18-cls` | `classify` | **0.27 ms** | **0.46 ms** | **2.04 ms** | 36/36 (100%) |
| `LibreRealESRGANx4t` | `restore` | **0.65 ms** | **1.09 ms** | **3.86 ms** | 75/75 (100%) |
| `LibreConvNeXtV2atto-cls` | `classify` | **0.72 ms** | **1.41 ms** | — | 258/258 (100%) |
| `LibreViTti-cls` | `classify` | **0.83 ms** | **1.36 ms** | — | 371/371 (100%) |
| `LibreHRNetw32-pose` | `pose` | **0.88 ms** | **1.60 ms** | **5.95 ms** | 486/486 (100%) |
| `LibreYOLOXn` | `detect` | **0.96 ms** | **1.91 ms** | **4.70 ms** | 427/427 (100%) |
| `LibrePICODETs` | `detect` | **1.07 ms** | **1.76 ms** | **3.28 ms** | 633/633 (100%) |
| `LibreRTMDett` | `detect` | **3.07 ms** | **5.66 ms** | **22.49 ms** | 395/395 (100%) |
| `LibrePPYOLOEs` | `detect` | **3.37 ms** | **6.24 ms** | **26.51 ms** | 371/371 (100%) |
| `LibreYOLO9E2Et` (DWConv) | `detect` | **3.40 ms** | **6.29 ms** | **21.66 ms** | 810/810 (100%) |
| `LibreYOLO9t` (DWConv) | `detect` | **3.44 ms** | **6.31 ms** | **21.51 ms** | 810/810 (100%) |
| `LibreDeepLabv3mv3-sem` (1x1 fold) | `semantic` | **4.17 ms** | **7.72 ms** | — *(v69+)* | 144/144 (100%) |
| `LibreYOLO9s` (DWConv) | `detect` | **4.26 ms** | **8.07 ms** | **21.37 ms** | 807/807 (100%) |
| `LibreYOLONASs-pose` | `pose` | **5.42 ms** | **11.09 ms** | — | 554/554 (100%) |
| `LibreDEIMv2pico` (GridSample) | `detect` | **6.17 ms** | **10.64 ms** | — | 859/859 (100%) |
| `LibrePPLiteSegt50-sem` | `semantic` | **6.95 ms** | **9.00 ms** | **38.04 ms** | 149/149 (100%) |
| `LibreYOLO9m` (DWConv) | `detect` | **7.61 ms** | **14.61 ms** | **45.61 ms** | 596/596 (100%) |
| `LibreYOLO9P2s` (DWConv) | `detect` | **7.67 ms** | **15.59 ms** | **40.87 ms** | 1020/1020 (100%) |
| `LibreYOLO9c` (DWConv) | `detect` | **8.73 ms** | **18.35 ms** | **58.91 ms** | 627/627 (100%) |
| `LibreSSD300` | `detect` | **11.90 ms** | **19.11 ms** | **42.74 ms** | 161/161 (100%) |
| `LibreYOLONASs-obb` | `obb` | **16.58 ms** | **27.80 ms** | — | 553/553 (100%) |
| `LibreSegformerb0-sem` | `semantic` | **17.20 ms** | **28.46 ms** | — *(v69+)* | 327/327 (100%) |
| `LibreZipDepthb` (pure-4D) | `depth` | **18.56 ms** | **33.42 ms** | — | 144/144 (100%) |
| `LibreFCNr50` | `semantic` | **18.86 ms** | **31.15 ms** | — | 80/80 (100%) |
| `LibrePIDNets-sem` | `semantic` | **19.15 ms** | **32.10 ms** | — | 192/192 (100%) |
| `LibreDEKRw32-pose` | `pose` | **22.56 ms** | **29.71 ms** | — | 647/647 (100%) |
| `LibreDDRNets-sem` | `semantic` | **37.64 ms** | **60.44 ms** | — | 156/156 (100%) |

#### Multi-family & multi-task real-silicon latency (FP16, 100.0% NPU offload)

| Model | Task | Galaxy S25 (v79) | X Elite CRD (v73) | Arduino VENTUNO Q (v75) | NPU Ops |
| --- | --- | --- | --- | --- | --- |
| `LibreFOMOs` (`160x160`) | `point` | **0.14 ms** | — | **0.26 ms** | 40/40 (100%) |
| `LibreMobileNetV4s-cls` | `classify` | **0.23 ms** | **0.36 ms** | **0.46 ms** | 93/93 (100%) |
| `LibreQuickSRNetm2` | `restore` | **0.24 ms** | — | **0.64 ms** | 19/19 (100%) |
| `LibreResNet18-cls` | `classify` | **0.58 ms** | — | — | 51/51 (100%) |
| `LibreRealESRGANx4t` | `restore` | **0.76 ms** | — | **2.43 ms** | 74/74 (100%) |
| `LibreYOLOXn` | `detect` | **0.92 ms** (`0.74 ms` S26 / `0.85 ms` X2E) | **1.62 ms** | **1.89 ms** | 394/394 (100%) |
| `LibrePICODETs` | `detect` | **1.08 ms** (`1.05 ms` S26 / `1.09 ms` X2E) | **2.25 ms** | **2.03 ms** | 511/511 (100%) |
| `LibreViTti-cls` | `classify` | **1.35 ms** | — | **2.52 ms** | 386/386 (100%) |
| `LibreConvNeXtV2atto-cls` | `classify` | **1.43 ms** | — | **2.27 ms** | 259/259 (100%) |
| `LibreHRNetw32-pose` | `pose` | **1.46 ms** | — | **4.02 ms** | 747/747 (100%) |
| `LibreL2CSr18` (`448x448`) | `gaze` | **1.99 ms** | — | **5.87 ms** | 52/52 (100%) |
| `LibreYOLO9E2Et` (DWConv) | `detect` | **3.56 ms** (`3.00 ms` S26 / `3.31 ms` X2E) | **9.66 ms** | **7.22 ms** | 750/750 (100%) |
| `LibreYOLO9t` (DWConv) | `detect` | **3.57 ms** (`2.99 ms` S26 / `3.73 ms` X2E) | **9.47 ms** | **7.22 ms** | 750/750 (100%) |
| `LibreTEED` | `edge` | **3.73 ms** | — | **7.33 ms** | 93/93 (100%) |
| `LibreRTMDett` | `detect` | **3.89 ms** (`3.46 ms` S26 / `3.95 ms` X2E) | **7.24 ms** | **8.62 ms** | 335/335 (100%) |
| `LibrePPYOLOEs` | `detect` | **4.09 ms** (`3.26 ms` S26 / `3.83 ms` X2E) | **7.25 ms** | **9.22 ms** | 335/335 (100%) |
| `LibreYOLO9s` (DWConv) | `detect` | **4.51 ms** (`3.63 ms` S26 / `4.33 ms` X2E) | **14.56 ms** | **11.63 ms** | 750/750 (100%) |
| `LibreYOLONASs` | `detect` | **4.58 ms** | **8.63 ms** | **12.24 ms** | 432/432 (100%) |
| `LibreYOLONASs-pose` | `pose` | **5.22 ms** | **9.93 ms** | **14.33 ms** | 480/480 (100%) |
| `LibreDeepLabv3mv3-sem` (1x1 fold) | `semantic` | **5.82 ms** | — | **13.61 ms** | 158/158 (100%) |
| `LibreDEIMv2pico` (GridSample) | `detect` | **5.92 ms** (`5.09 ms` S26 / `5.23 ms` X2E) | **11.50 ms** | **10.76 ms** | 672/672 (100%) |
| `LibrePIDNets-sem` | `semantic` | **7.30 ms** | **13.98 ms** | **18.06 ms** | 208/208 (100%) |
| `LibreZipDepthb` (pure-4D) | `depth` | **7.72 ms** | **14.97 ms** | **13.89 ms** | 133/133 (100%) |
| `LibreDFINEn` (GridSample) | `detect` | **8.06 ms** (`6.75 ms` S26 / `6.97 ms` X2E) | **16.29 ms** | **15.77 ms** | 769/769 (100%) |
| `LibreDEIMn` (GridSample) | `detect` | **8.23 ms** | — | **15.94 ms** | 786/786 (100%) |
| `LibreRFDETRn` | `detect` | **8.64 ms** | — | — | 659/659 (100%) |
| `LibreYOLO9m` (DWConv) | `detect` | **8.65 ms** (`6.50 ms` S26 / `7.79 ms` X2E) | **15.46 ms** | **24.95 ms** | 536/536 (100%) |
| `LibreYOLO9P2s` (DWConv) | `detect` | **9.13 ms** | — | **20.44 ms** | 952/952 (100%) |
| `LibreYOLO9c` (DWConv) | `detect` | **10.12 ms** (`7.22 ms` S26 / `9.15 ms` X2E) | **18.26 ms** | **29.77 ms** | 569/569 (100%) |
| `LibreYOLONASs-obb` | `obb` | **12.73 ms** | — | **31.57 ms** | 455/455 (100%) |
| `LibreSSD300` | `detect` | **12.88 ms** | — | **29.98 ms** | 154/154 (100%) |
| `LibreRTDETRv4s` (GridSample) | `detect` | **12.99 ms** | **24.38 ms** | **25.55 ms** | 881/881 (100%) |
| `LibreRTDETRv2n-obb` (pure-4D) | `obb` | **13.41 ms** (`11.12 ms` S26 / `10.44 ms` X2E) | **28.00 ms** | **28.52 ms** | 643/643 (100%) |
| `LibreDDRNets-sem` | `semantic` | **13.64 ms** | **24.80 ms** | **32.20 ms** | 157/157 (100%) |
| `LibrePPLiteSegt50-sem` | `semantic` | **15.78 ms** | — | **26.41 ms** | 143/143 (100%) |
| `LibreDEKRw32-pose` | `pose` | **18.80 ms** | — | **46.36 ms** | 982/982 (100%) |
| `LibreRiODETRv2n-obb` (pure-4D) | `obb` | **19.78 ms** (`15.81 ms` S26 / `15.97 ms` X2E) | **38.16 ms** | **36.18 ms** | 1047/1047 (100%) |
| `LibreDFINEn-seg` (GridSample) | `segment` | **22.87 ms** | **40.35 ms** | **43.22 ms** | 803/803 (100%) |
| `LibreDepthAnythingV2s` | `depth` | **23.20 ms** | — | — | 394/394 (100%) |
| `LibreFCNr50` | `semantic` | **28.50 ms** | — | **86.23 ms** | 129/129 (100%) |
| `LibreSegformerb0-sem` | `semantic` | **29.37 ms** | **44.78 ms** | **49.18 ms** | 433/433 (100%) |
| `LibreECs` (GridSample) | `detect` | **32.88 ms** | **63.34 ms** | **60.99 ms** | 1473/1473 (100%) |
| `LibreECs-seg` (GridSample) | `segment` | **36.67 ms** | — | **67.23 ms** | 1500/1500 (100%) |
| `LibreECs-pose` (GridSample) | `pose` | **46.59 ms** | **86.32 ms** | **82.85 ms** | 1448/1448 (100%) |
| `LibreEfficientDetd0` (Add fold) | `detect` | **238.50 ms** | — | **321.86 ms** | 666/666 (100%) |

Cross-chip real-silicon numerical consistency for `LibreYOLO9t` FP16 on the
same input image:
- Galaxy S25 (v79) vs Galaxy S26 (v81): **bit-exact** (cosine `1.00000000`, MAE `0.000000`).
- Galaxy S25 (v79) vs Snapdragon X Elite (v73), Arduino VENTUNO Q (v75), and
  Dragonwing IQ-9075 (v73): cosine `0.99999995`, raw MAE `0.00175–0.00181`.

## Current boundaries

- **Static shapes only:** `dynamic=True` is rejected before tracing. Export at
  the exact `(H, W)` and `batch` you deploy with (default `batch=1`).
- **No embedded NMS:** `nms=True` is rejected because Hexagon HTP targets run
  pure tensor graphs cleanly with host-side NMS in `QnnBackend`.
- **Blocked families:** Variable-shape / rank-5 video / proposal-loop / DeformConv2d
  models (`faster_rcnn`, `birefnet`, `feynobg`, `vjepa2`, `levjepa`, etc.) remain
  blocked for QNN.
- **Exported but not validated:** `gtr` (`segment`, FP16 matches 7/9 instances),
  `gtr` (`obb`, FP16 box cosine 0.979 after query alignment at 1024),
  `rfdetr` (`pose`, unstable person matches), `dinodetr` (`detect`, memory and
  parity issues) and `ppdoclayoutv3` (`detect`) are marked `available`.
- **W8A16 tried and not validated:** `gtr`, `rtmdet` (`detect`); `gtr` (`segment`,
  `pose`, `obb`, `semantic`, `depth`); `dfine`, `ec`, `rfdetr` (`pose`); `rtdetrv2`,
  `riodetrv2` (`obb`); `dfine`, `unet`, `dinov2`, `lingbotvision` (`semantic`); `mobilenetv4`
  (`classify`). Use FP16 for these. The measured reason for each is in the tables
  above and in the registry.
- **Per-SoC and QAIRT version portability:** An AOT-compiled QNN EPContext
  binary targets a specific Hexagon HTP SoC/architecture (`qnn_target`) and
  matches the installed `onnxruntime-qnn` / QAIRT runtime version. Re-export
  with the matching `name=` when deploying to a different Hexagon generation.

See [export_support.md](export_support.md) for the canonical family/task matrix.
