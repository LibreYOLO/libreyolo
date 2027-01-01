# LibreYOLO Model Nomenclature

This document catalogs the model-naming conventions **currently in use** in
the LibreYOLO repository. It is descriptive — it records what is there today,
not a proposal. Sources of truth are the `FAMILY` and `FILENAME_PREFIX`
class constants in `libreyolo/models/<family>/model.py` and the
task-resolution rules in [`libreyolo/tasks.py`](../libreyolo/tasks.py).

## Model groups

Families are enrolled in coverage groups used by cross-family tests and
tooling. A group does not grant or restrict a user-facing capability; support
comes from the family's implemented API and format-specific capability checks.
The single source of truth is `MODEL_GROUPS` in
[`libreyolo/models/registry.py`](../libreyolo/models/registry.py); the CLI
inventory exposes each family's group, and
`tests/unit/test_model_registry.py` fails when a registered family is not
enrolled.

| Group | Meaning |
|---|---|
| `g0` | Flagship anchors (`yolo9`, `rfdetr`) required in shared-feature coverage. |
| `g1` | Trainable detector coverage set. |
| `g2` | Additional trainable-family coverage set. |
| `g3` | Families without a training implementation. |
| `g4` | Historical families with inference coverage (`deit`, `yolo1`-`yolo4`). |
| `s`  | Sibling APIs (SAM, open-vocab, VLM, zero-shot) covered separately. |

Groups classify **families, not tasks**. A task-scoped coverage run says so
explicitly (for example, "`g1` detect"). Capability decisions must remain
explicit at the family, task, and format surface rather than being inferred
from group membership.

## Filename schema

Every weight file follows:

```
Libre<FAMILY><size>[-<task>].pt
```

- `FAMILY` — family-specific prefix (see table below).
- `<size>` — single-letter or backbone-named size code. Always **lowercase**,
  attached directly to the family prefix with no separator.
- `<task>` — optional task suffix, hyphen-prefixed.
  Detect is **implicit** (no suffix), following the common YOLO naming convention.

## Family prefixes

The model families registered into the model factory (the VLM tier is a
separate category, covered in the note below). Most are detectors; `hrnet` is
pose-only; `deeplabv3`, `fcn`, `pidnet`, `ddrnet`, `segformer`, and `lingbotvision` are
semantic-only; `eomt` supports semantic, instance, and panoptic segmentation;
the `alexnet` / `deit` / `mobilenetv4` / `convnext` / `efficientnetv2` /
`resnet` / `swin` / `vgg` / `vit` families are classify-only:

| Family id (`FAMILY`) | Filename prefix | Casing rule applied |
|---|---|---|
| `yolox`     | `LibreYOLOX`    | All-caps acronym |
| `yolo1`     | `LibreYOLO1`    | All-caps acronym + version digit (YOLOv1 / Darknet, public domain; VOC-20, fixed 448) — inference-only |
| `yolo2`     | `LibreYOLO2`    | All-caps acronym + version digit (YOLOv2 / Darknet, public domain) — inference-only |
| `yolo3`     | `LibreYOLO3`    | All-caps acronym + version digit (YOLOv3 / Darknet, public domain) — inference-only |
| `yolo4`     | `LibreYOLO4`    | All-caps acronym + version digit (YOLOv4 / Darknet, public domain) — inference-only |
| `yolo7`     | `LibreYOLO7`    | All-caps acronym + version digit (YOLOv7 / MIT MultimediaTechLab/YOLO) |
| `yolo9`     | `LibreYOLO9`    | All-caps acronym + version digit |
| `yolo9_e2e` | `LibreYOLO9E2E` | All-caps acronym + version + variant |
| `yolo9_p2`  | `LibreYOLO9P2`  | All-caps acronym + version + variant (stride-4 small-object) |
| `libreyolo26` | `LibreYOLO26` | LibreYOLO's own YOLO family; the family id keeps the full name. Detect, segment, pose, obb and classify, all trainable |
| `yolonas`   | `LibreYOLONAS`  | All-caps acronym (hyphen dropped from `YOLO-NAS`) |
| `hrnet`     | `LibreHRNet`    | All-caps acronym (`HRNet`, High-Resolution Net); inference-only top-down pose |
| `dekr`      | `LibreDEKR`     | All-caps acronym (`DEKR`, Disentangled Keypoint Regression); inference-only bottom-up pose |
| `dfine`     | `LibreDFINE`    | All-caps acronym (hyphen dropped from `D-FINE`) |
| `deim`      | `LibreDEIM`     | All-caps acronym |
| `deimv2`    | `LibreDEIMv2`   | All-caps acronym + lowercase version |
| `tinyformer` | `LibreTinyFormer` | PascalCase word (`TinyFormer`) |
| `detr`      | `LibreDETR`     | All-caps acronym |
| `rtdetr`    | `LibreRTDETR`   | All-caps acronym (hyphen dropped from `RT-DETR`) |
| `rtdetrv2`  | `LibreRTDETRv2` | All-caps acronym + lowercase version |
| `riodetrv2` | `LibreRiODETRv2` | Upstream brand casing preserved (`RiO-DETRv2`, hyphen dropped); inference-only oriented-box family. Filenames always carry `-obb`; DOTA-v1.0 is the bare name, DIOR-R is the `-diorr` weight variant (`LibreRiODETRv2s-obb-diorr.pt`) |
| `rtdetrv4`  | `LibreRTDETRv4` | All-caps acronym + lowercase version |
| `rtmdet`    | `LibreRTMDet`   | Upstream brand casing preserved (`RTMDet`) |
| `rfdetr`    | `LibreRFDETR`   | All-caps acronym (hyphen dropped from `RF-DETR`) |
| `lwdetr`    | `LibreLWDETR`   | All-caps acronym (hyphen dropped from `LW-DETR`) |
| `domedetr`  | `LibreDOMEDETR` | All-caps acronym (hyphen dropped from `Dome-DETR`); trainable tiny-object detector. Canonical filenames always carry a dataset suffix (`LibreDOMEDETRs-aitod.pt`, `LibreDOMEDETRs-visdrone.pt`): there is no COCO checkpoint and no bare `LibreDOMEDETRs.pt` |
| `faster_rcnn` | `LibreFasterRCNN` | Upstream acronym and underscore retained in the family id; canonical filename drops punctuation; inference-only two-stage detector |
| `retinanet` | `LibreRetinaNet` | Upstream CamelCase brand preserved; inference-only one-stage focal-loss detector |
| `ssd`       | `LibreSSD`       | All-caps acronym; fixed-300 inference-only single-shot detector |
| `mask_rcnn` | `LibreMaskRCNN` | Upstream acronym and underscore retained in the family id; canonical filename drops punctuation; inference-only two-stage detection and instance segmentation |
| `fcn`       | `LibreFCN`      | All-caps acronym; inference-only semantic family. This is torchvision's dilated-ResNet adaptation, not the original VGG FCN-8s graph |
| `centernet` | `LibreCenterNet` | Upstream CamelCase brand preserved; inference-only center-point detector |
| `fcos`      | `LibreFCOS`     | All-caps acronym; inference-only anchor-free detector |
| `deeplabv3` | `LibreDeepLabv3` | Upstream brand casing preserved; inference-only semantic family whose canonical filenames require `-sem` |
| `efficientdet` | `LibreEfficientDet` | Upstream CamelCase brand preserved; inference-only BiFPN detector |
| `deformable_detr` | `LibreDeformableDETR` | Upstream name rendered as `DeformableDETR`; the family id retains the separator |
| `dinodetr`  | `LibreDINODETR`  | Upstream DINO detector rendered as `DINO-DETR`; the explicit `detr` suffix avoids collision with DINOv2 and Grounding DINO |
| `dinov2`    | `LibreDINOv2`   | All-caps acronym + lowercase version (DINOv2 backbone) |
| `eomt`      | `LibreEoMT`     | Mixed-case upstream brand preserved (`EoMT`) - semantic + instance + panoptic segmentation transformer family |
| `pidnet`    | `LibrePIDNet`   | All-caps acronym + `Net` brand casing - semantic-only real-time family |
| `ppliteseg` | `LibrePPLiteSeg` | Upstream brand casing preserved (`PP-LiteSeg`, hyphen dropped) - semantic-only real-time family; rectangular canvases; weights are non-commercial |
| `ddrnet`    | `LibreDDRNet`   | All-caps acronym + `Net` brand casing - semantic-only real-time two-branch CNN; whole-frame 1024x2048 canvas (1024x1024 is the train crop) |
| `unet`      | `LibreUNet`     | Mixed-case brand (`U-Net` hyphen dropped) - semantic-only encoder-decoder; modern same-padded S5-D16 + FCN head, not the 2015 Caffe graph; whole-frame 1024x2048 canvas (512x1024 is the train crop) |
| `segformer` | `LibreSegformer` | CamelCase preserved (upstream brand casing) — semantic-only transformer family; weights are non-commercial |
| `lingbotvision` | `LibreLingBotVision` | Upstream brand casing preserved (`LingBot-Vision`, hyphen dropped) — semantic-only ViT family; Apache-2.0 backbone weights |
| `picodet`   | `LibrePICODET`  | All-caps (`PicoDet` rendered uppercase) |
| `ppyoloe`   | `LibrePPYOLOE`  | All-caps, hyphen dropped (`PP-YOLOE` rendered uppercase) |
| `ec`     | `LibreEC`    | Short form of EdgeCrafter — used as the family alias for the three sibling upstream models `ECDet`, `ECPose`, `ECSeg` |
| `loopdvr` | `LibreLoopDVR` | Upstream mixed-case acronym preserved (`LoopDVR`) — looped transformer family covering `LoopDet`, `LoopSeg`, and `LoopPose` (`s`/`m`/`l`/`x`), with native inference, export, and fine-tuning |
| `l2cs`      | `LibreL2CS`     | All-caps acronym (`L2CS` gaze estimation) — inference-only |
| `fomo`      | `LibreFOMO`     | All-caps acronym (Faster Objects, More Objects) |
| `mobilenetv4` | `LibreMobileNetV4` | CamelCase preserved (MobileNet is not an acronym) — first classify-only family |
| `convnext`  | `LibreConvNeXt`  | CamelCase preserved (upstream brand casing `ConvNeXt`) — classify-only family |
| `convnextv2` | `LibreConvNeXtV2` | Upstream ConvNeXt V2 casing; classify-only family |
| `deit`      | `LibreDeiT`      | Upstream mixed-case acronym preserved (`DeiT`) — plain 224px classify-only museum family |
| `efficientnetv2` | `LibreEfficientNetV2` | CamelCase preserved (EfficientNet is not an acronym) — classify-only accuracy tier |
| `resnet`    | `LibreResNet`    | CamelCase preserved (`ResNet` brand casing) — classify-only baseline |
| `vit`       | `LibreViT`       | All-caps acronym (`ViT` classic Vision Transformer) — inference-only classifier |
| `alexnet`   | `LibreAlexNet`   | CamelCase preserved (`AlexNet` brand casing) — inference-only museum classifier |
| `vgg`       | `LibreVGG`       | All-caps acronym (`VGG`); classify-only, inference-only family |
| `swin`      | `LibreSwin`      | Upstream brand casing preserved (`Swin Transformer V1`) — classify-only and inference-only |
| `clip`      | `LibreCLIP`     | All-caps acronym (`CLIP` zero-shot classify + image/text embed) — inference-only |
| `siglip2`   | `LibreSigLIP2`  | Upstream brand casing preserved (`SigLIP`) + version (`SigLIP 2` zero-shot classify + image/text embed); inference-only |
| `pe`        | `LibrePE`       | All-caps acronym (`PE`, Perception Encoder) kept short so canonical filenames stay compact; zero-shot classify + image/text/video embed; inference-only |
| `vjepa2`    | `LibreVJEPA2`   | All-caps acronym + version (`V-JEPA 2`), hyphen dropped; video clip embedding (`embed`) + attentive-probe video classification (`classify`) |
| `levjepa`   | `LibreLeVJEPA`  | Upstream mixed-case name preserved; inference-only clip and patch video embeddings |
| `nafnet`    | `LibreNAFNet`   | All-caps acronym + CamelCase `Net`; restore-only image-restoration family |
| `raft`      | `LibreRAFT`     | All-caps acronym (RAFT); flow-only optical flow family |
| `neuflowv2` | `LibreNeuFlowv2` | Upstream brand casing `NeuFlow` + lowercase `v2`; flow-only optical flow family |
| `ddcolor`   | `LibreDDColor`  | Upstream mixed-case brand preserved (`DDColor`); restore-only automatic colorization family |
| `hvi_cidnet` | `LibreHVICIDNet` | All-caps upstream acronyms (`HVI-CIDNet`) with the separator retained only in the family id; restore-only low-light enhancement family |
| `lama`      | `LibreLaMa`     | Upstream mixed-case acronym preserved (`LaMa`); mask-guided inpainting under the restore task |
| `realesrgan` | `LibreRealESRGAN` | Upstream brand casing (`RealESRGAN`); restore-only super-resolution family |
| `quicksrnet` | `LibreQuickSRNet` | Upstream brand casing (`QuickSRNet`); compact restore-only super-resolution family |
| `swinir`    | `LibreSwinIR`    | Upstream brand casing (`SwinIR`); restore-only transformer super-resolution family |
| `depth_anything` | `LibreDepthAnythingV2` | CamelCase preserved + version (Depth Anything V2), depth-only |
| `depth_anything3` | `LibreDepthAnything3` | CamelCase preserved + version (Depth Anything 3), depth-only |
| `video_depth_anything` | `LibreVideoDepthAnything` | CamelCase preserved (Video Depth Anything); depth-only sequence family, one depth map per frame |
| `depthpro2` | `LibreDepthPro2` | CamelCase preserved (`DepthPro2`); metric image & video depth with focal-length estimation (`s`/`b`/`l`/`h`), Apple Sample Code License code and `apple-amlr` non-commercial research weights |
| `waft` | `LibreWAFT` | All-caps acronym (Warping-Alone Field Transforms), flow-only |
| `dpflow`    | `LibreDPFlow` | All-caps acronym `DP` (dual pyramid) + `Flow`; flow-only, inference-only. Canonical `LibreDPFlowm-flow.pt` is the FlyingThings3D stage; benchmark fine-tunes use the `WEIGHT_VARIANTS` suffixes `-sintel`, `-kitti`, `-spring` |
| `zipdepth`  | `LibreZipDepth` | CamelCase preserved (`ZipDepth` brand casing); depth-only lightweight CNN (speed/edge tier) |
| `midas`     | `LibreMiDaS` | Upstream mixed-case brand preserved (`MiDaS`); inference-only relative-depth museum family |
| `searaft`   | `LibreSEARAFT` | All-caps acronym (hyphen dropped from `SEA-RAFT`); flow-only, inference-only; canonical filenames require `-flow` |
| `moge2`     | `LibreMoGe2` | Upstream brand casing preserved (`MoGe`) + version; surface-normal-only |
| `moge3`     | `LibreMoGe3` | Upstream brand casing preserved (`MoGe`) + version; metric depth with point map and intrinsics, plus normals |
| `marigold_v2` | `LibreMarigoldV2` | Marigold V2 depth, normals and albedo; pinned Qwen base with task adapters |
| `memfof`    | `LibreMEMFOF` | All-caps acronym (`MEMFOF`); three-frame optical flow, flow-only |
| `teed`      | `LibreTEED` | All-caps acronym (`TEED`); edge-only tiny CNN specialist |
| `dexined`   | `LibreDexiNed` | Upstream brand casing preserved (`DexiNed`); edge-only base CNN specialist |
| `flowseek`  | `LibreFlowSeek` | Upstream brand casing (`FlowSeek`); flow-only, SEA-RAFT style recurrent optical flow with a frozen Depth Anything V2 encoder |
| `unimatch`  | `LibreUniMatch` | Upstream brand casing preserved (`UniMatch`); flow-only GMFlow optical flow family |
| `birefnet`  | `LibreBiRefNet` | CamelCase preserved (Bilateral Reference); matte-only background-removal family |
| `feynobg`   | `LibreFeyNobg` | CamelCase preserved (FeyNobg); matte-only background-removal family built on the BiRefNet architecture |
| `ben2`      | `LibreBEN2` | All-caps acronym plus version digit; matte-only BEN2 Base background-removal family |
| `vitmatte`  | `LibreViTMatte` | Upstream brand casing preserved (`ViTMatte`); trimap-guided matte family |
| `ppocr`     | `LibrePPOCR`    | All-caps acronym (PP-OCR brand, hyphen dropped); ocr-only two-stage text detection + recognition family |
| `ppdoclayoutv3` | `LibrePPDocLayoutV3` | Upstream brand casing preserved (`PP-DocLayoutV3`, hyphen dropped); detect-only document layout family with reading order; inference-only |
| `facerec`   | `LibreFaceEmbedder` | Descriptive family name (no upstream brand): embed-only two-stage face detection + identity-embedding family, inference-only |
| `sam3dbody` | `LibreSAM3DBody` | All-caps acronym plus CamelCase `Body` (hyphens dropped); mesh-only family. Named in full rather than shortened so it does not collide with the `LibreSAM` promptable-segmentation tier. Sizes are backbone codes: `d3` (DINOv3 ViT-H/16+) and `h` (ViT-H). This family wraps an optional third-party package rather than porting it; see ADR 0013 |
| `instanthmr` | `LibreInstantHMR` | Upstream brand casing preserved (`InstantHMR`); mesh-only family. Canonical filenames carry `-mesh`; the `m` size has a `-commercial` weight variant trained only on commercially usable images |

Casing rules observed in the table:

1. **Acronyms remain all-caps** (`YOLOX`, `YOLO9`, `YOLONAS`, `DFINE`, `DEIM`,
   `RTDETR`, `RFDETR`).
2. **Hyphens and dots from upstream branding are dropped**
   (`D-FINE` → `DFINE`, `RT-DETR` → `RTDETR`, `RF-DETR` → `RFDETR`,
   `YOLO-NAS` → `YOLONAS`).
3. **Version suffixes are lowercase** (`DEIMv2`, not `DEIMV2`).
4. **`ec` is a family alias, not a single model name.** The EdgeCrafter
   project ships three sibling upstream models — `ECDet`, `ECPose`, `ECSeg`
   — that share a backbone+encoder and differ only in the head. LibreYOLO
   collapses all three into one family (`FAMILY = "ec"`) with three task
   variants (`SUPPORTED_TASKS = ("detect", "pose", "segment")`); the
   filename prefix `LibreEC` is the short form of EdgeCrafter, with the
   task carried in the `-pose` / `-seg` suffix.

For these checkpoint-emitting detector families the casing rule is uniform:
**every family prefix is all-caps after `Libre`**, with the mixed-case
exceptions being lowercase version suffixes (`DEIMv2`, `RTDETRv2`,
`RTDETRv4`) and preserved upstream brand casing (`RTMDet`).

The VLM and promptable SAM tiers are separate categories and do not follow this
rule. Their weights-directory prefixes (`LibreQwen3VL`, `LibreQwen3VLEmbedding`, `LibreLFM2VL`,
`LibreSmolVLM2`, `LibreInternVL3`, `LibreFlorence2`, `LibreKosmos2`,
`LocateAnything`, `LibreGemma4`, `LibreMoondream`, `LibreMolmo2`, `LibreWeVisOneVL`, `LibreFalconPerception`, `LibreDeepSeekOCR`, `LibrePaddleOCRVL`, `LibreGLMOCR`, `LibreFalconOCR`, `LibreMODUS`, `LibreSAM`,
`LibreSAM2`, `LibreSAM3`, `LibreSAM31`, `LibreMobileSAM`, `LibrePicoSAM3`, `LibreEdgeTAM`)
are not registered
into the detector factory and do not emit `Libre<FAMILY><size>.pt` detector
checkpoints. Their `FILENAME_PREFIX` is only a weights-directory prefix for a
downloaded Hugging Face snapshot or promptable checkpoint, so upstream brand
casing (CamelCase) is intentionally preserved. See
[`librevlm_design.md`](librevlm_design.md) and
[`adr/0007-libresam-contract.md`](adr/0007-libresam-contract.md).

The grounding tier (`LibreGround`) is also separate from the checkpoint
factory. Its weights-directory prefixes (`LibreShowUI`,
`LibreGroundFlorence2`, `LibreGroundQwen3VL`) identify
downloaded Hugging Face snapshots. Ground wrappers that share an upstream
with a VLM family use distinct `FAMILY` ids (`ground_florence2`,
`ground_qwen3vl`) so they do not replace the VLM inventory row. These models
emit `Results.points` (task `point`). See
[`libreground_design.md`](libreground_design.md) and
[`adr/0020-libreground-contract.md`](adr/0020-libreground-contract.md).

The open-vocabulary detector tier is also separate from the checkpoint factory.
Its weights-directory prefixes (`LibreGroundingDINO`, `LibreOWLv2`,
`LibreOMDetTurbo`) identify
downloaded Hugging Face snapshots, not `Libre<FAMILY><size>.pt` checkpoints.
These models are discriminative text-conditioned detectors with calibrated
scores; they are not VLMs. Upstream brand casing is intentionally preserved.
See [`openvocab_design.md`](openvocab_design.md).

`LibreLLM` is a fourth sibling: an OpenAI-compatible chat client with no
weights, no `FILENAME_PREFIX`, and no `Results`. It is not registered in the
detector factory. See [`librellm.md`](librellm.md) and
[`adr/0019-librellm-contract.md`](adr/0019-librellm-contract.md).

## Size codes

Sizes are family-specific. The table below records what each family currently
ships:

| Family | Size codes |
|---|---|
| `yolox`     | `n`, `t`, `s`, `m`, `l`, `x` |
| `yolo1`     | `t` (tiny-yolov1, 448), `b` (yolov1, 448) (both fixed 448; the FC head forbids dynamic shapes) |
| `yolo2`     | `t` (yolov2-tiny, 416), `b` (yolov2, 608) |
| `yolo3`     | `t` (yolov3-tiny, 416), `b` (yolov3, 416), `spp` (yolov3-spp, 608) |
| `yolo4`     | `t` (yolov4-tiny, 416), `b` (yolov4, 608) |
| `yolo7`     | `b` (yolov7, 640) |
| `yolo9`     | `t`, `s`, `m`, `c` |
| `yolo9_e2e` | `t`, `s`, `m`, `c` (inherited from yolo9) |
| `yolo9_p2`  | `t`, `s` |
| `libreyolo26` | `n`, `s`, `m`, `l`, `xl` (640; obb 1024; classify 224) |
| `yolonas`   | `s`, `m`, `l` |
| `hrnet`     | `w32`, `w48` (parallel-stream width; fixed person-crop canvases 256x192 and 384x288) |
| `dekr`      | `w32` (HRNet parallel-stream width at 640; the export-friendly no-deformable-conv variant is recorded as `variant=no_dc` in checkpoint metadata, never in the size token) |
| `dfine`     | `n`, `s`, `m`, `l`, `x` |
| `deim`      | `n`, `s`, `m`, `l`, `x` |
| `deimv2`    | per-cfg (see `SIZE_CONFIGS`) |
| `tinyformer` | `s`, `m`, `l`, `x`, `xl` (all 640; `xl` must match before `x`/`l` in filename parsing) |
| `detr`      | `r50`, `r50dc5`, `r101`, `r101dc5` (ResNet depth plus optional dilated C5; all use a fixed 800 square) |
| `rtdetr`    | `r18`, `r34`, `r50`, `r50m`, `r101`, `l`, `x` |
| `rtdetrv2`  | detect: `r18`, `r34`, `r50`, `r50m`, `r101`; OBB: `n`, `s`, `m`, `l`, `x` (fixed 1024) |
| `riodetrv2` | `n`, `s`, `m`, `l`, `x`; native canvas from the checkpoint: 1024 (DOTA-v1.0), 800 (`-diorr`) |
| `rtdetrv4`  | `s`, `m`, `l`, `x` |
| `gtr`       | detect, segment, pose, depth: `s`, `m`, `l`, `x` (640); semantic: `s`, `m`, `l`, `x` (1024x2048 canvas); OBB: `s`, `x` (fixed 1024) |
| `rtmdet`    | `t`, `s`, `m`, `l`, `x` |
| `rfdetr`    | `n`, `s`, `m`, `l` |
| `lwdetr`    | `t`, `s`, `m`, `l`, `x` (upstream tiny / small / medium / large / xlarge; all at 640, which must stay a multiple of 64) |
| `faster_rcnn` | `n`, `s`, `m`, `l` (MobileNetV3 320-FPN / MobileNetV3 FPN / ResNet-50 FPN v1 / ResNet-50 FPN v2; public input sizes 320 / 800 / 800 / 800) |
| `retinanet` | `r50`, `r50v2` (ResNet-50 FPN v1 / ResNet-50 FPN v2; aspect-preserved short side 800, long side capped at 1333) |
| `ssd`       | `300` (SSD300 VGG16; input is always fixed at 300 x 300) |
| `mask_rcnn` | `r50` (ResNet-50 FPN v2 enhanced recipe; public input size 800) |
| `fcn`       | `r50`, `r101` (dilated ResNet-50 / ResNet-101; both use 520-pixel square inputs) |
| `centernet` | `resdcn18`, `dla34` (ResNet-18 with deformable upsampling / DLA-34 with deformable aggregation; both fixed at 512) |
| `fcos`      | `r50` (ResNet-50 FPN; short side 800, long side at most 1333, then stride-32 padding) |
| `deeplabv3` | `r50`, `r101`, `mv3` (dilated ResNet-50 / ResNet-101 / MobileNetV3-Large; all use fixed 520x520 stretch deployment) |
| `efficientdet` | `d0`, `d1`, `d2`, `d3`, `d4` (compound-scaled EfficientNet + BiFPN tiers at fixed 512 / 640 / 768 / 896 / 1024 square inputs) |
| `deformable_detr` | `r50ss`, `r50ssdc5`, `r50`, `r50refine`, `r50twostage` (single-scale, single-scale DC5, multi-scale base, iterative refinement, and refinement plus two-stage; all fixed at 800) |
| `dinodetr`  | `r50`, `r50s5`, `swinl` (ResNet-50 four-scale, ResNet-50 five-scale, and Swin-L five-scale; all fixed at 800) |
| `dinov2`    | `n`, `s`, `m`, `l` (projector width; all sizes share the DINOv2-S encoder) |
| `eomt`      | `s`, `b`, `l` — semantic: ADE20K 150-class at 512 (l only); segment: COCO 80-class at 640 (l only, also 1280); panoptic: COCO 133-class at 640 (s/b/l) |
| `pidnet`    | `s`, `m`, `l` (PIDNet Small/Medium/Large, Cityscapes checkpoints at 1024) |
| `ppliteseg` | `t50`, `b50`, `t75`, `b75` (`t`/`b` is the STDC1/STDC2 backbone; `50`/`75` is the source validation scale against Cityscapes' 1024x2048, giving native canvases of 512x1024 and 768x1536 - not a width multiplier) |
| `ddrnet`    | `s`, `m`, `l` (DDRNet-23-slim / DDRNet-23 / DDRNet-39; evaluate whole Cityscapes frames at 1024x2048, train on 1024x1024 crops) |
| `unet`      | `s` (UNet-S5-D16, base 64 channels; evaluates whole Cityscapes frames at 1024x2048, trains on 512x1024 crops) |
| `segformer` | `b0`, `b1`, `b2`, `b3`, `b4`, `b5` (MiT-b0..b5 encoder depth/width tiers; ADE20K at 512, b5 at 640) |
| `lingbotvision` | `s`, `b`, `l`, `g` (ViT-S/B/L distilled from the ViT-g teacher; g is the 1.1B teacher, loadable but no hosted weights; all at 512) |
| `picodet`   | `s`, `m`, `l` (320 / 416 / 640 input) |
| `ppyoloe`   | `s`, `m`, `l`, `x` (all at 640) |
| `ec`     | `s`, `m`, `l`, `x` |
| `loopdvr` | `s`, `m`, `l`, `x` (all at 640; detect, segment, pose) |
| `l2cs`      | `r18`, `r34`, `r50`, `r101`, `r152` (ResNet backbone depth) |
| `instanthmr` | `n`, `t`, `s`, `m` (HGNetV2-B0/B1/B2/B4 backbone; all at a fixed 288 person crop) |
| `fomo`      | `s`, `m`, `l` |
| `mobilenetv4` | `s`, `m`, `l` (conv-Small/Medium/Large) |
| `convnext`  | `t`, `s`, `b` (V1 Tiny/Small/Base) |
| `convnextv2` | `atto`, `femto`, `pico`, `n`, `t`, `b`, `l`, `h` (Atto through Huge) |
| `deit`      | `t`, `s`, `b` (plain DeiT Tiny/Small/Base, patch 16 at fixed 224; no distilled or 384px variants) |
| `efficientnetv2` | `b0`, `b1`, `b2`, `b3` (EfficientNetV2-base scaling tiers) |
| `resnet`    | `18`, `34`, `50`, `101` (ResNet depth) |
| `vit`       | `ti`, `s`, `b`, `l` (classic patch-16 Tiny/Small/Base/Large; all at 224) |
| `alexnet`   | `b` (the single torchvision ImageNet-1K graph; fixed 224 input) |
| `vgg`       | `16`, `19`, `16bn`, `19bn` (VGG depth plus optional batch normalization; all fixed 224) |
| `swin`      | `t`, `s`, `b`, `l` (Swin V1 Tiny/Small/Base/Large; patch 4, window 7, all at 224) |
| `nafnet`    | `s`, `l` (small width-32 / large width-64 restoration models). Weight variants select the degradation: `LibreNAFNetl-restore.pt` (GoPro deblur) and `LibreNAFNetl-restore-sidd.pt` (SIDD denoise, the model behind the `denoise` alias) |
| `raft`      | `s`, `l` (raft-small / raft, native resolution by default (`imgsz` caps the long side), padded to a multiple of 8). Weight variants of `l` select the fine-tuning set: `LibreRAFTl-flow.pt` (raft-things, canonical), `LibreRAFTl-flow-sintel.pt` (raft-sintel), `LibreRAFTl-flow-kitti.pt` (raft-kitti) |
| `neuflowv2` | `s` (the single released 9M-parameter network, default canvas 432x768). Training-data variants: `LibreNeuFlowv2s-flow.pt` (upstream `neuflow_mixed.pth`), `LibreNeuFlowv2s-flow-sintel.pt` and `LibreNeuFlowv2s-flow-things.pt` |
| `ddcolor`   | `t`, `l` (ConvNeXt-T and ConvNeXt-L encoders; both use a fixed 512 colorization graph and restore the source canvas) |
| `hvi_cidnet` | `t` (the 1.98M-parameter generalization checkpoint; native resolution with padding to a multiple of 8) |
| `lama`      | `b` (the single fixed-512 OpenCV Zoo QDQ ONNX graph embedded in a safe LibreYOLO checkpoint) |
| `realesrgan` | `x4`, `x2`, `x4t` (size code encodes scale + tier: `x4` = RealESRGAN_x4plus RRDBNet 4x quality default, `x2` = RealESRGAN_x2plus RRDBNet 2x, `x4t` = realesr-general-x4v3 SRVGG compact 4x fast/video tier) |
| `quicksrnet` | `m2` (QuickSRNet Medium architecture with 2x pixel-shuffle output; the scale is encoded in the size code) |
| `swinir`    | `s`, `m`, `l` (all 4x: lightweight SwinIR-S, real-world SwinIR-M, and real-world SwinIR-L) |
| `depth_anything` | `s`, `b`, `l`, `g` (ViT-S/B/L/G, all at 518) |
| `depth_anything3` | `l` (DA3MONO-LARGE ViT-L, native upper-bound 504) |
| `video_depth_anything` | `s`, `b`, `l` (ViT-S/B/L, 518 short side lower-bound, smaller for frames wider than 16:9; `b` and `l` weights are CC BY-NC 4.0) |
| `depthpro2` | `s`, `b`, `l`, `h` (ViT-S/B/L/H+-16 DINOv3 EVA presets; metric depth + FoV estimator, single image or buffered/unbuffered video; `apple-amlr` non-commercial weights) |
| `waft` | `t`, `s`, `m`, `l` by parameter count: `t` a2 DINOv3 ViT-S/16 (56.5 M), `s` a2 Depth Anything V2 ViT-S (56.9 M), `m` a1 Depth Anything V2 ViT-S (64.2 M, upstream's recommended checkpoint), `l` a2 Twins-SVT-Large (136.0 M); native resolution by default (`imgsz` caps the long side), the backbone is the weight variant (`-dinov3`, `-dav2`, `-twins`); `m` has no variant suffix |
| `dpflow`    | `m` (the single published DPFlow graph, 10.0M parameters; runs at the native frame size by default, pyramid depth chosen from the image diagonal; `imgsz` caps the long side) |
| `zipdepth`  | `b` (base, GPU/CPU convex upsampling), `bnpu` (base capacity with the separately trained unfold-free upsampling head for NPU/edge compilers); both at short-side 384 |
| `midas`     | `s` (MiDaS v2.1 Small, EfficientNet-Lite3, upper-bound 256), `l` (DPT-Large, ViT-L/16, minimal-resize 384) |
| `searaft`   | `s` (ResNet18 encoders, 4 iterations), `m` (ResNet34, 4 iterations), `l` (the `m` weights at 12 iterations, upstream's SEA-RAFT L); native resolution padded to a multiple of 8, long side capped at 960 |
| `moge2`     | `s`, `b`, `l` (official MoGe-2 ViT-S/B/L-14 normal checkpoints; all at native short side 518, `l` quality default) |
| `moge3`     | `l`, `g` (official MoGe-3 ViT-L/14 and ViT-g/14; `imgsz` 840 sets a 3600-token budget, inputs keep native resolution) |
| `marigold_v2` | `b` (20B Qwen base; task and depth-variant suffix select the adapter) |
| `memfof`    | `m` (single released network, ResNet-34 FPN at dim 512; native resolution, `imgsz` caps the long side at 1920). Bare `LibreMEMFOFm-flow.pt` is upstream MEMFOF-Tartan-T-TSKH; variants `-tartan`, `-tartan-t`, `-kitti`, `-sintel`, `-spring` are the other published stages and fine-tunes, one Hugging Face repo per file |
| `teed`      | `t` (tiny, 58,910 parameters; fixed 352 square) |
| `dexined`   | `b` (base, 35.2M parameters; fixed 352 square) |
| `flowseek`  | `t`, `s`, `m`, `l` (upstream FlowSeek-T/S/M/L: t and s share the ResNet-18 + DAv2 ViT-S weights at 4 and 12 iterations, m and l share the ResNet-34 + DAv2 ViT-B weights at 4 and 12; native resolution by default (`imgsz` caps the long side), padded to a multiple of 8) |
| `unimatch`  | `s` (GMFlow scale1, FlyingThings), `l` (GMFlow+ scale2 with 6 refinement steps, mixed data; quality default). Weight variants `-sintel` and `-kitti` select the `l` finetunes: `LibreUniMatchl-flow-sintel.pt`, `LibreUniMatchl-flow-kitti.pt` |
| `birefnet`  | `t` (BiRefNet_lite, Swin-T tier), `l` (BiRefNet general, Swin-L tier); both at fixed 1024 |
| `feynobg`   | `l` (single released variant: Swin-L tier with stage 3 deepened to 24 blocks, 263M params) at fixed 1024 |
| `ben2`      | `b` (the single public BEN2 Base checkpoint, 94M parameters) at fixed 1024 |
| `vitmatte`  | `s` (ViT-S backbone; native image resolution with bottom/right padding to a multiple of 32; nominal checkpoint canvas 512) |
| `ppocr`     | `t` (PP-OCRv5 mobile det + mobile rec, CPU tier), `l` (PP-OCRv5 server det + server rec, quality tier); detection long side 960 |
| `ppdoclayoutv3` | `l` (the single released variant, HGNetV2-L backbone) at fixed 800 |
| `clip`      | `b32`, `b16`, `l14` (ViT patch size baked in, all at 224) |
| `siglip2`   | `b16` (base patch-16 at 256), `so400m` (shape-optimized 400M patch-14 at 384) |
| `pe`        | `t16`, `s16` (patch-16 at 384), `b16` (patch-16 at 224), `l14` (patch-14 at 336), `g14` (gigantic patch-14 at 448) — ViT patch size baked in, resolution varies per size |

VLM snapshot families use model-specific size names:

| Family | Size codes |
|---|---|
| `molmo2` | `4b` (default), `8b`, `o-7b`; single-image point task |
| `wevisonevl` | `2b` (default), `4b`; Qwen3-VL backbone plus the `mask_decoder.pt` pixel decoder |
| `paddleocrvl` | `0.9b` (only size); PaddleOCR-VL-0.9B recognizer plus the PP-DocLayoutV2 layout detector under `layout/` in one mirror |
| `glmocr` | `0.9b` (only size); GLM-OCR recognizer plus the PP-DocLayoutV3 layout detector under `layout/` in one mirror |
| `falconocr` | `270m` (only size); Falcon OCR 1.5, mirror `LibreYOLO/LibreFalconOCR270m` |
| `falconperception` | `600m` (default, detect and segment), `300m` (detect only); vendored early-fusion transformer, no Hugging Face remote code |
| `libremodus` | `14b-a7b` (14B total parameters, approximately 7B active; external MODUS snapshot) |
| `deepseekocr` | `1` (DeepSeek-OCR, default; mirror `LibreYOLO/LibreDeepSeekOCR1`), `2` (DeepSeek-OCR-2; mirror `LibreYOLO/LibreDeepSeekOCR2`); both 3B MoE |

Promptable SAM tier size aliases:

| Family | Size codes |
|---|---|
| `sam` | `base`, `large`, `huge` |
| `sam2` | `tiny`, `small`, `base-plus`, `large` |
| `edgetam` | `edge` (the default and only shipped size; 1024px input) |
| `sam3` | `large` (the default and only shipped size) |
| `sam31` | `large` (the default and only shipped size) |
| `mobilesam` | `tiny` (the default and only shipped size) |
| `picosam3` | `pico` (the default and only shipped size; 96px ROI input) |

Open-vocabulary detector snapshot families use their own size codes:

| Family | Size codes |
|---|---|
| `grounding_dino` | `t` (Swin-T), `b` (Swin-B) |
| `owlv2` | `b16` (base patch-16 ensemble), `l14` (large patch-14 ensemble) |
| `omdet_turbo` | `t` (Swin-T, the only released checkpoint) |
| `ov_deim` | `s`, `m`, `l` (ViT-tiny / ViT-tinyplus / DINOv3-S backbones) |

Notes:

- Standard codes are `n` (nano), `t` (tiny), `s` (small), `m` (medium),
  `l` (large), `x` (xlarge).
- `yolo9` uses `c` for "compact" instead of `l`.
- `rtdetr` mixes backbone-named codes (`r18`, `r50`, …) with letter codes
  (`l`, `x`).

## Task suffixes

From `libreyolo/tasks.py`:

| Task          | Filename suffix |
|---|---|
| `detect`      | *(none — implicit)* |
| `segment`     | `-seg` |
| `semantic`    | `-sem` |
| `panoptic`    | `-panoptic` |
| `pose`        | `-pose` |
| `classify`    | `-cls` |
| `gaze`        | `-gaze` |
| `obb`         | `-obb` |
| `point`       | `-point` |
| `depth`       | `-depth` |
| `edge`        | `-edge` |
| `normal`      | `-normal` |
| `albedo`      | `-albedo` |
| `restore`     | `-restore` |
| `matte`       | `-matte` |
| `ocr`         | `-ocr` |
| `embed`       | `-embed` |
| `mesh`        | `-mesh` |
| `detect3d`    | `-detect3d` |
| `act`         | `-act` |
| `generate`    | `-generate` |
| `generate3d`  | `-generate3d` |
| `flow`        | `-flow` |

The factory accepts selected upstream-style aliases (`detection`, `det`,
`segmentation`, `keypoints`, `cls`, …) at the API boundary; only the canonical
names above appear in filenames.

`point` is the task for object-localization models whose learned output is a
single image coordinate per detection, exposed as `(x, y, class, confidence)`.
This keeps box detection under `detect` while allowing centroid-style models to
use point-specific result and validation contracts.

`pose` is the task for per-instance keypoint estimation. Models expose
`Results.keypoints` with shape `(N, K, 3)` in original-image coordinates; the
last dimension is `(x, y, confidence)`, and rows align exactly with
`Results.boxes`. Top-down families such as HRNet first obtain person regions,
then run a pose head on one fixed crop per person. Their end-to-end validation
score therefore depends on the selected person detector as well as the pose
head. Canonical pose filenames retain the `-pose` suffix even when pose is the
family's only task.

`semantic` is the task for dense semantic segmentation: one class label per
pixel with no instance separation. `segment` remains the task for
instance segmentation (per-object masks). Semantic models expose
`Results.semantic_mask` and use per-pixel validation metrics (mIoU,
pixel accuracy) instead of box/mask mAP.

`panoptic` is the task for panoptic segmentation: every pixel gets exactly one
non-overlapping label, unifying `semantic` "stuff" (amorphous regions) with
`segment` "things" (countable instances). Panoptic models expose
`Results.panoptic` (a `(H, W)` segment-id map plus `segments_info`) and are
scored with Panoptic Quality (PQ = SQ x RQ) rather than mIoU or mask mAP. The
canonical suffix is the full word `-panoptic` (not an abbreviation), so
`LibreEoMTs-panoptic.pt` is a first-class panoptic checkpoint, not a `segment`
checkpoint in disguise. Ground truth follows the COCO-panoptic format
(`PanopticDataset`) and `model.val()` reports PQ / SQ / RQ split into things and
stuff. The per-family panoptic postprocess is what a model family provides (a
family without it raises from `_postprocess`); the `eomt` family implements it
as a Mask2Former-style non-overlapping thing+stuff merge.

`depth` is the task for dense monocular depth estimation. Models expose
`Results.depth_map`, a float `(H, W)` relative inverse-depth map on the
original image canvas. Higher values mean closer to the camera; no metric unit
is implied without user-side calibration.

Inverse depth is the default `DepthMap.encoding`. Marigold V2 also declares
`depth` and `log_depth`, which increase with distance and are affine-relative
in their named spaces. See ADR 0025. Its default depth file is
`LibreMarigoldV2b-depth.pt` (Log-stage2); the six other depth variants use
`LibreMarigoldV2b-depth-<variant>.pt`. See ADR 0027 for the variant list.

Video Depth Anything is a depth sequence family: every source is one ordered
frame sequence, `N` frames give `N` depth maps in one relative scale, and a
single image is a one-frame sequence. See ADR 0006 and ADR 0032.

`flow` is the task for dense optical flow. Models expose `Results.flow`, a
float32 `(H, W, 2)` displacement field on the original canvas of the first
frame: `flow.data[y, x]` is `(dx, dy)` in pixels from frame `t` to frame
`t + 1`, `+x` right and `+y` down, with an optional `(H, W)` confidence map.
Every multi-image source is a sequence and `N` frames give `N - 1` results;
a single image is an error. Families that need more than two frames declare
`FLOW_CONTEXT = (before, after)`. Validation reports end-point error and the
1 px, 3 px and KITTI Fl-all outlier rates. See ADR 0032. MEMFOF declares
`FLOW_CONTEXT = (1, 0)`: it reads frames `t - 1`, `t`, `t + 1` and reports the
forward flow of frame `t`.

Views and saving: `plot()` draws the Middlebury colour wheel, `plot(arrows=True)`
draws arrows on the frame, `plot(warp=True)` shows the next frame warped back
onto the current one as a correctness check; `predict(save=True, arrows=...,
warp=...)` writes the chosen view and `predict(save_flow=True)` writes each
pair's raw field as `<frame stem>_<frame index>.flo` (`FlowField.save` writes
`.flo` or `.npy`); `show=True` previews the view per pair. `imgsz` is the
maximum long side for the flow families that run at native resolution (RAFT,
WAFT, FlowSeek, DPFlow, default 8192 so nothing is resized unless asked; SEA-RAFT
caps at 960 and MEMFOF at 1920): larger frames are downscaled before the network
and the flow is rescaled back to the original canvas; NeuFlow v2 stretches to
its 432x768 canvas or an explicit `imgsz` multiple of 16.

```python
m = LibreYOLO("LibreSEARAFTm-flow.pt")
r = m(["a.jpg", "b.jpg"])[0]
r.plot(arrows=True, save=True)          # frame with arrows
r.plot(warp=True, save=True)            # frame t | frame t+1 warped onto t
r.flow.save("a.flo")                    # raw (H, W, 2) field
m("clip.mp4", save=True, warp=True, save_flow=True)   # video of the warp check plus one .flo per pair
```

`albedo` predicts `Results.albedo`, a float32 `(H,W,3)` linear-RGB reflectance
map in `[0,1]`. Its preview uses sRGB while the numeric payload remains linear.
The first checkpoint is `LibreMarigoldV2b-albedo.pt`; see ADR 0026.

`edge` is the task for dense edge detection. Models expose `Results.edges`, a
float32 `(H, W)` probability map in `[0, 1]` on the original image canvas.
`EdgeMap.binary(threshold)` produces a boolean mask. Plotting renders the
continuous map as inverted grayscale (high-confidence edges are black), but
does not alter the stored probabilities. Validation reports BSDS-style ODS and
OIS F-measures after non-maximum thinning with one-to-one pixel matching.

`normal` is the task for dense surface-normal estimation. Models expose
`Results.normal_map` (also available as `Results.normals`), a float32
`(H, W, 3)` unit-vector field in `[-1, 1]` on
the original image canvas at its original resolution. Vectors use the OpenCV
camera frame: `+x` points right, `+y` points down, and `+z` points into the
scene. Normals face the camera (`n . ray < 0` for each visible surface), so a
fronto-parallel wall facing the viewer is `(0, 0, -1)`. The RGB mapping
`(normal + 1) / 2` is a visualization produced by plotting and saving; it is
never the stored payload. Each family converts its upstream convention at the
family boundary before constructing `NormalMap`.

`restore` is the task for paired image restoration, including deblurring,
denoising, and super-resolution. Models expose `Results.restored`, a uint8 RGB
`(H, W, 3)` image. For deblur/denoise the restored canvas equals the input; for
super-resolution it is `Results.restore_scale` times larger on each axis
(`restore_scale` is `1` for deblur/denoise and every non-super-resolution
result). Canonical restore filenames must carry the `-restore` suffix; task
aliases such as `deblur`, `denoise`, `restoration`, `sr`, `super-resolution`,
and `upscale` resolve to `restore` at the API boundary.

`matte` is the task for background removal / dichotomous image segmentation.
Models expose `Results.matte`, a float `(H, W)` soft alpha map in `[0, 1]` on
the original image canvas (`1` = foreground, `0` = background), plus
`results.cutout()` (RGBA) and a transparent-PNG `results.save()`. Canonical
matte filenames must carry the `-matte` suffix; task aliases such as `matting`,
`background-removal`, `rembg`, and `dis` resolve to `matte` at the API boundary.
See ADR 0010 for the full contract.

Document layout families (`ppdoclayoutv3`) use the `detect` task: boxes over
layout classes such as text, titles, tables and figures. Their `Results` rows
are sorted in reading order and carry `Results.reading_order`, a one-based
integer rank per box (the same shape and slicing rules as `track_id`). It is
the rank among the regions kept at the requested `conf`; a `classes=` filter or
`max_det` cut keeps the surviving boxes' ranks, so the values can have gaps.
Other families leave `Results.reading_order` as `None`.

`ocr` is the task for located text: detection quads plus transcripts. Models
expose `Results.ocr`, a list of text regions each carrying a 4-point `polygon`
in original-image coordinates, the recognized `text`, and recognition plus
detection confidences, in reading order (top to bottom, then left to right).
Detection quads are genuine polygons (rotated text) and do not populate
`Results.boxes`. Canonical ocr filenames must carry the `-ocr` suffix; task
aliases `text`, `text-recognition`, and `text_recognition` resolve to `ocr` at
the API boundary.

`embed` turns an image, image region, or paired-tower text into a float32,
L2-normalized vector whose dot product measures agreement. Whole-image results
carry `Results.embeddings` with shape `(1, D)` and no boxes; region results use
`(N, D)` rows aligned with `Results.boxes`. Paired image/text families expose
`model.embed_text(texts) -> (M, D)`; a string passed to `model(...)` remains an
image path and is never inferred to be text. `Gallery` stores named references
for any shape, while `FaceGallery` remains its compatibility alias.

Dedicated embed checkpoints use `-embed`. Dual-task CLIP, SigLIP2 and PE reuse
their existing `-cls` two-tower artifact with an explicit `task="embed"`; no
duplicate artifact is published for identical weights. PE additionally accepts a
finite video under `task="embed"` and returns one row for the whole clip rather
than one per frame. DINOv2 likewise loads
an existing family checkpoint and bypasses its task head. Task aliases
`facial-recognition`, `face-recognition`, `recognition`, `face`, `faceid`,
`embedding`, and `reid` resolve to `embed` at the API boundary. See ADR 0017
for the face-region contract and ADR 0015 for the general contract.
`mesh` is the task for human body mesh recovery: recovering a posed 3D body per
detected person. Models expose `Results.meshes`, row-aligned with
`Results.boxes` exactly as pose keypoints are, carrying the parametric core
(`global_orient`, `body_pose`, `betas`, `transl`) plus decoded `vertices`,
`joints3d` and `joints2d`. Everything is in the camera frame of the original
image, with metric translation in meters and `joints2d` in original-image
pixels; there is no world frame in this version. Parameter layouts vary by body
model, so `Meshes.body_model` names the parameterization and shapes are read
from the tensors rather than assumed. Canonical mesh filenames must carry the
`-mesh` suffix; task aliases `body-mesh`, `hmr`, and `human-mesh-recovery`
resolve to `mesh` at the API boundary. Note that `smpl` is deliberately *not*
an alias: the shipped body model is MHR, and accepting the name would imply an
interoperability that is not provided. See ADR 0013 for the full contract.

Dataset and label contracts are documented in
[`dataset_schema.md`](dataset_schema.md). A task is supported by a model family
only when it appears in that family's `SUPPORTED_TASKS`.

## Per-family task support

The VLM tier is separate from the detector checkpoint factory. LibreMODUS is
the multi-task analysis family in that tier:

| Family | `SUPPORTED_TASKS` | Default | Notes |
|---|---|---|---|
| `libremodus` | `("detect", "depth", "normal", "edge")` | detect | External `14b-a7b` snapshot; standard tasks plus image-conditioned `any2any()`; inference-only; no RGB output |
| `deepseekocr` | `("ocr",)` | ocr | Vendored port, sizes `1` and `2`; `prompt="ocr"` / `"markdown"` / `"free"`, `resolution=` tiny to gundam; inference-only, `val()` runs the OCR validator |

The promptable SAM tier is separate from the detector checkpoint factory. Its
families all expose the promptable `segment` task:

| Family | `SUPPORTED_TASKS` | Default | Notes |
|---|---|---|---|
| `sam` | `("segment",)` | segment | SAM-1 image prompting |
| `sam2` | `("segment",)` | segment | SAM-2 image prompting; video deferred |
| `edgetam` | `("segment",)` | segment | EdgeTAM image prompting; video deferred |
| `sam3` | `("segment",)` | segment | SAM 3 visual and concept prompting |
| `sam31` | `("segment",)` | segment | SAM 3.1 image path, same prompting as `sam3`; video deferred |
| `mobilesam` | `("segment",)` | segment | MobileSAM image prompting |
| `picosam3` | `("segment",)` | segment | PicoSAM3 box prompting |

Detector-factory family support follows:

| Family    | `SUPPORTED_TASKS`                   | Default | Notes |
|---|---|---|---|
| `yolox`     | `("detect",)` (default)             | detect | detect-only |
| `yolo1`     | `("detect",)` (default)             | detect | YOLOv1 (Darknet, public domain); Pascal VOC 20 classes, fixed 448; inference-only in LibreYOLO |
| `yolo2`     | `("detect",)` (default)             | detect | YOLOv2/YOLO9000 (Darknet, public domain); inference-only in LibreYOLO |
| `yolo3`     | `("detect",)` (default)             | detect | YOLOv3 (Darknet, public domain); inference-only in LibreYOLO |
| `yolo4`     | `("detect",)` (default)             | detect | YOLOv4 (Darknet, public domain); inference-only in LibreYOLO |
| `yolo7`     | `("detect",)` (default)             | detect | YOLOv7 (MIT MultimediaTechLab/YOLO); trainable via SimOTA loss |
| `yolo9`     | `("detect",)`                       | detect | detect-only (non-detect flagship variants removed in #436) |
| `yolo9_e2e` | `("detect",)` (default)             | detect | detect-only |
| `yolo9_p2`  | `("detect",)`                       | detect | detect-only |
| `libreyolo26` | `("detect", "segment", "pose", "obb", "classify")` | detect | one architecture for five tasks; any task can start from detector weights with `train(pretrained=...)`, except classification in size `s` |
| `dfine`     | `("detect", "segment", "semantic", "pose")` | detect | segment uses the D-FINE-seg mask head; semantic the D-FINE-seg dense head on the 1024x2048 Cityscapes canvas (19 classes); pose the D-FINE-seg keypoint head (COCO 17-keypoint person); COCO `-seg`, Cityscapes `-sem` (all sizes) and COCO `-pose` (size `s` only) weights on HF; fine-tuning another task from detect weights needs an explicit transfer flag |
| `deim`      | `("detect",)` (default)             | detect | detect-only |
| `deimv2`    | `("detect",)` (default)             | detect | detect-only |
| `gtr`       | `("detect", "segment", "pose", "obb", "depth", "semantic")` | detect | all tasks trainable; segment adds the GTRSeg mask head, pose is COCO 17-keypoint person, OBB uses the upstream DOTA v1.0 class order with `s`/`x` only, depth returns inverse depth, semantic is Cityscapes 19-class |
| `tinyformer` | `("detect",)`                      | detect | detect-only; dataset-variant weights `-visdrone` (nc=10) and `-obj2coco` |
| `detr`      | `("detect",)`                       | detect | original DETR; inference-only (no trainer, `train()` raises); fixed 800 square |
| `rtdetr`    | `("detect",)` (default)             | detect | detect-only |
| `rtdetrv2`  | `("detect", "obb")`               | detect | OBB uses the DOTA `n`/`s`/`m`/`l`/`x` graph and is inference-only; detect remains trainable |
| `riodetrv2` | `("obb",)`                         | obb    | inference-only; DOTA-v1.0 (nc=15) default, `-diorr` variant (nc=20) |
| `rtdetrv4`  | `("detect",)` (default)             | detect | detect-only |
| `lwdetr`    | `("detect",)`                       | detect | detect-only; inference-only (no trainer, `train()` raises) |
| `faster_rcnn` | `("detect",)`                     | detect | detect-only; inference-only native RPN + RoI graph; official COCO heads map sparse 91-way ids to contiguous COCO-80 |
| `retinanet` | `("detect",)`                       | detect | detect-only; inference-only native focal-loss head and P3-P7 anchor graph; official COCO heads map sparse 91-way ids to contiguous COCO-80 |
| `ssd`       | `("detect",)`                     | detect | detect-only; inference-only fixed-300 VGG16 graph; official COCO head maps sparse 91-way ids to contiguous COCO-80 |
| `mask_rcnn` | `("detect", "segment")`          | segment | shared official COCO checkpoint; segment is default and detect skips the mask branch; inference-only; sparse COCO-91 ids map to contiguous COCO-80 |
| `fcn`       | `("semantic",)`                   | semantic | inference-only torchvision ResNet FCN, not the original VGG FCN-8s; 21 COCO-trained VOC-style labels; primary logits drive predict/val and the auxiliary head is retained for checkpoint fidelity |
| `centernet` | `("detect",)`                      | detect | detect-only; inference-only fixed-512 affine pipeline; top-100 center decoding without NMS |
| `fcos`      | `("detect",)`                     | detect | detect-only; inference-only native dense graph; official 91-column COCO head maps sparse ids to contiguous COCO-80 |
| `deeplabv3` | `("semantic",)`                    | semantic | background plus 20 VOC-named classes, trained on the matching COCO subset; fixed 520; inference + `val`; `train()` raises |
| `efficientdet` | `("detect",)`                    | detect | EfficientDet D0-D4; inference-only; fixed native resolution per size; ONNX, TorchScript, OpenVINO, and TensorRT export parity validated |
| `rtmdet`    | `("detect", "segment")` (default: detect) | detect | RTMDet-Ins uses `-seg`; detect training is implemented and directly callable, segment training is not implemented |
| `picodet`   | `("detect",)` (default)             | detect | detect-only |
| `ppyoloe`   | `("detect",)` (default)             | detect | detect-only; no task suffix; pretrained weights linked from the source CDN, not mirrored |
| `rfdetr`    | `("detect", "segment", "pose", "obb")` | detect | seg uses smaller sizes; pose/OBB use detect sizes; dataset-variant weights `-ui` (class-agnostic UI elements, nc=1) |
| `dinov2`    | `("semantic", "classify", "embed")` | semantic | DINOv2 backbone + task head; embed bypasses heads and returns the 384-d final CLS token at 224 (all sizes share DINOv2-S); no text tower |
| `eomt`      | `("semantic", "segment", "panoptic")` | semantic | DINOv2 backbone; sizes s/b/l. Semantic: ADE20K 150-class at 512. Instance segment: COCO 80-class at 640 (l also at 1280). Panoptic: COCO 133-class at 640. Upstream ships no COCO instance checkpoint at s/b. DINOv3 variants excluded |
| `pidnet`    | `("semantic",)`                     | semantic | real-time PIDNet semantic segmentation; s/m/l at 1024; Cityscapes 19-class checkpoints; inference + `val`; not trainable in LibreYOLO |
| `ppliteseg` | `("semantic",)`                     | semantic | real-time PP-LiteSeg (STDC backbone + SPPM + UAFM decoder); t50/b50 at 512x1024 and t75/b75 at 768x1536, Cityscapes 19-class. Pretrained weights are NON-COMMERCIAL (Cityscapes dataset terms); trainable, and weights trained from scratch carry no such restriction. The 75 recipe trains on a 768x768 crop and validates on 768x1536 |
| `ddrnet`    | `("semantic",)`                     | semantic | official DDRNet port; s/m ship Cityscapes 19-class checkpoints (MIT implied, trained on non-commercial Cityscapes), l has no released Cityscapes checkpoint; fresh models train from the official ImageNet backbone; trainable |
| `unet`      | `("semantic",)`                     | semantic | UNet-S5-D16 + FCN head (mmseg same-padded 2D graph, not the 2015 Caffe valid-convolution U-Net); size `s` evaluates at 1024x2048 and trains on 512x1024 crops, Cityscapes 19-class, Apache-2.0 weights; trainable |
| `segformer` | `("semantic",)`                     | semantic | SegFormer MiT-b0..b5 encoder + all-MLP decode head; ADE20K 150-class at 512 (b5 at 640). Pretrained weights are NON-COMMERCIAL (NVIDIA Source Code License, research/evaluation only); also trainable from scratch via `model.train(...)` for unrestricted use |
| `lingbotvision` | `("semantic",)`                 | semantic | LingBot-Vision self-supervised ViT (Apache-2.0, arXiv:2607.05247) + 1x1 dense head (the report's linear probe); s/b/l/g at 512; ADE20K 150-class hosted weights for s/b/l; head-only training by default (`freeze_backbone=False` for full fine-tune) |
| `yolonas`   | `("detect", "pose", "obb")`         | detect | pose adds size `n`; obb is YOLO-NAS-R (DOTA2, s/m/l at 1024, trainable) |
| `hrnet`     | `("pose",)`                          | pose   | inference-only top-down COCO-17 pose; `w32` uses 256x192 crops, `w48` uses 384x288; configurable person detector |
| `dekr`      | `("pose",)`                          | pose   | inference-only bottom-up COCO-17 pose; no person detector; `LibreDEKRw32-pose.pt` at 640; person boxes are derived from decoded keypoints, not predicted |
| `ec`     | `("detect", "pose", "segment")`     | detect | all three tasks |
| `loopdvr` | `("detect", "pose", "segment")`    | detect | looped ViT + recurrent decoder (Apache-2.0 code and COCO weights); trainable on all three tasks; ONNX, TorchScript, and QNN export validated |
| `l2cs`      | `("gaze",)`                         | gaze   | inference-only; two-stage (face detector + gaze head); not trainable in LibreYOLO |
| `instanthmr` | `("mesh",)`                     | mesh   | best-effort fine-tuning from a pretrained checkpoint on YOLO-pose COCO-17 person keypoints (no from-scratch training, no `val`); two-stage (person detector, RF-DETR by default, + per-crop MHR regression); ONNX export of the crop network with the MHR body; `n`/`t`/`s`/`m` weights CC BY-NC 4.0, `m` `-commercial` variant Apache-2.0 |
| `fomo`      | `("point",)`                        | point  | point-only localizer model |
| `depth_anything` | `("depth",)`                   | depth  | Depth Anything V2 (DINOv2 + DPT); sizes `s`/`b`/`l`/`g` all at 518; predict + zero-shot `val`; not trainable in LibreYOLO |
| `depth_anything3` | `("depth",)`                  | depth  | Depth Anything 3 mono (ViT-L + DPT); size `l` at upper-bound 504; recommended quality default; Apache-2.0 code/weights; predict + zero-shot `val`; not trainable in LibreYOLO |
| `depthpro2` | `("depth",)`                        | depth  | Apple Depth Pro 2 metric image and video depth + FoV estimator (`s`/`b`/`l`/`h`, `SEQUENCE_INPUT = True`); Apple Sample Code License subtree + `apple-amlr` non-commercial weights; predict + zero-shot `val`; not trainable or exportable in LibreYOLO |
| `zipdepth`  | `("depth",)`                        | depth  | ZipDepth lightweight CNN (RepVGG encoder + FPN decoder, DA2-L distilled); sizes `b`/`bnpu` at short-side 384; predict + zero-shot `val` + fixed-resolution ONNX/TorchScript export; MIT code and weights; not trainable in LibreYOLO |
| `midas`     | `("depth",)`                        | depth  | MiDaS relative inverse depth, defined only up to a per-image scale and shift; higher means closer and values have no metric unit. Sizes `s`/`l`; predict + zero-shot `val` + fixed-resolution ONNX/TorchScript/TensorRT/OpenVINO export; inference-only |
| `flowseek`  | `("flow",)`                         | flow   | FlowSeek (ICCV 2025) optical flow; `FLOW_CONTEXT = (0, 0)`; predict + `val`; Apache-2.0 code; m/l embed the CC BY-NC 4.0 DAv2 Base encoder (non-commercial); not trainable in LibreYOLO |
| `moge2`     | `("normal",)`                       | normal | MoGe-2 ViT-S/B/L-14 normal models; sizes `s`/`b`/`l` at native short-side 518 (`l` quality default); OpenCV camera-frame unit normals; predict + zero-shot `val` + fixed-resolution ONNX export; official code and checkpoints are MIT; not trainable in LibreYOLO |
| `moge3`     | `("depth", "normal")`             | depth  | MoGe-3 ViT-L/g-14 with sparse volumetric refinement; metric depth (`encoding="depth"`, `metric=True`) plus point map, pixel intrinsics, and validity mask on `Results.depth_map`, or OpenCV-frame unit normals; predict + zero-shot `val`; fixed-resolution normal export; MIT code and weights; not trainable in LibreYOLO |
| `teed`      | `("edge",)`                         | edge   | TEED tiny edge CNN at 352; MIT architecture source; predict + ODS/OIS `val` + fixed-resolution ONNX; local checkpoints only because the released BIPED-trained weights are non-commercial |
| `unimatch`  | `("flow",)`                         | flow   | UniMatch / GMFlow optical flow; sizes `s` (scale1) and `l` (scale2 + 6 refinement steps) at native geometry rounded up to 16 / 32; MIT code, weights hosted under the implied MIT grant; predict only, not trainable in LibreYOLO |
| `dexined`   | `("edge",)`                         | edge   | DexiNed base edge CNN at 352; MIT architecture source; predict + ODS/OIS `val` + fixed-resolution ONNX; local checkpoints only because the released BIPED-trained weights are non-commercial |
| `nafnet`    | `("restore",)`                      | restore | NAFNet RGB restoration; sizes `s`/`l`; native predict runs at original resolution with reflect padding; paired PSNR/SSIM train+val; fixed-resolution ONNX v1. Published denoise weights: `LibreNAFNetl-restore-sidd.pt` (SIDD width-64, bit-exact conversion, upstream PSNR 40.3045 dB) |
| `raft`      | `("flow",)`                         | flow   | RAFT optical flow, inference-only; sizes `s`/`l`; native predict pads to a multiple of 8 (upstream InputPadder) with 20 refinement iterations; `FLOW_CONTEXT = (0, 0)`; variants `-sintel`, `-kitti` of `l` |
| `neuflowv2` | `("flow",)`                         | flow | NeuFlow v2 pair flow, `FLOW_CONTEXT = (0, 0)`; frames stretch-resized to 432x768 (any multiple of 16), field resized back with per-axis vector rescale; inference-only; variants `-sintel`, `-things` |
| `ddcolor`   | `("restore",)`                      | restore | DDColor automatic image colorization; sizes `t`/`l`; fixed 512 Lab chroma prediction plus exact original-resolution luminance reconstruction; inference + paired PSNR/SSIM `val`; export blocked pending a luminance side-input contract |
| `hvi_cidnet` | `("restore",)`                    | restore | HVI-CIDNet low-light enhancement; size `t`; native-resolution predict with `gamma`, `saturation`, and `intensity` controls; paired PSNR/SSIM `val`; inference-only |
| `lama`      | `("restore",)`                      | restore | LaMa mask-guided inpainting; size `b`, fixed 512 graph; `predict(image, mask=mask)` preserves unmasked pixels exactly; paired validation additionally requires `mask_dir`; inference-only opaque ONNX Runtime path |
| `birefnet`  | `("matte",)`                        | matte  | BiRefNet background removal; sizes `t` (lite)/`l` (general), both fixed 1024; predict + `cutout` + transparent-PNG save + zero-shot `val` (MAE/S-measure); inference-only in v1; fixed-resolution ONNX (opset 19 DeformConv) |
| `feynobg`   | `("matte",)`                        | matte  | FeyNobg background removal (BiRefNet architecture, deeper stage 3); size `l`, fixed 1024; same matte surface as birefnet; inference-only; fp8/nvfp4 pre-quantized checkpoints published on HF |
| `ben2`      | `("matte",)`                        | matte  | BEN2 Base background removal; size `b`, fixed 1024; batched predict + `cutout` + transparent-PNG save + zero-shot `val`; inference-only; fixed-resolution ONNX/TorchScript export |
| `vitmatte`  | `("matte",)`                       | matte  | ViTMatte trimap-guided alpha matting; size `s`; `predict(image, trimap=trimap)` accepts only three-level guides; validation accepts explicit trimaps or derives a deterministic guide from GT; pretrained Composition-1k weights are non-commercial; inference-only |
| `ppdoclayoutv3` | `("detect",)`                   | detect | PP-DocLayoutV3 document layout; size `l`, fixed 800; 25 layout classes; rows sorted in reading order with `Results.reading_order`; inference-only; ONNX/TorchScript export |
| `ppocr`     | `("ocr",)`                          | ocr    | PP-OCRv5 two-stage text detection + recognition (zh/zh-TW/en/ja/pinyin, one dictionary); sizes `t` (mobile)/`l` (server); one composite checkpoint bundles det.* and rec.* plus the charset; predict + `val` (hmean / e2e F1 / 1-NED); inference-only; export unsupported (two-network pipeline) |
| `realesrgan` | `("restore",)`                     | restore | Real-ESRGAN super-resolution; sizes `x4`/`x2`/`x4t`; native predict at original resolution, `Results.restored` is `restore_scale` x the input; optional seam-free tiling (`predict(..., tile=512)`); inference + PSNR/SSIM `val` only (no training); dynamic-H/W ONNX |
| `quicksrnet` | `("restore",)`                     | restore | QuickSRNet Medium 2x compact super-resolution; size `m2`; native arbitrary-resolution predict; inference + PSNR/SSIM `val` only (no training); dynamic-H/W ONNX and fixed-canvas TorchScript |
| `swinir`    | `("restore",)`                     | restore | SwinIR transformer super-resolution; sizes `s`/`m`/`l`, all 4x; native predict at original resolution with window padding; optional tiled inference; inference + PSNR/SSIM `val` only (no training); fixed-resolution ONNX |
| `mobilenetv4` | `("classify",)`                | classify | MobileNetV4-conv image classifier; s/m/l at 224/224/256; predict + top-1/top-5 `val` + CE fine-tune train + ONNX |
| `convnext`  | `("classify",)`                | classify | ConvNeXt V1 image classifier; t/s/b at 224; predict + top-1/top-5 `val` + CE fine-tune train + ONNX |
| `convnextv2` | `("classify",)` | classify | ConvNeXt V2; eight 224px classifiers; predict, top-1/top-5 validation, supervised fine-tuning, ONNX and TorchScript |
| `deit`      | `("classify",)`                | classify | Plain DeiT patch-16 classifier; t/s/b at fixed 224; predict + top-1/top-5 `val`; inference-only museum family |
| `efficientnetv2` | `("classify",)`             | classify | EfficientNetV2-base image classifier; b0/b1/b2/b3 at 224/240/260/300; predict + top-1/top-5 `val` + CE fine-tune train + ONNX |
| `resnet`    | `("classify",)`             | classify | vanilla ResNet image classifier (v1.5); 18/34/50/101 at 224; predict + top-1/top-5 `val` + CE fine-tune train + ONNX |
| `vit`       | `("classify",)`             | classify | classic patch-16 Vision Transformer; ti/s/b/l at 224 with AugReg ImageNet-1k weights; predict + top-1/top-5 `val` + ONNX; inference-only |
| `alexnet`   | `("classify",)`             | classify | torchvision AlexNet museum classifier; b at 224; predict + top-1/top-5 `val`; inference-only; ONNX, TorchScript, OpenVINO, and TensorRT |
| `vgg`       | `("classify",)`             | classify | VGG-16/VGG-19 with optional batch normalization; all at 224; predict plus fixed-resolution ONNX, TorchScript, OpenVINO, and TensorRT; inference-only |
| `swin`      | `("classify",)`             | classify | Swin Transformer V1 image classifier; t/s/b/l at 224; predict + top-1/top-5 `val` + ONNX/TorchScript/OpenVINO/TensorRT; inference-only |
| `clip`      | `("classify", "embed")`     | classify | shared two-tower `-cls` weights; zero-shot classify or whole-image/text embeddings in one space |
| `siglip2`   | `("classify", "embed")`     | classify | shared two-tower `-cls` weights; zero-shot classify or multilingual whole-image/text embeddings in one space |
| `pe`        | `("classify", "embed")`     | classify | shared two-tower `-cls` weights; zero-shot classify, or image/text/whole-video embeddings in one space. The only family whose `embed` task pools a finite video into a single row (`VIDEO_EMBED_MODE = "clip"`) |
| `facerec`   | `("embed",)`                | embed | two-stage face-region embeddings; rows align with face boxes; inference-only |

Families that override `SUPPORTED_TASKS` also declare `TASK_INPUT_SIZES` so
each task can use a different per-size input resolution (relevant for RF-DETR).
LibreFOMO uses `SUPPORTED_TASKS = ("point",)`. No pretrained weights are auto-downloadable for this family; see `libreyolo/models/fomo/model.py`. Other point-localization families must opt into `SUPPORTED_TASKS = ("point",)` or an equivalent multi-task tuple.

`segformer` weights are auto-downloadable but **non-commercial**. All six sizes
are converted from NVIDIA's ADE20K checkpoints, whose license permits
redistribution (with the license attached) but restricts use to research or
evaluation only. LibreYOLO hosts them and prints that restriction before each
download, exactly as it does for the VisDrone research-preview weights. They are
not covered by LibreYOLO's permissive license; train from scratch for
unrestricted use. See `libreyolo/models/segformer/NOTICE`.

## Examples by family + task

### Detection only

```text
LibreCenterNetresdcn18.pt
LibreCenterNetdla34.pt
LibreYOLOXn.pt
LibreYOLO9s.pt
LibreYOLO9E2Es.pt
LibreYOLONASm.pt
LibreDFINEl.pt
LibreDEIMx.pt
LibreDEIMv2s.pt
LibreRTDETRr50.pt
LibreRFDETRn.pt
LibreRetinaNetr50.pt
LibreRetinaNetr50v2.pt
LibreSSD300.pt
LibreEfficientDetd0.pt
LibrePICODETs.pt
LibreECs.pt
LibrePPDocLayoutV3l.pt
```

### Pose only

```text
LibreHRNetw32-pose.pt      # W32, fixed 256x192 person crop
LibreHRNetw48-pose.pt      # W48, fixed 384x288 person crop
```

### Multi-task families

```text
# yolonas — detect + pose + obb
LibreYOLONASs.pt           # detect (default)
LibreYOLONASn-pose.pt      # pose (note: size n only ships for pose)
LibreYOLONASs-pose.pt
LibreYOLONASm-pose.pt
LibreYOLONASl-pose.pt
LibreYOLONASs-obb.pt       # obb (YOLO-NAS-R, DOTA2; s/m/l only)
LibreYOLONASm-obb.pt
LibreYOLONASl-obb.pt

# dfine - detect + segment + semantic + pose
LibreDFINEn.pt            # detect (default)
LibreDFINEn-seg.pt        # segment
LibreDFINEn-sem.pt        # semantic (Cityscapes, 1024x2048 canvas)
LibreDFINEs-pose.pt       # pose (COCO person; only size s ships)

# mask_rcnn - segment default + detect from one shared checkpoint
LibreMaskRCNNr50.pt       # segment (default); pass task="detect" for boxes only

# rfdetr - detect + segment + pose + obb
LibreRFDETRn.pt            # detect
LibreRFDETRn-seg.pt        # segment
LibreRFDETRx-pose.pt       # pose (preview; only size x ships)
LibreRFDETRn-obb.pt        # obb
LibreRFDETRm-ui.pt         # detect; UI element variant (UI-DETR-1, 1 class)

# dinov2 — DINOv2 backbone + task head (NOT the RF-DETR detector)
# No trained heads are published: build LibreDINOv2(size=...) from the
# pretrained backbone and train; these names are for your own checkpoints.
LibreDINOv2n.pt            # semantic (default task; dense head at 518)
LibreDINOv2n-cls.pt        # classify (linear probe at 224)
# Either artifact may be loaded with task="embed"; the head is bypassed and
# the final 384-d DINOv2-S CLS token is returned. No duplicate -embed weights.

# fcn - torchvision's ResNet FCN semantic models (not the original VGG FCN-8s)
# Semantic is the default and only task, so the canonical names are suffixless.
LibreFCNr50.pt            # ResNet-50, 21 COCO-trained VOC-style labels, 520px
LibreFCNr101.pt           # ResNet-101, 21 COCO-trained VOC-style labels, 520px

# eomt - semantic (ADE20K), instance segmentation (COCO), and panoptic (COCO things+stuff)
LibreEoMTl-sem.pt          # EoMT-L, ADE20K 150-class semantic, DINOv2 backbone, 512px
LibreEoMTl-seg.pt          # EoMT-L, COCO 80-class instance segment, DINOv2 backbone, 640px
LibreEoMTl-seg-1280.pt     # EoMT-L, COCO 80-class instance segment, DINOv2 backbone, 1280px
LibreEoMTs-panoptic.pt     # EoMT-S, COCO 133-class panoptic (80 things + 53 stuff), DINOv2 backbone, 640px
LibreEoMTb-panoptic.pt     # EoMT-B, COCO 133-class panoptic (80 things + 53 stuff), DINOv2 backbone, 640px
LibreEoMTl-panoptic.pt     # EoMT-L, COCO 133-class panoptic (80 things + 53 stuff), DINOv2 backbone, 640px
# NOTE: "-panoptic" is a first-class task suffix (see the task table above), so
# these load with task="panoptic" and nc=133 (things 0-79, stuff 80-132).
# Upstream ships no COCO *instance* checkpoint at s/b; those sizes are panoptic
# only. Slicing a panoptic head down to the 80 things would discard the 53
# stuff classes, so LibreYOLO does not publish LibreEoMT{s,b}-seg.

# pidnet - real-time semantic segmentation
LibrePIDNets-sem.pt        # PIDNet-S, Cityscapes 19-class semantic
LibrePIDNetm-sem.pt        # PIDNet-M, Cityscapes 19-class semantic
LibrePIDNetl-sem.pt        # PIDNet-L, Cityscapes 19-class semantic

# ppliteseg - real-time semantic segmentation on native rectangular canvases
LibrePPLiteSegt50-sem.pt   # STDC1 backbone, Cityscapes 19-class, 512x1024
LibrePPLiteSegb50-sem.pt   # STDC2 backbone, Cityscapes 19-class, 512x1024
LibrePPLiteSegt75-sem.pt   # STDC1 backbone, Cityscapes 19-class, 768x1536
LibrePPLiteSegb75-sem.pt   # STDC2 backbone, Cityscapes 19-class, 768x1536

# gtr - GTR semantic segmentation, 1024px windows over a native 1024x2048 canvas
LibreGTRs-sem.pt           # GTR-S, Cityscapes 19-class semantic
LibreGTRm-sem.pt           # GTR-M, Cityscapes 19-class semantic
LibreGTRl-sem.pt           # GTR-L, Cityscapes 19-class semantic
LibreGTRx-sem.pt           # GTR-X, Cityscapes 19-class semantic

# ddrnet - real-time two-branch semantic segmentation on a native 1024x2048 canvas
LibreDDRNets-sem.pt        # DDRNet-23-slim, Cityscapes 19-class, 1024x2048
LibreDDRNetm-sem.pt        # DDRNet-23, Cityscapes 19-class, 1024x2048

# unet - encoder-decoder semantic segmentation on a native 1024x2048 canvas
LibreUNets-sem.pt          # UNet-S5-D16 + FCN head, Cityscapes 19-class, 1024x2048

# deeplabv3 - COCO-trained semantic segmentation with VOC label names
LibreDeepLabv3r50-sem.pt   # dilated ResNet-50, fixed 520
LibreDeepLabv3r101-sem.pt  # dilated ResNet-101, fixed 520
LibreDeepLabv3mv3-sem.pt   # dilated MobileNetV3-Large, fixed 520

# segformer — MiT-b0..b5 ADE20K semantic segmentation; weights are
# NON-COMMERCIAL (see the note above)
LibreSegformerb0-sem.pt
LibreSegformerb1-sem.pt
LibreSegformerb2-sem.pt
LibreSegformerb3-sem.pt
LibreSegformerb4-sem.pt
LibreSegformerb5-sem.pt

# lingbotvision — LingBot-Vision ViT + dense head, ADE20K semantic
# segmentation (Apache-2.0 backbone; head trained by LibreYOLO)
LibreLingBotVisions-sem.pt
LibreLingBotVisionb-sem.pt
LibreLingBotVisionl-sem.pt

# ec — detect + pose + segment
LibreECs.pt             # detect (default)
LibreECs-pose.pt        # pose
LibreECs-seg.pt         # segment

# libreyolo26 — five tasks (Apache-2.0 weights)
LibreYOLO26m.pt         # detect, COCO (default)
LibreYOLO26m-obj365.pt  # detect, Objects365 (365 classes), to start your own training
LibreYOLO26m-seg.pt     # segment
LibreYOLO26m-pose.pt    # pose
LibreYOLO26m-obb.pt     # oriented boxes, DOTA-v1.0 (15 classes)
LibreYOLO26m-cls.pt     # classify, ImageNet-1K

# loopdvr — detect + pose + segment (Apache-2.0 weights)
LibreLoopDVRs.pt        # detect (default)
LibreLoopDVRs-pose.pt   # pose
LibreLoopDVRs-seg.pt    # segment

# depth_anything — Depth Anything V2 (depth-only)
LibreDepthAnythingV2s-depth.pt   # ViT-S (Apache-2.0 weights)
LibreDepthAnythingV2b-depth.pt   # ViT-B (CC-BY-NC-4.0 weights)
LibreDepthAnythingV2l-depth.pt   # ViT-L (CC-BY-NC-4.0 weights)
LibreDepthAnythingV2g-depth.pt   # ViT-G (local checkpoints only; not released upstream)

# flowseek: FlowSeek optical flow (flow-only)
LibreFlowSeekt-flow.pt   # ResNet-18 + DAv2 ViT-S, 4 iterations (Apache-2.0 weights)
LibreFlowSeeks-flow.pt   # same weights, 12 iterations (Apache-2.0 weights)
LibreFlowSeekm-flow.pt   # ResNet-34 + DAv2 ViT-B, 4 iterations (CC BY-NC 4.0 encoder)
LibreFlowSeekl-flow.pt   # same weights, 12 iterations (CC BY-NC 4.0 encoder)

# depth_anything3 — Depth Anything 3 mono (recommended depth quality default)
LibreDepthAnything3l-depth.pt    # DA3MONO-LARGE ViT-L (Apache-2.0 weights)

# waft: WAFT optical flow (flow-only, BSD-3-Clause; t also carries the DINOv3 License)
LibreWAFTt-flow-dinov3.pt        # a2, DINOv3 ViT-S/16 encoder
LibreWAFTs-flow-dav2.pt          # a2, Depth Anything V2 ViT-S encoder
LibreWAFTm-flow.pt               # a1, Depth Anything V2 ViT-S (canonical)
LibreWAFTl-flow-twins.pt         # a2, Twins-SVT-Large encoder

# zipdepth — ZipDepth lightweight CNN (depth-only, MIT weights)
LibreZipDepthb-depth.pt          # base, convex upsampling (GPU/CPU default)
LibreZipDepthbnpu-depth.pt       # base, unfold-free upsampling (NPU/edge export)

# midas — MiDaS relative inverse depth (official upstream downloads)
LibreMiDaSs-depth.pt             # MiDaS v2.1 Small, EfficientNet-Lite3, 256
LibreMiDaSl-depth.pt             # DPT-Large, ViT-L/16, 384

# raft — RAFT optical flow (flow-only, BSD-3-Clause code and weights)
LibreRAFTs-flow.pt               # raft-small
LibreRAFTl-flow.pt               # raft-things (canonical)
LibreRAFTl-flow-sintel.pt        # raft-sintel
LibreRAFTl-flow-kitti.pt         # raft-kitti
# unimatch: UniMatch / GMFlow optical flow (flow-only)
LibreUniMatchs-flow.pt           # GMFlow scale1, FlyingThings
LibreUniMatchl-flow.pt           # GMFlow+ scale2 regrefine6, mixed data (default)
LibreUniMatchl-flow-sintel.pt    # Sintel finetune of l
LibreUniMatchl-flow-kitti.pt     # KITTI 2015 finetune of l

# moge2 — MoGe-2 surface normals (normal-only, MIT weights)
LibreMoGe2s-normal.pt            # ViT-S/14, native short side 518
LibreMoGe2b-normal.pt            # ViT-B/14, native short side 518
LibreMoGe2l-normal.pt            # ViT-L/14, native short side 518, quality default

# moge3 - MoGe-3 metric geometry (depth + point map + intrinsics) and normals, MIT weights
LibreMoGe3l-depth.pt             # ViT-L/14, metric depth, point map, intrinsics
LibreMoGe3l-normal.pt            # ViT-L/14, surface normals (same tensors as -depth)
LibreMoGe3g-depth.pt             # ViT-g/14, metric depth, point map, intrinsics
LibreMoGe3g-normal.pt            # ViT-g/14, surface normals (same tensors as -depth)

# depthpro2 - Apple Depth Pro 2 metric image & video depth + focal length (apple-amlr non-commercial research weights, mirrored on LibreYOLO HF)
LibreDepthPro2s-depth.pt         # ViT-S/16 DINOv3 + DPT + FoV estimator
LibreDepthPro2b-depth.pt         # ViT-B/16 DINOv3 + DPT + FoV estimator
LibreDepthPro2l-depth.pt         # ViT-L/16 DINOv3 + DPT + FoV estimator
LibreDepthPro2h-depth.pt         # ViT-H+/16 DINOv3 + DPT + FoV estimator

# edge specialists - architecture code is MIT; no released weights are mirrored
LibreTEEDt-edge.pt               # tiny TEED, local compatible checkpoint
LibreDexiNedb-edge.pt            # base DexiNed, local compatible checkpoint

# nafnet — NAFNet restoration (restore-only)
LibreNAFNets-restore.pt
LibreNAFNetl-restore.pt

# neuflowv2: NeuFlow v2 optical flow (flow-only)
LibreNeuFlowv2s-flow.pt
LibreNeuFlowv2s-flow-sintel.pt
LibreNeuFlowv2s-flow-things.pt

# specialist restoration (restore-only)
LibreDDColort-restore.pt         # DDColor ConvNeXt-T automatic colorization
LibreDDColorl-restore.pt         # DDColor ConvNeXt-L automatic colorization
LibreHVICIDNett-restore.pt       # HVI-CIDNet low-light enhancement
LibreLaMab-restore.pt            # LaMa mask-guided inpainting, fixed 512

# quicksrnet: QuickSRNet Medium 2x super-resolution (restore-only)
LibreQuickSRNetm2-restore.pt

# swinir: SwinIR super-resolution (restore-only, all 4x)
LibreSwinIRs-restore.pt
LibreSwinIRm-restore.pt
LibreSwinIRl-restore.pt

# birefnet — BiRefNet background removal (matte-only)
LibreBiRefNett-matte.pt          # BiRefNet_lite (Swin-T tier)
LibreBiRefNetl-matte.pt          # BiRefNet general (Swin-L tier), MIT weights

# feynobg — FeyNobg background removal (matte-only)
LibreFeyNobgl-matte.pt           # FeyNobg (Swin-L tier, 24 stage-3 blocks), Apache-2.0 weights
LibreFeyNobgl-matte-fp16.pt      # half-precision cast (HF only, pass path as weights; GPU-oriented)
LibreFeyNobgl-matte-fp8.pt       # pre-quantized fp8 variant (HF only, pass path as weights; native fp8 tensor-core execution on Ada/Hopper/Blackwell)

# ben2 - BEN2 Base background removal (matte-only)
LibreBEN2b-matte.pt              # BEN2 Base, MIT weights, fixed 1024

# vitmatte - trimap-guided professional matting (matte-only)
LibreViTMattes-matte.pt          # ViTMatte-S Composition-1k, non-commercial weights

# ppocr — PP-OCRv5 text detection + recognition (ocr-only)
LibrePPOCRt-ocr.pt               # mobile det + mobile rec (CPU tier), Apache-2.0 weights
LibrePPOCRl-ocr.pt               # server det + server rec (quality tier), Apache-2.0 weights
```

### Zero-shot / open-vocabulary classify (inference-only)

```text
# clip — CLIP zero-shot, open-vocabulary (set_classes); no fixed label set.
# Defaults to ImageNet-1k classify. Use the same -cls artifact with
# task="embed"; no duplicate -embed checkpoint is published.
LibreCLIPb32-cls.pt       # OpenCLIP ViT-B/32, LAION-2B (MIT weights)
LibreCLIPb16-cls.pt       # OpenCLIP ViT-B/16, LAION-2B (MIT weights)
LibreCLIPl14-cls.pt       # OpenCLIP ViT-L/14, LAION-2B (config + converter ready; weights not yet published)

# siglip2: SigLIP 2 zero-shot classify or paired image/text embedding.
# SentencePiece tokenizer, sigmoid-native scoring with a multi_label option.
# Use the same -cls artifact with task="embed"; size codes bake in resolution.
LibreSigLIP2b16-cls.pt    # google/siglip2-base-patch16-256 (Apache-2.0 weights), 256 px
LibreSigLIP2so400m-cls.pt # google/siglip2-so400m-patch14-384 (Apache-2.0 weights), 384 px

# pe: Perception Encoder Core zero-shot classify, or image/text/whole-video
# embedding. Use the same -cls artifact with task="embed"; size codes bake in
# patch size, and resolution varies per size.
LibrePEt16-cls.pt         # timm/PE-Core-T-16-384 (Apache-2.0 weights), 384 px, dim 512
LibrePEs16-cls.pt         # timm/PE-Core-S-16-384 (Apache-2.0 weights), 384 px, dim 512
LibrePEb16-cls.pt         # timm/PE-Core-B-16 (Apache-2.0 weights), 224 px, dim 1024
LibrePEl14-cls.pt         # timm/PE-Core-L-14-336 (Apache-2.0 weights), 336 px, dim 1024
LibrePEg14-cls.pt         # timm/PE-Core-bigG-14-448 (Apache-2.0 weights), 448 px, dim 1280
# vjepa2: V-JEPA 2 self-supervised video encoder. Consumes a CLIP, not a frame.
# Size codes bake in the crop, because g256 and g384 are the same network at
# different input resolutions. Every artifact carries a task suffix: a bare
# LibreVJEPA2l256.pt is not canonical.
LibreVJEPA2l256-embed.pt        # facebook/vjepa2-vitl-fpc64-256 (MIT weights), 256 px, 64 frames
LibreVJEPA2h256-embed.pt        # facebook/vjepa2-vith-fpc64-256 (MIT weights), 256 px, 64 frames
LibreVJEPA2g256-embed.pt        # facebook/vjepa2-vitg-fpc64-256 (Apache-2.0 weights), 256 px, 64 frames
LibreVJEPA2g384-embed.pt        # facebook/vjepa2-vitg-fpc64-384 (Apache-2.0 weights), 384 px, 64 frames

# levjepa: 16-frame video encoder. The weights are non-commercial.
LibreLeVJEPAl-embed.pt           # ViT-L/16, CC BY-NC 4.0, 224 px, 16 frames

# Published attentive probes place the dataset variant AFTER the task suffix.
# Only these four size/variant pairs exist; -cls without a variant, and any
# other size/variant combination, are rejected even though the filename regex
# can parse them. A locally trained probe loads from its explicit path and is
# never assigned a published variant.
LibreVJEPA2l256-cls-ssv2.pt     # 16 frames, 174 classes (MIT weights)
LibreVJEPA2l256-cls-diving48.pt # 32 frames,  48 classes (MIT weights)
LibreVJEPA2g384-cls-ssv2.pt     # 64 frames, 174 classes (MIT weights)
LibreVJEPA2g384-cls-diving48.pt # 32 frames,  48 classes (MIT weights)
```

### VLM analysis (external snapshot tier)

```text
# libremodus - external Hugging Face snapshot, no .pt checkpoint filename.
# The canonical factory alias resolves this directory without renaming or
# mirroring the upstream files.
libremodus-14b-a7b -> weights/LibreMODUS14b-a7b/
```

LibreMODUS is resolved by `LibreVLM("libremodus-14b-a7b")`, not by the
single-file `LibreYOLO(...)` checkpoint factory. A local path may point directly
at an upstream snapshot directory instead. See
[`libremodus.md`](libremodus.md).

### Open-vocabulary detection (inference-only snapshot tier)

```text
# grounding_dino - Hugging Face snapshot, no .pt checkpoint filename
weights/LibreGroundingDINOt/
weights/LibreGroundingDINOb/

# owlv2 - Hugging Face snapshot, no .pt checkpoint filename
weights/LibreOWLv2b16/
weights/LibreOWLv2l14/

# omdet_turbo - Hugging Face snapshot, no .pt checkpoint filename
weights/LibreOMDetTurbot/

# ov_deim - Hugging Face snapshot, no .pt checkpoint filename
weights/LibreOVDEIMs/
weights/LibreOVDEIMm/
weights/LibreOVDEIMl/
```

### Gaze (inference-only)

```text
LibreL2CSr50.pt           # L2CS gaze estimation (ResNet-50, Gaze360 weights)
```

### Point (object-localizer)

```text
LibreFOMOs-point.pt       # FOMO point-localizer (size s, point task)
LibreFOMOm-point.pt       # FOMO point-localizer (size m, point task)
LibreFOMOl-point.pt       # FOMO point-localizer (size l, point task)
```

These are the canonical filenames for LibreFOMO checkpoints. Pretrained weights
are not currently auto-downloadable; pass a local checkpoint path or train from
scratch. See `libreyolo/models/fomo/model.py` for details.

`gaze` is L2CS's only task, so — like `detect` for the detection families —
it carries no suffix in the canonical filename; `-gaze` is accepted but
redundant. L2CS weights are not hosted by LibreYOLO (the Gaze360 dataset
license forbids redistribution); see `libreyolo/models/l2cs/model.py`.

### Classification (classifier-only)

```text
LibreMobileNetV4s-cls.pt   # MobileNetV4-conv-Small  (224, ImageNet-1k)
LibreMobileNetV4m-cls.pt   # MobileNetV4-conv-Medium (224, ImageNet-1k)
LibreMobileNetV4l-cls.pt   # MobileNetV4-conv-Large  (256, ImageNet-1k)

LibreConvNeXtt-cls.pt      # ConvNeXt-V1-Tiny        (224, ImageNet-1k)
LibreConvNeXts-cls.pt      # ConvNeXt-V1-Small       (224, ImageNet-1k)
LibreConvNeXtb-cls.pt      # ConvNeXt-V1-Base        (224, ImageNet-1k)

LibreDeiTt-cls.pt          # Plain DeiT-Tiny patch16 (224, ImageNet-1k)
LibreDeiTs-cls.pt          # Plain DeiT-Small patch16 (224, ImageNet-1k)
LibreDeiTb-cls.pt          # Plain DeiT-Base patch16 (224, ImageNet-1k)

LibreEfficientNetV2b0-cls.pt   # EfficientNetV2-base-b0 (224, ImageNet-1k)
LibreEfficientNetV2b1-cls.pt   # EfficientNetV2-base-b1 (240, ImageNet-1k)
LibreEfficientNetV2b2-cls.pt   # EfficientNetV2-base-b2 (260, ImageNet-1k)
LibreEfficientNetV2b3-cls.pt   # EfficientNetV2-base-b3 (300, ImageNet-1k)

LibreResNet18-cls.pt       # ResNet-18  (224, ImageNet-1k, a1 recipe)
LibreResNet34-cls.pt       # ResNet-34  (224, ImageNet-1k, a1 recipe)
LibreResNet50-cls.pt       # ResNet-50  (224, ImageNet-1k, a1 recipe)
LibreResNet101-cls.pt      # ResNet-101 (224, ImageNet-1k, a1 recipe)

LibreViTti-cls.pt          # ViT-Tiny/16  (224, AugReg ImageNet-1k)
LibreViTs-cls.pt           # ViT-Small/16 (224, AugReg ImageNet-1k)
LibreViTb-cls.pt           # ViT-Base/16  (224, AugReg2 ImageNet-1k)
LibreViTl-cls.pt           # ViT-Large/16 (224, AugReg ImageNet-1k)
LibreAlexNetb-cls.pt       # AlexNet     (224, ImageNet-1k, inference only)
LibreVGG16-cls.pt          # VGG-16     (224, ImageNet-1k)
LibreVGG19-cls.pt          # VGG-19     (224, ImageNet-1k)
LibreVGG16bn-cls.pt        # VGG-16-BN  (224, ImageNet-1k)
LibreVGG19bn-cls.pt        # VGG-19-BN  (224, ImageNet-1k)
LibreSwint-cls.pt          # Swin-V1-Tiny  (224, ImageNet-1k)
LibreSwins-cls.pt          # Swin-V1-Small (224, ImageNet-1k)
LibreSwinb-cls.pt          # Swin-V1-Base  (224, ImageNet-1k)
LibreSwinl-cls.pt          # Swin-V1-Large (224, ImageNet-22k to ImageNet-1k)
```

Unlike `gaze`/`point` (which carry their suffix despite being single-task),
`classify` keeps its `-cls` suffix to match the ecosystem-wide convention. The
`mobilenetv4` family is a native port of MobileNetV4 (the speed tier); the
`convnext` family is a native port of ConvNeXt V1; the `efficientnetv2` family
is a native port of EfficientNetV2-base (the accuracy tier); `deit` is an
inference-only museum port of the plain DeiT patch-16 classifiers; and `vit`
is the inference-only classic patch-16 Vision Transformer family. The
inference-only `swin` family reuses LibreYOLO's shared Swin V1 tower and ships
the official patch-4/window-7 Tiny, Small, Base, and Large classifiers. All
are derived from timm (Apache-2.0) and load bit-identically. MobileNetV4,
ConvNeXt, DeiT, EfficientNetV2, ResNet, and ViT use Apache-2.0 ImageNet-1k
weights. Swin's released weights are MIT and its Large model was pretrained on
ImageNet-22k before ImageNet-1k fine-tuning. See each family's `NOTICE`, e.g.
`libreyolo/models/efficientnetv2/NOTICE`, `libreyolo/models/swin/NOTICE`.
`alexnet` is instead an inference-only museum port of torchvision v0.26.0
(BSD-3-Clause). Its official checkpoint mirror uses BSD-3-Clause on a disclosed
implied basis because no checkpoint-specific grant is attached; see
`libreyolo/models/alexnet/NOTICE` and `docs/provenance/alexnet.md`.
ConvNeXt V2 ships separately as `convnextv2`, with MIT code and official
224px ImageNet-1K EMA weights under CC-BY-NC-4.0. Canonical names are
`LibreConvNeXtV2{atto,femto,pico,n,t,b,l,h}-cls.pt`. The non-commercial
weight terms travel with converted checkpoints and subsequent fine-tunes.
FCMAE pretraining and 384/512px weight variants are not included.
EfficientNetV2 ships only the ImageNet-1k checkpoints, as the
`.in21k`/JFT variants carry extra-data terms. DeiT ships only the plain 224px
models; distilled-token and 384px variants require separate public contracts.

`vgg` is an inference-only native port of torchvision's BSD-3-Clause VGG
implementation. Official ImageNet-1k V1 tensors load unchanged and produce
bit-exact logits for all four variants. The publisher does not attach a
checkpoint-specific license file, so the separate weight repositories disclose
BSD-3-Clause as implied by the releasing project and repeat torchvision's
pretrained-model data-provenance caveat.

**Eval resolution is a deliberate choice.** The classify families evaluate at a
real-time-friendly default (224 for AlexNet, DeiT, MobileNetV4 s/m, ConvNeXt,
ResNet, Swin, ViT; 256 for MobileNetV4-l; 224/240/260/300 for EfficientNetV2
b0–b3) rather than timm's
larger *test* resolutions (e.g. 256/288/320), which trade ~1.6–2× compute for a
few tenths of a percent top-1. This does **not** affect parity — given the same
input tensor the logits are bit-identical to the family's pinned upstream
implementation — only the headline ImageNet number, which sits a hair below
the test-size figure. Each family threads its
`crop_pct`/`interpolation` through `predict()`, `val()`, and exported-backend
inference so all three agree.

## Resolution precedence

When loading via `LibreYOLO("...")`, the task is resolved with this priority
(see `libreyolo/tasks.py:resolve_task` and the factory in
`libreyolo/models/__init__.py`):

```
explicit task=    →    checkpoint["task"]    →    filename suffix    →    family DEFAULT_TASK
```

Official LibreYOLO v1.0 checkpoints must carry `task` metadata; see
[`checkpoint_schema.md`](checkpoint_schema.md). State-dict key inspection is a
legacy compatibility path for old LibreYOLO checkpoints, not the standard for
new artifacts.

## Filename regex

`BaseModel._filename_regex` builds the canonical pattern as:

```
<prefix>(?P<size>{size_alternation})(?P<task>{task_suffixes})?(?P<variant>-{variants})?\.pt
```

with `task_suffixes` derived from `WEIGHT_TASKS` when a family declares it,
otherwise from `SUPPORTED_TASKS`, via
`libreyolo.tasks.task_suffix_pattern`. `WEIGHT_TASKS` is used only when
multiple runtime tasks share one artifact (CLIP, SigLIP2, and DINOv2 embed);
it prevents a nonexistent duplicate checkpoint suffix from being advertised.
This is the single source of truth for parsing a filename back into
`(family, size, task, variant)`.

The `variant` group only exists for families that declare `WEIGHT_VARIANTS`, a
dataset suffix for published checkpoints trained on a non-default dataset.
Example: `yolo9_p2` declares `("visdrone",)`, so `LibreYOLO9P2s-visdrone.pt`
resolves the Hugging Face repo `LibreYOLO/LibreYOLO9P2s-visdrone` (a research
preview under VisDrone's CC BY-NC-SA license, announced by a download notice).
Plain COCO-default weights never carry a variant suffix.

EC declares `("obj2coco",)` for Objects365 pretraining followed by COCO
fine-tuning: `LibreECs-obj2coco.pt`, `LibreECs-seg-obj2coco.pt`, and
`LibreECs-pose-obj2coco.pt` (sizes s/m/l/x). These opt-in weights are
redistributed under the non-commercial EdgeCrafter License, with a notice
before download. The existing bare COCO filenames and defaults are unchanged.
The suffix does not denote the raw 365-class pretraining checkpoints.
See [EdgeCrafter provenance](provenance/edgecrafter.md) for the earlier
Apache-2.0 defaults and the upstream license-change history.

## Generative image models

`LibreFlux2Klein` (`flux2_klein`, size `4b`, aliases `flux2-klein` and
`flux2-klein-4b`) and `LibreSanaSprint` (`sana_sprint`, size `0.6b`, aliases
`sana-sprint` and `sana-sprint-0.6b`), `LibrePRX` (`prx`, sizes
`1024-beta`, `512-sft-distilled`, `512-sft`, `512`, `512-dc-ae-sft-distilled`,
`512-dc-ae-sft`, `512-dc-ae`, `256-sft` and `256`, aliases `prx-<size>` and
`prx` for `1024-beta`) and `LibrePRXPixel` (`prxpixel`, size `7b`, aliases
`prxpixel`, `prxpixel-7b` and `prx-pixel`) are a sibling API behind the
`LibreGen(...)` factory, wrapping `diffusers` pipelines through the optional
`libreyolo[gen]` runtime. They use `generate`, with aliases `generation`,
`image-generation`, `text-to-image`, `text2image`, `txt2img` and `t2i`, and
coverage group `s`. Base weights are pinned Hub snapshots downloaded into
`weights/LibreFlux2Klein4b/`, `weights/LibreSanaSprint0.6b/`,
`weights/LibrePRX<size>/` (for example `weights/LibrePRX512-sft-distilled/`)
and `weights/LibrePRXPixel7b/` as pipeline
directories; they are not `.pt` files and are not registered in the
`LibreYOLO(...)` state-dict factory.

`Results.generated` stores the `(H, W, 3)` uint8 RGB image with its prompt,
seed and call parameters. `LibreGen(path)` loads a local pipeline directory
of a supported family. The CLI verb is `libreyolo generate`. See ADR 0030
for the call contract, the family-knob rule and the reserved surface.

`LibreSperidlabsIdol` (`speridlabs_idol`, size `0.6b`, aliases
`speridlabs-idol` and `speridlabs-idol-0.6b`) is the first image-to-3D
family behind the same `LibreGen(...)` factory. The name keeps its maker:
the model is Speridlabs Idol, and there is no bare `idol` alias. It uses
`generate3d`, with aliases `generation3d`, `3d-generation`, `image-to-3d`,
`image23d`, `img2-3d`, `img-to-3d` and `i23d`, and coverage group `s`. Its
own weights are the pinned `speridlabs/idol` snapshot in
`weights/LibreSperidlabsIdol0.6b/`; the FLUX.2 VAE loads from
`FLUX.2-klein-4B` and the DINOv3 encoder from LibreYOLO's bf16 mirror
`LibreYOLO/LibreDINOv3vith16plus`, both at pinned revisions. `Results.gaussians` stores the
object as a `Gaussians` payload; `libreyolo generate source=...` is the CLI.
See ADR 0031.

`LibreSperidlabsIrisZ` (`speridlabs_irisz`, sizes `9b` for upstream's
Iris-Z-small and `32b` for Iris-Z-big, aliases `speridlabs-iris-z` (`9b`),
`speridlabs-iris-z-9b`, `speridlabs-iris-z-small`, `speridlabs-iris-z-32b`
and `speridlabs-iris-z-big`) is the LibreGen family with two tasks:
`generate` (default, text to image) and `depth` (image to relative log
depth, `LibreGen(..., task="depth")`). Like Idol, the name keeps its maker
and there is no bare `iris-z` alias. Weights are not mirrored: the size's
folder of the pinned `speridlabs/iris-z` snapshot downloads into
`weights/LibreSperidlabsIrisZ<size>/`; the FLUX.2 VAE loads from
`FLUX.2-klein-4B` and the text encoders from their publishers, all at pinned
revisions. Coverage group `s`. See ADR 0033.

`LibreOpenVisionBanana` (`open_vision_banana`, sizes `4b` and `9b`, aliases
`open-vision-banana` (`4b`), `open-vision-banana-4b` and
`open-vision-banana-9b`) is FunAILab's Open Vision Banana, a FLUX.2 [klein]
Base fine-tune. It keeps the `generate` task: the prompt names the
perception task and an optional `source=` image is the photo it answers
about. The name is upstream's; FunAILab publishes it without a maker
prefix. Weights are LibreYOLO's complete-pipeline mirrors
`LibreYOLO/LibreOpenVisionBanana<size>` in
`weights/LibreOpenVisionBanana<size>/`. Coverage group `s`. See
`docs/open_vision_banana.md`.

`LibreTripoSplat` (`triposplat`, size `0.6b`, aliases `triposplat` and
`triposplat-0.6b`) is the second image-to-3D family, the TripoAI model Idol
builds on; the name is upstream's and already carries its maker. Same task,
aliases, coverage group and encoders as Idol. Its own weights are the
denoiser, decoder and BiRefNet files of LibreYOLO's mirror
`LibreYOLO/LibreTripoSplat0.6b` (byte-identical to the pinned
`VAST-AI/TripoSplat` snapshot) in `weights/LibreTripoSplat0.6b/`, kept in their upstream folders
(`diffusion_models/`, `vae/`, `background_removal/`).

`LibreTRELLIS` (`trellis`, size `l` for upstream's `TRELLIS-image-large`,
aliases `trellis` and `trellis-image-large`) is the third image-to-3D
family, Microsoft's model; the class keeps upstream's capitalisation. Same
task, aliases and coverage group as Idol. Its weights are LibreYOLO's mirror
`LibreYOLO/LibreTRELLISl` (byte-identical to the pinned
`microsoft/TRELLIS-image-large` files, upstream layout under `ckpts/`, plus
the BiRefNet weights) in `weights/LibreTRELLISl/`; its image encoder is
`facebook/dinov2-with-registers-large` at a pinned revision.

`LibreLGM` (`lgm`, size `0.4b` for upstream's released `big`
configuration, 0.42B parameters, aliases `lgm` and `lgm-0.4b`) is an
image-to-3D family with a multi-view diffusion stage in front. Same task,
aliases and coverage group as Idol. Its weights are LibreYOLO's mirror
`LibreYOLO/LibreLGM0.4b` (byte-identical to the pinned
`ashawkey/LGM` `model_fp16_fixrot.safetensors`, plus the BiRefNet weights) in
`weights/LibreLGM0.4b/`; its multi-view stage is LibreYOLO's mirror
`LibreYOLO/LibreImageDream` of `ashawkey/imagedream-ipmv-diffusers`, at a
pinned revision.

`LibreTRELLIS2` (`trellis2`, size `4b` for upstream's `TRELLIS.2-4B`,
aliases `trellis2`, `trellis2-4b`, `trellis.2` and `trellis.2-4b`) is an
image-to-3D family that returns a mesh (`Results.meshes`); the class keeps
upstream's capitalisation. Same task and coverage group as Idol. Its
geometry weights are LibreYOLO's mirror `LibreYOLO/LibreTRELLIS2-4b`
(byte-identical to the pinned `microsoft/TRELLIS.2-4B` files, upstream
layout under `ckpts/`) in `weights/LibreTRELLIS2-4b/`; the sparse-structure
decoder and BiRefNet load from `LibreYOLO/LibreTRELLISl`, the DINOv3 ViT-L/16
encoder from `LibreYOLO/LibreDINOv3vitl16`, at pinned revisions.

`LibreTripoSR` (`triposr`, alias `triposr`; one published model, so no size
code) is an image-to-3D family that returns a mesh (`Results.meshes`)
instead of Gaussians. Same task and coverage group as
Idol. Its weights are LibreYOLO's mirror `LibreYOLO/LibreTripoSR`
(byte-identical to the pinned `stabilityai/TripoSR` `config.yaml` and
`model.ckpt`) in `weights/LibreTripoSR/`; BiRefNet loads from
`LibreYOLO/LibreTRELLISl`.

`LibreCRM` (`crm`, alias `crm`; one published model, so no size code) is an
image-to-3D family that returns a mesh (`Results.meshes`) instead of
Gaussians. Same task and coverage group as Idol. Its weights are LibreYOLO's
mirror `LibreYOLO/LibreCRM` (byte-identical to the pinned `Zhengyi/CRM`
`pixel-diffusion.pth`, `ccm-diffusion.pth` and `CRM.pth`) in
`weights/LibreCRM/`; BiRefNet loads from `LibreYOLO/LibreTRELLISl`.

`LibreDirect3DS2` (`direct3d_s2`, size `v11` for upstream's
`direct3d-s2-v-1-1` release, aliases `direct3d-s2` and `direct3d-s2-v1.1`)
is an image-to-3D family that returns a mesh (`Results.meshes`). Same task
and coverage group as Idol. Its weights are LibreYOLO's mirror
`LibreYOLO/LibreDirect3DS2v11` (byte-identical to the pinned
`wushuang98/Direct3D-S2` `direct3d-s2-v-1-1/` folder, upstream layout) in
`weights/LibreDirect3DS2v11/`; BiRefNet loads from `LibreYOLO/LibreTRELLISl`
and DINOv2 from `facebook/dinov2-with-registers-large`, at pinned revisions.

## Vision-language-action policies

`LibreACT` (`act_policy`, aliases `act` and `act-policy`) and
`LibreDiffusionPolicy` (`diffusion_policy`, aliases `diffusion` and
`diffusion-policy`) use the same `act` task and coverage group `s`. They
start without a pretrained policy, require no instruction, and save policy
directories with null base repo/revision. Their default size is `base`.

`LibreSmolVLA` (`smolvla`, coverage group `s`) is a sibling API wrapping the
SmolVLA policy through the optional `lerobot` runtime (`libreyolo[vla]`,
Python 3.12+). It uses `act`, with aliases `action`, `actions`, `vla`,
`policy` and `robot-policy`. Its base checkpoint is size `base`, pinned to a
`lerobot/smolvla_base` commit and downloaded into `weights/LibreSmolVLAbase/`
as a snapshot directory; it is not a `.pt` and is not registered in the
`LibreYOLO(...)` state-dict factory.

`Results.actions` stores the `(T, D)` action chunk with its per-dimension
names, control rate and instruction. Fine-tunes written by `train()` are
directories carrying `libreyolo_vla.json`; `LibreVLA(path)` reloads them.
There is no CLI verb in this version. See ADR 0028 for the observation and
action contracts and the explicit scope.

## Promptable 3D detection

`LibreWildDet3D` (`wilddet3d`, coverage group `s`) is a sibling API wrapping
an optional upstream runtime. It uses `detect3d`, with aliases `detection3d`
and `3d-detection`. Its full upstream model has a fixed 1008-pixel input and
is listed as size `l` in inventory. It accepts a local upstream checkpoint or
downloads the byte-identical `wilddet3d_alldata_all_prompt_v1.0.pt` mirror from
`LibreYOLO/LibreWildDet3D`. This raw upstream checkpoint is not converted and
is not registered in the `LibreYOLO(...)` state-dict factory.

`Results.boxes3d` stores metric camera-frame cuboids aligned with 2D boxes.
The corresponding CLI is `libreyolo wilddet3d`; the generic `predict` command
and UI do not carry its camera/prompt inputs. See ADR 0021 for the interface,
coordinate contract, and the explicit inference-only scope.

`Libre3DMOOD` (`3dmood`, coverage group `s`) is the open-set text-conditioned
sibling. Sizes `t` and `b` correspond to the official Swin-T and Swin-B
checkpoints and canonical filenames `Libre3DMOODt.pt` and `Libre3DMOODb.pt`.
Both run on a fixed 800x1333 model canvas while preserving original-image
coordinates in results.
It shares the `detect3d` result and camera convention, adds
`Results.depth_map`, and is invoked through `libreyolo 3dmood`. It is not part
of the generic checkpoint factory. See ADR 0022.

`LibreDetAny3D` (`detany3d`, coverage group `s`) is a box-, point- and
text-prompted sibling with predicted calibration. Its full upstream model is
listed as size `h` with an 896-pixel canvas. It takes an unchanged upstream
checkpoint and a separate runtime. Omitting `model_path` downloads the
byte-identical `detany3d.pth` mirror from `LibreYOLO/LibreDetAny3D`; those
weights are non-commercial (CC BY-NC 4.0, UniDepth v2 depth lineage) and are
announced by a download notice. This raw upstream checkpoint is not converted
and is not registered in the `LibreYOLO(...)` state-dict factory. The CLI is
`libreyolo detany3d`. See ADR 0024.

### FCOS3D

`LibreFCOS3D` (`fcos3d`, group `s`, variant `r101`) is a native inference-only
sibling for calibrated monocular `detect3d`. It accepts the unchanged official
R101 nuScenes checkpoint, or downloads the byte-identical finetuned mirror
`fcos3d_r101_caffe_fpn_gn-head_dcn_2x8_1x_nus-mono3d_finetune_20210717_095645-8d806dc2.pth`
from `LibreYOLO/LibreFCOS3D` when `model_path` is omitted. Those weights are
non-commercial under nuScenes terms and are announced by a download notice.
This raw upstream checkpoint is not converted and is not registered in the
generic state-dict factory. See
[ADR 0023](adr/0023-fcos3d-inference.md) for API and evidence.

## GTR

Family `gtr`, class `LibreGTR`, sizes `s`, `m`, `l`, `x`, tasks `detect`
(default), `segment`, `pose`, `obb`, `depth` and `semantic`. Canonical
checkpoint names are `LibreGTR{s,m,l,x}.pt`, `LibreGTR{s,m,l,x}-seg.pt` and
`LibreGTR{s,m,l,x}-pose.pt`. Upstream detection, segmentation and pose `.pth`
files auto-convert using EMA parameters. Pose is COCO person-only with 17
keypoints. See [GTR validation evidence](gtr.md).

Task `obb` uses sizes `s` and `x` (the only published DOTA weights) with
canonical names `LibreGTR{s,x}-obb.pt`; upstream `gtrobb_{s,x}_dota.pth` files
auto-convert the same way.

GTR depth: task `depth`, sizes `s`, `m`, `l`, `x`, canonical checkpoint names
`LibreGTR{s,m,l,x}-depth.pt` (the `-depth` suffix is required; there is no
depth checkpoint under the bare name). `Results.depth_map` is relative inverse
depth per ADR 0006: the reciprocal of the upstream log-depth head's metre
output, so `1 / depth_map` recovers upstream's metre estimate for cameras like
its training ones. Predict, zero-shot `val`, fixed-resolution ONNX/TorchScript
export and SILog fine-tuning are supported.

GTR semantic segmentation (`task="semantic"`, suffix `-sem`) uses the same
class and sizes: `LibreGTR{s,m,l,x}-sem.pt`, Cityscapes 19-class, native
1024x2048 canvas with 1024px sliding windows.
