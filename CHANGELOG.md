# Changelog

All notable changes to LibreYOLO are documented in this file. The format is
based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/). Releases
before 1.4.0 are documented in the
[GitHub Releases](https://github.com/LibreYOLO/libreyolo/releases) only.

## [Unreleased]

### Added

- **D-FINE-seg semantic segmentation and pose, `LibreDFINE(task="semantic")` and `LibreDFINE(task="pose")`.** Ports the two newer heads of ArgoHA/D-FINE-seg (Apache-2.0): the dense semantic head, with the Cityscapes models `LibreDFINE{n,s,m,l,x}-sem.pt` (19 classes on the whole 1024x2048 frame; 77.99 to 84.84 val mIoU upstream), and the keypoint head with its keypoint decoder, with the COCO person model `LibreDFINEs-pose.pt` (17 keypoints; upstream released size `s` only). The third column of pose `keypoints` is the probability that the point is labelled (presence); the head's separate visibility output is not exposed. Every network output matches the upstream code bit for bit on all six published checkpoints, and predictions match upstream's own inference on any frame size (`weights/parity_dfine_seg.py`; semantic labels differ on 0.4% to 0.9% of pixels off the canvas because LibreYOLO resizes the logits before the argmax, as for every semantic model). Raw upstream files auto-convert (`dfine_sem_*_cityscapes.pt`, `dfine_kpts_s_coco.pt`) and `weights/convert_dfine_weights.py` converts both. ONNX and TorchScript export are validated: pose exports `pred_logits`, `pred_boxes`, `pred_keypoints` with the keypoint-quality rescoring inside the graph, semantic the shared `semantic_logits` contract at the 1024x2048 canvas. Starting pose or semantic training from detect weights (or semantic from `-seg` weights) is an explicit transfer, `allow_detect_to_pose_transfer=True` / `allow_detect_to_semantic_transfer=True`, which `libreyolo train ... task=pose|semantic` passes. Both heads train with `model.train(data=...)` on a dense-mask dataset (semantic) or a YOLO pose dataset (pose). Semantic training follows the D-FINE-seg recipe: Muon with Adan (see NOTICE), a OneCycle schedule, per-size learning rates, upstream's scale jitter and rotation, on the whole canvas (1024x2048 for Cityscapes); its loss matches upstream's criterion bit for bit. Pose training adds the keypoint losses, the keypoint matching cost, keypoint denoising and OKS validation to the D-FINE detection recipe, with upstream's flip, photometric and mosaic settings. Upstream's mosaic is not ported: semantic training uses upstream's scale-jitter alternative, pose training a mosaic built on LibreYOLO's keypoint affine, without shear. The CLI applies each task's defaults, and for semantic runs passes only the options you set, so each size keeps its learning rate and trains on the whole frame. Training was smoke-tested only; the accuracy figures above are upstream's and were not re-measured.

- **LoopDVR detection, instance segmentation, and pose estimation, `LibreLoopDVR` (sizes `s`, `m`, `l`, `x`).** Native port of `Intellindust-AI-Lab/LoopDVR` (arXiv:2611.32067, Apache-2.0) covering `LoopDet`, `LoopSeg`, and `LoopPose` (`LibreLoopDVR{s,m,l,x}.pt`, `-seg.pt`, `-pose.pt`). Turns the ViT backbone and recurrent decoder into looped architectures with per-iteration rank-modulated LoRA adapters (~30% fewer parameters than EdgeCrafter at comparable accuracy). Includes native fine-tuning across all three tasks (`LoopDVRTrainer`, `LoopDVRSegTrainer`, `LoopDVRPoseTrainer` with `looped_vit.*` backbone LR grouping and contrastive denoising), bit-identical (`max_abs_diff = 0.0`) inference verified against all 12 official v1.0 COCO checkpoints (`weights/parity_loopdvr.py`), runtime auto-conversion for raw upstream `.pth` files (`loopdet-*.pth`, `loopseg-*.pth`, `looppose-*.pth`), `weights/convert_loopdvr_weights.py`, ONNX + TorchScript export/backend parity across all three tasks, and all 12 official Apache-2.0 checkpoints mirrored on Hugging Face (`LibreYOLO/LibreLoopDVR*`).

- **DDRNet semantic segmentation, `LibreDDRNet` (sizes `s`, `m`, `l` = DDRNet-23-slim, DDRNet-23, DDRNet-39).** Ported from the MIT official implementation (ydhongHIT/DDRNet); `weights/parity_ddrnet.py` matches it bit for bit. `LibreDDRNets-sem.pt` and `LibreDDRNetm-sem.pt` are the official Cityscapes checkpoints (77.8 and 79.5 val mIoU upstream), whole 1024x2048 frames. Predict, val and train: OHEM cross-entropy plus 0.4x auxiliary head, SGD and poly decay on 1024x1024 crops, and `val_loss=True` scores the same OHEM on the main head; a fresh model starts from the official ImageNet backbone (`pretrained=False` for random init). Upstream released no Cityscapes DDRNet-39, so `l` trains from its ImageNet backbone. The Cityscapes checkpoints are trained on non-commercial Cityscapes data. Proposed in #637.
- **Axelera Metis: DDRNet s and m run on the Metis as three compiled parts at the native 1024x2048 frame (supported).** As PIDNet: both branches with the DAPPM's per-branch layers, the DAPPM sums, then the head; the host only upsamples (bilinear, with a (16, 32) factor pair for the 1x1 global branch) and concatenates. Fidelity to FP32 labels on 300 COCO val2017 images at the same frame: s mIoU 0.791 (94.0% of pixels agree), m 0.810 (94.5%). Faster than the FP32 CPU at 4 host threads: s 3.04 / 7.46 img/s at batch 1 / 8 vs 1.90, m 1.46 / 4.61 vs 0.57. Compiled whole the compiler does not finish in 3 hours, and a square 1024x1024 canvas changes most labels; DDRNet-l has no published Cityscapes checkpoint.
- **DDRNet exports to ONNX (validated) and OpenVINO (available).** The export carries the shared dense-logits contract (`semantic_logits` at stride 8; the exported backend resizes bilinearly to the source and takes the argmax, as `predict()`), at the native 1024x2048 frame or any canvas divisible by 8. ONNX logits match PyTorch within 1.3e-5 and `predict()` labels match on COCO images for s and m.

- **Speridlabs Iris-Z: depth to image and image plus depth.** `LibreGen("speridlabs-iris-z")("a neon city in the rain", source="photo.jpg")` paints a new scene on the photo's depth; `source=` also takes a depth `Results`/`DepthMap` or a grayscale depth map with `depth_format="depth"` or `"disparity"`. `depth=True` returns the generated image and its depth together (`Results.generated` and `Results.depth_map`). Ported from the Apache-2.0 Iris-Z SDK's `depth_to_image` and `text_to_rgbd`. See the ADR 0033 amendment.

- **Open Vision Banana: segmentation, depth, normals and editing from one prompt, `LibreGen("open-vision-banana")`.**
  FunAILab's FLUX.2 [klein] Base fine-tune answers a perception prompt about a photo with an image: segmentation as flat colours, relative inverse depth as grey, surface normals as RGB. `model(prompt, source="photo.jpg")` returns `Results.generated`; without `source` it generates from text. Sizes `4b` (default) and `9b`, the paper's non-zero-shot checkpoints, 28 steps at guidance 3.5. Weights are mirrored as complete diffusers pipelines at `LibreYOLO/LibreOpenVisionBanana4b` and `9b` (transformer cast to bf16, outputs bit-identical to upstream's quickstart; FLUX Non-Commercial License). No network code: it runs through diffusers' `Flux2KleinPipeline`. Prompts and NumPy readouts in `docs/open_vision_banana.md`. Install `libreyolo[gen]`.

- **Axelera Metis export for the PP-OCR text detector (t), previously not exportable.** `LibrePPOCR.export(format="axelera")` compiles the whole PP-OCRv5 mobile detection network at a 960x960 canvas (shrink-map logits windowed to [-8, 8]; sigmoid and DB box extraction on the host) after exact rewrites: the PP-LCNetV3 rep layers folded into single convolutions (the unfused stride-2 1x1 depthwise branch does not compile), scalar affines as per-channel constants, squeeze-excitation gates as HardSigmoid. `LibrePPOCR(weights, text_detector=<dir>)` runs detection on the Metis and recognition with PyTorch (the SVTR recognizer has no Metis form). Supported: ICDAR2015 test det hmean 0.3166 vs 0.3689 FP32 at the same canvas (-5.23; -7.50 vs the pipeline's own resize), with per-channel depthwise ranges (hybrid scheme) by default; 8.75 / 15.85 img/s at batch 1 / 8 against 8.58 for the best FP32 CPU run.

- **Axelera Metis export for RTMDet-Ins-x, previously blocked (does not compile).** It runs as six compiled parts on the Metis: the CSPNeXt-x backbone with the neck's first reduce, one part per PAFPN block (its level's output conv plus box, class and kernel towers) and the mask-feature module. Host: resize+concat between parts, no weights (nearest upsampling and channel concatenation between neck parts, and a bilinear resize of the stride-16 and stride-32 outputs before the mask part; new host operation `resize_concat`); this relies on the same host data-movement decision as FCOS's GroupNorm on the host. Supported: mask mAP50-95 0.4077 vs 0.4227 FP32 (-1.50), box 0.4394 vs 0.4842 (-4.48) on 1000 COCO val2017 images. End to end 1.69 / 3.53 / 4.49 img/s at batch 1 / 8 / 32 against 0.44 img/s for the FP32 network forward on the CPU. The export's output-order probe now also accepts a one-output part that returns a bare tensor.

- **Axelera Metis export for PicoSAM3, previously ONNX only.** `LibrePicoSAM3().export(format="axelera")` compiles the raw 96x96 ROI CNN under the same contract as the ONNX export (`roi_image [1,3,96,96] -> mask_logits [1,1,96,96]`, batch 1); cutting the ROI from a box and pasting the logits back stay in Python. Calibration ROIs are cut from the dataset's ground-truth boxes as `predict(bboxes=...)` cuts them. The stem's depthwise 3x3 on the image runs as an exact dense 3->3 convolution (the compiler has no depthwise form for the input layer). On 2360 ground-truth-box ROIs of 297 COCO val2017 images the device masks match FP32 with mean IoU 0.968 and pixel agreement 0.992 (supported; fidelity, no ground-truth masks).

- **Axelera Metis export for PP-LiteSeg semantic segmentation (t50, b50, t75, b75), previously not available.** Its UAFM fusions blend `x * a + skip * (1 - a)` with `a = sigmoid(z)`; the constant-minus-tensor breaks under INT8 (on the CPU-quantized t50 the UAFM outputs keep cosine 0.59-0.78 vs FP32 and 56% of pixels agree, as on the device, while the STDC backbone and SPPM stay above 0.98). The export now writes each blend in the exact form `x * sigmoid(z) + skip * sigmoid(-z)` and the whole graph runs on the Metis: fidelity mIoU against FP32 labels on 1000 COCO val2017 images is 0.850 (t50), 0.857 (b50), 0.807 (t75) and 0.848 (b75), up from 0.17-0.19, with 94-96% of pixels agreeing. Supported: PP-LiteSeg is Cityscapes-trained and no Cityscapes masks were used.

- **Axelera Metis export for EfficientNetV2-b1, -b2 and -b3.** They no longer fail to compile with two output buffers: an exact graph pass reads the stage-0 residual skip through an identity 1x1 convolution (b0 is unchanged). At their native sizes on 1000 ImageNetV2 images b1 (-0.2 top-1) and b3 (+1.1) are validated and b2 (-1.3) is supported.

- **Axelera Metis export for DexiNed edge detection, supported.** The whole graph runs on the Metis at 352x352; against FP32 the device edge maps keep cosine 0.997 and edge-pixel F1 0.965 on 300 COCO val2017 images. LibreYOLO does not host the BIPED-trained checkpoint; edge preprocessing now also takes a square (h, w) size.

- **Axelera Metis export for FCOS detection, supported r50.** FCOS's GroupNorm head has no INT8 form, so the export runs as six compiled parts: the ResNet-FPN trunk, the four head convolutions (both towers stacked, all five levels packed onto one zero-gutter canvas) and the predictor on the Metis, with GroupNorm + ReLU per level and the box decode on the host (new host operations `pack_levels`, `gn_relu_levels`, `fcos_decode`). On a Metis M.2 Max at the 800x800 canvas: 0.3405 vs 0.3818 FP32 mAP50-95 (-4.13) on 1000 COCO val2017 images. FCOS's own export keeps opset 18 for every other format and lets Axelera choose its opset.

- **Axelera Metis export for Real-ESRGAN-x2, supported as three compiled parts.** It reuses x4's RRDB split with its pixel unshuffle as an exact one-hot convolution at a 128x128 canvas, and keeps PSNR 0.34 dB below FP32 (24.73 vs 25.07 dB on 296 COCO crops).

- **Axelera Metis export for Real-ESRGAN-x4, validated as three compiled parts.** Its whole graph's constants overflow the Metis DDR pool, so the RRDB network runs as three compiled parts split at block 12, and the host adds the trunk skip between parts 2 and 3 (new host operation `add`). On 296 COCO crops upscaled 4x from 64 px: PSNR 22.44 vs 22.49 dB FP32 (-0.05 dB). The library export reproduces the measurement exactly (22.4383 dB).

- **Speridlabs Iris-Z: text to image and image to depth from one model, `LibreGen("speridlabs-iris-z")`.**
  Speridlabs' FLUX.2 fine-tune that denoises an image and its depth together. `LibreGen("speridlabs-iris-z")("a lighthouse at dusk")` generates images (50 steps); `LibreGen("speridlabs-iris-z", task="depth")("street.jpg")` returns `Results.depth_map` as relative log depth at the photo's size, with sky masked, in 4 steps (`ensemble=10` for the multi-seed median of the paper's benchmarks). Sizes `9b` (Iris-Z-small, default) and `32b` (Iris-Z-big). CLI: `libreyolo generate source=street.jpg task=depth`. The transformer, samplers and prompt embedders are ported from the Apache-2.0 Iris-Z SDK; weights are not mirrored and download from `speridlabs/iris-z` at a pinned revision (FLUX Non-Commercial License), the FLUX.2 VAE from FLUX.2 klein and the text encoders from Mistral AI and Qwen (Apache-2.0). Nothing is gated. Install `libreyolo[gen]`. See ADR 0033 and `docs/libregen.md`.

- **Axelera Metis: Real-ESRGAN-x2 is validated (PSNR -0.28 dB vs FP32, was -0.34).** Its size recipe now uses histogram activation ranges (`hybrid_per_tensor_per_channel`): 24.80 vs 25.07 dB on 296 COCO crops upscaled 2x from 128 px (SSIM 0.738). Under that scheme the second compiled part enters through a dense 1x1 identity convolution instead of a depthwise one, the same function, which the SDK's input-quantization pass needs. End-to-end speed is unchanged (9.7 / 15.8 img/s at batch 1 / 8, about 9x / 16x the FP32 CPU at 4 host threads).
- **Axelera Metis: PP-YOLOE-m is validated (mAP50-95 -0.84 vs FP32, was -1.22).** Its size recipe now uses histogram activation ranges (`hybrid_per_tensor_per_channel`, as PP-YOLOE-x): 0.4454 vs 0.4538 FP32 on 1000 COCO val2017 images (-0.85 on 300, was -1.29). End-to-end speed is unchanged (17.8 / 51.5 img/s at batch 1 / 8, 5x / 14x the FP32 CPU at 4 host threads).
- **Axelera Metis: accuracy is a label, not a gate.** Every size that compiles, runs on a Metis device and gives sensible output now exports. "validated" (within 1.0 point of FP32 on the paired set) stays a quality label; a size with a larger measured drop is "supported" and its export logs one warning with the measured delta and dataset (`SIZE_ACCURACY_NOTES` replaces `REFUSED_SIZES`, which raised). Newly exportable: YOLO-NAS-pose n and s, YOLOX-n, YOLOv4-b, PP-YOLOE s/m/x, MobileNetV4 s/l. Each size compiles with its best measured recipe (`AXELERA_SIZE_RECIPES`): YOLOv4-b histogram ranges and a [-6, 6] box-output window (-1.52 instead of -6.8), MobileNetV4-s histogram ranges without the residual-stream transform, MobileNetV4-l min-max with it, YOLO-NAS-pose-s a bound on the keypoint tower as well as the class tower. "blocked" now means structural failure only. `docs/axelera.md` lists every size with its delta and label.

- **Axelera Metis export for YOLO9-P2 detection, validated s.** YOLO9-P2 adds a stride-4 level to YOLO9's head; the export cuts after all four levels' head convolutions with YOLO9's output windows, and LibreYOLO decodes on the host. YOLO9-P2-s (the non-commercial VisDrone research preview) on a Metis M.2 Max: 0.1758 vs 0.1785 FP32 mAP50-95 (-0.27) on 448 VisDrone2019-DET val images, calibrated on 100 other val images (a fixed, disjoint split). YOLO9-P2-t has no published checkpoint.
- **Axelera Metis export for YOLOv1 detection, validated b.** The whole graph runs on the Metis after exact rewrites: the [local] locally connected layer (an Einsum, which the 1.9 quantizer rejects) as one convolution per 7x7 output position, every Darknet batch norm folded into its convolution (unfused, the compiler stops with "more than one ODR op"), and the [connected] layer as row convolutions; the dense-grid decode runs on the host. Export calibration and verify now pass YOLOv1's stretch preprocessing an (h, w) pair, which it accepts. On a Metis M.2 Max: 0.1617 vs 0.1638 FP32 mAP50-95 (-0.21) on 1000 COCO val2017 images limited to the 20 VOC classes.

- **Axelera Metis export for YOLO9-E2E detection, validated t, s, m and c.** The graph is cut after the one-to-one head convolutions, the branch YOLO9-E2E's NMS-free inference decodes, with YOLO9's output windows and class-tower bound; LibreYOLO rebuilds the export's candidates on the host. On a Metis M.2 Max: -0.74, -0.50, -0.46 and -0.49 mAP50-95 against FP32 on 1000 COCO val2017 images.

- **EfficientDet-d1 and -d2 on Axelera Metis at a fixed 512x512 canvas (supported).** Their native 640 and 768 do not compile (no L1 tiling fits), so the exporter rebuilds the BiFPN for d0's 512 canvas with the same weights. On 1000 COCO val2017 images the canvas costs 3.10 and 5.31 mAP50-95 points in FP32 and INT8 1.64 and 1.38 more (0.3475 and 0.3606 on the device, above EfficientDet-d0's 0.3185); the export warns about it.

- **Axelera Metis export for RTMDet-Ins instance segmentation, supported t, s, m and l.** `LibreYOLO("LibreRTMDett-seg.pt").export(format="axelera")` is the first exported format for RTMDet-Ins: the device returns each level's box, class and dynamic-kernel outputs plus the stride-8 mask feature (layout `rtmdet_ins_raw_heads_v1`), and LibreYOLO's own RTMDet-Ins postprocess builds boxes and masks on the host. With the balanced CSPNeXt pointwise equalization, on 1000 COCO val2017 images on a Metis M.2 Max, RTMDet-Ins-t scores mask mAP50-95 0.3250 vs FP32 0.3394 (-1.44) and box 0.3574 vs 0.3825 (-2.51), RTMDet-Ins-s mask 0.3139 vs 0.3719 (-5.80) and box 0.3445 vs 0.4171 (-7.26; with the activation-only factor s collapses), RTMDet-Ins-m mask 0.3932 vs 0.4011 (-0.79) and box 0.4149 vs 0.4545 (-3.96), and RTMDet-Ins-l mask 0.4113 vs 0.4163 (-0.50) and box 0.4193 vs 0.4727 (-5.34); m and l are supported for their box drop. RTMDet-Ins-x does not compile for Metis (no tiling factor fits L1 at 640x640) and is blocked. RTMDet-Ins export to other formats stays blocked.

- **Axelera Metis export for RTMDet detection, supported t, s, m and l.** `LibreYOLO("LibreRTMDett.pt").export(format="axelera")` cuts the graph after each level's box and class convolutions (layout `rtmdet_raw_heads_v1`, decoded on the host) and equalizes the CSPNeXt pointwise-conv inputs on the export copy (FP32 outputs unchanged; the user's model is untouched). For detection the per-channel factor is balanced, sqrt(activation peak / weight peak). On a Metis M.2 Max, 1000 COCO val2017 images: RTMDet-t 0.3677 vs FP32 0.3906 mAP50-95 (-2.29; -2.84 with the activation-only factor, -4.44 without equalization) and RTMDet-s 0.3446 vs 0.4121 (-6.75; it collapses without the balanced factor) RTMDet-m 0.4461 vs 0.4727 (-2.66) and RTMDet-l 0.4618 vs 0.4805 (-1.87). RTMDet-x does not compile for Metis (the compiler's LowerTIR pass overflows its on-chip buffers at 640x640) and is blocked.

- **Axelera Metis export for DeepLabV3 semantic segmentation, supported mv3, r50 and r101.** The whole graph runs on the Metis AIPU (`graph_outputs_v1`) after two exact, deeplabv3-only graph passes: the ASPP image-pooling branch becomes a broadcast add (`pooled_branch_split`) and oversized ASPP convolutions are split by input channels (`conv_reduction_split`); MobileNetV3 compiles with per-channel depthwise ranges. DeepLabV3-MobileNetV3 keeps mIoU 3.77 points below FP32 (0.4853 vs 0.5230 on 300 COCO val2017 images with VOC-21 masks). ResNet50/101 lower once each dilated ASPP convolution runs as per-tap 1x1 convolutions plus zero-filled shifts (exact; as dilated convolutions they find no L1 tiling at output stride 8): R50 0.4735 vs 0.5243 (-5.08), R101 0.3795 vs 0.5888 (-20.93) on the same 300 images. R101's large loss happens on the device (device vs CPU-quantized output cosine 0.895); it is supported because it runs, but check its accuracy on your data or use R50.

- **Axelera Metis export for MiDaS-s depth, supported.** The whole graph runs on the Metis AIPU (`graph_outputs_v1`, images stretched to the compiled canvas, calibration uses the same preprocessing); the device depth agrees with FP32 at AbsRel 0.069 (delta1 0.94) on 300 COCO val2017 images at 256 px.

- **Axelera Metis export for QuickSRNet super-resolution, supported.** The whole graph runs on the Metis AIPU (`graph_outputs_v1`); before calibration the exporter equalizes QuickSRNet's hidden channels through their Hardtanh bounds and corrects its biases for INT8 weight rounding (`libreyolo/models/quicksrnet/quantize.py`, on a deep copy). QuickSRNet-m2 keeps PSNR 0.46 dB below FP32 (28.66 vs 29.12 dB on 296 COCO crops, 2x from 128 px; 1.75 dB without the preparation). Images smaller than the compiled canvas are padded into it.

- **Axelera Metis export for SSD300 detection, validated, as a two-part export.** SSD's conv4_3 L2Norm (each pixel divided by its own channel norm) has no Metis operator, so the export compiles two parts with the norm on the host between them: part 1 runs the VGG trunk and the level 1-5 heads, part 2 the level-0 heads, and LibreYOLO decodes the 8,732 default boxes on the host (layout `ssd_raw_heads_v1`; `metadata.yaml` lists the `parts` and the host operation). Artifacts without `parts` run exactly as before. SSD300 on a Metis M.2 Max: 0.2403 vs FP32 0.2408 mAP50-95 on 1000 COCO val2017 images (-0.05). Keep both `.axm` files with the metadata.

- **Axelera Metis export for YOLOv2 detection, validated t and b.** YOLOv2's single region head exports as `darknet_region_raw_heads_v1` (box terms, objectness and class logits split per anchor, decoded on the host), and the `[reorg]` passthrough of YOLOv2-b becomes an exact convolution instead of layout transforms. On a Metis M.2 Max, 1000 COCO val2017 images: YOLOv2-t 0.1097 vs FP32 0.1108 mAP50-95 (-0.11) and YOLOv2-b 0.2856 vs 0.2947 (-0.91). YOLOv1 is blocked (its `[local]` layer exports as an Einsum the 1.9 quantizer does not support), and MiDaS-l is blocked (its ViT encoder stops at the quantizer's ONNX import).

- **Axelera Metis export for AlexNet classification, validated.** AlexNet compiles whole through the plain classifier path (its 9216-wide fc6 maps as is, no graph pass). On a Metis M.2 Max, calibrated on 250 ImageNetV2 images, top-1 is 0.440 vs FP32 0.434 (+0.6) and top-5 0.664 vs 0.667 on a paired 1000-image ImageNetV2 set.

- **Axelera Metis export for VGG classification, validated 16, 19 and 16bn, supported 19bn.** VGG's fully connected head runs as convolutions through an exact, VGG-only graph pass (`fc_rowconv`: fc6 as one row convolution per row of the 7x7 map, summed; fc7 and fc8 as 1x1 convolutions), since its 25088-wide reduction does not map onto the AIPU in one piece. VGG-16 on a Metis M.2 Max with min-max ranges, calibrated on 250 ImageNetV2 images: top-1 0.606 vs FP32 0.608 (-0.2), top-5 0.812 vs 0.819, on a paired 1000-image ImageNetV2 set. With the same recipe VGG-19 scores 0.619 vs 0.610 (+0.9, validated), VGG-16-BN compiles with histogram activation ranges and scores 0.631 vs 0.633 (-0.2, validated; -2.9 with min-max), and VGG-19-BN is supported with its measured drop on min-max, 0.593 vs 0.644 (-5.1; histogram ranges gave -6.0).

- **Axelera Metis export for EfficientNetV2 (classify), supported.** b0 compiles with histogram activation ranges and keeps top-1 1.0-1.1 points below FP32 on a paired 1000-image ImageNetV2 set; b1, b2 and b3 do not compile with SDK 1.9.0 (the compiled model has two output buffers for its one output) and are blocked (`BLOCKED_SIZES`, structural reasons only).

- **Axelera Metis export for dense models; FCN-ResNet50/101 validated.** A new output layout, `graph_outputs_v1`, runs the whole graph of a super-resolution, depth, semantic or heatmap-pose model on the Metis AIPU: the device returns the family's ONNX output tensors and LibreYOLO's shared parsers decode them on the host. Calibration images go through the same fixed-canvas preprocessing as prediction. FCN-ResNet50 and -101 (semantic, 520x520) stay within 0.3 mIoU of FP32 (0.6492 vs 0.6515 and 0.6779 vs 0.6798 on 300 COCO val2017 images with VOC-21 masks). See `docs/axelera.md`.
- **Axelera Metis export for MobileNetV4-m.** The exporter equalizes MobileNetV4's residual streams per channel, bounds the stage-2 stream (both nearly FP32-neutral) and calibrates with histogram activation ranges, which keeps MobileNetV4-m at 0.684 top-1 vs 0.682 in FP32 on a paired 1000-image ImageNetV2 set. Sizes s and l stay 1.7 points below FP32 at best and are refused with their numbers. `libreyolo.export.axelera.default_quantization_scheme(family, task)` names the scheme each model compiles with. See `docs/axelera.md`.
- **Axelera Metis export for ResNet classifiers.**
  `LibreYOLO("LibreResNet50-cls.pt").export(format="axelera", data="my_calib.yaml")` compiles the whole classifier for Axelera's Metis AIPU (layout `classify_logits_v1`: the device returns the logits, the host applies the softmax with the model's own resize, crop and normalization), and `LibreYOLO("<dir>")` predicts and validates on the device. ResNet-18/34/50/101 stay within 1.0 top-1 point of FP32 on a paired 1000-image ImageNetV2 set when calibrated on images from their own domain (`data=` a dataset YAML whose train folder holds 100-400 of them); without `data=` LibreYOLO calibrates on coco128 and warns that this costs accuracy (ResNet-18: -1.1 instead of -0.6). See `docs/axelera.md`.

- **Axelera Metis export: `format="axelera"` for YOLO-NAS detection, oriented boxes and pose, and YOLO9 detection. (#969)**
  `model.export(format="axelera")` compiles an INT8 `.axm` for Axelera's Metis AIPU into `weights/<stem>_axelera_model/` (`<stem>.axm`, `compiler_config_final.toml`, `metadata.yaml`), and `LibreYOLO("<dir>")` runs it with the usual `predict` and `val` (Python and CLI). The graph is cut after the head convolutions and LibreYOLO decodes boxes, scores and keypoints on the host, so coordinates never pass through an 8-bit tensor; calibration defaults to min-max ranges, which keeps YOLO-NAS-s/m/l COCO mAP50-95 within 0.5 points of FP32 (paired 1000-image val2017 subset, Metis M.2 Max, Voyager SDK 1.9.0). `verify=True` writes a quantized-vs-FP32 parity report. Needs Axelera's `axelera-devkit` (compile, Linux) and `axelera-rt` (run), installed from Axelera's own index; LibreYOLO prints the command, or installs them with `LIBREYOLO_AUTOINSTALL=1`. YOLO-NAS-R (obb) needs `data=` for calibration; YOLO-NAS-R-s/m/l stay within 1.0 mAP50-95 of FP32 on 300 DOTA-v2.0 tiles. YOLO-NAS-pose m and l stay within 1.0 keypoint mAP50-95 of FP32 thanks to pose-head transforms the exporter applies (output windows, keypoint-branch equalization, a class-branch cap); n and s are refused with their measured loss. YOLO9 detection exports the same way (YOLO9-t/s/m/c: mAP50-95 within 0.6 points of FP32 on the paired 1000-image subset; the export bounds the class towers' outlier activations, which otherwise cost 5.7 points in INT8). Other families are blocked until measured. See `docs/axelera.md`.

- **Axelera Metis export for YOLOX detection.**
  `LibreYOLO("LibreYOLOXs.pt").export(format="axelera")` compiles YOLOX the same way: the graph stops after each level's box, objectness and class convolutions and LibreYOLO decodes on the host (layout `yolox_raw_heads_v1`). YOLOX-t, -s, -m, -l and -x are validated on a Metis M.2 Max within 0.8 mAP50-95 of FP32 on 1000 COCO val2017 images. Models with depthwise convolutions now compile with per-channel ranges for the depthwise inputs; with one range per tensor, YOLOX-n lost almost all accuracy, and with them it still misses the one-point bar (-1.66), so YOLOX-n export is refused.

- **Axelera Metis export for YOLOv4 detection; exported Darknet models validate correctly.**
  `LibreYOLO("LibreYOLO4t.pt").export(format="axelera")` splits each head convolution into box, objectness and class convolutions and decodes the anchors on the host (layout `darknet_raw_heads_v1`, which also covers YOLOv3). YOLOv4-tiny is validated on a Metis M.2 Max: 0.1968 vs FP32 0.2021 mAP50-95 on 1000 COCO val2017 images. Exported Darknet models of every format were validated with the wrong preprocessing (a YOLOv4-tiny ONNX export scored 0.031 instead of 0.22); they now use Darknet's letterbox, and Darknet INT8 calibration no longer skips every image.

- **Axelera Metis export for PicoDet detection (supported, measured drop).**
  `LibreYOLO("LibrePICODETs.pt").export(format="axelera")` cuts the graph after each level's box-distribution and class convolutions (layout `picodet_raw_heads_v1`, decoded on the host like YOLO-NAS) and turns ESNet's channel shuffles into fixed permutation convolutions, which the compiler otherwise rejects. On a Metis M.2 Max, 1000 COCO val2017 images: PicoDet-s 0.2453 vs FP32 0.2687 mAP50-95 (-2.34), PicoDet-m 0.3163 vs 0.3449 (-2.86) and PicoDet-l 0.3801 vs 0.3971 (-1.70), all supported with their measured drop; the loss sits in the backbone's activation ranges.

- **Axelera Metis export for YOLOv3 detection.**
  `LibreYOLO("LibreYOLO3t.pt").export(format="axelera")` uses the same Darknet raw-head path. Two graph changes make YOLOv3 compile: Darknet batch norms are folded into the convolutions (exported unfused, they stopped the compiler on every YOLOv3 size), and the -inf padding of YOLOv3-tiny's stride-1 max pool becomes the MaxPool's own padding (the AIPU accepts only zero-valued Pad). YOLOv3-tiny, YOLOv3 and YOLOv3-SPP are validated on a Metis M.2 Max: 0.1006 vs FP32 0.1023, 0.3580 vs 0.3656 and 0.4261 vs 0.4304 mAP50-95 on 1000 COCO val2017 images.
- **Axelera Metis export for YOLOv7 detection; exported YOLOv7 models validate correctly.**
  `LibreYOLO("LibreYOLO7b.pt").export(format="axelera")` fuses the RepConv branches, folds the implicit-knowledge terms into the head convolutions and decodes the anchors on the host (layout `yolo7_raw_heads_v1`). Validated on a Metis M.2 Max: 0.2859 vs FP32 0.2843 mAP50-95 on 1000 COCO val2017 images. Exported YOLOv7 models of every format were validated with 0-255 pixels instead of 0-1; they now use the YOLO9 letterbox preprocessing, as the PyTorch model does.

- **Axelera Metis export for PP-YOLOE detection.**
  `LibreYOLO("LibrePPYOLOEl.pt").export(format="axelera")` fuses the RepVGG blocks, stops after the distribution and class convolutions and decodes on the host with the YOLO-NAS decoder (layout `ppyoloe_raw_heads_v1`). PP-YOLOE-l is validated on a Metis M.2 Max: 0.4740 vs FP32 0.4771 mAP50-95 on 1000 COCO val2017 images. PP-YOLOE-s, -m and -x stay 1.2 to 1.7 points below FP32 and are refused.

- **Axelera Metis export for Real-ESRGAN-x4t super-resolution, supported.** The compact network's convolution trunk runs on the Metis AIPU and the host applies the pixel shuffle and the nearest-upsampled input skip (layout `restore_shuffle_skip_v1`), since a graph whose output depends directly on its input cannot be split into a host preamble and an accelerated core. Compiled at a fixed 64x64 canvas, Real-ESRGAN-x4t on a Metis M.2 Max scores PSNR 22.00 vs FP32 22.49 dB (-0.49 dB; SSIM 0.606 vs 0.658) on 296 COCO crops upscaled 4x from 64 px: supported (the restoration bar is 0.3 dB). x4 and x2 have not been measured on a Metis yet and are not exportable until they are.

- **GTR on Axelera Metis: out of scope (all six tasks).** Its neck puts a channel LayerNorm after every convolution (GTR-s: 30 of each), so a hybrid export would need about 30 single-convolution parts.
- **Axelera Metis export for EfficientDet-d0 detection, supported.** EfficientDet runs whole on the Metis AIPU through `graph_outputs_v1` after four exact, EfficientDet-only graph rewrites (the BiFPN fusion division as a multiplication, its stacked sum as additions, squeeze-excite averages as staged 2x2 pools before the global average); the box decode runs on the host in float. EfficientDet compiles with per-channel activation ranges (`hybrid_per_tensor_per_channel`; min-max lost 17.2 points on 300 images). EfficientDet-d0 on a Metis M.2 Max: 0.3185 vs FP32 0.3363 mAP50-95 on 1000 COCO val2017 images (-1.78), supported. d1-d4 have not been measured on a Metis yet and are not exportable until they are. EfficientDet's numpy preprocessing also accepts a square `(h, w)` canvas, as calibration and export verification pass it.

- **Axelera Metis export for RetinaNet detection on a fixed canvas, supported r50.**
  `LibreYOLO("LibreRetinaNetr50.pt").export(format="axelera")` fits each image into one square canvas (1024x1024 by default for R50, padded bottom-right; imgsz=800 for speed), stops after the box-delta and class convolutions and rebuilds the anchors on the host (layout `retinanet_raw_heads_v1`). RetinaNet-R50 on a Metis M.2 Max at the 1024 canvas: 0.3410 mAP50-95 on 1000 COCO val2017 images vs 0.3521 for the PyTorch model's own val() (-1.11 end to end; FP32 on the canvas 0.3472, INT8 -0.62), supported, not validated; the 1024 canvas is about 1.64x the device compute of 800, and imgsz=800 scores 0.3296 (-2.25) (docs/axelera.md). r50v2 is blocked: like FCOS, its GroupNorm head does not quantize (quantization stops on the head's InstanceNormalization ops). `export()` no longer pins ONNX opset 13 for formats other than ONNX.

- **LGM, image to 3D Gaussians through four generated views: `LibreGen("lgm")`.**
  LGM (MIT) behind the same call as the other image-to-3D families: ImageDream samples four views of the object, LGM turns them into Gaussian splats, `libreyolo generate source=chair.jpg model=lgm`. Upstream needs xformers on CUDA; LibreYOLO runs it in plain PyTorch on NVIDIA GPUs, Apple silicon and CPU. Knobs `steps`, `guidance`, `elevation`. Weights download from LibreYOLO's mirrors `LibreYOLO/LibreLGM0.4b` (MIT) and `LibreYOLO/LibreImageDream` (OpenRAIL use restrictions apply).

- **PRX and PRXPixel text-to-image models from Photoroom.**
  `LibreGen("prx-512-sft-distilled")("a red fox")` runs Photoroom's PRX, a 1.3B text-to-image transformer trained from scratch. All nine published checkpoints load by name: `prx-1024-beta` (also `prx`), `prx-512-sft-distilled`, `prx-512-sft`, `prx-512`, the DC-AE autoencoder versions `prx-512-dc-ae-sft-distilled`, `prx-512-dc-ae-sft` and `prx-512-dc-ae`, and `prx-256-sft` and `prx-256`. Each uses its model card's settings (28 steps at guidance 5.0, or 8 steps without guidance for the distilled ones), and `negative=` sets a negative prompt (also `libreyolo generate negative=...`). A local PRX folder whose checkpoint cannot be told from its config asks for `size=`. `LibreGen("prxpixel-7b")` runs PRXPixel, the 7B version that generates pixels directly, and needs `diffusers>=0.39`. Both are diffusers pipelines, downloaded from byte-identical mirrors at `LibreYOLO/LibrePRX<size>` and `LibreYOLO/LibrePRXPixel7b` pinned to a commit. Apache-2.0 weights; PRX's T5Gemma text encoder is under the Gemma Terms of Use, and the loader says so once. Install `libreyolo[gen]`, which now also installs `ftfy` (Apache-2.0) because both pipelines clean prompts with it.

- **RiO-DETRv2: real-time oriented-box DETR.**
  `LibreRiODETRv2` (n/s/m/l/x) on the `obb` task: D-FINE-style four-side boundary distributions in the box's own frame, a coarse-to-fine angle residual (circular first layer, bounded linear later layers) and an angle-aware quality score. `LibreRiODETRv2n-obb.pt` is the DOTA-v1.0 checkpoint (15 classes, 1024 px); `-obb-diorr` is DIOR-R (20 classes, 800 px), with the canvas read from the checkpoint. Raw outputs and decoded rotated boxes match the upstream Apache-2.0 release exactly (max_abs_diff 0) for all ten checkpoints on CPU; ONNX and TorchScript export round-trip. Code from the initial Apache-2.0 commit only (upstream relicensed to AGPL-3.0 later without code changes). Inference only; `train()` raises.

- **Grayscale models: `channels: 1` in the dataset YAML. (#1011)**
  Same key and behaviour as Ultralytics. Images are converted to gray when they are read, for training, validation and prediction, so colour datasets train grayscale models without a converted copy. The input convolution becomes one-channel, starting from the pretrained RGB weights summed (exactly the RGB model's response to a gray image for families that divide by 255, a close start for ImageNet-normalized ones). Checkpoints store `channels: 1`, and exports take a one-channel `(N, 1, H, W)` input with `channels` in their metadata. Supported on YOLO9 (and E2E, P2), YOLO7, YOLOX, YOLO-NAS, RTMDet, PP-YOLOE, PicoDet, D-FINE, DEIM, DEIMv2, RT-DETR, RT-DETRv2, RT-DETRv4, RF-DETR, EC and FOMO. RGB models, checkpoints and exports are unchanged. See `docs/dataset_schema.md`.

- **Video Depth Anything: temporally consistent depth for videos. (#994)**
  `LibreVideoDepthAnything` (s/b/l, `LibreVideoDepthAnythings-depth.pt`) on the `depth` task. A list of frames, a directory, a video or a stream is one sequence: `N` frames give `N` depth maps, all in one relative scale, from upstream's overlapping 32-frame windows with scale/shift alignment between them, streamed with at most one window of lag. A single image is a one-frame sequence. New shared hook: families set `SEQUENCE_INPUT = True` and implement `_forward_sequence` to reuse the optical flow sequence runner with one result per frame (ADR 0006 and 0032 amendments). Apache-2.0 code; `s` weights Apache-2.0, `b`/`l` CC BY-NC 4.0 with a non-commercial notice. Metric checkpoints are refused. Inference only; export is rejected.

- **Qwen3-VL-Embedding, image and text retrieval on the `embed` task. (#994)**
  `LibreVLM("qwen3-vl-embedding-2b")` (or `LibreQwen3VLEmbedding`) runs Qwen3-VL-Embedding-2B (Apache-2.0), the first VLM-based embedder. `predict(image)` returns `Results.embeddings` of shape `(1, 2048)`, `embed(source)` stacks rows, and `embed_text(texts, prompt=None)` returns text rows in the same space, as CLIP, SigLIP2 and PE do. `prompt` is the model's instruction: set it at construction or per `embed_text` call, so queries can carry a retrieval instruction while page images keep the default. Embeddings match upstream's reference embedder (text max abs difference 7.4e-7, image cosine at least 0.99998, float32 on CPU). Weights download from the `LibreYOLO/LibreQwen3VLEmbedding2b` mirror. Inference only; `chat()`, `train()`, `val()` and `export()` raise. Install `libreyolo[vlm]`. See `docs/librevlm_design.md`.

- **SAM 3.1 image segmentation: `LibreSAM("sam3.1")`. (#994)**
  `LibreSAM31` runs Meta's SAM 3.1 image path (detector plus interactive SAM head) on the existing SAM 3 pipeline: point, box and segment-everything prompts through `Sam3TrackerModel`, and `text=` concept prompts through `Sam3Model`, same API and `Results` as `LibreSAM3`. Meta ships SAM 3.1 only as an original-format checkpoint; `weights/convert_sam31_weights.py` converts its image path to the Transformers SAM 3 layout, using a key map that reproduces the official SAM 3 weights exactly. Weights download from the gated `LibreYOLO/LibreSAM31large` mirror under Meta's SAM License (not MIT). SAM 3.1 Object Multiplex video tracking is not supported. Install `libreyolo[sam]`.

- **Falcon Perception VLM family.**
  `LibreVLM("falcon-perception", names=[...])` (or `LibreFalconPerception`) runs TII's Falcon Perception 600m (default) and 300m, Apache-2.0 code and weights, from a vendored inference port with no remote code, at pinned revisions. Each vocabulary entry is one text query and every instance found gets its class id. Tasks: `detect` (boxes) on both sizes and `segment` (boxes plus masks) on 600m only; 300m has no mask head. Inference only: confidence is a constant 1.0, and `train()`, `val()`, `export()` and `chat()` raise. Runs on CPU when only MPS is available (complex RoPE tables). Install `libreyolo[vlm]`. Checked against the upstream engine on CPU in fp32: logits and hidden states bitwise equal on every forward pass, and generated tokens, box floats and mask bytes identical (`weights/parity_falcon_perception.py`). See `docs/librevlm_design.md`.

### Changed

- **Axelera Metis: multi-part exports run each image's host steps on the host thread pool.** For a batch, the host operations and host ONNX graphs between compiled parts now run one image per worker (`OMP_NUM_THREADS`, by default up to 4) instead of one image after another. Results are bitwise identical (14 checks on SSD-300, FCOS-r50, HRNet-w32, PIDNet-s, RTMDet-Ins-x, Real-ESRGAN-x4 and a two-part EfficientDet-d0, batch 1 and 8). End to end at batch 8 / 32: RTMDet-Ins-x +18% / +14%, HRNet-w32 +2% / +7%, a two-part EfficientDet-d0 build +50%; batch 1 is unchanged.

- **Axelera Metis: HRNet-w48 pose runs on the Metis as 14 compiled parts (supported, keypoint mAP50-95 -1.28 vs FP32; was not measured).** Same `fusion_parts` recipe as w32, at its 384x288 crop: 0.7727 vs 0.7855 FP32 on 1172 COCO val2017 person crops. 1.61 img/s at batch 1 and 4.98 batched vs 1.49 and 1.88 for the best FP32 CPU run (4 host threads).

- **Axelera Metis: RTMDet-x runs as four compiled parts instead of five, 2.6x faster at batch 1.** The backbone part now also runs the neck's first top-down block (recipe `neck_parts: stem_td0`). The runtime keeps up to four compiled models resident; with five, every part reloaded on each call. End to end at 4 host threads: 7.16 img/s at batch 1 (was 2.73) and 11.1 at batch 8 (was 6.4), vs 0.80 for the best FP32 CPU run. mAP50-95 on 1000 COCO val2017 images 0.4756 vs 0.5128 FP32 (-3.72, was -3.40; -3.48 on 300, was -2.92); still supported.

- **Axelera Metis: HRNet-w32 pose runs on the Metis as 14 compiled parts and is validated (keypoint mAP50-95 -0.92 vs FP32; was not supported).** Compiled as one graph its output drifts on the device through stage 4's fusion modules. New per-size recipe `fusion_parts`: the trunk to stage 3, one part per branch of each stage-4 module, and the heatmap layer; the host only upsamples (nearest) and concatenates between parts, and each fusion's sum runs in the next part as a fixed 1x1 conv. 0.7566 vs 0.7658 FP32 on 1172 COCO val2017 person crops. 16.4 img/s batched vs 6.87 for the best FP32 CPU run (4 host threads); slower than the CPU at batch 1 (3.69 vs 4.98 img/s). HRNet-w48 has not been measured this way yet.

- **Axelera Metis: `predict()` batches lists, directories and video files 8 images at a time by default.** On the Metis the host steps bound end-to-end speed, and a batched submission keeps several AIPU cores busy while the host pre- and post-processes in parallel (YOLO9-s 18 img/s image by image, 49 at batch 8). `batch=None` is now the default for every backend and resolves to the backend's `default_predict_batch`: 8 for Axelera, 1 everywhere else (unchanged). `batch=1` opts out; `batch=0` raises. Video files now pass `batch` through as well (live streams and single images still run frame by frame). Results are bitwise identical to image-by-image calls.

- **Axelera Metis: UNet-s calibrates with histogram activation ranges.** Per-size recipe `quantization_scheme: hybrid_per_tensor_per_channel` (whole graph, as before): fidelity mIoU against FP32 labels on 1000 COCO val2017 images is 0.856 (was 0.777 with min-max), with 95.3% of pixels agreeing (was 91.3%). It stays supported.
- **Axelera Metis: RTMDet-x detection runs on the Metis as five compiled parts (was blocked: does not compile).** Its PAFPN neck finds no L1 tiling compiled whole (nor as backbone + neck), but each CSP block compiles alone: per-size recipe `neck_parts` compiles the backbone with the neck's first reduce, then one part per PAFPN block carrying its level's output conv and head; between parts the host only upsamples (nearest) and concatenates channels, as the neck itself does. mAP50-95 on 1000 COCO val2017 images 0.4788 vs 0.5128 FP32 (-3.40, -2.92 on 300); supported. 2.79 img/s at batch 1 and 6.79 at batch 8 end to end on the test NUC, vs 0.80 for the best FP32 CPU run.
- **Axelera Metis: a default export calibrates on the images the size was measured with.** `export(format="axelera")` (and `libreyolo export`) without `fraction` now uses the size's measured share of the calibration set (recipe key `calibration_fraction`): 0.5 (64 of coco128's 128 images) for the 41 YOLO-NAS-s/l, YOLO9, YOLOX, YOLOv3/v4/v7, PP-YOLOE, PicoDet, RTMDet, RTMDet-Ins (t-x), DexiNed, UNet and PP-LiteSeg sizes measured that way, 0.25 for PIDNet-m, 1.0 for every other size (unchanged). Before, a default export calibrated on all 128 images, which is not the configuration those sizes' accuracy was measured with. Behaviour change: the default calibration now follows each size's measured recipe; pass `fraction=1.0` (CLI `--fraction 1.0`) for the old behaviour. An explicit `fraction` always wins; other formats keep 1.0.
- **Axelera Metis: PIDNet-s runs on the Metis as three compiled parts (was not available: the whole graph collapses in INT8).** The branches through layer 5 with the pyramid pooling's per-branch layers, the pooling sums and compression, then the boundary-attention fusion and the head; every sum is a fixed 1x1 conv and the host only upsamples (bilinear) and concatenates between parts. Fidelity mIoU 0.864 against FP32 labels on 300 COCO val2017 images at 1024x1024 (95.0% of pixels agree). Faster than the FP32 CPU at 4 host threads: 5.17 img/s at batch 1 and 7.36 at batch 8 vs 2.89 / 2.93. PIDNet-l (DAPPM + Bag): fidelity mIoU 0.820 on 100 images (95.1% of pixels agree), 1.92 / 4.07 img/s vs 0.48 / 0.49 on the CPU. PIDNet-m: fidelity mIoU 0.825 on 96 images (95.3% of pixels agree), 1.75 / 3.48 img/s vs 0.50 / 0.56 on the CPU; measured with `fraction=0.25` (32 calibration images), since the SDK calibrates m at about a minute per image.
- **Axelera Metis: face detector.** `LibreFaceEmbedder.export(format="axelera", component="detector")` compiles the family's face detector (`librefacerec-det`) at a 640 canvas, its 12 head convolutions on the Metis, sigmoids, box and landmark decode and NMS on the host; `LibreFaceEmbedder(..., face_detector="librefacerec-det_axelera_model")` runs it. The face pipeline now takes lists (and still directories and video files) and runs them 8 images per detector call on the Metis by default (`batch=1` opts out; results are identical). Against the FP32 detector at the same canvas on 300 COCO val2017 images: face recall 0.986, precision 0.975, matched-box IoU 0.940. Detector end to end at 4 host threads vs ONNX Runtime with the same decode: 0.81x at batch 1 (slower) and 1.61x at the default batch 8.
- **Axelera Metis: face recognition head.** `LibreFaceEmbedder.export(format="axelera")` compiles the recognition head (aligned 112x112 face in, embedding out; detection, alignment and L2 normalization stay on the host) and `LibreYOLO("librefacerec-l_axelera_model")` runs it. The 25088-input embedding layer runs as row convolutions (as VGG fc6); calibration uses faces the family detector finds in `data=` (128). Supported with a measured fidelity: on 890 aligned COCO val2017 faces the embedding cosine with the FP32 head is 0.993 (hybrid_per_tensor_per_channel, the default; min-max 0.974) and all same/different decisions at 0.4 match.
- **Faster preprocessing and pipelined list predict on Axelera Metis.** RTMDet normalizes the letterboxed image one channel plane at a time straight into its contiguous CHW input (`libreyolo.preprocess.normalize_hwc_to_chw`, same float32 arithmetic and the same memory layout, bitwise identical in every backend): preprocessing about 3.7x faster. On Axelera artifacts, a predict over a list of images preprocesses the next image or chunk while the device runs the current one (single-part exports; multi-part exports such as SSD stay sequential). Outputs are bitwise identical. End to end on a list of 48 images (Metis M.2 Max host, 4 threads, busy machine): batch 1 RTMDet-s 1.4x, PP-YOLOE-s 1.3x, YOLO-NAS-s 1.2x, YOLO9-s 1.1x, ResNet-50 1.5-2.6x; batch 8 1.1-1.3x on the detectors (ledger yolo9/ppyoloe/rtmdet detect s 2026-11-20/10-11, yolonas/detect/s/2026-11-20/3-4, resnet/classify/50/2026-11-20/11-12; measured with the normalization also on PP-YOLOE, YOLO9 and YOLO-NAS, since reverted there because it changed the memory layout of native PyTorch batches).
- **Axelera Metis: faster batched predict.** With `predict(images, batch=N)` the per-image host steps (preprocessing, raw-head decode and `Results` building) run in parallel on host threads (`OMP_NUM_THREADS`, by default up to 4) instead of one after another; outputs are bitwise identical. End to end at batch 8 on a Metis M.2 Max host (Core Ultra 5 125H, 4 host threads, busy machine, base vs this change alternated): ResNet-50 3.7x (49 to 179 img/s), RTMDet-s 1.6x, PP-YOLOE-s 1.5x, PP-LiteSeg-t50 1.5x, YOLO9-s 1.0-1.2x (ledger resnet/classify/50/2026-11-20/6, rtmdet/detect/s/2026-11-20/7, ppyoloe/detect/s/2026-11-20/7, ppliteseg/semantic/t50/2026-11-20/4, yolo9/detect/s/2026-11-20/7). Batch 1 is unchanged. Other backends are unchanged.
- **Axelera Metis: MobileNetV4-s is validated (top-1 -0.7 vs FP32, was -1.7).** New per-size recipe `network_learned_rounding`: layer by layer, the export learns whether each weight rounds up or down on the per-channel INT8 grid the compiler uses, so that each layer's output matches the FP32 network's output for that layer on 64 calibration images (about 4 minutes at export). MobileNetV4-s on 1000 ImageNetV2 images: 0.617 vs 0.624 FP32 (was 0.607); on a held-out 1000: 0.603 vs 0.612. MobileNetV4-l gained nothing from it and stays supported (-1.7).
- **Axelera Metis: support means the whole network runs on the Metis.** Only light host pre- and post-processing (decode, NMS) and the light numpy steps between compiled parts (SSD, FCOS, Real-ESRGAN, HRNet, RTMDet-x, PIDNet) run on the host. Families that would need part of the network itself on the host (RT-DETR, RT-DETRv2, RiO-DETRv2, D-FINE, DEIM, DEIMv2, RT-DETRv4, DETR, Deformable DETR, DINO-DETR, Faster R-CNN, Mask R-CNN, PP-DocLayoutV3, DEKR, ZipDepth, CenterNet, TinyFormer; RetinaNet-r50v2, EfficientDet-d3/d4) are blocked with that reason. DeepLabV3-R50/R101 run their whole graph, supported with measured drops (-5.09 and -20.93 mIoU).
- **Axelera Metis: the RTMDet-Ins-x block records where the compile overflows.** A plain retry fails the same way; the CSPNeXt-x backbone alone compiles, so the overflow is in the neck and heads.
- **Axelera Metis: PP-YOLOE-x calibrates with histogram activation ranges.** Per-size recipe `quantization_scheme: hybrid_per_tensor_per_channel` for x only (the other sizes keep min-max): mAP50-95 on 1000 COCO val2017 images is 1.08 below FP32 (was 1.71), and 1.23 below on 300 (was 2.41). It stays supported.
- **Axelera Metis: RTMDet-Ins-s learns the INT8 rounding of its CSPNeXt pointwise convolutions, as RTMDet-s.** Same per-size recipe (`pointwise_learned_rounding`) on the segmentation export: on 1000 COCO val2017 images mask mAP50-95 is 3.27 below FP32 (was 5.80) and box 5.02 (was 7.26). It stays supported.
- **Axelera Metis: RTMDet-s learns the INT8 rounding of its CSPNeXt pointwise convolutions.** Almost all of RTMDet-s's INT8 loss is the weight rounding of one stage-2 pointwise convolution, so its export now chooses each pointwise weight's rounding direction on the per-channel INT8 grid to match the FP32 output after batch norm and SiLU on calibration activations, and folds the mean shift into the bias (per-size recipe `pointwise_learned_rounding`, about 7 minutes at export). mAP50-95 on 1000 COCO val2017 images is 4.40 below FP32 (was 6.75), and 5.15 below on a held-out 1000 (7.29 without). It stays supported. It also removes RTMDet-s's sensitivity to the calibration count (all 128 coco128 images instead of 64 cost 7.6 points before, 0.6 now, on the CPU-quantized model). The docs now state that the COCO rows calibrate on the first 64 coco128 images (`fraction=0.5`).

- **Axelera Metis: FOMO is "not available yet".** Its published checkpoints are architecture-only random weights, so there is no trained model to measure.

- **Axelera Metis: Real-ESRGAN-x4t is validated with an equalized trunk.** Before calibration the export equalizes the compact network's 33 conv+PReLU pairs (cross-layer equalization, exact in FP32) through the new per-size recipe key `weight_equalization`. PSNR is 0.19 dB below FP32 on 296 COCO crops (was 0.49 dB) and 0.20 dB on a held-out half of them.

- **Axelera Metis: QuickSRNet-m2 is validated with learned INT8 rounding.** After the Hardtanh equalization the export now learns each weight's rounding direction on the per-channel INT8 grid (AdaRound-style, one convolution at a time, 300 steps with a fixed seed, on up to 128 calibration images) and corrects the biases, through the new per-size recipe key `learned_rounding`. PSNR is 0.20 dB below FP32 on 296 COCO crops (was 0.46 dB with nearest rounding) and 0.17 dB on a held-out half of them; the export takes about 12 minutes instead of 3.


- **Axelera Metis: the EfficientNetV2-b1/b2 block names its measured cause.** The compiled model's extra output buffer is the channel-padded input; the classifier as a 1x1 convolution and four public compiler options leave it in place.

- **Axelera Metis: UNet-s is supported.** The whole graph compiles at the 512x1024 training crop (about 12.7 h) and runs on a Metis; device labels match FP32 labels at fidelity mIoU 0.777 (91.3% of pixels) on 1000 COCO val2017 images. UNet also gains an ONNX semantic export at its rectangles.

- **Axelera Metis: PP-LiteSeg is "not available yet", with its measured loss.** All four sizes now compile and run on a Metis after exact graph rewrites (new: wide pyramid-pool windows split into 2x2 steps, `avgpool_staged`, for t75/b75), but device labels agree with FP32 on only 48-56% of pixels; device prefix cuts show the STDC backbone drifting stage by stage, most in its stride-32 stage. The export raises with that reason.

- **Axelera Metis: NAFNet is "not available yet", not blocked; ConvNeXt's block names its measured limit.** NAFNet has no published LibreYOLO weights, so nothing can be measured on a Metis; its whole-graph skip and LayerNorms are known work, not a measured failure. ConvNeXt stays blocked: the per-pixel LayerNorm's reciprocal square root feeds the GELU with no exact AIPU form, and a host split would need about 23 parts for ConvNeXt-t.

- **Ultralytics names now fail with the LibreYOLO line to type instead.**
  `from libreyolo import YOLO` (also `RTDETR`, `NAS`, `YOLOWorld`, `YOLOE`, `SAM`) raises an `ImportError` naming `LibreYOLO("LibreYOLO9s.pt")` or the matching LibreYOLO class; attribute access raises an `AttributeError`, so `hasattr()` is unchanged. `LibreYOLO("yolov8n.pt")` and the other Ultralytics weight names (v3u to v26, n/s/m/l/x, `-seg`/`-pose`/`-obb`/`-cls`, `-world`, `yoloe-*`, model `.yaml`) name the closest LibreYOLO weights, and the CLI suggests the `model=` value. A checkpoint trained with Ultralytics is refused with a message to fine-tune a LibreYOLO model instead; it never reaches the autoconverter. `predict()` options `project`, `name`, `tracker`, `persist`, `save_txt` and `save_conf` name their LibreYOLO equivalents. None of these names became aliases.

- **Optical flow task (`flow`) with eight families.**
  A new dense task: `Results.flow` is a `FlowField` with `(H, W, 2)` pixel displacements from frame t to frame t+1 on the original canvas, optional per-pixel confidence and the next frame. Any multi-image source (list, directory, video, stream, screen) is a sequence: N frames give N-1 results, `stream=True` yields per pair, a single image raises. Three views: the Middlebury colour wheel (default), arrows over the frame (`plot(arrows=True)`) and a warp check (`plot(warp=True)`); raw fields save as `.flo` or `.npy` (`save_flow=True`, `FlowField.save`). `FlowDataset` reads Middlebury `.flo`, KITTI 16-bit PNG and `.npy`; `FlowValidator` reports `metrics/epe`, `px1`, `px3` and `fl_all` with `px1` as fitness. CLI: `--source a.jpg,b.jpg`, `--arrows`, `--warp`, `--save-flow`, a flow block in `--json` and `libreyolo val`. ADR 0032. Inference only; training and export are rejected until their contracts land.
  Families, all with recorded parity against upstream on a 23-pair clip and weights mirrored on the LibreYOLO Hugging Face org: `LibreSEARAFT` (s/m/l, BSD-3, with a confidence map from its uncertainty head), `LibreRAFT` (s/l plus Sintel and KITTI variants, BSD-3), `LibreNeuFlowv2` (s plus Sintel and Things variants, Apache-2.0, the edge model), `LibreWAFT` (t/s/m/l by backbone, BSD-3; the DINOv3 `t` weights carry the DINOv3 licence), `LibreFlowSeek` (t/s/m/l, Apache-2.0; m and l embed the CC BY-NC Depth Anything V2 Base encoder and ship with a non-commercial banner), `LibreDPFlow` (m plus Sintel, KITTI and Spring variants, Apache-2.0 code from ptlflow; its weights are CC BY-NC-SA and ship with a non-commercial banner), `LibreUniMatch` (s/l plus Sintel and KITTI variants, MIT) and `LibreMEMFOF` (m plus five variants, BSD-3, the three-frame family that uses the `FLOW_CONTEXT` window). UFM was evaluated and left out: its DPT head imports non-commercial code.

- **TRELLIS.2, image to 3D mesh on any device: `LibreGen("trellis2")`.**
  Microsoft's TRELLIS.2-4B (MIT) geometry path: one image in, the object's shape out as a mesh in `Results.meshes`, `libreyolo generate source=chair.png model=trellis2`. Upstream needs CUDA-only extensions (FlexGEMM, flash-attn, o-voxel); LibreYOLO runs it in plain PyTorch on NVIDIA GPUs, Apple silicon and CPU. Knobs `steps`, `guidance`, `resolution` (512, 1024, 1536), `margin`, `max_tokens`. No texture stage (upstream bakes it with the non-commercial nvdiffrast). The seed and knobs are recorded in `Meshes.seed` and `Meshes.generation_params`. Weights from LibreYOLO's mirrors of `microsoft/TRELLIS.2-4B` and DINOv3 ViT-L/16 (Meta DINOv3 License).
- **TRELLIS, image to 3D Gaussians on any device: `LibreGen("trellis")`.**
  Microsoft's TRELLIS-image-large (MIT) behind the same call as Idol and TripoSplat: one image in, the object out as Gaussian splats, `libreyolo generate source=chair.jpg model=trellis`. Upstream needs CUDA-only extensions (spconv, xformers or flash-attn); LibreYOLO runs it in plain PyTorch, on NVIDIA GPUs, Apple silicon and CPU. Knobs `steps`, `guidance`, `shift`, `margin`. Weights download from LibreYOLO's mirror of `microsoft/TRELLIS-image-large`; DINOv2 from `facebook/dinov2-with-registers-large`.

- **DeepSeek-OCR. (#994)**
  `LibreVLM("deepseek-ocr")` (or `LibreDeepSeekOCR`) runs DeepSeek-OCR, a 3B mixture-of-experts document OCR model with MIT code and weights, on the `ocr` task. Default predict returns one `Results.ocr` region per text line from the grounding prompt; `prompt="markdown"` returns layout blocks and the whole page as markdown, `prompt="free"` the page text only, and `resolution=` picks the release's `tiny`, `small`, `base`, `large` or `gundam` (default) input mode. The architecture is a vendored PyTorch port that reproduces the release token for token in bf16 on CUDA and also runs in float32 on CPU and MPS; weights download from the byte-identical `LibreYOLO/LibreDeepSeekOCR1` mirror. `LibreVLM("deepseek-ocr-2")` runs DeepSeek-OCR-2 (Apache-2.0, Qwen2-based vision encoder) through the same API from the `LibreYOLO/LibreDeepSeekOCR2` mirror, with `gundam` and `base` resolutions. `val()` runs the OCR validator; `train()` and `export()` raise. Install `libreyolo[vlm]`. See `docs/librevlm_design.md`.

- **`Results.ocr.markdown` and `Results.ocr.labels`.**
  OCR results can carry the whole page as text (`markdown`, `""` when the model emits only regions) and a per-region layout category (`labels`, `None` for line-level OCR). The JSON output of `libreyolo predict` includes both when set.

- **PaddleOCR-VL document parsing on the `ocr` task. (#994)**
  `LibreVLM("paddleocr-vl")` (or `LibrePaddleOCRVL`) runs PaddlePaddle's two-stage document parser, Apache-2.0 code and weights: PP-DocLayoutV2 finds layout regions and their reading order, and PaddleOCR-VL-0.9B reads each region as text, a table (returned as HTML) or a formula (LaTeX), with charts opt-in through `use_chart_recognition=True`. `Results.ocr` holds one region per block in reading order, and two new optional fields: `labels` (the layout class of each region) and `markdown` (the whole page). `use_layout_detection=False` with `prompt_label=` reads a pre-cropped element. `val()` runs the OCR validator. Both networks load through native transformers classes (transformers 5.3 or newer) from the pinned mirror `LibreYOLO/LibrePaddleOCRVL0.9b`; the surrounding pipeline is ported from PaddleX. Inference only; `train()` and `export()` raise. Install `libreyolo[vlm]`. See `docs/librevlm_design.md`.

- **GLM-OCR document parsing on the `ocr` task. (#994)**
  `LibreVLM("glm-ocr")` (or `LibreGLMOCR`) runs Z.ai's GLM-OCR pipeline: PP-DocLayoutV3 finds layout regions and their reading order, and the 0.9B GLM-OCR recognizer (MIT weights) reads each region as text, a table (HTML) or a formula (LaTeX). `Results.ocr` holds one block per region in reading order with `labels` and the page `markdown`, formatted as the official SDK does (titles, `\tag{}` formula numbers, hyphenation and bullet fixes). `use_layout_detection=False` with `prompt_label=` reads a pre-cropped element and `chat()` covers the JSON information-extraction prompts. Both networks load through native transformers classes (transformers 5.3 or newer) from the pinned mirror `LibreYOLO/LibreGLMOCR0.9b`; the pipeline is ported from the Apache-2.0 GLM-OCR SDK. Inference only; `train()` and `export()` raise. Install `libreyolo[vlm]`. See `docs/librevlm_design.md`.

- **Falcon OCR on the `ocr` task. (#994)**
  `LibreVLM("falcon-ocr")` (or `LibreFalconOCR`) runs TII's Falcon OCR 1.5, a 0.27B early-fusion document OCR model with Apache-2.0 code and weights. Default predict reads the whole page in one pass into `Results.ocr.markdown` (one page-sized region, label `plain`); `layout=True` runs LibreYOLO's PP-DocLayoutV3 first and reads each region with its category prompt, filling `Results.ocr.labels`; `prompt=` picks a category (`table`, `formula`, ...) or a custom instruction. The architecture is a PyTorch port of the release (no remote code, Triton or FlexAttention) that reproduces it token for token in float32 on CPU; weights download from the byte-identical `LibreYOLO/LibreFalconOCR270m` mirror. `val()` runs the OCR validator; `train()` and `export()` raise. Install `libreyolo[vlm]`. See `docs/librevlm_design.md`.
- **TripoSplat, a second image-to-3D family: `LibreGen("triposplat")`.**
  TripoAI's MIT model that Speridlabs Idol builds on, behind the same call: one image in, up to 262,144 Gaussian splats out, `.ply` and `.splat` files, `libreyolo generate source=chair.jpg model=triposplat`. Knobs `steps`, `guidance`, `shift`, `gaussians`, `margin`. Weights download from LibreYOLO's mirror of the `VAST-AI/TripoSplat` snapshot; the DINOv3 and FLUX.2 VAE encoders are the ones Idol uses. Runs on CUDA, Apple MPS and CPU.

- **MoGe-3 monocular geometry: `LibreMoGe3`, sizes `l` (ViT-L) and `g` (ViT-g), tasks `depth` and `normal`. (#994)**
  `LibreYOLO("LibreMoGe3l-depth.pt").predict(img)` returns metric depth in metres on `Results.depth_map` (`encoding="depth"`, `metric=True`), with the camera-space point map, OpenCV pixel intrinsics, and validity mask attached as `depth_map.point_map`, `depth_map.intrinsics`, and `depth_map.valid_mask`; pixels outside the mask are `inf`. `LibreMoGe3l-normal.pt` returns unit normals. The sparse volumetric refiner is plain PyTorch and runs on CPU, CUDA, and MPS. `imgsz` (default 840) sets the token budget; inputs keep their resolution. The single-forward graph matches upstream bit for bit; refined depth matches to floating-point rounding (p99 relative difference 4.7e-6 for `l`, 3.7e-5 for `g`). Normal export to ONNX and TorchScript is validated; depth export is blocked. Inference only; MIT code and weights, mirrored on the LibreYOLO Hugging Face org.

- **PP-DocLayoutV3 document layout detection with reading order. (#994)**
  `LibreYOLO("LibrePPDocLayoutV3l.pt")` finds 25 kinds of page regions (text, titles, tables, figures, formulas, headers, footers, seals, ...) and returns them sorted in reading order, with the one-based rank in the new `Results.reading_order` field. Ported from PaddleOCR's PP-DocLayoutV3 (Apache-2.0 code and weights), outputs match the reference bit for bit, and ONNX and TorchScript export keep the reading order. The official `model.safetensors` also loads directly. Inference-only.

### Changed

- **`results[0]` on a single-image `Results` is the whole result.**
  `predict()` of one image returns one `Results`, and code written for a per-image list does `results = model(img); r = results[0]; r.boxes.xyxy`. That used to return only the first detection. Now an integer `0` or `-1` returns the `Results` itself with all its detections, and `for r in results` yields it once (it used to step through detections, and never stopped for classification and dense results). Slices, boolean masks and index arrays still select detections (`results[:1]`, `results[results.boxes.conf > 0.5]`). Other integers (`results[2]`) still select one detection with a `DeprecationWarning` naming `results[2:3]` or `results.boxes[2]`. The first `results[0]` or iteration of a result with more than one detection emits a one-time `DeprecationWarning` describing the change. `len(results)` still counts detections.

- **`Results.save()` saves the annotated image for every task, and `Results.show()` displays it.**
  `save()` used to raise outside generation and matting; it now does `plot(save=True)`, takes `filename=` as well as a path, defaults to `results_<image name>`, and returns the path. Generated images, 3D objects and mattes save as before.

- **`val()` results name their metrics: `metrics.box.map`, `.map50`, `.map75`, `.mp`, `.mr` and `.maps`.**
  `map`, `map50` and `map75` read the existing `metrics/...(B)` keys (or the unsuffixed detection keys); `maps` is AP50-95 per class index at the run's `max_det`, the overall mAP where a class has no ground truth. `mp` and `mr` are the class means of `box.p` and `box.r`, precision and recall at the best mean-F1 confidence (`metrics/precision` holds a COCO AP summary, so they do not read it). Segmentation adds `metrics.seg` (`map`, `map50`, `map75`, `maps`) with the mask values and the keys `metrics/mAP75(B)` and `metrics/mAP75(M)`. Detect and segment.

- **More Ultralytics spellings fail with the LibreYOLO line to use.**
  Class-name hints are case-insensitive (`from libreyolo import Yolo`, `yolo`, `Rtdetr`), `hasattr()` unchanged. Weight-name hints cover later versions (`yolo27n.pt`, `yolov27s-seg.pt`, `yolo30x.pt`) with the latest known mapping. `model.add_callback()` names `train(callbacks=...)`; it is an `AttributeError`, so `hasattr(model, "add_callback")` is False. `export(format=...)` with `saved_model`, `pb`, `tfjs` or `edgetpu` names the closest supported format.

- **Pre-1.0 all-caps class names import again, with a `DeprecationWarning`.**
  `LIBREYOLO`, `LIBREYOLOX`, `LIBREYOLO9`, `LIBREYOLORFDETR` and `LIBREYOLONCNN` resolve to `LibreYOLO`, `LibreYOLOX`, `LibreYOLO9`, `LibreRFDETR` and `NcnnBackend`, for dataset cards and tutorials written before 1.0. `import libreyolo` still does not import torch.

- **`DepthMap` can carry camera geometry.** New optional keyword-only fields `metric`, `point_map`, `intrinsics`, and `valid_mask` (ADR 0006 amendment). Existing depth families are unchanged.
- **MoGe-2 no longer claims MoGe-3 checkpoints**, which share its encoder, neck, and head names.

- **Videos saved from a live source with `vid_stride > 1` are written at `fps / vid_stride`. (#1084)**
  Webcams and network streams reported their capture rate for every kept frame, so a saved video with `vid_stride=5` played five times too fast. The rate now drops with the stride, as for a single video file; optical flow on a live source does the same. `StreamSource.fps` still reports the capture rate.

### Fixed

- **Training and validation with COCO JSON annotations no longer list every file in the image folder first.**
  `load_data_config` scanned the image directory of each split even when the split had a COCO JSON under `annotations:`, then the COCO loader ignored that list and took the images from the JSON. On a large image root shared by several splits this added minutes to every run (#1078). A split with a COCO JSON is no longer scanned (a missing image directory still logs a warning), so `{split}_img_files` and `{split}_label_files` are not set for it. LibreLabel still lists the images of such a split, and INT8 calibration still takes the train images when train is a COCO split.

- **D-FINE, DEIM, EC and LoopDVR models no longer stay in training mode after loading a checkpoint with another class count.**
  `LibreYOLO()` builds these families with 80 classes and lets the loader rebuild the head for the checkpoint's own count; the rebuilt module came back in training mode, so `predict()` ran the training-only decoder paths and dropout (on the D-FINE-seg keypoint model it returned fewer detections than upstream). Loading now leaves the model in eval mode, as the shared loader does.

- **`libreyolo train` uses the task's own training defaults.**
  The CLI filled every run with the family's detection defaults, so LoopDVR pose trained without its augmentation (HSV 0 instead of 0.5, rotation 0 instead of 5 degrees, translation 0 instead of 0.1) and LoopDVR segment and pose runs were named `loopdvr_exp`. Families whose tasks train with different defaults declare them through `train_config_for_task`, which the CLI now reads, so CLI runs get the same defaults as `model.train()`.

- **A broken transformers install no longer breaks the CLI and auto-conversion for other families.**
  With transformers 5.4.0 and kernels 0.19 installed together, importing RF-DETR raises `ValueError`, which escaped the RF-DETR availability check and stopped `libreyolo train` and the auto-conversion of raw checkpoints for every family. RF-DETR and DINOv2 now count as unavailable, with one warning that names the import error; loading their weights still raises it.

- **`libreyolo train` warns about augmentation options the trained task ignores.**
  On multi-task families the warning covered only options every task ignores, so EC and LoopDVR detect and segment runs took `hsv_prob`, `degrees` and `translate` silently (only their pose pipeline reads them), as did DINOv2 semantic and detect runs with the classification options. The augmentation spec now records which tasks read an option, and the CLI warns for the task being trained.

- **`libreyolo train` names the metric that picked the best epoch.**
  Classify, semantic, depth and restore runs printed their selection metric (top-1 accuracy, mIoU, delta1, PSNR) as `mAP50` and `mAP50-95`. The summary now prints it under its own name, and the JSON output adds `best_metric_name`.

- **Multi-GPU classify and semantic fine-tuning keep SyncBatchNorm.**
  With `sync_bn=True`, a dataset with another class count rebuilt the head after BatchNorm had been converted, so the run silently fell back to per-GPU statistics. The rebuilt network is now converted again.

- **D-FINE instance segmentation predicts as D-FINE-seg does.**
  Frames are now resized with OpenCV linear interpolation, as the `-seg` models were trained and as LibreYOLO's D-FINE validation already resized, instead of PIL's antialiased bilinear: on downscaled frames PIL lost detections (10 instead of 13 on a 1536x1194 photo with `LibreDFINEn-seg`) and moved scores by up to 0.086. The decoder anchors are rebuilt instead of loaded from the checkpoints, whose copies drifted under EMA (up to 4e-4) and are ignored by D-FINE-seg's own inference. Predictions now match upstream: the same detections and scores, and 99.996% of mask pixels (`weights/parity_dfine_seg.py`). Detection keeps the original D-FINE resize and its stored anchors.

- **`predict(tiling=True)` on a pose model raises an error instead of dropping the keypoints.**
  Merging the tiles keeps only boxes, scores and classes, so the result had boxes but `keypoints` was `None`, without a warning. It now raises `ValueError`, as for segmentation and OBB models.

- **Dense targets only replace a directory named exactly `images`. (#1082)**
  Semantic masks, depth, edge and normal maps and their validity masks rewrote every path component that started with `images`, so a dataset under `images_projects/` or an image named `images_0001.png` raised a missing-target error, and an edge or normal validity mask was silently dropped, scoring invalid pixels. Only the last directory named exactly `images` is now replaced, as for optical flow; `images_v2/` no longer maps to `masks_v2/` (or `depths_v2/`, ...), so such layouts need a real `images/` directory, an outer `images` directory above a nested one is kept, and a relative image path that starts with `images/` is now mapped too. A required target that resolves to the image file itself (for example a `.png` image outside any `images/` directory) raises `FileNotFoundError` instead of being read as its own target; an optional validity mask that does is ignored.

- **Video files in a source list or `.streams` file keep every frame. (#1084)**
  Each list item is read on its own thread, and a video file's reader overwrote every frame inference had not taken yet: with a model slower than decoding, `model(["clip.mp4"], stream=True)` returned a few frames of a 300-frame clip, without a warning. A local video file, or an HTTP(S) video URL other than HLS and YouTube that reports a frame count, now waits for inference, so every frame selected by `vid_stride` is kept with at most one queued, with or without `stream_buffer`, and a saved video plays at the original speed. Webcams, RTSP/RTMP/TCP/UDP, HLS, YouTube and HTTP(S) videos without a frame count keep the newest-frame policy. Local files in a list are opened by absolute path, so a file named `0` never reaches a camera.

- **A dataset YAML whose `nc` disagrees with `names` is rejected. (#1083)**
  `nc: 2` with three names trained a two-class model and dropped every class-2 box with one "out of range" warning per row; `nc: 3` with two names trained a third, unnamed `class_2`; validation mixed the two counts. Loading the YAML now raises `ValueError` naming the file and both counts, in either direction, before any download and before `single_cls` or `classes` apply, so `single_cls=True` no longer hides a mismatch and resuming a run started on such a YAML fails. A `names` list shorter than `nc` is now rejected instead of padded with `class_N` names, as OBB validation did. The check reads `nc` written as `2`, `2.0` or `'2'` as 2; a YAML without `nc` or without `names` is not checked. Family `train()` wrappers now let this `ValueError` (and other `ValueError`s raised while loading the YAML) through instead of reporting them as `FileNotFoundError`. LibreLabel no longer opens such a YAML. LibreDoctor still loads it and reports `config.nc_names_mismatch`, and a LibreLabel export of a YAML that declares `nc` without `names` no longer writes `names: []`.

- **LibreDoctor reads `nc` as training does. (#1099)**
  `nc: '3'` next to two names, `nc: true` and `nc: two` passed `libreyolo doctor` with exit 0 while `libreyolo train` rejected the YAML, and with `nc` written as a string the class-range checks were skipped, so an out-of-range class id went unreported. Doctor now reads `nc` with the loader's own rule (`libreyolo.data.utils.parse_nc`): a digit string is compared with `names` like a number, and a value that is not a whole number of classes is a new `config.invalid_nc` error (instead of `config.nc_names_mismatch`), with `labels.class_out_of_range` and `balance.class_zero_instances` falling back to the number of names. A negative `nc` is now invalid for both, so loading such a YAML raises the "not a whole number of classes" error instead of the count mismatch.

- **A dataset YAML whose `names` keys are not the class ids `0..N-1` is rejected. (#1098)**
  `names: {0: a, 2: c}` trained a two-class model that skipped every class-2 box, saved `{0: 'a', 1: 'class_1'}` in the checkpoint (losing `c`), skipped every per-epoch validation and made `val()` raise `KeyError: 1`; 1-based keys (`{1: a, 2: b, 3: c}`) and digit-string keys (`'0': a`) also made `val()` raise `KeyError`. Loading the YAML now raises `ValueError` naming the file, saying class ids are zero-indexed and contiguous and listing the missing and unexpected ids, before the `nc` check, before any download and before `single_cls` or `classes` apply, so `nc: 3` with `{0: a, 2: c}` reports the keys and `single_cls=True` no longer trains on such a YAML. Bool keys (`true: a`) and two keys for one id (`0` and `'0'`) are rejected too. Digit-string keys are accepted and returned as int keys, in id order; `names: {}` stays a valid empty project. LibreLabel no longer opens such a YAML. LibreDoctor still loads it and reports the new `config.names_not_contiguous` error, read from the raw keys, instead of `config.nc_names_mismatch` (or `config.missing_names` when no key is an int).

- **Validation counts the dataset's classes when the YAML has `names` but no `nc`. (#1100)**
  `val()` used the model's class count instead: an 80-class COCO model on a three-name YAML was scored as 80 classes (an 81x81 confusion matrix, 80 `results.box.maps` entries) with no class-count warning, and a two-class model on that YAML dropped every class-2 label as "out of range". Detection (and segmentation, Mask R-CNN, Faster R-CNN, FCOS, RetinaNet) and point validation now take an explicit `nc` first (`0` included; `nc: null`, which raised `TypeError`, counts as absent; `nc: '2'`, which raised `TypeError` in point validation, is read as 2), then the number of `names`, and the model's count only when the YAML has neither, so the confusion matrix and `box.maps` take the dataset's shape (4x4 and 3 entries in the example). An `nc` that is not a whole number of classes (`true`, `2.5`, `-1`) in a YAML without `names`, which detection validation read as 1, 2 or -1, now raises the loader's `ValueError` in detection and point validation. A different model class count stays a warning, now also in point validation. FOMO validation on a dataset with more classes than the model (`nc: 3` on a two-class model raised `IndexError`) leaves those classes out of the validation loss and counts their points as missed in the grid metrics.

## [1.7.4] - 2026-11-07

### Fixed

- **Extras no longer install an old LibreYOLO on Python 3.13 and 3.14.**
  On Python 3.14, `pip install "libreyolo[all]"` installed LibreYOLO 1.2.0, `[tflite]` 1.2.0, `[litert]` 1.3.1 and `[executorch]` 1.7.0; `[paddle]` installed 1.4.0 on Python 3.13 and 3.14. A pinned dependency had no wheels for that Python, so pip went back through older releases until one resolved. Environment markers now skip those dependencies there, and the current release installs without that backend: the onnx2tf TFLite converter on 3.14 (it pins ai-edge-litert 2.1.2 and numpy 2.2.6; TFLite inference still installs), ExecuTorch 1.2 on 3.14, paddlepaddle 2.6.2 and X2Paddle on 3.13+, `tensorrt-cu12` 10.16 on 3.14, and coremltools on 3.14. Using a skipped backend says which Python it needs. The dependency-resolution CI check now covers Python 3.14.

- **Missing-extra messages quote the install command.**
  Messages such as `pip install libreyolo[rfdetr]` failed in zsh, the macOS default shell, which reads the brackets as a glob. All of them now read `pip install "libreyolo[rfdetr]"`, including the hints in `libreyolo models`.

- **ONNX export without the `onnx` extra points at `pip install "libreyolo[onnx]"`.**
  It suggested `uv sync --extra onnx`, which only works in a repo clone, or `pip install onnx`, which leaves out onnxruntime and onnxsim.

### Changed

- **README: CPU-only install on Linux, a Hub example, and links that work on PyPI.**
  The README, also the PyPI page, shows how to install the CPU build of PyTorch on Linux to skip the CUDA wheels, shows `LibreYOLO("LibreYOLO/LibreYOLO9t")`, and uses absolute links and image paths. Same in the Chinese README.

## [1.7.3] - 2026-11-07

### Fixed

- **`LibreYOLO("owner/repo")` works on a plain `pip install libreyolo`.**
  `huggingface_hub` is now a core dependency, so loading a model by its Hugging Face repo id no longer needs the `hf` extra. The extra still exists for pushing to the Hub and gated downloads.

- **Loading `LibreYOLO/LibreYOLO9t`, `LibreYOLO/LibreYOLOXs` and the other YOLO9 and YOLOX repos by repo id.**
  These repos also hold a legacy lowercase checkpoint, so the loader stopped with "multiple checkpoints". When a repo holds several checkpoints, the one named after the repo is now chosen.

- **A `libreyolo/` folder in the working directory no longer hides Hub repo ids on macOS and Windows.**
  The check for a local `LibreYOLO/` folder ignored case on those filesystems, so running from a folder containing a LibreYOLO clone made `LibreYOLO("LibreYOLO/<repo>")` look for a local file.

### Changed

- **TFLite INT8 export quantizes once instead of twice.**
  `onnx2tf -oiqt` builds the integer model twice — float32 I/O, then int8 I/O — and only the second is shipped, although the I/O dtype does not change the calibrated scales. `export(format="tflite", int8=True, ...)` now builds the SavedModel with onnx2tf and runs a single in-process `TFLiteConverter` pass; `int8_backend="onnx2tf"` keeps the previous route, and `int8_output_dtype="float32"` writes float outputs for host-dequantizing runtimes (in-process backend only).

## [1.7.2] - 2026-11-03

### Changed

- **`libreyolo[all]` no longer includes `paddle`. (#989)**
  X2Paddle needs ONNX 1.17 or earlier while the TFLite exporter in `all` needs ONNX 1.20, so the two cannot share an environment. Install `libreyolo[paddle]` on its own; Paddle export needs Python 3.10 or 3.11.

### Fixed

- **Validating a YOLOv1 model uses the stretch resize it predicts with.**
  `val()` on the PyTorch YOLOv1 model used the Darknet letterbox of YOLOv2/v3/v4, while its fully-connected head and postprocessing expect a plain square stretch, so every box was misplaced; an ONNX or other exported YOLOv1 model instead used the standard preprocessor, a stretch on BGR pixels. On the 100-image COCO val2017 set relabelled to the 20 VOC classes, `LibreYOLO1b.pt` scored mAP50-95 0.0293 in PyTorch and 0.1745 as ONNX. Both now validate with the RGB stretch that `predict()` uses: 0.1679 in PyTorch and 0.1673 as ONNX. `predict()` was not affected.

- **Validating an exported Mask R-CNN model no longer reports mAP 0.**
  `val()` on an ONNX Mask R-CNN export used the standard preprocessor, which resizes every image to a fixed square, while the graph does its own aspect resize and returns boxes and full-image masks in the coordinates of the image it was fed, so every box and mask was misplaced: on 10 COCO val2017 images the `r50` segment export scored mask mAP50-95 0.0 (box 0.0052) instead of 0.5029 (box 0.5097) for the PyTorch model. Exported backends now validate Mask R-CNN with its own source-resolution preprocessing and validator, one image at a time, and the ONNX export scores 0.5029 (box 0.5097), identical to the PyTorch model. `predict()` was not affected.

- **Validating an exported FCOS model uses FCOS's own preprocessing.**
  `val()` on an ONNX or TorchScript FCOS export used the standard preprocessor, which stretches every image to a BGR 0-1 square, while the model expects torchvision's aspect resize (shorter side 800, longer side up to 1333) with ImageNet normalization and the parser undoes that geometry, so on 100 COCO val2017 images the `r50` ONNX export scored mAP50-95 0.0306 instead of 0.4376 for the PyTorch model. Exported backends now validate FCOS with its own preprocessing and validator, one image at a time because the input size varies per image, and the ONNX export scores 0.4376, identical to the PyTorch model. `predict()` was not affected.

- **Validating an exported Faster R-CNN model no longer reports mAP 0.**
  `val()` on an ONNX Faster R-CNN export used the standard preprocessor, which resizes every image to a fixed square, while the graph does its own aspect resize and returns boxes in the coordinates of the image it was fed, so every box was misplaced: on 100 COCO val2017 images the `n` ONNX export scored mAP50-95 0.0 instead of 0.2347 for the PyTorch model. Exported backends now validate Faster R-CNN with its own source-resolution preprocessing and validator, one image at a time because the input size varies per image, and the ONNX export scores 0.2347, identical to the PyTorch model. `predict()` was not affected.

- **Validating an exported SSD model uses SSD's own preprocessing.**
  `val()` on an ONNX or other exported SSD300 model used the standard preprocessor, which feeds BGR 0-1 pixels to a model that expects RGB 0-255 pixels with SSD's mean subtracted, so on 100 COCO val2017 images the ONNX export scored mAP50-95 0.023 instead of 0.250 for the PyTorch model. Exported backends now validate SSD with its own preprocessing: the ONNX export scores 0.2497, identical to the PyTorch model. `predict()` was not affected.

- **Validating an exported RetinaNet model works.**
  `val()` on an ONNX or other exported RetinaNet model used the standard preprocessing, whose geometry does not match RetinaNet's resize (shorter side 800, longer side up to 1333), so it raised "anchor count does not match preprocessing geometry" (120087 vs 182403 anchors for r50). Exported backends now validate RetinaNet with its own preprocessing and validator, one image at a time because the input size varies per image: on 100 COCO val2017 images the ONNX export scores mAP50-95 0.3785, identical to the PyTorch model. `predict()` was not affected.

- **Validating an exported YOLOv7 model uses the model's own preprocessing.**
  `val()` on an ONNX, TensorRT or other exported YOLOv7 model used the standard preprocessor, which feeds 0-255 pixels to a model that expects 0-1 (mean input 151 instead of 0.54 on a test image). Exported backends now validate YOLOv7 with the letterbox, RGB, 0-1 recipe the PyTorch model uses. `predict()` was not affected.

- **Validating an exported YOLOv2/v3/v4 (Darknet) model no longer reports mAP near 0.**
  `val()` on an ONNX, TensorRT or other exported Darknet model used the standard resize instead of Darknet's letterbox (top-left placement, 128 fill), which the postprocessing undoes, so every box was misplaced: a YOLOv4-tiny ONNX export scored 0.031 mAP50-95 on 100 COCO val2017 images instead of 0.2235 for the PyTorch model. Exported backends now validate Darknet models with the Darknet letterbox (0.2206). `predict()` was not affected.

- **Validating an exported YOLO-NAS-R (oriented boxes) model no longer reports mAP near 0.**
  `val()` on an ONNX, TensorRT or other exported YOLO-NAS-R model resized and padded the images with the detection recipe while the postprocessing undid the oriented-box recipe (longest side to 1024, bottom-right padding), so every box landed in the wrong place: mAP50 0.003 instead of 0.72 on a 300-tile DOTA-v2.0 subset. Exported backends now pick the oriented-box validation preprocessing, as the PyTorch model already did. `predict()` was not affected.

- **INT8 calibration of YOLO-NAS pose and YOLO-NAS-R models uses their own preprocessing.**
  `_get_preprocess_numpy()` returned the detection preprocessing for every YOLO-NAS task, so INT8 exports calibrated pose and oriented-box models on images resized, padded and channel-ordered differently from what the models see at inference. It now returns the task's own preprocessing (pose: BGR, bottom-right padding with 127; obb: BGR, 1024 canvas), shared with inference through `preprocess_pose_numpy` / `preprocess_obb_numpy`. Affects every INT8 export of those models.

- **`pip install "libreyolo[all]"` works on Python 3.12 and 3.13, Apple Silicon and Linux ARM. (#989)**
  On Python 3.12 and newer the `paddle` and `tflite` extras in `all` pinned incompatible ONNX versions, so pip failed or fell back to an older LibreYOLO release. On macOS and Linux ARM, `vlm`, `vlm-train`, `ground` and `all` failed on `decord`, which ships wheels for Linux x86_64 and Windows only; it is now installed only there, the platforms where LocateAnything can run. `tensorrt-cu12`, which has no ARM wheels, is skipped on Linux ARM, where JetPack provides TensorRT. Loading LocateAnything where decord is not available now says so before downloading its weights, and Core AI export on Python 3.10 says it needs Python 3.11 instead of repeating the install command. Thanks @gboeer.

- **Every extra installs without a compiler on Linux x86_64 and Windows, and on Apple Silicon with Python 3.12+. (#989)**
  pip compiled three packages from source, which fails on a machine without the matching toolchain. `tensorrt` (and so `all`) pulled `pycuda`, which needs the CUDA toolkit headers; it is gone. TensorRT export and inference never needed it, and INT8 calibration uses `cuda.bindings`, which PyPI torch installs on Linux (elsewhere, `pip install cuda-python`). `tflite` pulled `onnx-simplifier`, a C++ build that duplicated the `onnxsim` module the `onnx` extra already provides; it is gone. `coreml` pulled `coremltools` on Windows and Linux ARM, where it has no wheels; it is now installed on macOS and Linux x86_64 only, and CoreML export elsewhere says so. Remaining source builds, all upstream: on Linux ARM, `tflite` (and so `all`) on Python 3.12+ compiles two packages onnx2tf pins exactly, and `executorch` compiles coremltools; `triton` (and so `all`) compiles gevent on macOS with Python 3.10 or 3.11 (needs the Xcode command line tools) and on Linux ARM with Python 3.10.

- **`pip install "libreyolo[executorch]"` gets a runtime that loads. (#989)**
  ExecuTorch 1.2's compiled runtime is built against torch 2.11 but accepts any newer torch, so pip paired it with torch 2.15 and loading a `.pte` failed with `Symbol not found` in `libc10`. The extra now pins `torch>=2.11,<2.12`.

- **MNN and ExecuTorch export work from a virtualenv that is not activated. (#989)**
  Running the venv's python directly (an IDE run button, a Jupyter kernel, `venv/bin/python script.py`) left `mnnconvert` and ExecuTorch's `flatc` off `PATH`, so MNN export said `mnnconvert` was missing and ExecuTorch export could not start `flatc`. Both are now found in the environment's own scripts directory.

- **A failing `import MNN` on current Linux says why. (#989)**
  MNN's Linux wheel asks for an executable stack, which glibc 2.41 and newer refuse (Ubuntu 25.04+, Fedora 42+), so MNN export and inference failed with "Install with: pip install libreyolo[mnn]" although MNN was installed. The error now names the cause and the workarounds: `GLIBC_TUNABLES=glibc.rtld.execstack=2` (glibc 2.42+) or `patchelf --clear-execstack`.

- **`uv sync` resolves from a source checkout. (#989)**
  The dev group asked for pytest 9 while ExecuTorch 1.2 requires pytest below 9, `coreai-torch` was requested on Python 3.10 although it needs 3.11, and extras that cannot share an environment (`vla` with `molmo2` or `marigold`, `executorch` or `paddle` with `tflite`) were not declared as conflicts. A new `Dependency resolution` workflow resolves `uv lock` and every extra on Python 3.10 to 3.13 for Linux x86_64, Linux ARM, Windows and Apple Silicon, on dependency changes and nightly. Thanks @gboeer.

## [1.7.1] - 2026-11-02

### Changed

- **RF-DETR PyTorch boxes are clipped to the image. (#980)**
  Every exported backend (ONNX, TensorRT, OpenVINO, ExecuTorch, ...) clips RF-DETR boxes to the image, and upstream RF-DETR does since rf-detr#1168; PyTorch predict and val did not, so a box could extend past the picture. COCO val2017 mAP50-95 moves by +0.00003 to +0.00008 (n/s/m/l).

- **YOLO9-E2E TFLite export is validated. (#983)**
  With onnx2tf 2.6.9 or newer and LiteRT 2.1.2, the trained LibreYOLO9E2Et checkpoint passes raw and public predict parity at a 128x128 canvas, so its tier moves from blocked to validated. Older onnx2tf versions, which change its predicted classes, are refused with an upgrade hint. YOLO9-P2 TFLite stays blocked.

- **The `executorch` extra installs ExecuTorch 1.2. (#983)**
  `pip install libreyolo[executorch]` could resolve ExecuTorch 1.0 with an older Torch; it now pins the validated `executorch>=1.2,<1.3`.

### Fixed

- **Unguarded `train()` and `val()` scripts run on macOS and Windows. (#971)**
  A call at the top level of a script, outside `if __name__ == "__main__":`, now runs with `workers=0` and logs one line on how to get parallel data loading back, instead of stopping with an error (#954). This applies under the `spawn` and `forkserver` start methods; guarded scripts, notebooks, the CLI and Linux `fork` keep their workers.

- **TorchScript exports of YOLO9, YOLO9-E2E and YOLO9-P2 run on any device. (#974)**
  An export traced on CPU, the TorchScript default, failed on CUDA with "Expected all tensors to be on the same device": the head built its anchor grid inside the traced graph, which kept the trace device. The exporter now pins the grid as constants for the fixed export canvas, and `torch.jit.load(map_location=...)` moves them with the weights. FP16 exports included.

- **OpenVINO FP32 and INT8 exports keep full-precision weights. (#975)**
  `openvino.save_model` compresses weights to FP16 unless told otherwise, so `half=False` exports wrote FP16 weights. FP16 exports are unchanged.

- **A failed Paddle export raises an error instead of ending the script. (#975)**
  X2Paddle calls `exit(0)` when its static-graph conversion fails, which ended the calling process as a success with no model written. On Python 3.12 and later, where paddlepaddle 2.6.2 cannot build that static graph, Paddle export now says so before converting.

- **RF-DETR ExecuTorch programs load on Linux. (#979)**
  The Linux ExecuTorch 1.2 runtime has no `aten::grid_sampler_2d` kernel (the macOS one does), so RF-DETR detect, segment, pose and OBB `.pte` files failed to load with "Missing operator" (error 0x14). The exporter now decomposes grid sampling into primitives every runtime registers, as the Core AI exporter already does.

- **A missing image directory says so. (#979)**
  A data yaml whose `train`/`val` folder does not exist (a dataset that was never downloaded, a typo) raised `ValueError: Unsupported path format`; it now raises `FileNotFoundError: Image directory not found`.

- **`LibreYOLO("LibreRFDETRn-sem.pt")` loads by name. (#981)**
  The only published DINOv2 semantic weight keeps its pre-split RF-DETR name; it loaded from a path, but auto-download stopped with "unable to determine size from filename". It now downloads and loads as `LibreDINOv2` semantic.

- **Two instances of one LibreGen model can load at the same time. (#986)**
  They share one weights directory, and the first loads could race on the download's completion marker: one instance read it half written, removed it and raised `FileNotFoundError` although the download had succeeded. Snapshot preparation is now serialized per directory and the marker is written atomically.

- **The 3D generation knob error no longer lists `imgsz`. (#970)**
  Speridlabs Idol has a fixed input size, so an unknown-knob error listed an argument it does not accept.

### Documentation

- **Validation results, class-agnostic NMS and `clip_max_norm` are documented, and the CLI help for `batch` and `aux_weight` describes what they do. (#970)**
- **The upgrade guide covers 1.7.0 to 1.7.1. (#984)**
  What an unguarded top-level `train()` / `val()` does now, the RF-DETR box clip, and the onnx2tf floor for YOLO9-E2E TFLite.

- **A Colab quickstart notebook. (#977)**
- **Retired weight repositories are listed with the reason. (#976, #982)**
  15 YOLO9 and RF-DETR Hugging Face repositories that LibreYOLO cannot load (YOLO9 classification and pose, legacy RF-DETR classification, RF-DETR pose n/s/m/l) are private; `docs/retired_weights.md` explains why.

## [1.7.0] - 2026-10-31

Two new tasks arrive with the `LibreGen` factory: `generate` (text to image) and `generate3d` (one image to 3D Gaussian splats). The release also adds the WeVisOne-VL VLM family, a confusion matrix on detect, segment and classify validation, per-class precision/recall/F1 curves on detect and segment validation, class-agnostic NMS, and YOLO9 training fixes; checkpoints written by earlier releases load and give bit-identical float outputs. 116 commits, 27 merged pull requests. Several changes move training results, metrics or output paths you may be comparing against v1.6.0 (YOLO9-family and YOLOv7 training recipes, `perspective` warps, D-FINE CLI defaults, some CLI run folders, confusion-matrix counts, `single_cls` validation, segmentation masks for box-only label rows, RTMDet-Ins detection counts): read **Changed** and **Breaking changes** before upgrading.

### Highlights

- **Image and 3D generation. (#933, #964)**
  `LibreGen` runs FLUX.2 klein 4B and SANA-Sprint 0.6B for text to image, and Speridlabs Idol turns one picture of an object into 3D Gaussian splats.

- **WeVisOne-VL. (#957)**
  Tencent's 2B and 4B VLMs detect, point, segment, matte and read text through `LibreVLM`.

- **Validation explains more of its results. (#931)**
  Detect and segment `val()` return a confusion matrix and per-class P/R/F1 curves, classify `val()` a confusion matrix, and predict and val gain class-agnostic NMS.

- **YOLO9 training fixes. (#930, #939)**
  Fine-tunes no longer start with a randomly initialised PGI branch, gradients are clipped, labels are assigned in fp32, and label-assignment memory no longer grows with `max_labels`. Existing checkpoints load unchanged and predict the same boxes.

### Added

- **Image-to-3D generation: the `generate3d` task and Speridlabs Idol. (#964)**
  `LibreGen("speridlabs-idol")("chair.jpg").save("chair.ply")` turns one picture of an object into the whole object as 3D Gaussian splats. Speridlabs Idol (a 0.66B denoiser on DINOv3 ViT-H+ and FLUX.2 VAE encoders; Apache-2.0 code and weights) is ported from the Speridlabs SDK, and on CUDA a seed gives the same object as the SDK, apart from a rare cuDNN run-to-run variation the SDK shows too (ADR 0031). Sources are what predict takes (paths, URLs, PIL, NumPy, folders, lists); a real alpha channel in an image file or a PIL image is used as the cutout, and other inputs are cut out by BiRefNet. `Results.gaussians` is a `Gaussians` payload (`xyz`, `scales`, `rotations`, `opacities`, `sh`, `colors`, the inferred input `camera`, `seed`), saved as the standard 3DGS `.ply` or as `.splat`, with `plot()` as a preview. Knobs: `steps`, `guidance`, `shift`, `gaussians` (32,768 to 1,048,576), `mode` (`synthetic` or `real`) and `margin`; `compile=True` compiles the sampler on CUDA. Nothing is gated and no login is needed: the FLUX.2 VAE is read from the Apache-2.0 FLUX.2 klein repo, and the DINOv3 encoder from LibreYOLO's new bf16 mirror `LibreYOLO/LibreDINOv3vith16plus` (Meta's DINOv3 License, tensor-identical to Meta's gated checkpoint in bf16). CLI: `libreyolo generate source=chair.jpg`. Install `libreyolo[gen]`. See ADR 0031 and `docs/libregen.md`.

- **LibreGen sibling factory and the `generate` task. (#933)**
  `LibreGen("flux2-klein-4b")("a red fox")` returns `Results.generated`, a `GeneratedImage` holding an `(H, W, 3)` RGB image with the prompt, seed and call parameters that reproduce it. Shared arguments are `imgsz`, `seed`, `n`, `save` and `stream`; settings only some models have (`steps`, `guidance`) are per-family knobs with defaults, and an unsupported one raises. First families are FLUX.2 klein 4B and SANA-Sprint 0.6B (both Apache-2.0; SANA-Sprint bundles a Gemma 2 text encoder under the Gemma Terms of Use), loaded through `diffusers` at pinned revisions. `LibreGen(path)` loads a local pipeline directory. CLI: `libreyolo generate prompt="..."` (or `prompt_file=` with one prompt per line); the CLI saves generations by default, under `runs/generate/predict` (in Python, pass `save=True`). Install `libreyolo[gen]`. Training, validation, export and image-conditioned generation are reserved and raise. See ADR 0030 and `docs/libregen.md`.

- **WeVisOne-VL VLM family. (#957)**
  `LibreVLM("wevisone-vl", names=[...])` (or `LibreWeVisOneVL`) runs Tencent's WeVisOne-VL 2B (default) and 4B, Apache-2.0 code and weights, through the native transformers Qwen3-VL classes at pinned revisions. Tasks: `detect` (whole vocabulary in one generation, or one referring phrase per generation with `referring=True`, which returns nothing for an absent target), `point`, `segment` (boxes plus binary masks), `matte` (`Results.matte`) and `ocr` (`Results.ocr`); `segment`, `matte` and referring detection need `names=`. Masks and mattes come from a minimal Apache-2.0 port of the released pixel decoder (`mask_decoder.pt`). Inference only: confidence is a constant 1.0, and `train()`, `val()` and `export()` raise. Install `libreyolo[vlm]`. See `docs/librevlm_design.md`.

- **`libreyolo train clip_max_norm=` (or `--clip-max-norm`). (#930)**
  Sets the gradient-norm clip from the CLI for families whose registered training config declares `clip_max_norm`: YOLO9, YOLO9-E2E and YOLO9-P2 (default 10), and D-FINE, DEIM, DEIMv2, DINOv2, DOME-DETR, GTR, RF-DETR, RT-DETR, RT-DETRv2, RT-DETRv4 and TinyFormer (default 0.1). `0` disables clipping; negative or non-finite values are rejected, and other families exit with `config_unsupported`.

- **Class-agnostic NMS. (#931)**
  `predict(agnostic_nms=True)` and `val(agnostic_nms=True)` (CLI `--agnostic-nms` or `agnostic_nms=True`) keep only the highest-scoring box among boxes that overlap above `iou`, whatever their classes. It is one step applied to a family's finished detections, after the `classes` filter, so it behaves the same for NMS-free families and exported backends, with TTA (`augment=True`) and tiling; masks and keypoints follow their box, and oriented boxes use rotated IoU. Predict covers detect, segment, pose and OBB. On the standard predict path, tasks without boxes raise `ValueError`; `LibreEnsemble` and HRNet raise `NotImplementedError`, the SAM tier rejects the keyword with `TypeError`, and the gaze, OCR, body-mesh and face-embedding runners ignore it. Validation covers detect and segment, and `val(agnostic_nms=True)` on any other task raises `ValueError`.

- **Confusion matrix on validation results. (#931)**
  `val()` returns `results.confusion_matrix` for detect, segment and classify: `matrix[predicted, true]` (detection adds a `background` row and column), with `summary()`, `to_df()` (Polars, optional), `to_csv()`, `to_json()`, `tp_fp()`, `nonzero()`, `plot()` and `class_accuracy()` (per class, the share of its images, or for detection of its found objects, that got that class). It is computed on every validation, not only with `plots=True`. For classification with more than 2,000 classes the dense matrix (`matrix`, `summary()`, `to_*()`, `plot()`) raises and `plots=True` skips its images; `tp_fp()`, `nonzero()` and `class_accuracy()` still work.

- **Per-class precision, recall and F1 across confidence thresholds. (#931)**
  Detect and segment results expose `box.p_curve`, `box.r_curve` and `box.f1_curve` over `box.px` (1000 confidences, IoU 0.5 matching; box-level for segmentation too), one row per class with ground truth in `box.ap_class_index`, plus `box.p`, `box.r` and `box.f1` at the confidence that maximizes mean F1. `plots=True` also writes `f1_conf_box.png`.

- **Classification validation results object. (#931)**
  Classification `val()` results gain `top1`, `top5` and `confusion_matrix`. They are still a flat metrics dict (a `dict` subclass) with the same keys. `plots=True` writes `confusion_matrix.png` (counts) and `confusion_matrix_normalized.png`; 1.6.0 wrote no classification plots.

### Changed

- **YOLO9-family training gives different results than 1.6.0. (#930)**
  YOLO9, YOLO9-E2E and YOLO9-P2 clip the gradient norm at 10 by default (1.6.0 did not clip), and the training assigner scores anchors in fp32, so under fp16 AMP the chosen positives can differ. Plain YOLO9 fine-tunes from the published `LibreYOLO9{t,s,m,c}.pt` weights no longer attach a PGI branch at `aux_weight=0.25`. A YOLO9-family run started in 1.6.0 and resumed in 1.7.0 also clips from the resumed epoch, because its saved config has no `clip_max_norm`; pass `clip_max_norm=0` to resume it unchanged. The fixes behind these changes are listed under Fixed.

- **YOLO9 internal module names changed. (#930)**
  Code that reaches into the network sees `YOLO9Head` instead of `DDetect` (box and class towers in `anchor_convs` / `class_convs`, `anchor2vec` instead of `dfl`, `num_classes` instead of `nc`, `strides` (the level strides, a tuple) instead of the `stride` buffer and the per-anchor `strides` cache; `no`, `nl`, `anchors` and `dynamic` are gone), `RepConv` instead of `RepConvN`, `Bottleneck` instead of `RepNBottleneck` (the old plain-conv `Bottleneck` is gone), `Anchor2Vec` instead of `DFL`, and `convN` instead of `cvN` (`conv` instead of `cv` in AConv) and `bottleneck` instead of `m` inside blocks. Block constructors take new arguments. In YOLO9-E2E, `YOLO9E2EHead` replaces `YOLO9E2EDetect`, and the one-to-one towers are `one_to_one_anchor_convs` / `one_to_one_class_convs` (were `one2one_cv2` / `one2one_cv3`). ONNX node names follow in the head, backbone and neck, e.g. `/head/anchor_convs.0/...` (update Hailo end-node configs; the `libreyolo-export-hailo` skill carries the new names). Model inputs, outputs and output names are unchanged. Freshly built YOLO9-t, YOLO9-E2E-t and YOLO9-P2-t/s models with more than 100 classes get class towers up to 128 channels wide instead of 100; other sizes are unchanged, and a loaded checkpoint keeps its stored width. `LibreYOLO9Model.fuse()`, `RepConvN.fuse_convs()`, `Conv.forward_without_bn()`, `Concat` and `yolo9.utils.decode_boxes` are removed; predict, val and export never called them. There are no compatibility aliases. Float inference is unchanged: raw outputs of checkpoints written by 1.6.0 (t/s/m/c, 2 and 120 classes) and sample-image detections of the published t and m weights are bit-identical. Checkpoints written by earlier releases load through a rename of legacy tensor names, and of the module names in quantization manifests; resumed training checkpoints go through the same rename. Exported-runtime parity beyond ONNX on YOLO9-t and CUDA mixed-precision training were not measured.

- **YOLO9-m and YOLO9-c build the CBLinear/CBFuse auxiliary branch when PGI is attached. (#930)**
  The training-only PGI branch of these two sizes is now the one in the upstream `v9-m.yaml` / `v9-c.yaml`: `CBLinear` taps on the three backbone stages, a second backbone fed with the image whose stages are summed with those taps by `CBFuse`, and a detection head on its outputs. 1.6.0 built the YOLO9-t/s top-down branch for every size. Converting upstream `v9-m.pt` / `v9-c.pt` now keeps their auxiliary tensors (`aux.*`, `aux_head.*`) instead of skipping them, so fine-tunes from those conversions train with PGI. At 80 classes the branch and its head have 12.8M parameters for YOLO9-m (7.5M before) and 25.7M for YOLO9-c (10.2M before), so PGI training of these sizes uses more memory and time per step; inference, export and YOLO9-t/s are unchanged. Checkpoints that carry the previous m/c branch (`aux.spp.*`, `aux.elan_a4.*`, `aux.elan_a3.*`) still resume and fine-tune with that branch.

- **`perspective` augmentation uses corner displacement. (#930)**
  With `perspective > 0`, the four corners of the augmentation canvas are each pulled inward by a random amount and the image and boxes are warped by the resulting homography, on top of the usual rotation, scale, shear and translation. `distortion_scale = min(perspective * 100, 0.2)` in the sense of torchvision's `RandomPerspective`, so `perspective=0.001` moves each corner by at most 5% of the canvas side, at any resolution. The same value therefore gives a different warp than in 1.6.0, and negative values raise `ValueError` when the first sample is warped. The default `perspective=0` is unchanged. Applies to every family that uses the shared affine warp: YOLO9 (and its E2E and P2 variants), YOLOX, YOLOv7, YOLO-NAS, PP-YOLOE, RTMDet, PicoDet, RT-DETR and RT-DETRv2.

- **The YOLO9 mosaic pipeline samples the mixup ratio from Beta(1, 1). (#930)**
  The ratio was drawn from Beta(32, 32) before, which kept it close to 0.5. **Default YOLOv7 training changes**, because YOLOv7 shares this pipeline and enables mixup by default (`mixup_prob=1.0`). For YOLO9, YOLO9-E2E, YOLO9-P2, RT-DETR and RT-DETRv2 it applies only when mixup is enabled (`mixup_prob` is 0 by default; RT-DETR and RT-DETRv2 also need `mosaic_prob > 0`, which is 0 by default too).

- **`libreyolo train` without `name=` uses the run name `model.train()` uses for more families. (#946)**
  EC, D-FINE, SegFormer and LingBot-Vision runs go to `runs/train/ec_exp`, `dfine_exp`, `segformer_exp` and `lingbotvision_exp` instead of `runs/train/exp`; V-JEPA 2 probes go to `runs/train/train`, and YOLO9-P2 to `runs/train/yolo9_exp` (was `yolo9_p2_exp`). Families with a registered training config already did this in 1.6.0. Pass `name=exp` for the old path, or `name=yolo9_p2_exp` for YOLO9-P2. Thanks @Emyyr.

- **Confusion matrix plots. (#931)**
  `plots=True` now writes raw counts to `confusion_matrix.png` and per-true-class shares to `confusion_matrix_normalized.png` (previously one normalized image named `confusion_matrix.png`). Detections are counted at confidence 0.25, or `conf` if higher, instead of 0.15 (or `conf` if higher), matching `visualize` and `box.image_metrics`; with `classes=`, ground truth of the dropped classes is no longer counted as missed. The exported `libreyolo.validation.ConfusionMatrix` now indexes `matrix[predicted, true]` (it was `[actual, predicted]`), defaults to `conf_thres=0.25` (was 0.15), exposes `matrix` as a property that can no longer be reassigned and takes keyword-only `names=` and `task=`; it lives in `libreyolo.validation.confusion_matrix`, and the old imports still work.

- **`predict(agnostic_nms=True)` now suppresses overlapping boxes. (#931)**
  1.6.0 warned and ignored it. `agnostic_nms=False` is accepted as before, now without the warning.

### Breaking changes

- **YOLO9-family checkpoints saved by 1.7.0 do not load in 1.6.x. (#930)**
  YOLO9, YOLO9-E2E and YOLO9-P2 checkpoints use the new tensor names. 1.6.x loads YOLO9 and YOLO9-P2 ones with a missing-keys warning, leaves most layers at their initial weights and predicts no boxes; `LibreYOLO()` in 1.6.x routes a YOLO9-E2E one to plain YOLO9 and raises a `model_family` mismatch error. Checkpoints from earlier releases still load in 1.7.0, and ONNX exports are unaffected.
  Migration: Upgrade every environment that reads YOLO9-family checkpoints written by 1.7.0.

- **YOLO9 module names, attributes and ONNX node names changed, with no aliases. (#930)**
  See the YOLO9 internals entry under Changed.
  Migration: Update code that reaches into `model.model` and tools keyed on ONNX node names, such as Hailo end-node configs; the YOLO9 internals entry under Changed lists the renames, and `docs/upgrading.md` has the main ones.

- **`libreyolo.validation.ConfusionMatrix` is transposed and its plot files changed. (#931)**
  `matrix[predicted, true]` replaces `[actual, predicted]`, the default `conf_thres` is 0.25, `matrix` can no longer be reassigned, and `confusion_matrix.png` holds counts.
  Migration: Transpose code that indexed the old matrix, pass `conf_thres=0.15` for the old counts, and read `confusion_matrix_normalized.png` for the normalized plot.

- **`predict(agnostic_nms=True)` raises where it is not supported. (#931)**
  In `predict()`, tasks without boxes raise `ValueError`, and predict paths that do not implement it raise `NotImplementedError`, where 1.6.0 warned and continued.
  Migration: Drop `agnostic_nms=True` from those calls.

- **An unknown classifier `interpolation` raises. (#942)**
  Names other than `bilinear`, `bicubic`, `nearest` and `bilinear_no_antialias`, and the torchvision modes `LANCZOS`, `BOX`, `HAMMING` and `NEAREST_EXACT`, raise `ValueError`; 1.6.0 resized bilinearly or passed them through.
  Migration: Use one of the four supported names.

- **Training recipes and some CLI run folders changed. (#930, #946, #955)**
  YOLO9-family and YOLOv7 training, D-FINE CLI training and the default CLI run folder of EC, D-FINE, SegFormer, LingBot-Vision, YOLO9-P2 and V-JEPA 2 differ from 1.6.0; see Changed and Fixed.
  Migration: To get closer to 1.6.0 runs, pass `clip_max_norm=0` and `aux_weight=0.25` (YOLO9), `name=exp` (CLI; `name=yolo9_p2_exp` for YOLO9-P2), and for D-FINE the generic values 1.6.0 sent (`epochs=300 optimizer=sgd lr0=0.01 weight_decay=5e-4 warmup_epochs=5 mosaic=1.0 mixup=1.0 hsv_prob=1.0 degrees=10 translate=0.1 shear=2.0`). The mixup ratio, the fp32 label assignment and the perspective warp have no switch, so default YOLOv7 training, and YOLO9 runs that use mixup or perspective, cannot be reproduced exactly.

### Fixed

- **A missing `libreyolo[rfdetr]` extra is named instead of a misleading error. (#965)**
  Without `transformers`, `LibreYOLO("LibreRFDETRn.pt")` and the DINOv2 names failed with `unable to determine size from filename`, an explicit `size=` failed with `Could not determine download URL`, and `libreyolo predict model=LibreRFDETRn.pt` (or `model=rfdetr-n`) printed `Unknown model` with a list that left RF-DETR out. All of them now point to `pip install libreyolo[rfdetr]`, as loading a local RF-DETR checkpoint already did; the CLI's JSON error code for these names is now `model_load_failed` (was `model_not_found`). Other unknown names keep their errors.

- **CLI training uses the SegFormer, LingBot-Vision and D-FINE recipes and loads the RF-DETR segment checkpoint. (#955)**
  SegFormer, LingBot-Vision and D-FINE did not declare their training config, so `libreyolo train` passed them the generic detection defaults. SegFormer and LingBot-Vision rejected the CLI's `yoloxwarmcos` scheduler (`Unknown ... scheduler`), and D-FINE trained with the generic `lr0=0.01`, weight decay, 300 epochs and mosaic/mixup augmentation. They now start from their own recipes; for D-FINE detection and segmentation that means 132 epochs, `lr0=2e-4`, `weight_decay=1e-4`, 2 warmup epochs and no mosaic, mixup, HSV or affine augmentation (D-FINE always trained with AdamW and flat cosine). `libreyolo train --model LibreRFDETRn-seg.pt --task segment` built the model from scratch instead of loading the checkpoint; it now loads it, whatever its filename, since the checkpoint metadata decides the task. A detection checkpoint with `--task segment` stops with a cross-task error, as in the Python API. Thanks @lwlovelmm.

- **Unguarded `train()` / `val()` scripts stop with one clear line. (#954)**
  On macOS, Windows, and with the `spawn` or `forkserver` start method, DataLoader workers re-run the user's script, so a `train()` or `val()` call outside `if __name__ == "__main__":` failed with hundreds of lines of multiprocessing tracebacks. Each worker now stops first and prints `LibreYOLO: val() was called at the top level of your script...`, which names the fix (the main guard, or `workers=0`). Guarded scripts, `workers=0`, Linux `fork` and multi-GPU DDP are unchanged.

- **`libreyolo train device=0,1` trains on several GPUs. (#912)**
  The CLI built the model on `'0,1'` and stopped with `Invalid device string: '0,1'`. It now builds the model on the first listed GPU and passes the list to `train()`, which launches the DDP ranks. `device=[0,1]` means the same.

- **RTMDet-Ins respects `max_det` above 100. (#953)**
  The instance-segmentation postprocess capped detections at `min(max_det, 100)`, so `predict(max_det=1000)` still returned at most 100 masks and dense scenes silently lost objects. MMDetection's `max_per_img=100` is a test-config default, not a ceiling, so `max_det` is now applied as given, like the other families and RTMDet detection. Default calls now keep up to 300 masks per image (`max_det=300`), so RTMDet-Ins `val()` numbers can differ from 1.6.0, mostly on images with more than 100 objects (one dense-scene report in #950: mask mAP50 0.726 to 0.796); pass `max_det=100` for MMDetection's setting.

- **Segmentation validation treats box-only label rows as rectangle masks. (#945)**
  A 5-field row in a YOLO-format segment dataset got an empty mask in `val()`, so predictions on those objects counted as mask misses, while training used the rectangle. Mask mAP on datasets that mix box-only and polygon rows goes up; polygon-only datasets score as before. Thanks @Emyyr.

- **`libreyolo formats --family` reports only the precisions `export()` accepts. (#952)**
  The FP16 and INT8 fields described the format alone, so blocked rows, FP32-only GTR rows, non-YOLO9 ONNX INT8 rows and TFLite INT8 rows other than YOLOX and YOLO9 detection still printed `True`, and the matching `export()` call raised. With `--family`, each row now also applies the combination's tier, FP32-only families and the per-format INT8 allowlists, which `export()` reads from the same table. Without `--family` the fields still describe the format.

- **`libreyolo models` lists SenseNova-Vision and MODUS. (#948)**
  The model inventory left out both families, so `libreyolo models` and the export-support tables did not show them; they now appear with their extras (`sensenova`, `modus`) and install hints, and `libreyolo formats --family` reports their export formats as blocked. Thanks @Emyyr.

- **TensorRT export no longer fails at network creation on TensorRT 11. (#944)**
  TensorRT 11 removed the `EXPLICIT_BATCH` network flag that export read, so `export(format="engine")` failed before building. The network is now created without it there; older TensorRT is unchanged. Thanks @Emyyr.

- **YOLO9 label assignment no longer scales with `max_labels`. (#939)**
  The task-aligned matcher of YOLO9, YOLO9-E2E and YOLO9-P2 built dense batch × `max_labels` × anchors tensors over the padded label rows, so a high `max_labels` ran out of GPU memory even on sparse data (an estimated 40 GiB at batch 16, 800 px and `max_labels=3000`). Each image is now matched on its own boxes, as YOLOX and MMDetection assign labels, so memory follows the densest image in the batch. Assignments and losses are unchanged, and matching was faster in an MPS benchmark (CUDA memory and timing were not measured). Boxes beyond `max_labels` are still dropped, now with a one-time warning.

- **A classifier's `interpolation` now applies everywhere and is saved with the model. (#942, #956)**
  Setting `model.interpolation` (`"bilinear"`, `"bicubic"` or `"nearest"`) changed training, `val()` and export metadata, but `predict()` and INT8 calibration kept each family's built-in filter (bicubic for MobileNetV4, ResNet, ConvNeXt, EfficientNetV2, DeiT, Swin and ViT; bilinear for AlexNet and VGG), and the value reset to that default on reload and in DDP workers. `predict()` and calibration now read it too, `save()`, `best.pt` and `last.pt` record it (only ConvNeXt V2's `save()` did before) and loading restores it (older checkpoints keep the family default; CLIP, SigLIP2 and PE restore it too), and an unknown filter name raises instead of silently resizing bilinearly. A new value, `model.interpolation = "bilinear_no_antialias"`, resizes with plain bilinear and no antialiasing in training (`RandomResizedCrop` included), evaluation, `predict()`, calibration and exported backends, as torch `F.interpolate(..., antialias=False)` does, and as `cv2.resize(INTER_LINEAR)` does to within one grey level, so a classifier can be trained on the pixels a TFLite or OpenCV-style runtime resize gives it. Defaults are unchanged.

- **COCO crowd regions no longer count as false positives in the confusion matrix, `image_metrics` and `visualize`. (#938)**
  The dataloaders skip `iscrowd=1` annotations, so a prediction on a crowd region was counted as a false positive by the confusion matrix, `results.box.image_metrics` and the `visualize` images, while mAP (pycocotools) ignored it in the same `val()` run. They now apply the COCO rule too: a prediction no ground truth of its class matched, lying at least half inside a same-class crowd region (intersection over its own area), is ignored. mAP is unchanged, and datasets without crowd annotations score exactly as before.

- **`val(single_cls=True)` scores a multiclass model's detections as one class. (#938)**
  The ground truth was collapsed to class 0 but the predictions kept the model's own class ids, so with a model trained on several classes (a COCO checkpoint, say) every detection that wasn't class 0 was dropped from mAP and the confusion matrix, and counted as a false positive by `image_metrics` and `visualize`. Detections are now kept to `classes=` in the model's label space and then relabelled 0 (1.6.0 kept only the model's class 0). Models trained with `single_cls=True` score exactly as before. YOLO9-t on coco8 with `single_cls=True`, measured in #938 against dev before the fix: mAP50-95 0.222 before, 0.383 after.

- **Simultaneous `save=True` runs no longer share a run directory. (#933)**
  `increment_path(..., mkdir=True)` now reserves the directory by creating it, so two processes that save predictions (image, video or CLI `predict` and `val`) or generations at the same moment get separate numbered folders (`predict`, `predict2`, ..., or `exp`, `exp2`, ... for CLI `val`) instead of overwriting each other's files.

- **YOLO9 training clips the gradient norm and assigns labels in fp32. (#930)**
  YOLO9, YOLO9-E2E and YOLO9-P2 clip the gradient L2 norm at 10 before each optimizer step (`clip_max_norm`, `0` to disable). The training assigner scores anchors in fp32, so fp16 autocast can no longer flush every class probability to zero and leave a batch without positives.

- **YOLO9 fine-tuning no longer trains a randomly initialised PGI branch by default. (#930)**
  Since 1.6.0, `train()` attached the PGI auxiliary branch at `aux_weight=0.25` to every new plain-YOLO9 training run, but the published `LibreYOLO9{t,s,m,c}.pt` weights carry no PGI tensors, so the branch started from random weights on top of a converged model. The branch is now attached by default only when the loaded or `pretrained=` weights contain PGI tensors, or when training from scratch; otherwise the run trains the main head only, as in 1.5.0, and logs it. Passing `aux_weight` explicitly (Python or `libreyolo train aux_weight=0.25`) still attaches a new branch. Resumed runs keep their checkpoint's PGI setup. YOLO9-E2E and YOLO9-P2 have no PGI branch.

- **PGI head weights load when their class-tower width differs from a fresh build. (#930)**
  The PGI head now takes the class-tower width stored in the checkpoint, as the main head already did. Before, a width mismatch left the PGI class towers randomly initialised without a message.

- **TensorRT batched predict with `classes` and a small `max_det`. (#931)**
  The batched path of dynamic-batch engines cut to `max_det` before the class filter, so it could return fewer boxes than `batch=1`. It now uses the same candidate budget as single-image predict.

- **Validation no longer crashes when training with `amp_dtype="bfloat16"`. (#941)**
  Validation under bf16 autocast passed bfloat16 outputs to postprocessors that convert them to NumPy, which has no bfloat16, so it failed with `Got unsupported ScalarType BFloat16`. The validator now casts bfloat16 outputs to float32 before postprocessing; fp16 and fp32 outputs are passed through unchanged. Thanks @AnuarSv.

- **`libreyolo label`: `N` visits every Radar finding, and the Radar button reopens the last results. (#961)**
  `N` skipped flagged images because it followed image ids instead of the worst-first order shown in the Radar dialog; it now follows that order and wraps at the end. The Radar button (`Y`) reopens the last scan, with its time and a Rescan button, instead of scanning again.

### Security/Licensing

- **Third-party notices for the YOLO9 family. (#930)**
  `THIRD_PARTY_NOTICES.txt` gains entries for the DATE design (Apache-2.0) behind the YOLO9-E2E one-to-one head, and for the torchvision `RandomPerspective` design and batched-NMS coordinate trick (BSD-3-Clause); its MMDetection entry now also credits `filter_scores_and_topk` (Apache-2.0), and the RepVGG entry is removed with `fuse_convs()`.

- **Notices for the new families. (#967)**
  `NOTICE` gains a WeVisOne-VL entry, and `weights/LICENSE_NOTICE.txt` gains entries for the Speridlabs Idol, FLUX.2 klein and SANA-Sprint weights, including the Gemma Terms of Use that cover SANA-Sprint's Gemma 2 text encoder. All three download from their publishers at pinned revisions.

- **GitHub detects the license as MIT. (#966)**
  `LICENSE` now holds only the MIT License text. Its two appended notes, on weights and on third-party code, moved word for word near the top of `NOTICE`; with them in `LICENSE`, GitHub's license detection reported the repository as "Other". The license terms are unchanged.

### Dependencies & extras

- **New `gen` extra. (#933)**
  `libreyolo[gen]` installs `diffusers>=0.38.0`, `transformers>=5.1.0` and `accelerate>=1.7.0` for LibreGen and Speridlabs Idol. It is part of `libreyolo[all]` and cannot be installed together with `libreyolo[molmo2]`.

### Known limitations

- Class-agnostic NMS raises on `LibreEnsemble`, HRNet pose and the SAM tier, and is silently ignored by the gaze, OCR, body-mesh and face-embedding runners. With `max_det` of 300 or more, which includes the default of 300, the slots it frees are not refilled.
- `track(save=True)` output files are not reserved, so two simultaneous tracking runs on the same video name can still collide.
- TensorRT 11 was checked only with a mocked TensorRT module at network creation; no engine build (FP32, FP16 or INT8) was run on TensorRT 11, and the FP16/INT8 builder flags may still fail there.
- `libreyolo train` still sends the generic CLI defaults to EC (detect, segment, pose) and V-JEPA 2, and DEIM's CLI `lr0` (1e-4) differs from Python `train()` (4e-4) (#925).
- Still open from the 1.6.0 QA (#925): RF-DETR n/s/m/l pose weights download and then fail to load (only `LibreRFDETRx-pose.pt` loads); `LibreYOLOX("LibreYOLOXn.pt")` called on the class directly ignores the size in the name; `from_fiftyone()` exports boxes only; `LibreVLM("moondream-3")` does not load from the pinned mirror; the `[all]`, `[vlm]`, `[vlm-train]` and `[ground]` extras do not install on macOS arm64 and aarch64 Linux.

### Contributors

- **Emyyr**, first-time contributor, 4 commits: TensorRT 11 export (#944), rectangle masks for box-only rows in segmentation validation (#945), family run names in CLI training (#946), SenseNova and MODUS in the model inventory (#948).
- **AnuarSv**, first-time contributor, 1 commit: validation under bf16 training (#941).
- **lwlovelmm**, 3 commits: CLI segmentation training recipes and RF-DETR segment checkpoints (#955).
- **Xuban Ceccon**: everything else, 108 commits.

Thanks to the people whose issues closed in this window: AnuarSv (#940, #950), christuchez (#928, #934), derdobner (#958, #959), feyzhen (#951), ManuelZ (#935, #936), moltco (#960), tom20040101-wq (#927).

### Stats

116 commits, 202 files changed, +19,764 / -2,718 lines, 27 merged pull requests (#911-#967), 11 issues closed as completed. 14 new test modules (589 to 603). 3 new documentation pages.

```
pip install --upgrade libreyolo
```

## [1.6.0] - 2026-09-27

Three new tasks (`detect3d`, `albedo` and `act`, taking the canonical task list from 17 to 20), 34 new top-level `Libre*` exports (31 model classes, the `LibreLLM` client and the `LibreGround` and `LibreVLA` factories), validation error analysis, and a release QA pass over 1.5.0 behavior. 592 commits, 105 merged pull requests. Several changes move outputs or numbers you may be comparing against v1.5.0 (NumPy channel order, batched inputs, resume, RF-DETR preprocessing, EdgeCrafter pose, COCO evaluation ids): read **Changed** and **Breaking changes** before upgrading.

### Highlights

- **Three new tasks. (#845, #846, #847, #848, #850, #857, #858)**
  3D boxes, albedo and robot action chunks join the existing result contracts.

- **More detection, pose, semantic and classification models. (#752, #759, #750, #745, #751, #836, #868, #894)**
  PP-YOLOE, TinyFormer, DEKR, YOLO-NAS oriented boxes, PP-LiteSeg, U-Net, ConvNeXt V2 and six-task GTR expand the model choices.

- **Video representations. (#746, #747, #748, #832)**
  Perception Encoder, V-JEPA 2 and LeVJEPA add finite-clip embeddings with explicit export and training limits.

- **Image restoration and matting. (#799, #800, #803)**
  BEN2, QuickSRNet, DDColor, HVI-CIDNet, LaMa and ViTMatte add specialized image-to-image workflows.

- **Language, grounding and VLM training. (#802, #804, #791, #764, #788, #861, #767)**
  LibreGround and LibreLLM add sibling APIs; LibreVLM gains model choices and Qwen3-VL detection fine-tuning.

- **Validation explains more of its results. (#890, #902, #883, #778)**
  Error images, per-image box counts, classification macro metrics and detection confidence estimates expose distinct evaluation views.

- **Training control. (#812, #875, #900, #782, #819, #905)**
  Class filtering, custom fitness, opt-in training helpers, opt-in `torch.compile` and guardless local DDP extend existing training paths.

- **Data and deployment workflows. (#789, #780, #865, #893, #897)**
  Hub and FiftyOne integration, event histograms, TFLite INT8 I/O and expanded result plotting are available.

- **Release QA fixes. (#907)**
  Release testing with GPU runs and API, CLI and docs audits fixed 23 bugs present in 1.5.0 (the Fixed entries credited only to #907); resume, NumPy input channel order, batched inputs, validation scheduling and CLI exit codes change behavior (see Changed and Breaking changes).

### Added

- **Histogram-based calibration algorithms. (#774)**
  Quantization accepts `algorithm="mse"` and `algorithm="entropy"` in Python and `libreyolo quantize`. They choose activation clipping ranges by quantization-error or KL-divergence sweeps; `algorithm="auto"` continues to use min/max calibration.

- **Three new task contracts. (#845, #850, #857)**
  `detect3d`, `albedo` and `act` extend the canonical task list from 17 to 20. New exported payloads `Boxes3D`, `AlbedoMap` and `Actions` integrate with `Results`.

- **PP-YOLOE detection. (#752)**
  `LibrePPYOLOE` adds `s`, `m`, `l` and `x` at 640, detection-dataset training, two-stage ATSS/task-aligned assignment and class-head rebuilding. The ATSS-to-task-aligned switch scales with `epochs` unless `static_assigner_epochs` is set, and augmentation follows the source recipe (random affine scale and translation, MixUp, HSV, horizontal flips, 90-degree rotation and RGB-to-BGR swaps, no mosaic). ONNX, TorchScript, TensorRT and OpenVINO export paths are available. Pretrained files are downloaded from the source CDN and SHA-256 checked; they are not mirrored.

- **TinyFormer detection. (#759, #903)**
  `LibreTinyFormer` adds trainable `s`, `m`, `l`, `x` and `xl` sizes, with parsing and conversion for `-visdrone` and `-obj2coco` variants. ONNX and OpenVINO are the recorded export paths; rectangular inference is rejected. Hosted weights retain Apache-2.0 plus DINOv3 terms.

- **DEKR bottom-up pose. (#750)**
  `LibreDEKRw32-pose.pt` adds inference-only COCO-17 multi-person pose without a separate person detector, using the released `no_dc` graph at 640. `Results.boxes` are fitted to confident decoded joints. ONNX, TorchScript, TensorRT and OpenVINO export paths emit heatmaps and offsets for decoding. Weights remain linked to the source CDN.

- **YOLO-NAS gains oriented-box training and inference. (#745, #907)**
  `LibreYOLONAS{s,m,l}-obb.pt` uses a 1024 canvas and 18 DOTA2 classes, returning the existing `Results.obb` payload. Training uses rotated assignment/losses and `metrics/mAP50-95(OBB)` for checkpoint selection; `load_detect_weights_for_obb()` initializes from detection weights. ONNX, TorchScript, TensorRT and OpenVINO paths are available. Training defaults follow the upstream DOTA recipe (AdamW at `lr0=5e-5`, weight decay 3.5e-6, cosine decay to 0.1, EMA 0.9997, FP32); augmentation is flips and HSV. Pretrained weights remain non-commercial and non-redistributable, downloaded from the source CDN and SHA-256 checked. `libreyolo train` uses the OBB recipe unless options are set (#907, d6b5d27b).

- **GTR detection, segmentation, pose, oriented boxes, depth and semantic segmentation. (#894, 3e136716; #907)**
  `LibreGTR` adds 22 hosted weights: `LibreGTR{s,m,l,x}.pt` for COCO detection, `-seg`, `-pose` (17 COCO keypoints), `-depth` and `-sem` (19 Cityscapes classes) in the same four sizes, and `LibreGTR{s,x}-obb.pt` for the 15 DOTA v1.0 classes. Inputs are square, a multiple of 32 and at least 160 pixels, default 640; OBB uses a fixed 1024 canvas, and semantic segmentation slides 1024-pixel windows over a 1024×2048 canvas. Postprocessing is NMS-free. Depth returns relative inverse depth, so `1 / depth_map` gives upstream's metres. CPU and MPS run a portable PyTorch recurrence; CUDA uses `flash-linear-attention` when it is installed separately. All six tasks train, in FP32 by default. Detection defaults to 30 epochs, batch 4, AdamW and the flat-cosine schedule (other optimizers and schedulers raise), with upstream Mosaic and MixUp in the first 6 epochs. `lora=True` covers detection, segmentation, pose and OBB. Pose training requires a single-class 17-keypoint dataset at 640. ONNX and TorchScript export fixed-shape FP32 graphs; other formats are rejected. Resume continues the checkpoint's run with the call's device, `exist_ok=False` opens a new run, and `pretrained=` accepts only `True` or `False` (#907, a30759d4, 1777942b, 30decab6, 59019f1b). Code is MIT with retained Apache-2.0 notices; weights are MIT, as the upstream weight repository declares.

- **PP-LiteSeg semantic segmentation. (#751, #907)**
  `LibrePPLiteSeg{t50,b50,t75,b75}-sem.pt` adds trainable Cityscapes segmentation; `t`/`b` select the STDC1/STDC2 backbone and `50`/`75` the source evaluation scale. Evaluation uses 512×1024 for `t50`/`b50` and 768×1536 for `t75`/`b75`; default training crops are 512×1024 and 768×768 respectively. The recipe includes auxiliary heads, Dice/cross-entropy/edge loss, SGD with non-backbone parameters at 10x `lr0`, 10 warmup epochs, polynomial decay, EMA 0.9999 and FP32, and selects checkpoints by `metrics/mIoU`. ONNX, TorchScript, TensorRT and OpenVINO support the native rectangles. `resume=True` resumes the loaded checkpoint and keeps writing into its run, a path resumes that file, and `libreyolo train` keeps the size-aware recipe unless options are set (#907, ad52e7f5, 878464cd).

- **U-Net semantic segmentation. (#836, #908)**
  `LibreUNets-sem.pt` (`LibreUNet`, size `s`) downloads from `LibreYOLO/LibreUNets-sem` and loads the trainable same-padded UNet-S5-D16 graph with FCN head: 19 Cityscapes classes, 1024×2048 evaluation and 512×1024 training crops from a 0.5 to 2.0 rescale of the source frame, with cross-entropy plus 0.4× auxiliary cross-entropy, in FP32 by default. The weights are mmsegmentation's official Cityscapes checkpoint under the Apache-2.0 license it declares (#908, 781ffea5). Export is unsupported.

- **ConvNeXt V2 classification. (#868)**
  Eight sizes, `atto`, `femto`, `pico`, `n`, `t`, `b`, `l` and `h`, add 224-pixel classification, raw-checkpoint conversion, supervised fine-tuning/resume and ONNX/TorchScript export. The constructor defaults to `size="atto"`. Code is MIT; official ImageNet-1K weights retain CC-BY-NC-4.0.

- **Perception Encoder image, text and video embeddings. (#746, #892)**
  `LibrePE` adds `t16`, `s16`, `b16`, `l14` and `g14`: zero-shot classification through `set_classes()`, image/text embeddings and one embedding for a finite video. `clip_frames=8` controls uniform frame sampling; frame embeddings are averaged and L2-normalized. Image embedding families such as CLIP, SigLIP2 and DINOv2 keep one result per video frame; for PE, live cameras, network streams and screen captures raise `ValueError`. Canonical weights use `-cls`; select `task="embed"` for embeddings. Training is unsupported. ONNX/TorchScript include image and fixed-frame video graphs; exported video graphs require direct runtime input. Weights are Apache-2.0.

- **V-JEPA 2 video embeddings and attentive probes. (#747, #748, #892)**
  Four encoders, `l256`, `h256`, `g256` and `g384`, and four released classification probes support finite-video clips and still images. `embed_tokens()` returns `(B, T', H', W', D)`; the public embedding is the normalized mean of final tokens. Frozen-encoder probe training validates video manifests, takes the class count and names from the video dataset, and selects checkpoints by top-1 accuracy; validation rejects a manifest whose ordered class names differ from the model's. ONNX/TorchScript embedding graphs take direct 5D clip input; generic exported video preprocessing is unsupported. Full encoder fine-tuning and pretraining are unsupported. The two giant encoder artifacts are Apache-2.0; the other six artifacts are MIT.

- **LeVJEPA clip and patch embeddings. (#832)**
  `LibreLeVJEPAl-embed.pt` adds inference-only 16-frame ViT-L/16, normalized 1024-dimensional CLS embeddings and patch tokens through `embed_tokens()`. Finite videos use a centered window sampled at approximately 7.5 FPS. TorchScript export requires direct input at batch 1, 16 frames and 224×224. Weights retain CC-BY-NC-4.0.

- **BEN2 background removal. (#799)**
  `LibreBEN2b-matte.pt` adds fixed-1024 background removal, batched native prediction, matte validation and transparent cutout saving. ONNX/TorchScript exports use fixed resolution and batch 1. Weights are MIT.

- **QuickSRNet 2× super-resolution. (#800)**
  `LibreQuickSRNetm2-restore.pt` adds native-resolution Medium 2× upscaling, paired PSNR/SSIM validation, dynamic-spatial ONNX and fixed-canvas TorchScript export. Weights are BSD-3-Clause.

- **Colorization, low-light enhancement, inpainting and guided matting. (#803)**
  `LibreDDColor{t,l}-restore.pt` colorizes images; `LibreHVICIDNett-restore.pt` enhances low light with `gamma=1.0`, `saturation=1.0` and `intensity=1.0`; `LibreLaMab-restore.pt` requires `mask=` for inpainting; `LibreViTMattes-matte.pt` requires `trimap=` for matting. Python and predict CLI accept the single-image guides. All four support paired validation and reject training/export. LaMa runs an embedded ONNX graph and needs `libreyolo[onnx]`.

- **Four 3D detection APIs. (#845, #846, #847, #848, #851)**
  `LibreWildDet3D`, `Libre3DMOOD`, `LibreFCOS3D` and `LibreDetAny3D` return `Results.boxes3d`, with dedicated `wilddet3d`, `3dmood`, `fcos3d` and `detany3d` CLI commands. FCOS3D is native; the other three require separately installed upstream runtimes. WildDet3D, 3D-MOOD and FCOS3D require camera `intrinsics`; DetAny3D estimates them. The payload stores center, dimensions and a `wxyz` quaternion in camera coordinates, plus confidence/class fields and intrinsics. Plotting projects cuboids. Training, validation, tracking and export are unsupported for all four.

- **Marigold V2 depth, normals and albedo. (#850)**
  Nine adapters use a separately downloaded pinned base model, default `quantization="4bit"` and `seed=2025`. Four-bit inference requires CUDA; `quantization="none"` enables a CPU code path, whose full execution was not verified. `AlbedoMap` stores linear RGB and converts to sRGB for display; albedo validation reports PSNR/SSIM in linear RGB and uses PSNR as fitness. Training and export are unsupported. Adapters and base model are Apache-2.0.

- **LibreGround instruction-to-point API. (#802, #804)**
  `LibreGround()` defaults to ShowUI-2B, with Florence-2 base/large and Qwen3-VL 2B/4B/8B adapters. `prompt=` or `query=` sets a per-call instruction; `set_query()` persists it. Single-image multi-query calls merge at most one click per query into `Results.points`. This is inference-only. Florence-2 and ShowUI weights are MIT; Qwen3-VL weights are Apache-2.0.

- **Additional LibreVLM model choices. (#764, #788, #861)**
  Gemma 4 E2B/E4B adds detection, with `gemma-4` selecting E4B; Moondream 2 adds detection, points and native chat, one class per query (Moondream 3 does not load yet, see Known limitations); North Micro Vision runs one detection query per vocabulary class, and an absent but plausible class can produce a hallucinated box; `lfm2-vl-3b` adds LFM2.5's 3B size and 0-1000 box parsing. Molmo2 4B/8B/O-7B returns points, and custom pointing templates must include `{label}`. These additions are inference-only. LFM retains its Open License; the other listed snapshots are Apache-2.0.

- **Qwen3-VL detection fine-tuning. (#767, #834, #907)**
  `LibreVLM("qwen3-vl-2b").train(data=...)` adds LoRA by default, optional full language-model fine-tuning with the vision tower frozen, checkpoint-directory reload, callbacks/loggers and validation-loss checkpoint selection. Defaults include `epochs=10`, `batch=1`, `accumulate=8`, `workers=0`, `hflip=0.5` and gradient checkpointing. `lr0=None` resolves to `1e-4` for LoRA or `2e-5` for full language-model tuning. Runs default to `runs/vlm/train` with `exist_ok=False`. Optimizer-state resume, resuming full language-model fine-tuning, COCO-JSON training and detection-mAP validation are unsupported. `resume=True` on a model loaded from `<run>/weights/<best|last>` continues and writes into that run, and a resumed LoRA adapter is applied to the base weights once (#907, ce888888).

- **LibreVLA robot-policy API. (#857, #858, #860)**
  `LibreVLA()` defaults to SmolVLA; ACT and Diffusion Policy provide training from scratch without a pretrained policy base. Prediction accepts camera frames and `state=`, returning an action chunk `(T, D)` with names, control rate and instruction. SmolVLA needs an instruction; ACT and Diffusion Policy predict without one. LeRobot-data training defaults to `epochs=5`, `batch=8`, `val_split=0.1` and `workers=0`. Offline validation reports aggregate L1/MSE, first-action L1 and per-dimension L1. Checkpoints are directories with `libreyolo_vla.json`. Diffusion keeps observation history; use `reset()` between episodes. No CLI, tracking or export is provided. ACT may download its pretrained image backbone.

- **LibreLLM compatible-endpoint client. (#791)**
  `LibreLLM` supports `api="responses"` by default or `api="chat.completions"`, image requests via `image=`, streaming, `async_call()`, custom `base_url` and `openai/`/`openrouter/` provider prefixes. It returns native SDK responses. The constructor's default model is `gpt-5.6-luna`; no local weights are loaded.

- **RF-DETR UI detector weights. (#897)**
  `LibreRFDETRm-ui.pt` adds a class-agnostic screenshot detector with the single class `object`, routed to `LibreYOLO/LibreRFDETRm-ui`. The weights are racineai's UI-DETR-1, an RF-DETR-M fine-tune. Only the medium detection variant is accepted. The weight declaration is MIT.

- **Dome-DETR checkpoints auto-download. (#797)**
  The six official AI-TOD-V2 and VisDrone checkpoints download from LibreYOLO mirrors; 1.5.0 refused and printed a manual download command. Each download prints a notice that the weights are for academic research only and are not covered by LibreYOLO's MIT license.

- **Validation error images. (#890, #902)**
  `val(visualize=True)` draws class-aware box TP/FP/FN for detection/segmentation and label versus top-1 for ImageFolder classification. Matching uses IoU `0.5` and confidence `max(0.25, conf)`. True positives are drawn green, false positives red and false negatives orange, with a TP/FP/FN count per image; a wrong class counts as one false positive and one false negative. The metrics are unchanged. Images go to `visualize/errors/` or `visualize/correct/` under the run directory. Defaults are `visualize=False`, `show_labels=True`, `show_conf=True`; all are exposed on the val CLI. Unsupported tasks and the separate V-JEPA 2 clip validator reject visualization.

- **Per-image validation box metrics. (#902)**
  Detection and segmentation `val()` results remain dictionary-compatible and expose `.box.image_metrics`, keyed by image filename, with `precision`, `recall`, `f1`, `tp`, `fp` and `fn`. The first occurrence keeps its basename; subsequent duplicates use full paths. Counts use the visualization matching rule even when `visualize=False`; segmentation counts boxes. Zero denominators return `0.0`. These records are not gathered across distributed ranks.

- **Image classification macro metrics. (#883)**
  ImageFolder validation adds `metrics/precision`, `metrics/recall` and `metrics/f1`, averaging over classes present in validation targets, with zero precision for unpredicted classes. Top-1/top-5 keys remain, and default fitness remains top-1. CLI text and JSON include the new values, and the per-epoch `metrics.jsonl` rows and loggers gain three columns (`results.csv` too for DINOv2 and RF-DETR). Targets outside the classifier head's range raise a mismatch error.

- **F1-optimal detection confidence thresholds. (#778, #907)**
  Detection validation adds `metrics/best_conf` and `metrics/best_conf_f1`, computed at IoU `0.50` with micro F1 over classes; per-class thresholds, keyed by class name, are on `results.box.best_conf_per_class`. Equal-score detections are grouped, and F1 ties choose the higher threshold. When no threshold reaches F1 > 0 the threshold and F1 are `0.0`, so the returned metrics stay a flat dict of finite numbers (#907, 9831fa94). Segmentation's separate metrics implementation does not expose these keys.

- **Configurable validation sample plots. (#880)**
  `plot_samples=8` sets the retained sample-image budget on validation, training configuration and both CLI commands. `0` disables sample images and `-1` retains all. Detection, segmentation and pose validation honor it, and an invalid value raises `ValueError`. It does not limit evaluated images or the separate `visualize=True` output.

- **`val()` without `data=` reuses the training dataset. (#907, 625cfbe0, a725680d, 4bee7b7a)**
  Native `model.val()` with no `data`, `data_dir` or `keypoints_json` validates on the dataset path saved in the loaded checkpoint's training configuration, or on the dataset of a `train()` that finished in the same session. Released weights carry none and raise `ValueError` asking for `data=`.

- **`val(project=, name=, exist_ok=)`. (#907, 6595f5e8)**
  Native and exported-backend `val()` write to `project/name` (defaults `runs/val` and `exp`), incremented unless `exist_ok=True`; combining them with `save_dir` raises. Without either, output keeps the timestamped `runs/val/` directory.

- **Two-channel event-histogram detection. (#865)**
  YOLO9 and RF-DETR detection accept prepared `(H, W, 2)` `.npy` arrays containing finite, nonnegative positive/negative counts. Dataset `input_profile` declares `format="event_histogram"`, `layout="HWC"`, `polarity="positive_negative"`, `encoding="counts"`, positive `scale` and positive integer `window_us`. Preprocessing clips to `scale`, divides by it and resizes without RGB normalization. RGB-weight initialization sets both input channels to `1.5 * mean(R,G,B)`; checkpoints preserve profile and initialization metadata. Native train/val/predict and FP32 ONNX without embedded NMS are supported. This path requires fixed-batch, single-device training and excludes live event decoding, video, TTA, tiling, LoRA, distillation and quantization.

- **Custom tracker instances. (#869, #907)**
  `track(tracker=instance)` accepts the exported `libreyolo.tracking.Tracker` protocol: `reset()` and `update(results, image=None)`. Each run resets the instance once, unless `persist=True` continues it from the previous `persist=True` call on the same model and stream (#907, 48542ae9), and passes the original RGB PIL frame. Returned `track_id` must be a one-dimensional integer array/tensor aligned with boxes and on the matching backend/device. Custom instances use `track_conf=0.25` by default; configure them directly instead of passing `tracker_config` or tracker kwargs.

- **Tracking across image sequences. (#825, #907)**
  `track()` accepts individual images, filename-sorted folders, lists, tuples and lazy image iterators as consecutive frames. New `fps=30.0` and `color_format="auto"` control timing and the channel order of NumPy frames: `"auto"` reads them as BGR, like `cv2` frames, and `"rgb"` as RGB (#907, d80e1627). `vid_stride` reduces the output rate to `fps / vid_stride`; ByteTrack and BoT-SORT use that retained rate unless explicitly configured.

- **`track(..., persist=True)` keeps the tracker across calls. (#907, 48542ae9)**
  A call with `persist=True` continues the tracker and track IDs of the previous `persist=True` call on the same model, for per-frame loops such as `model.track(frame, persist=True)`. A different tracker or configuration, or another video file or directory, starts a fresh tracker; the default `persist=False` always does.

- **Hub checkpoint loading and publishing. (#789, #907)**
  `LibreYOLO("owner/repo")` or `LibreYOLO("hf://owner/repo@revision/path/model.pt")` loads schema-tagged checkpoints through the Hub cache; existing local paths take precedence. `model.push_to_hub("owner/repo", private=False)` publishes `model.pt` and a model card. `HuggingFaceHubLogger` or `loggers="hf:owner/repo"` uploads `weights/best.pt`, falling back to `last.pt`, at training end; the logger defaults to `private=True`. Ambiguous repositories require an explicit filename; a sole `.pt` takes precedence over `.safetensors` candidates. A bare `owner/name` whose last segment has a file extension (`weights/model.pt`, `ckpts/best.pth.tar`) or starts with `librefacerec-` is treated as a local path (#907, 5c8a9acb).

- **FiftyOne model application and dataset exchange. (#780)**
  `libreyolo.integrations.fiftyone` exports `apply_model`, `to_fiftyone_model`, `to_fiftyone` and `from_fiftyone`. Model application supports detect, segment, pose, OBB and classify. Dataset exchange covers detection/segmentation YOLO layouts and native COCO annotations, with curated views exportable to training YAML. `apply_model` defaults to `label_field="predictions"`, `conf=0.25`, `iou=0.45`, `max_det=300`, `mask_format="mask"` and `skip_failures=True`.

- **TFLite INT8 inputs and outputs for YOLOX and YOLO9 detection. (#893)**
  `export(format="tflite", int8=True, data=..., fraction=1.0, batch=1)` creates separate normalized-box and score outputs with independent quantization scales. The backend uses sidecar `output_layout` metadata to reconstruct predictions. Missing `data` falls back to `coco8.yaml` with a warning. `libreyolo export --model <weights> --format tflite --int8 --data <yaml>` does the same from the CLI. Requires `onnx2tf[tensorflow]`; `half=True`, `dynamic=True`, other INT8 families/tasks and batch sizes other than 1 are rejected. Some internal operators may remain floating point. On 200 held-out COCO val2017 images with 100 calibration images, mAP50-95 goes from 0.453 (FP32) to 0.416 for YOLOX-s and from 0.442 to 0.367 for YOLO9-t.

- **Expanded `Results.plot()` rendering. (#897, #907)**
  Detection, masks, pose, OBB, classification top-5, points, OCR, semantic/panoptic results and other image-overlay payloads use a shared renderer. Overlay output is contiguous `HxWx3` uint8 BGR; `pil=True` requests PIL. Depth, normal, edge and albedo maps, 3D cuboids and action chunks return a PIL image by default; `pil=False` returns the array. New controls include `img`, `conf=True`, `labels=True`, `boxes=True`, `masks=True`, `probs=True`, `line_width=None`, `pil=None`, `show=False`, `save=False` and `filename=None`. `orig_img` is an `HxWx3` uint8 BGR array: in-memory and URL sources keep their decoded pixels, and local image or video files are read back from `path` on first access (#907, f4da8e89); videos and GIFs collected without `stream=True` keep no frames. In 1.5.0 `plot()` raised `NotImplementedError` for every result except edge and normal maps.

- **Class-subset and single-class detection training. (#812, #875, #838, #907)**
  `train(classes=[...])` filters supervision while preserving original class IDs and dataset `nc`/`names`; `single_cls=True` collapses retained labels to class 0, named `object`. Defaults are `classes=None`, `single_cls=False`. Both options support G0/G1 detection, including YOLO9 and RF-DETR; resuming or validating a subset-trained checkpoint inherits its saved settings, while a new run validates with its own `classes`/`single_cls` (#907, 3ce36e24). CLI train/val expose class subsets, and `libreyolo val --single-cls` evaluates G0/G1 detectors with classes merged (#907, 9d77b56b). The public OBB dataset loader can collapse classes, but model OBB training rejects `single_cls`.

- **Minimum epoch sample count. (#777)**
  `min_samples=0` (CLI `--min-samples`) adds an opt-in floor for the shared detection loader, including RF-DETR detection, segmentation and OBB. A shorter dataset is sampled with replacement; DDP rounds draws to equal rank lengths and reshuffles by epoch. The D-FINE line (D-FINE, DEIM, DEIMv2, RT-DETRv4, TinyFormer, Dome-DETR, EC and GTR detection), FOMO, V-JEPA 2, the RF-DETR, EC, GTR and YOLO-NAS pose trainers and the classification, semantic, depth and restoration loaders ignore it without a warning.

- **Class-balanced detection sampling. (#782)**
  `class_balanced=False` enables repeat-factor sampling when set to true on shared detection loaders, using per-image class occurrence, exponent `0.5` and the median positive class frequency as threshold. It combines with `min_samples` and DDP. Empty images retain weight 1; single-class collapse makes balancing uniform. Trainers bypassing the shared sampler reject enabled balancing.

- **Averaging selected training checkpoints. (#782, #900)**
  `average_best=0` defaults off; `average_best=N` writes `weights/average.pt` from up to N best-scoring snapshots. Floating tensors are averaged uniformly, and integer/boolean buffers come from the best snapshot. The pool persists for supported ordinary resume, and final validation is attempted separately.

- **An export check before epoch one. (#782)**
  `export_check=False` defaults off; enabling it writes `export_check.onnx` and fails the run if export fails. Native/ONNX raw outputs are compared at `rtol=1e-3`, `atol=1e-4` only when tensor layouts and dtypes match; otherwise the skipped comparison is logged. ONNX Runtime is required.

- **Final BatchNorm recalibration. (#782)**
  `precise_bn=0` defaults off; `precise_bn=N` consumes up to N training-loader images before final validation, preserves frozen BatchNorm and refreshes a historical best checkpoint when needed. Under DDP the budget is per participating rank before moment reduction. Models without BatchNorm are unchanged. D-FINE, DEIM, DEIMv2, RT-DETRv4, EC, Dome-DETR and GTR detection skip the final-epoch refresh and run it only on early stop or when refreshing an earlier `best.pt`.

- **Custom training fitness callbacks. (#900)**
  One callback may implement the exported `TrainFitnessCallback` protocol's `fitness(metrics)` and return a finite, higher-is-better scalar for `best.pt`, patience and checkpoint averaging. Raw metrics remain; scores use `fitness/custom` and checkpoints record `fitness_source="callback"`. Custom-fitness runs cannot resume, and an ordinary resumed run cannot add a scorer: load weights and start `resume=False`. The hook is Python-only and rejected by VLM/VLA trainers.

- **Classification loss weighting. (#841, #842, #868)**
  `cls_pw=0.0` accepts `[0,1]`, computing `n_c ** (-cls_pw)` normalized to arithmetic mean 1. Alternatively, `class_weights=True` uses `N / (C*n_c)`; its default is false, and it cannot combine with `cls_pw>0`. Supported families are ResNet, ConvNeXt, ConvNeXt V2, MobileNetV4, EfficientNetV2 and DINOv2. Weighting settings must match on resume. EfficientNetV2 and MobileNetV4 skip the shared training-option checks, so they accept `cls_pw>0` together with `class_weights=True`.

- **Classification crop and augmentation controls. (#877, #879, #881)**
  `scale=(0.5,1.0)` accepts a lower-bound float or explicit crop-area pair; `crop_pct=None` preserves the family's evaluation ratio. Python and CLI accept the new crop controls; CLI adds `auto_augment`, `erasing`, `cutmix`, `fliplr` and `flipud`. Classification CLI `mixup` now routes to batch mixing, default `0.0`, rather than detection `mixup_prob`. `flip_prob=0.5` and `flipud=0.0` control flips. A `crop_pct` override affects train/val evaluation; export retains native family preprocessing. The defaults keep the 1.5.0 training crop (`scale=(0.5, 1.0)`) and each family's evaluation ratio, and the CLI warns when `scale` or `crop_pct` is set for a detection family, which ignores them.

- **Guardless automatic local DDP. (#819, #907)**
  `model.train(device=[0,1])` and `device="0,1"` use coordinator-managed ranks without replaying an ordinary unguarded training script's top-level code. Guarded scripts and explicit `torchrun` remain supported. Callback/logger objects requiring the documented standard-pickle fallback still need a main guard. This includes the default DataLoader `workers>0`: rank worker processes do not re-run the script (#907, b034110d).

- **Opt-in `torch.compile` training. (#905, 0ce0d51c, bfad4596, 7b39ffe5; #907, 5e63bbe5)**
  `train(compile=...)` accepts `False` (default), `True` or `"default"`, `"reduce-overhead"`, `"max-autotune"` and `"max-autotune-no-cudagraphs"`; other values raise `ValueError`, and `libreyolo train compile=` exits `config_type_error` for them. The network forward and backward are compiled at the boundary CUDA-graph capture uses, including YOLO9's default PGI branch and RF-DETR detection; the loss, optimizer, EMA, validation, checkpoints and export stay eager, and checkpoints load without compilation. Only single-GPU CUDA runs compile. CPU, MPS, distributed and distillation runs, tasks without a capture boundary (including RF-DETR segmentation, pose, OBB and classification) and compiler failures train eager after a warning. `"reduce-overhead"`, `"max-autotune"` or `cuda_graph=True` replay CUDA graphs, except under gradient accumulation, which RF-DETR's defaults (`batch=4`, `nbs=16`) use. With RF-DETR's default multi-scale training, dynamic-shape compilation failed in release GPU testing and the run continued eager; the warning suggests `multi_scale=False`, which compiled (#907, 5e63bbe5). On an RTX 4090, RF-DETR nano trained 1.44x faster at batch 4 and 1.08x faster at batch 16, and YOLO9-t at batch 16 did not speed up; accuracy was not measured. Compilation takes several minutes.

- **RF-DETR multi-class pose. (#888)**
  Dataset `kpt_names`, keyed by class index or name, retains the first `len(names)` keypoint rows per class; `[]` marks a box-only class. Head resizing and checkpoints retain `num_keypoints_per_class`, and predictions pad keypoints to `kpt_shape`, zeroing box-only classes. Multiclass datasets require `names`, and at least one class must have keypoints. Default keypoint-mAP fitness does not score box-only classes.

- **Rectangular semantic training datasets. (#751)**
  `SemanticDataset` accepts `(height, width)`, adds `rescale_crop` sampling with ignore padding and supports a family-provided `photometric` transform. The shared `PolyLRScheduler` supports the semantic recipes.

- **Model-diagram authoring skill. (#837)**
  `skills/libreyolo-make-diagram/` provides architecture verification, editable SVG authoring, route checks and an interactive viewer workflow with matching SVG/PNG outputs.

### Changed

- **Output change: NumPy image inputs are read as BGR by default. (#907, d80e1627)**
  `predict()`, `track()`, exported backends, `LibreEnsemble` and `ImageLoader.load()` treat 3-channel NumPy arrays as BGR when `color_format` is `"auto"` (the default) or `"bgr"`, matching `cv2.imread()` and OpenCV frames; `color_format="rgb"` reads RGB arrays. In 1.5.0 `"auto"` meant RGB, so `model(cv2.imread(path))` saw swapped channels. PIL images, tensors, files, bytes and video files are unchanged.

- **Output change: batched arrays and tensors return one `Results` per image. (#907, 1df8cec2)**
  A 4-D NumPy array (NHWC or NCHW) or 4-D tensor is split into its images and returns a list with one `Results` each, also for a batch of one. 1.5.0 used only the first image and returned a single `Results`. `ImageLoader.load()` raises `ValueError` for a batch larger than one.

- **Output change: RF-DETR fine-tunes keep pretrained class logits when dataset class names match the checkpoint. (#907, 020f8eaf)**
  When every dataset class name matches a checkpoint class, the classification head is rebuilt from the matching rows; the released 91-column COCO head maps class names to COCO category-id columns. 1.5.0 truncated the head to `nc + 1` columns, which shifted every label on COCO-named data (coco8 fine-tune mAP 0.053 before, 0.642 after). Other datasets keep the truncate/tile resize, with a warning that the rows do not correspond to the dataset classes.

- **Output change: ONNX INT8 export keeps each family's float layers. (#907, e9743d71)**
  Unless `nodes_to_exclude` is given, the layers `model.quantize()` keeps in float stay float in ONNX INT8 export: YOLO9 `head.` and `backbone.conv0.`, RF-DETR class, box, angle, keypoint and segmentation heads, embeddings and reference points, and the listed BiRefNet/FeyNobg modules. YOLO9 INT8 scores no longer saturate at 0.5: coco8 mAP rises from 0.322 to 0.471 (FP32 0.527). Re-export INT8 models to pick this up.

- **Output change: exported MiDaS and Depth Anything V2 resize inputs bicubically. (#907, 6a33162d)**
  Their exported backends resize the `[0, 1]` float image with bicubic interpolation, as native prediction does, instead of bilinear on uint8, so their depth maps change (MiDaS ONNX had differed about 9% from `.pt`). Other depth families are unchanged.

- **Output change: EdgeCrafter pose keypoints match upstream. (#894)**
  At inference the keypoint position embedding also reaches the attention value, residual, gate input and the previous decoder layer's refinement features, as in upstream EdgeCrafter; 1.5.0 added it to queries and keys only. Released checkpoints reproduce the upstream decoder to float rounding (logits had moved by up to 2.1), and coco8-pose keypoint mAP50-95 rises from 0.186 to 0.813 (S) and from 0.438 to 0.818 (M). EC pose predictions and exports made with 1.5.0 differ from 1.6.0. Training keeps the query/key-only form.

- **Output change: YOLO-format detection and segmentation validation no longer counts a duplicate detection as a true positive. (#906, d1948c44)**
  The first prediction of each evaluation had id 0, which COCO evaluation reads as "unmatched", so the ground truth it matched stayed free and a lower-scoring duplicate of that object also counted as a true positive. Prediction ids now start at 1, as in pycocotools. At most one ground truth per evaluation was affected, so box and mask mAP and AR can fall slightly, most on small validation sets. COCO-JSON datasets and `faster_coco_eval=True` were not affected.

- **The final training epoch always validates, and `val=False` turns validation off. (#907, b9faf668, 6f038fcf, 0cc2598d)**
  With validation on, training validates every `eval_interval` epochs and after the final epoch, so runs shorter than `eval_interval` (10 for YOLO9, YOLOX, YOLOv7, D-FINE, DEIM, DEIMv2, RT-DETRv4, TinyFormer, EC detect/segment, YOLO-NAS detect, PP-YOLOE, PicoDet, RTMDet and Dome-DETR; 5 for EC pose) report metrics and write `best.pt`, and `best.pt` can come from the final epoch. Python `train(val=False)` sets `eval_interval=0` and skips all validation, including final plots and precise-BN metrics, so the run writes `last.pt` but no `best.pt`; 1.5.0 warned about `val` as an unknown key and validated anyway. `libreyolo train val=false` is honored for RF-DETR too.

- **Resume continues the saved run: its arguments, directory and checkpoint. (#907, 606144f4, a5816bc4)**
  For YOLO9 (incl. E2E and P2), YOLOX, YOLOv7, D-FINE, DEIM, DEIMv2, RT-DETR, RT-DETRv2, RT-DETRv4, EC, YOLO-NAS, PP-YOLOE, PicoDet, RTMDet, Dome-DETR, TinyFormer, FOMO, ConvNeXt, ConvNeXt V2, ResNet, MobileNetV4, EfficientNetV2, U-Net and NAFNet, `train(resume=True)` resumes the checkpoint the model was loaded from and `train(resume="path/to/last.pt")` resumes that file. Saved arguments such as `data`, `epochs`, `imgsz`, `batch`, `lr0` and `amp` are restored unless passed; `device` follows the call. A `<run>/weights/*.pt` checkpoint keeps writing into `<run>`, and `exist_ok=False` opens a new numbered run beside it. Released weights raise `ValueError` ("holds no training state") instead of `KeyError: 'epoch'`, and a finished run raises `ValueError` instead of training on. The CLI forwards only the options you set when resuming, so `libreyolo train model=<run>/weights/last.pt data=<yaml> resume=true` continues the run for YOLO9 (the CLI still requires `data`), and a missing checkpoint exits `checkpoint_not_found`. In 1.5.0 resume took the call's defaults (for YOLO9, a new 300-epoch run in a new directory) and resumed the loaded weights even when a path was given. An explicit `val=True` (CLI `val=true`) turns validation back on for a run saved with `val=False`, for these families, RF-DETR, DINOv2 and GTR (#909, 61592d7d, 65e72a16, 19b551d9).

- **RF-DETR resume restores the run's settings. (#907, 46bbff45, d19bb608, 59a347eb, 9f70b876)**
  `LibreRFDETR.train(resume=True|path)` takes the dataset, epochs, batch, lr0 and the other saved settings from the checkpoint unless passed, so `data=` is optional, and continues that run's directory; the CLI does the same, forwards only the options you set, and still requires `data`. 1.5.0 required `data=` and resumed with the signature defaults (100 epochs, batch 4, lr 1e-4), and the CLI opened a new run directory.

- **Validation during training writes to `<run>/val`. (#907, 654a17b3)**
  Every family's in-training validation writes `config.yaml`, plots and JSON inside the run folder. 1.5.0 created a `runs/val/<tag>_<time>/` directory in the working directory for each validation when plots were off.

- **Python `train()` honors `mosaic`, `fliplr` and detection `mixup`. (#907, baa54963, 073aeaab, 7a15208f)**
  `mosaic` sets `mosaic_prob`, `fliplr` sets `flip_prob`, and on non-classification models `mixup` sets `mixup_prob`, as the CLI does; on classification `mixup` stays batch MixUp. 1.5.0 ignored `mosaic` and `fliplr` with an unknown-key warning and routed detection `mixup` to the unused classification field. A call's value overrides the same setting from `cfg=`; an alias and its field with different values in one source raise `ValueError`.

- **`export(quantize=16|8|32)` selects precision. (#907, f8e12af1, 7c6d0119)**
  `16` exports FP16 (`half=True`), `8` INT8 (`int8=True`) and `32` FP32, in Python and with `libreyolo export quantize=`; other values or a conflicting `half`/`int8` raise. 1.5.0 accepted `quantize=16` silently and wrote FP32.

- **Unused export options are warned about. (#907, f8e12af1)**
  `export()` warns `Unknown <format> export arguments (ignored)` for keyword options the format's exporter does not take; 1.5.0 accepted them silently.

- **`track(conf=...)` sets the detection threshold. (#907, 220d9a72)**
  Detections below `conf` no longer reach the tracker, as with `predict(conf=)`. Without `conf` the detector keeps running at the tracker's low threshold. 1.5.0 warned about `conf` as an unknown tracker key and ignored it.

- **CLI YOLO-NAS training uses the task recipes. (#907, d6b5d27b)**
  `libreyolo train` for YOLO-NAS and PP-LiteSeg forwards only the options you set, so each YOLO-NAS task uses its Python recipe; pose gets AdamW, lr0 2e-3, weight decay 1e-6, 10 warmup epochs, 1000 epochs and AMP. 1.5.0 sent the generic CLI defaults (SGD, lr0 0.01, weight decay 5e-4, 5 warmup epochs, 300 epochs) to YOLO-NAS detection and pose training.

- **CLI exit codes follow the failure type. (#907, b5b9d406, d2c56c84, 7861400f)**
  Training failures from bad values or arguments exit 2 with `config_type_error`, `config_unknown_key` or `config_unsupported`; CUDA out-of-memory exits `cuda_oom` and missing device operators `device_not_available`; other failures stay `io_error` (exit 1). An unavailable CUDA/MPS device exits `device_not_available` instead of `model_load_failed`, an `imgsz` the model cannot run exits `invalid_imgsz`, a missing resume checkpoint exits `checkpoint_not_found` instead of `data_not_found`, and `libreyolo metadata` on an unreadable file exits `model_load_failed` instead of a traceback. 1.5.0 reported every training failure as `io_error`.

- **The CLI rejects out-of-range values. (#907, ebd26372)**
  `conf` and `iou` outside [0, 1], and `max_det`, `batch` or `epochs` below 1, exit `config_range_error` (exit 2) in predict, val, export and train; `batch=-1` still requests AutoBatch.

- **Unpublished weights fail fast, and `libreyolo models` lists only routable names. (#907, 9546891f, acef0fb1, 926d740a)**
  A weight URL answering 401, 403, 404 or 410 raises `WeightsNotPublishedError` ("No weights are published at ...") without retries. Names known to be unpublished, such as CLIP `l14`, Depth Anything V2 `g`, DINOv2 heads, EoMT `s`/`b` seg/sem and YOLOv1 `t`, explain why instead of downloading. `libreyolo models` drops names without a download route, lists known-unpublished names separately, and adds `cli_command`, `unpublished_names` and `python_class` to `--json`. It does not probe the network, so names whose repository is missing are still listed.

- **Unknown training keys suggest the close key. (#907, 6f2938e1)**
  `train(epoch=1)` warns `Unknown training config keys (ignored): ['epoch'] (did you mean 'epochs'?)` and still trains the default epochs; nothing is auto-corrected. Keys that are ecosystem arguments LibreYOLO lacks, such as `lrf`, get no suggestion.

- **Auto-converted upstream downloads use a new cache name. (#752)**
  An upstream checkpoint downloaded under its canonical name converts to `<canonical>-converted.pt` instead of `<canonical>-<canonical>.pt` (for example `LibreYOLONASs-LibreYOLONASs.pt`). Existing 1.5.0 caches convert once more on first load, and the old file stays until deleted. Other sources keep `<source stem>-<canonical>.pt`.

- **Expected optional-runtime fallbacks are quieter. (#811, #867)**
  Video output logs an H.264 fallback at INFO and caches failed probes by `(codec, width, height)` only after a later codec successfully opens the output. Missing xFormers in the depth DINOv2 layers is logged at DEBUG.

- **Package metadata and CLI text are updated. (#898, #773)**
  PyPI metadata gains keywords, classifiers and website, documentation, issue and changelog links. CLI help and status strings use plain punctuation. Export-support `since` metadata is restamped as release-line metadata; it is not a guarantee that a capability existed in v1.5.0.

- **Sponsorship links use Open Collective. (#855, #889)**
  The funding configuration, README badges and sponsorship policy point to the LibreYOLO collective.

- **Depth results carry an explicit encoding. (#850)**
  `DepthMap(..., encoding="inverse_depth")` keeps the existing default and adds `"depth"` and `"log_depth"`. Depth validation interprets the encoding before affine alignment; relative predictions do not acquire a metric-scale guarantee.

- **RF-DETR preprocessing changes detection results. (#897)**
  Detection, segmentation and OBB prediction/validation use floating-point OpenCV bilinear resize without antialiasing instead of PIL downscaling. Exported backends use the same preprocessing. Boxes, scores and validation metrics can change for the same checkpoint and input; on a 200-image COCO val2017 subset, RF-DETR-M mAP50-95 moved from 0.6195 to 0.6179. Pose retains its separate antialiased resize.

- **Classifier evaluation uses family-specific preprocessing. (#892)**
  Classification validation and INT8 calibration use the model's evaluation transform. Export metadata adds `norm_mean`, `norm_std` and `resize_mode`; exported ViT, CLIP and SigLIP2 validation uses their own normalization instead of ImageNet defaults. Legacy exports fall back to family values, so their validation scores can also change.

- **Saved classification predictions include the top five labels. (#897)**
  `predict(save=True)` and exported-backend saving use the shared result renderer, including tracking IDs. Matte saving still produces an RGBA cutout, while `plot()` provides a preview.

- **Classification augmentation can close for the final epochs. (#881)**
  `no_aug_epochs` disables `auto_augment`, `erasing`, `mixup` and `cutmix` in the final training tail while retaining crop and flips. Classification family configurations default that tail to `0`. Existing classifier helper imports remain re-exported from `data.classify_dataset` after the implementation moves to `data.augment.classify`.

- **Four detector recipes enable AMP by default. (#754, #907)**
  D-FINE, DEIM, RT-DETRv4 and YOLO-NAS detection now use `amp=True`; `amp_dtype="float16"` is unchanged. Dome-DETR keeps its FP32 default, and the new PP-YOLOE and YOLO-NAS OBB recipes also default to FP32. Resume restores a run's saved `amp` (#907, 606144f4), so a 1.5.0 FP32 run resumes in FP32.

- **YOLO9 training recipe and checkpoint geometry. (#796, #907)**
  New YOLO9 detection training runs (not YOLO9-E2E or YOLO9-P2) add a training-only PGI branch with `aux_weight=0.25`; `aux_weight=0` trains the main head only (Python, or `libreyolo train aux_weight=0` for YOLO9; #907, 3ce36e24). `max_labels` rises from 100 to 300 and SGD momentum warms from `0.8` to `0.937` over three epochs, for YOLO9, YOLO9-E2E and YOLO9-P2. Measured on YOLO9-s (coco128, batch 16, RTX 3090), peak training VRAM rises from 5.47 GB to 9.05 GB and training time by 37% compared with 1.5.0, so batch sizes that fit in 1.5.0 can run out of memory. Old single-head checkpoints resume as single-head. Unmarked checkpoints keep `letterbox_pad="topleft"`; new official conversions stamp `"center"`, and `letterbox_pad=None` inherits the checkpoint setting. Exports record `letterbox_pad`, and all exported backends, backend validation, INT8 calibration and DeepStream sidecars (`symmetric-padding=1` for center) use it; artifacts without the key stay top-left (#907, 0380a2d9, 9cc6e46b). Inference/export use the main head.

- **RF-DETR and DINOv2 use incremented training directories. (#834, #907)**
  Their Python `output_dir` default changes from `"runs/train"` to `None`, resolving to `runs/train/rfdetr_exp` and `runs/train/dinov2_exp`, with `exist_ok=False`. DINOv2's CLI default name is `dinov2_exp`. `resume=True` on a model loaded from `<run>/weights/*.pt`, or `resume="<run>/weights/last.pt"`, continues writing into that run in Python and the CLI, including multi-GPU runs and models built with `LibreRFDETR(path)`; `exist_ok=False` opens a new numbered run beside it (#907, 3ce36e24, d19bb608, 30decab6, 59a347eb, 3d814179; #908, fc06ed8c).

- **Mosaic and MixUp prefer annotated partners. (#776)**
  Mosaic partners are drawn with bounded retries in the shared YOLOX-style mosaic dataset (YOLOX, RTMDet, PicoDet, FOMO) and the YOLO9-style one (YOLO9 and its E2E/P2 variants, YOLOv7, RT-DETR); YOLO9-style MixUp does too. This applies where a family's recipe enables mosaic or MixUp. Up to 20 candidates are drawn, retaining the final draw if none have annotations. This changes the augmentation distribution for datasets containing empty images.

- **QAT disables incompatible training state. (#794, #782)**
  Quantized-model setup disables EMA and SyncBatchNorm and sets `average_best=0`, logging the changes. Ordinary floating-point training retains its requested settings.

- **Dataset-mutation hooks reject incompatible persistent workers. (#775, #881)**
  Training raises when active `close_mosaic`/`set_epoch` hooks cannot reach persistent multi-worker dataset copies. The default nonpersistent loader path is unaffected.

- **CUDA MSDA fallback offers an installation hint. (#793, #790)**
  Eager CUDA calls without an accepted accelerated provider emit one hint for `libreyolo[hub-kernels]`. `ms_deform_attn_available(value=None)` can inspect the actual tensor. `LIBREYOLO_HUB_KERNELS=0` disables Hub and its hint; Triton has a separate opt-out.

### Breaking changes

- **RGB NumPy arrays passed without `color_format` are read as BGR. (#907)**
  Code that passes `np.asarray(pil_image)` or other RGB arrays gets swapped channels.
  Migration: Pass `color_format="rgb"` for RGB arrays, or pass the PIL image; `cv2.imread()` output needs no change.

- **4-D array and tensor inputs return a list. (#907)**
  `model(batch)` returns one `Results` per image in a list, also for a batch of one.
  Migration: Index the list (`results[0]`) or pass a 3-D image.

- **Resume restores the run instead of starting from the call's defaults. (#907)**
  Resumed runs take their saved arguments and keep writing into the checkpoint's run directory; resuming released weights or a finished run raises.
  Migration: Pass the arguments you want to change (for example a larger `epochs=` to extend a finished run), pass `exist_ok=False` for a new run directory, and train without `resume` when starting from released weights.

- **Environments pinning ONNX Runtime below 1.18 no longer satisfy the ONNX extra. (#803)**
  The extra's lower bound changes from 1.16 to 1.18.
  Migration: Upgrade to `onnxruntime>=1.18.0` before installing `libreyolo[onnx]`.

- **SAM 3D Body accepts only the reviewed checkpoint/configuration asset set. (#807)**
  An explicit checkpoint path must identify `model.ckpt` beside its matching `model_config.yaml` and `LICENSE`, or the containing directory, with the pinned bytes. Arbitrary renamed or modified assets are rejected. Extra files outside the accepted snapshot inventories are rejected.
  Migration: Use automatic acquisition after installing `libreyolo[hf]` and obtaining access to the gated model, or provide the reviewed snapshot directory and pinned MHR asset on a trusted local filesystem.

- **Preprocessing corrections can invalidate saved validation baselines. (#897, #892)**
  RF-DETR non-pose resizing and exported classifier normalization change without a legacy-preprocessing compatibility flag.
  Migration: Re-run validation and recheck deployed confidence thresholds before comparing metrics or outputs with v1.5.0.

- **Default mixed precision changes four detector training recipes. (#754)**
  D-FINE, DEIM, RT-DETRv4 and YOLO-NAS detection use FP16 autocast by default.
  Migration: Pass `amp=False` to retain FP32 training.

- **New YOLO9 training runs use different defaults. (#796, #907)**
  PGI, the ground-truth cap and momentum warmup change new-run behavior.
  Migration: Use `aux_weight=0` (also `libreyolo train aux_weight=0`), `max_labels=100` and `warmup_momentum=0.937` for the former choices; the last two also apply to YOLO9-E2E and YOLO9-P2. Lower `batch` if a 1.5.0 batch size runs out of memory. Set `letterbox_pad="topleft"` when starting from a new center-stamped conversion if the old geometry is required.

- **Default RF-DETR and DINOv2 artifact paths change. (#834, #907)**
  Fresh Python runs use family-named, incremented directories; resumed runs keep writing into the checkpoint's own directory (#907).
  Migration: Update artifact-path consumers, or pass `output_dir="runs/train", exist_ok=True` to retain the old location and reuse behavior.

- **Invalid classification augmentation combinations now raise. (#881)**
  `mixup + cutmix > 1` is rejected at setup instead of silently reducing the effective CutMix probability.
  Migration: Keep classification mixing probabilities summing to at most 1.

- **QAT no longer keeps requested EMA or SyncBatchNorm active. (#794)**
  The quantized-model setup overrides both options.
  Migration: Use QAT best/last checkpoints without relying on EMA or SyncBatchNorm state; averaged fake-quant checkpoints are also disabled.

- **Custom persistent-worker loaders may now fail at mutation hooks. (#775, #881)**
  Loaders whose worker copies cannot observe scheduled dataset changes are rejected.
  Migration: Use `persistent_workers=False` for these loaders, or rebuild workers after dataset mutation.

- **CLI training errors use new codes. (#907)**
  Configuration errors exit 2 with `config_*` codes instead of `io_error` (exit 1); device, `imgsz` and missing-checkpoint failures have their own codes.
  Migration: Match the documented codes in scripts that parse `--json` errors or exit statuses.

### Fixed

- **YOLO text labels use the same geometry in training and validation. (#815, #827)**
  Finite boxes crossing an image border are clipped; boxes with no visible area, non-finite coordinates and malformed polygons are dropped. Training keeps segment rings aligned with accepted boxes and passes the configured class count to the parser, so out-of-range IDs are reported before target creation.

- **Training monitor completion counts and charts use the reported epoch. (#831)**
  `status.json` no longer adds one to the completed-epoch count, and the monitor no longer adds one to `current_epoch`, `best_epoch` or `metrics.jsonl` chart coordinates. ETA therefore includes the remaining final epoch.

- **RT-DETR weight names resolve to the right checkpoint. (#871, #850, #908, #909)**
  Size detection requires a delimiter around single-character `l` and `x` codes, and auto-download needs an RT-DETR name, so loading a missing `last.pt`, `lora.pt` or `model_xlnet.pt` no longer downloads `LibreRTDETRl.pt` or `LibreRTDETRx.pt` as in 1.5.0. `rtdetr-<size>.pt` and `LibreRTDETR-<size>.pt` download the canonical `LibreRTDETR<size>.pt`, and the r50 and r101 names now download `LibreRTDETRr50.pt` and `LibreRTDETRr101.pt` instead of the DETR checkpoints `LibreDETRr50.pt` and `LibreDETRr101.pt` (#908, 874f0c28). DINO-DETR and Deformable DETR names such as `dinodetr-r50.pt`, `dino-detr-r50.pt` and `deformable_detr-r50.pt` no longer download the DETR checkpoint either (#909, c0fd0ed9).

- **Custom RF-DETR pose checkpoints retain their names and device. (#884)**
  Checkpoint class names take precedence over legacy arguments instead of being replaced with `person`. Rebuilt GroupPose attention-mask buffers stay on the decoder device after a keypoint-schema change.

- **Skipped pose labels identify the file, line and parsing error. (#876)**
  Training and validation report malformed rows, quote at most the first five rejected lines and count the rest. Diagnostics distinguish non-numeric values from an incorrect field count and explain the expected `kpt_shape: [K, 2]` or `[K, 3]` layout.

- **Unavailable weight spellings fail with a useful alternative. (#773, #779)**
  Auto-download rejects task-suffixed FCN and Mask R-CNN names and names the hosted forms `LibreFCNr50.pt`, `LibreFCNr101.pt` and `LibreMaskRCNNr50.pt`. `lingbotvision-g` explains that no checkpoint is published and points to `s`, `b`, `l` or a local checkpoint.

- **Classifier preprocessors supply calibration arrays. (#892, #907)**
  AlexNet, VGG, ResNet, EfficientNetV2, ConvNeXt, MobileNetV4, DeiT, Swin and ViT satisfy the calibration `(CHW array, ratio)` contract, and their evaluation transforms accept the `(height, width)` size that export passes (#907, 12a2d321), so INT8 calibration no longer drops the images; non-square classification sizes raise `NotImplementedError`. DINOv2 classifier/embed calibration uses its classification pipeline instead of semantic preprocessing.

- **Rectangular fine-tunes restore their saved input canvas. (#901)**
  Loading restores `imgsz_h`/`imgsz_w`, and the live model adopts the training rectangle or clears it after a later square run. Default exports of square-native families that cannot use the rectangle (YOLOX, YOLOv7, RTMDet and PicoDet, and YOLO9 to ExecuTorch, Paddle or MNN) fall back to `max(height, width)` with a warning; explicitly requested unsupported rectangles still raise. Export CLI JSON reports the actual canvas, and tiling defaults to its long side.

- **Rectangular auxiliary inference paths use the requested size. (#901)**
  Fixes YOLOX validation ratios, TTA letterbox reversal, YOLO9-E2E default postprocessing, `InferenceProfiler`, validation preprocessors and `capture_graph(imgsz=(h,w))`. Finalized quantized `.pt` exports retain rectangular dimensions.

- **DETR-line rectangular prediction handles height and width separately. (#903)**
  RF-DETR, D-FINE, DEIM and EdgeCrafter accept `imgsz=(height, width)` in their resize paths; in 1.5.0 these calls failed with a `TypeError`. RF-DETR still checks the task-specific patch/window grid. DEIMv2 and TinyFormer give an explicit `ValueError` for rectangular predict/val requests. This does not add universal rectangular training or export.

- **Raw checkpoints retain the correct class metadata. (#897, #745)**
  RF-DETR's one-output class head converts as `nc=1` instead of receiving an 80-class record. YOLO-NAS detect/pose conversion reads `processing_params.class_names` when ordinary argument metadata is absent.

- **Converted RF-DETR checkpoints with empty `names` keep their class labels. (#906, 45d62c26, caef122d)**
  Auto-conversion of a raw RF-DETR checkpoint whose top-level `names` is empty takes labels from `args.class_names` or `hyper_parameters.class_names` when their count matches the resolved class count, and a checkpoint whose metadata identifies COCO gets the COCO-80 names. 1.5.0 labelled both `class_0`, `class_1` and so on.

- **DINOv2 resume restores training state. (#834, #907, #908)**
  `resume=` calls the trainer's resume path before continuing instead of only carrying the value in configuration, keeps the task's best score (`metrics/accuracy_top1` or `metrics/mIoU`) so the first resumed epoch no longer overwrites `best.pt`, takes the dataset, epochs, batch, lr0, imgsz and the other saved settings from the checkpoint unless passed (so `data=` is optional), and continues the checkpoint's run directory, in Python and the CLI (#907, a0222aaa, 59a347eb, 9f70b876; #908, 44829b22, fc06ed8c).

- **YOLO9 fine-tunes from COCO load at their own class count. (#907, 5c997862)**
  YOLO9-t, YOLO9-E2E-t, YOLO9-P2-t and YOLO9-P2-s models fine-tuned from COCO to another class count keep 80-wide class towers, which a fresh build at that count does not reproduce (64 wide for a 2-class YOLO9-t). Building such a checkpoint at its class count, as multi-GPU workers and `LibreYOLO(path, nb_classes=2)` do, now takes the tower width from the checkpoint, including the YOLO9-E2E one-to-one towers. In 1.5.0 these loads failed with a size mismatch, so a multi-GPU resume of such a run, or a new multi-GPU run started from its checkpoint, crashed in every worker.

- **OBB validation works with DataLoader workers on macOS and Windows. (#894, a5177119)**
  The OBB validation preprocessor recursed without end when unpickled, so spawned worker processes (the default on macOS and Windows) failed with `RecursionError` whenever `workers` was above 0, as it is by default (4). In 1.5.0 this affected RF-DETR and RT-DETRv2 OBB validation.

- **`cuda_graph=True` with gradient accumulation sums gradients correctly. (#905, 0ce0d51c)**
  Autograd adopted a replayed graph's gradient buffers as `.grad` and the next replay overwrote them, so an accumulation window stepped with twice the last micro-batch's gradient instead of the sum. Live gradients now get their own storage before each replay when accumulating. This affected every `cuda_graph=True` run with `nbs` above `batch`, including RF-DETR's defaults (`batch=4`, `nbs=16`); runs without accumulation are unchanged.

- **Loading models no longer changes `torch.compile` settings for the whole process. (#905, 0ce0d51c)**
  In 1.5.0, importing `libreyolo.models`, which every model load does, set `torch._dynamo.config.automatic_dynamic_shapes=False` and `accumulated_cache_size_limit=1024` through the vendored DINOv3 backbone, affecting any model compiled in the same process.

- **RF-DETR no longer prints a Transformers deprecation notice. (#905, 0ce0d51c)**
  The DINOv2 backbone reads `config.return_dict` instead of `config.use_return_dict`, which recent Transformers releases report as deprecated on the first prediction. Eager outputs and gradients are bitwise unchanged.

- **`track(tracker="bytetrack.yaml")` works. (#907, 462f2910)**
  The `.yaml`/`.yml` spellings of the built-in tracker names select that tracker instead of raising "Unknown tracker"; a local file with that name raises, because tracker yaml files are not read.

- **Resuming a non-SGD run without `optimizer=` works. (#907, 3ce36e24)**
  Resume uses the checkpoint's optimizer, so an AdamW run no longer rebuilds SGD and fails with `KeyError: 'momentum'`.

- **DINOv2 `train(batch=...)` is honored. (#907, 43da519b)**
  Every DINOv2 run trained at batch 4 regardless of the requested batch.

- **An ecosystem `cls` train key no longer crashes. (#907, de7807f5)**
  `train(cls=0.5)` and `cfg=` files with the `cls` loss gain are warned about as unknown keys instead of raising `TypeError: got multiple values for argument 'cls'`.

- **YOLO9 rounds `imgsz` up to a multiple of 32. (#907, eda9b46d)**
  Predict, val, export and train warn and round, for example 333 to 352, instead of failing with "Sizes of tensors must match".

- **`predict(classes=0)` and YOLO9 `imgsz=[h, w]` lists work. (#907, e72f3396, 5a40955a)**
  Native, exported-backend and ensemble predict accept a single int class id; YOLO9 predict and export accept list sizes.

- **`classes=` is applied before `max_det`. (#907, 6cef64d2)**
  In predict, TTA and exported backends, `classes=[16], max_det=1` returns the best class-16 box instead of nothing.

- **Tiling rejects `overlap_ratio` outside [0, 1). (#907, bd3be61a)**
  Values of 1 or more raise `ValueError` instead of never finishing.

- **FP16 ONNX and TorchScript exports load and predict. (#907, 321a9f93, 3be89e20)**
  YOLO9 and RF-DETR `half=True` ONNX files load in ONNX Runtime, backends cast inputs to the graph dtype, and the in-memory model is restored exactly after a half export.

- **ONNX INT8 export works with the default `dynamic=True`. (#907, 16e26385)**
  ONNX Runtime symbolic shape inference, which failed on dynamic-batch graphs, is skipped.

- **`val(device=...)` moves the model. (#907, 4a071ed1)**
  As `predict(device=...)` does, instead of failing with a mixed-device error; YOLO9 rebuilds its anchor cache after a device or dtype switch, including MPS to CPU.

- **TorchScript exports load on Apple Silicon. (#907, 32c0c4ff)**
  `device="auto"` picks CPU instead of MPS, which cannot load the traced float64 constants.

- **Quantization and QAT run on Apple Silicon. (#907, 7861400f)**
  Fake-quantized models move to CPU with a warning instead of failing on MPS.

- **Finalized fp16-remainder checkpoints return to float32 cleanly. (#907, 32a3e933)**
  Their half-width I/O hooks are removed, so export, QAT and dequantize work.

- **EfficientNetV2 and EfficientDet ONNX exports match PyTorch. (#907, 31a04e9b, 0124a09f)**
  SAME padding is baked as constants when tracing, so onnxsim no longer folds it into wrong pads; re-export existing ONNX files.

- **YOLO9 CoreML export works and letterboxes like `.pt`. (#907, 7d0869cf, 9cc6e46b)**
  Export no longer fails with `IndexError` (empty frozen anchor grid), and the CoreML backend letterboxes with the exported pad instead of stretching; a non-square coco8 image matches `.pt` with IoU 1.0.

- **Fixed-shape exports name the expected size. (#907, 01ac6b3d, ef43f7a0)**
  ONNX, TensorRT, OpenVINO and CoreML exports run at another `imgsz` raise `ValueError` with both sizes; the CLI exits `invalid_imgsz` and suggests the exported size.

- **`val(split=...)` with an empty dataset entry names the split. (#907, e5dc0225)**
  Detection, segmentation and OBB validation raise `FileNotFoundError` instead of `TypeError: PosixPath / NoneType`.

- **RF-DETR `batch=-1` fits in memory. (#907, 43ad8560)**
  Losses compute paired IoU/GIoU instead of an N x N matrix (same values), and AutoBatch probes the real loss at the largest multi-scale size, so it picks a smaller batch; on a 24 GB GPU it had estimated 10.6 GiB for a step that used more than 21 GiB.

- **Failed training setup leaves no `status.json` in the working directory. (#907, 544b44c4)**
  Failures after setup still record `state=failed` in the run folder.

- **CLI `--json` output is one JSON document. (#907, e4750317, 67b1f91e, e4afc028)**
  Third-party output (pycocotools tables, torch ONNX logs) goes to stderr, and predict failures and usage errors print JSON errors with documented codes instead of tracebacks.

- **CLI `--key value` values are not rewritten. (#907, 4e5fc889)**
  `--name show` names the run `show` instead of `--show`.

### Performance

- **Training reduces matcher transfers and optimizer launches. (#761, #762, #765, #771, #772)**
  Affected RF-DETR, D-FINE/DEIM and RT-DETR matchers separate cost building from host assignment with a depth-two pipeline. Broadcast L1 costs replace `cdist(p=1)` where applicable; YOLO9 batches loss logging transfers. Eligible CUDA Adam/AdamW construction is fused; SGD and non-CUDA parameters retain stock construction.

- **Denoising indices and EC tensors avoid repeated work. (#772)**
  D-FINE/DEIM derive denoising positive indices from known target counts and retain tensor normalizers. EC caches eligible anchor grids and projection vectors, bypassing caches for trainable parameters.

- **Hub MSDA accepts half-precision inputs. (#760, #762)**
  FP16/BF16 inputs are upcast to FP32 for the kernel and outputs are restored to the value dtype, with gradients retained through the casts.

- **In-tree Triton MSDA for eligible CUDA inference. (#784, #787, #790)**
  The provider supports FP32/FP16/BF16 when Triton is installed, rejects gradient-requiring inputs and falls back to portable attention. It does not need the `hub-kernels` extra; Hub remains preferred when installed, and `LIBREYOLO_TRITON_MSDA=0` disables Triton. On an RTX 5070 Ti the isolated kernel measured about 4x faster on RF-DETR-s shapes and about 12x on multi-level DETR shapes; RF-DETR-n end to end gained about 7%. EC pose adapts its split values to the shared slot. Provider fallback, device selection, capture handling and disable-after-failure behavior are included.

- **Training keeps PyTorch's CPU threads within the process's CPU allowance. (#905, 0ce0d51c, 888e810a, 7b39ffe5)**
  During `train()`, unless `OMP_NUM_THREADS` is set, the PyTorch thread count is lowered to the smaller of the cgroup CPU quota and the CPU affinity count, divided among local ranks, and restored afterwards; it is never raised. This stops CPU-limited containers from throttling every step: on an RTX 4090 host with a 30-core CPU quota, RF-DETR nano's default recipe went from 81 s to 9.7 s per epoch. It applies to all families on the shared trainer, not to LibreVLM or LibreVLA fine-tuning.

### Security/Licensing

- **Existing-family source and weight notices are completed. (#773, #779)**
  Notices add or clarify attribution and weight terms for LW-DETR, LingBot-Vision, face embedding/detection, SAM 3D Body, SenseNova-Vision and several existing classifier/detector families. FeyNobg mirror descriptions retain `fp16`/`fp8`; the withdrawn `nvfp4` claim is removed.

- **SAM 3D Body and MHR loading validate pinned assets. (#807)**
  SAM snapshots are keyed by immutable revisions and verify the checkpoint, configuration and license bytes. MHR acquisition checks the reviewed release archive and member identities. Integrity checks reject linked paths and compare files before and after construction; the path-based upstream constructor still requires a trusted, quiescent local filesystem.

- **Weight delivery preserves model-specific restrictions. (#753, #797, #862, #864, #851, #845, #846, #848)**
  MiDaS `s/l`, MoGe2 `s/l` and SAM1 base/large/huge route to LibreYOLO mirrors; MoGe2 `b` remains upstream. Six Dome-DETR mirrors are academic-research-only. Twelve EC `obj2coco` detect/segment/pose variants are opt-in and non-commercial; original COCO variants retain their recorded Apache-2.0 grant. DetAny3D weights are CC-BY-NC-4.0, WildDet3D retains the SAM license, and 3D-MOOD is Apache-2.0. These weight terms are separate from the library's MIT license. MiDaS is mirrored under the publisher's MIT grant.

### Dependencies & extras

- **Automatic DDP adds one core dependency. (#819)**
  `cloudpickle>=3.0.0` transports coordinator jobs. The package-wide Python requirement remains `>=3.10`.

- **The ONNX runtime floor rises. (#803)**
  `libreyolo[onnx]` now requires `onnxruntime>=1.18.0` instead of `>=1.16.0`, for LaMa's opset-21 graph.

- **New integration and language extras. (#789, #791, #780, #802, #767, #807, #908)**
  `hf` adds `huggingface_hub>=1.0.0`; `llm` adds `openai>=1.66.0`; `fiftyone` adds `fiftyone>=1.0.0` and caps `graphql-core<3.3`, whose 3.3.0 release breaks `import fiftyone` (#908, e122db89); `ground` installs `libreyolo[vlm]`; `vlm-train` adds that VLM stack and `peft>=0.17.0`. `all` gains `hf` and `llm`. FiftyOne remains separate because its headless OpenCV dependency overlaps the core `cv2` installation.

- **VLA, Marigold and Molmo2 have separate dependency stacks. (#857, #858, #860, #850, #861)**
  `vla` adds `lerobot[smolvla,diffusion,dataset]>=0.6.1` only on Python `>=3.12`. `marigold` pins `diffusers==0.38.0`, `peft==0.18.1`, `accelerate==1.13.0`, `transformers==5.4.0` and, on Linux/Windows, `bitsandbytes==0.49.2`. `molmo2` pins `transformers==4.57.1` with `einops>=0.8.0` and `accelerate>=0.26.0`. These extras are outside `all`; uv declares Molmo2 conflicts with the newer Transformers/Hub stacks, including `hf`, `vlm`, `ground`, `marigold` and `all`.

- **Some VLM families require newer Transformers than the common VLM extra floor. (#764, #788)**
  North Micro Vision checks for `transformers>=5.16.0`, and Gemma 4 for `>=5.10.0`, before loading; the shared `vlm` extra still declares `>=5.1.0`.

### Known limitations

- Detection and segmentation `metrics/precision` and `metrics/recall` (and their `(B)`/`(M)` names) hold mAP50-95 and AR100, not a precision/recall pair, and `metrics.box` has no `map`, `map50`, `map75` or `maps`, as in 1.5.0.
- Some call shapes differ from the ecosystem: `track()` returns a generator (`[0]` fails), single-image `predict()` returns a `Results` rather than a list, `show=True` is ignored for image, list and folder inputs (it works for video, streams and `track()`), display options such as `line_width` and `predict(half=True)` on `.pt` models only warn, `Results.save(filename)` works only for matte results and there is no `Results.show()` (use `plot(save=True, filename=...)` or `plot(show=True)`), and Python `export()` defaults to `dynamic=True` while the CLI defaults to `False`.
- YOLO9 and other families on the shared training configuration warn about and ignore these ecosystem training keys: `lrf`, `cos_lr`, `close_mosaic`, `deterministic`, `fraction`, `rect`, `plots`, `time`, `dropout`, `box`, `dfl`, `label_smoothing` and `overlap_mask`. `optimizer="auto"` raises `ValueError` (pass `sgd`, `adam` or `adamw`). Glob sources, `save_txt` and `save_crop` are not supported, and `Results.speed` is empty.
- Results from `stream=True`, `track()` and in-memory image inputs keep the decoded frame as `orig_img` (about 6 MB per 1080p frame; 1.5.0 kept none), so code that stores every result of a long stream or tracking run should keep only what it needs.
- CLI training of D-FINE, EC and SegFormer uses the generic `epochs=300` and `lr0=0.01` unless you set them, instead of the values their Python `train()` uses. `--dry-run` shows generic defaults for YOLO-NAS, PP-LiteSeg and GTR, although their training uses the family recipe.
- TorchScript exports are traced on CPU by default and fail when run on CUDA; export with `device=0` to trace on the GPU. Same as 1.5.0.
- Training checkpoints keep optimizer and EMA state (an RF-DETR `best.pt` is about 488 MB, and every `save_period` save adds another); `val(conf=)` is ignored by the DETR-family validators; validation on a split without labels reports mAP -1.0; RF-DETR ignores `seed=`, so its runs do not repeat.
- ONNX parity gaps, same as 1.5.0: Depth Anything V2 differs from PyTorch by about 2.5%, ZipDepth by 4% and Depth Anything 3 by 2-5%; HRNet ONNX treats the whole image as one person; BiRefNet and FeyNobg ONNX graphs contain DeformConv, which ONNX Runtime cannot run.
- Exported YOLO-NAS OBB models validate with the detection preprocessor, so their `val()` mAP is near 0; prediction is unaffected.
- GTR ONNX models failed the GPU end-to-end test for all four sizes in release testing; CPU ONNX export and prediction match PyTorch.
- `compile=True` needs a C compiler and Python headers on the training host; without them training continues uncompiled after a warning.
- Some advertised weight names have no published file, so loading them fails with "No weights are published at ...": `LibreNAFNet{s,l}-restore.pt` (`LibreNAFNetl-restore-sidd.pt` is published), `LibreDINOv2n.pt`, `LibreBiRefNett-matte.pt` (`LibreBiRefNetl-matte.pt` is published) and `LibreYOLO9P2{t,s}.pt` (`LibreYOLO9P2s-visdrone.pt` is published). FOMO weights have no download route, as in 1.5.0, and the L2CS upstream download returns 404.
- `from_fiftyone()` exports boxes only: instance masks on FiftyOne detections are not written, so an exported view trains detection, not segmentation.
- `LibreVLM("moondream-3")` does not load: the `LibreYOLO/LibreMoondream3` mirror's index names weight shards that the repository does not hold. Moondream 2 is unaffected.

### Contributors

- **François Joudelat** (fjoudelat), first-time contributor, 1 commit: training-monitor epoch numbers (#831).
- **Gordon Böer** (gboeer), first-time contributor, 29 commits: training and validating on a subset of a dataset's classes (#875), tracking over image sequences (#825), the class-count bounds check for non-OBB training and validation (#827), and RF-DETR and DINOv2 runs that no longer overwrite earlier runs (#834).
- **Javier Boix** (JBoixCampos), first-time contributor, 1 commit: DINOv2's missing-xFormers message moved to debug level (#867).
- **lwlovelmm**, first-time contributor, 1 commit: RT-DETR size detection for single-character size codes (#871).
- **massimiliano1991**, first-time contributor, 1 commit: OBB rows kept when `single_cls` collapses class ids (#838).
- **velu-97**, first-time contributor, 2 commits: classification macro precision, recall and F1 (#883).
- **Xuban Ceccon**: everything else, 550 commits.

Thanks to the people whose issues closed in this window: christuchez (#839, #870, #878, #886, #887, #899), gboeer (#808, #809, #823, #826, #828, #833), wuhaoyu010 (#872, #873, #874), thi23459112 (#756, #844), ajinkya-kulkarni (#863), ChocolatesX (#822), fjoudelat (#829), gokulkato2001 (#816), JBoixCampos (#866), MARIANOCEREDA (#830), ML-rookie (#810), tildekarthik (#805), velu-97 (#852).

### Stats

592 commits, 819 files changed, +127,443 / -3,421 lines, 105 merged pull requests (#745-#909), 51 issues closed. 136 new test modules (453 to 589). 28 new documentation pages.

```
pip install --upgrade libreyolo
```

## [1.5.0] - 2026-08-09

The largest release so far: 28 new model families, four new tasks (`edge`,
`normal`, `embed`, `mesh`), five new export formats, and torch-free ONNX
inference. 600 commits, 88 merged pull requests. Two changes move numbers you
may be comparing against v1.4.0, and one argument was removed: read **Changed**
and **Removed** before upgrading.

### Added

#### Tasks

- Four new canonical tasks, taking the task vocabulary from 13 to 17 entries
  with nothing removed: `edge`, `normal`, `embed` and `mesh`. Each ships an
  original-canvas result payload, visualization, dataset schema and filename
  suffix (`-edge`, `-normal`, `-embed`, `-mesh`). New public result types
  `EdgeMap`, `NormalMap`, `Embeddings`, `Identities` and `Meshes`; new
  validators `EdgeValidator` (ODS/OIS) and `NormalValidator` (angular error).
  Contracts in `docs/adr/`: `0013-mesh-task-contract`,
  `0014-normal-task-contract`, `0017-embed-task-contract` and
  `0018-edge-task-contract`. The embed and edge contracts first shipped as a
  second 0013 and a second 0015; they were renumbered after the release.

- `embed`: L2-normalized image and region embeddings. Ships `LibreFaceEmbedder`
  (ONNX Runtime only, `libreyolo[onnx]`), a `Gallery` / `FaceGallery` API, and
  three CLI commands: `libreyolo enroll` (build a gallery from a
  folder-per-person tree), `libreyolo compare` and its alias `libreyolo verify`
  (two-image verification by cosine similarity). `libreyolo predict` gains
  `--gallery` and `--gallery-threshold` for 1:N identification.
  `docs/adr/0015-embed-generalization` widens the task from face-only identity
  vectors to any region embedding, with `face-recognition` and `reid` as
  aliases.

- `mesh`: body mesh recovery. `LibreSAM3DBody` is available as an optional
  model gated on the `sam_3d_body` dependency; it is deliberately not exported
  from the top-level package.

#### Model families

28 new user-facing classes, exported under 29 names (`LibreModus` is an alias
of `LibreMODUS`). All are inference-only unless stated.

- **Dome-DETR** (`domedetr`), a **trainable** tiny-object detect family for
  aerial, drone and remote-sensing imagery, ported from
  [Dome-DETR](https://github.com/RicePasteM/Dome-DETR) (ACM Multimedia 2025).
  D-FINE plus DeFE (a density head), MWAS (encoder attention restricted to
  occupied windows) and PAQI (query count set by local density instead of a
  fixed 300). Sizes s/m/l at 800x800. `weights/parity_domedetr.py` reports
  `max_abs_diff == 0.0` against the six upstream checkpoints (a manual script
  that requires the upstream weights, not a CI test).

  Training is wired against upstream's full objective: the D-FINE losses plus
  DeFE density and count supervision, padded queries masked out of the
  classification terms, and per-image denoising attention masks. Upstream's
  published 160-epoch `MultiStepLR` schedule has not been reproduced, so the
  paper's AP numbers are unverified.

  Three things to know. Its advantage narrows as objects grow, so it sits
  beside D-FINE rather than replacing it. There is no COCO checkpoint upstream,
  only AI-TOD-V2 (9 classes) and VisDrone (12), so canonical filenames always
  carry a dataset suffix (`LibreDOMEDETRs-visdrone.pt`) and class names come
  from checkpoint metadata. And export is unsupported: PAQI's per-image query
  count makes a traced graph valid only for the image it was traced on, so
  `export()` raises rather than emitting one that silently returns wrong
  results. Weights are not rehosted; the upstream card claims Apache-2.0 while
  also restricting use to academic research, so they are linked upstream
  pending clarification, following the YOLO-NAS precedent. Convert them with
  `weights/convert_domedetr_weights.py`.

- **RT-DETRv2 oriented-object detection**, a second task on an existing family:
  inference for the official DOTA 1.0 `n`, `s`, `m`, `l` and `x` checkpoints,
  with strict local conversion, weight auto-download, aspect-preserving
  preprocessing, native `Results.obb` output, validation, and validated ONNX
  and TorchScript export. Checkpoints are distinguished from detect weights by
  `is_obb_state_dict`.

- **Detection**: `LibreDETR` (r50/r50dc5/r101/r101dc5 @800, bit-exact against
  the pinned facebookresearch/detr source; DC5 is recorded in the LibreYOLO
  checkpoint's `size` metadata because it changes the runtime graph without
  changing any tensor shape, so `size` is required when constructing directly),
  `LibreDeformableDETR` (r50ss/r50ssdc5/r50/r50refine/r50twostage @800, the
  portable `grid_sample` path bit-exact against upstream's pure-PyTorch
  reference), `LibreDINODETR` (r50/r50s5/swinl @800), `LibreLWDETR`
  (t/s/m/l/x @640, the architecture RF-DETR was forked from, so LibreYOLO now
  ships both the ancestor and its descendant), `LibreFasterRCNN` (n/s/m/l =
  MobileNetV3-Large 320-FPN, MobileNetV3-Large FPN, ResNet-50 FPN v1 and v2),
  `LibreMaskRCNN` (r50 @800, instance segmentation by default and detection
  from the same checkpoint), `LibreFCOS` (r50 @800), `LibreRetinaNet`
  (r50/r50v2 @800), `LibreSSD` (size `300` @300), `LibreCenterNet`
  (resdcn18/dla34 @512, legacy DCNv2 replaced by torchvision deformable
  convolution), `LibreEfficientDet` (d0-d4 at 512/640/768/896/1024).

- **Classification** at 224px: `LibreViT` (ti/s/b/l, bit-exact against the
  pinned timm AugReg checkpoints, AugReg2 for base), `LibreSwin` (t/s/b/l),
  `LibreDeiT` (t/s/b, museum tier; DeiT III and 384px variants out of scope),
  `LibreVGG` (16/19/16bn/19bn), `LibreAlexNet` (b). All use fused
  scaled-dot-product attention where applicable and respond to
  `libreyolo.kernels.attention.set_fused_attention`.

- **Semantic segmentation**: `LibreDeepLabv3` (r50/r101/mv3 @520) and
  `LibreFCN` (r50/r101 @520), both 21-class COCO-trained with VOC labels and
  bit-exact against pytorch/vision v0.26.0; and **`LibreLingBotVision`**
  (s/b/l/g @512), a **trainable** ViT family pairing self-supervised
  boundary-centric backbones with a 1x1 dense head on the linear-probing
  protocol. Sizes s/b/l are published; `g` is the 1.1B teacher and has no
  LibreYOLO-hosted checkpoint, so requesting it raises with the reason.

- **Pose**: `LibreHRNet`, top-down COCO-17 with W32 at 256x192 and W48 at
  384x288 person crops. Native heatmaps, affine crop geometry, flip testing and
  decoding are exact against the pinned MIT upstream. Full-image inference
  composes a person detector, or accepts explicit boxes or ready-made crops.

- **Depth**: `LibreMiDaS` (v2.1 Small @256, DPT-Large @384), relative inverse
  depth with no metric unit. Official release assets are downloaded from
  upstream and checksum-verified rather than rehosted, pending ADR 0006
  training-data clearance.

- **Normals**: **`LibreMoGe2`** (s/b/l @518), DINOv2 patch grid with letterbox
  preprocessing. Weights come from `Ruicheng/moge-2-*` at pinned revisions.

- **Edge**: `LibreDexiNed` (b @352) and `LibreTEED` (t @352) with native
  MIT-licensed architectures and local checkpoint converters. Upstream
  BIPED-trained checkpoints are not bundled, mirrored or auto-downloaded
  because the dataset terms are non-commercial.

- **Matte**: `LibreFeyNobg` (l @1024), BiRefNet architecture with stage 3
  deepened to 24 blocks, code and weights Apache-2.0.

- **Analysis**: `LibreMODUS` 14B-A7B, four tasks from one checkpoint
  (`detect`, `depth`, `normal`, `edge`) plus a phrase-grounding mode and
  image-conditioned `any2any()` chaining. The Apache-2.0 code port loads the
  upstream custom-term checkpoint directly or from a local directory and never
  mirrors it; BF16 plus a local-only weight-only FP8 cache.

- **Embeddings**: `LibreFaceEmbedder`, ONNX Runtime only, routed via
  `librefacerec-*` filenames. Not a `BaseModel` subclass.

- `libreyolo/models/registry.py` introduces `MODEL_GROUPS` as a public
  organizing concept (g0 flagship, g1/g2 trainable, g3 inference-only,
  g4 museum, s sibling APIs). A registered family missing from it fails
  `tests/unit/test_model_registry.py`.

#### Torch-free ONNX inference

- `import libreyolo` no longer pulls torch. Model and results names resolve
  through a lazy `__getattr__` with a matching `__dir__`; `__all__` went from
  101 to 142 names with zero removals. A new top-level `libreyolo/preprocess/`
  package provides numpy-native preprocessing for deim, deimv2, dfine, ec,
  rfdetr, rtdetr, yolo9, yolonas and yolox, so an ONNX Runtime install needs no
  torch at all. Answers discussion #711 (#737).

#### Export

- Five new formats: **`rknn`** (Rockchip, with `--name` for the target platform
  and `--verify` for PC-simulator versus ONNX Runtime parity, plus public
  `export_rknn`, `run_rknn_simulator`, `compare_rknn_outputs` and
  `verify_rknn_simulator_parity`), **`mnn`**, **`paddle`**, **`executorch`**
  and **`coreai`** (Apple Core AI, macOS only).
- `deepstream=True` on ONNX export writes DeepStream sidecar configs alongside
  the graph. It is an ONNX-only option rather than a `format=` key, and is
  mutually exclusive with `nms=True`.
- New required checkpoint sidecars: `<program>.pte.json` for ExecuTorch and
  `<model>.mnn.json` for MNN. HRNet exports carry `pose_input: "person_crop"`.

#### Serving and backends

- `TritonBackend` plus `create_triton_config` for NVIDIA Triton Inference
  Server (`docs/triton.md`), and `PaddleBackend` for Paddle Inference.

#### Training

- CUDA graph capture of the **training** step (`train(..., cuda_graph=True)` /
  `--cuda-graph`) extended from 2 families to **24**, across five tasks: detect
  (`yolo9`, `yolo9_p2`, `yolo9_e2e`, `yolox`, `yolo7`, `yolonas`, `picodet`,
  `rtmdet`, `rfdetr`, `dfine`, `deim`, `deimv2`, `rtdetr`, `rtdetrv2`,
  `rtdetrv4`, `ec`), classify (`resnet`, `convnext`, `mobilenetv4`,
  `efficientnetv2`), semantic (`segformer`, `lingbotvision`), point (`fomo`)
  and restore (`nafnet`). Measured on an RTX 5070 Ti under AMP: 3.63x (FOMO),
  2.74x (MobileNetV4), 1.99x (YOLO9-t), 1.04-1.26x for the rest; the win tracks
  how much of a step is network rather than loss, and is largest at small batch
  sizes. End to end on a real 20-epoch YOLO9-t fine-tune (406 images,
  dataloader and validation included): 428 s to 368 s, 1.16x, with identical
  mAP50-95 and per-epoch losses.

  The encoder-decoder detectors capture backbone plus encoder only, because
  their decoder sizes its denoising queries from the batch's ground-truth
  count, so its token count is not static. Most families are bit-identical to
  eager; the three documented exceptions (families whose own eager training is
  not reproducible, RTMDet's cross-level shared head convolutions, and networks
  with stochastic depth inside the captured region) are measured and
  tolerance-gated per family in
  `tests/e2e/test_cuda_graph_training_families.py`. The suite asserts capture
  actually engages per family rather than only that the run completes, which is
  what caught the DETR-line trainers routing through the eager `on_forward`
  instead of `_forward_train` while the specs were being written. See
  `docs/training_cuda_graphs.md`.

- Training from scratch (`pretrained=False`) now works for **every** g0/g1/g2
  family through a seeded `_from_scratch()` random init; previously only
  yolo9, rfdetr and dfine had a scratch path and the other families silently
  loaded the pretrained checkpoint anyway. RF-DETR now honors
  `pretrained=false`, which it previously ignored (#730).
- Rectangular (non-square) training input, e.g. `imgsz=480x640`, for the CNN
  detect families (`yolo9`, `yolo9_e2e`, `yolo9_p2`, `yolox`, `yolo7`,
  `rtmdet`, `picodet`). Transformer families and non-detect tasks raise a clear
  error, and both dimensions must divide the family stride (#649, #658).
- `amp_dtype` (`"float16"` default, `"bfloat16"`) on `TrainConfig`,
  `ValidationConfig`, and `--amp-dtype` on `train`, `val` and `profile`.
  GradScaler is skipped for bf16.
- Configurable validation caps during training: `max_det` (default 300) and
  `eval_max_det` (default `None`, preserving pycocotools maxDets behavior),
  which decouples the COCO evaluator cap from NMS.
- `val_loss=True` (still opt-in, `False` by default) extended from the `g0`
  flagships to every trainable family that can support it: detect (`yolo9`,
  `yolo9_p2`, `yolo9_e2e`, `yolonas`, `rtdetr`, `rtdetrv2`, `rtdetrv4`,
  `dfine`, `deim`, `deimv2`, `ec`, `rtmdet`, `picodet`, `yolox`, `yolo7`,
  `rfdetr`, `domedetr`), classify (`resnet`, `convnext`, `mobilenetv4`,
  `efficientnetv2`), semantic (`segformer`, `lingbotvision`, `dinov2`) and
  restore (`nafnet`). Detect, classify, semantic and restore only: segment,
  pose, obb and the dense tasks are not covered and raise. Components stay
  weighted so they sum to the reported total; denoising terms are never
  included because validation forwards without ground truth. `val_loss` moved
  from `YOLO9Config`/`RFDETRConfig` to `TrainConfig`, so a family that has not
  implemented it raises a clear error instead of ignoring the flag. FOMO
  already computed a validation loss unconditionally and now also publishes it
  under the shared `metrics/loss` keys so `libreyolo monitor` overlays it like
  every other family (`metrics/val_loss` is kept).
- Built-in Comet, ClearML, Neptune (`neptune-scale`) and DVC/DVCLive training
  loggers, with the same canonical metrics and failure-isolation contract as
  the existing TensorBoard, MLflow and Weights & Biases integrations. Neptune
  is excluded from the `all` extra because `neptune-scale` needs protobuf<7.
- A post-resize image cache point: families consuming the dataset's
  deterministic resize now cache the resized frame, which skips both decode and
  resize and is roughly an order of magnitude smaller. Caching also applies in
  the per-epoch validation loop.
- Autobatch and DDP spawn honor rectangular `imgsz` and the chosen AMP dtype
  when probing batch size.
- Training profiler coverage extended to the full trainable registry;
  `libreyolo profile infer` verified per family for g0/g1 plus g2 detect and
  point.

#### Inference

- CUDA graph capture for inference (`predict(..., cuda_graph=True)`), new in
  this release. 39 families are verified to capture and replay bit-identically
  against two probe inputs in the shared parity matrix
  (`tests/e2e/test_cuda_graph_families.py`), spanning detect, segment, pose,
  point, classify, semantic, depth, restore and matte; PP-OCR, SAM and
  SenseNova are enabled through family-specific paths with their own tests.
  Families that cannot be captured whole are split at a verified seam (Depth
  Anything 3's sky step, BiRefNet's deformable decoder, PP-OCR's recognition
  stage, SAM's prompt path, SenseNova's autoregressive generation) and the
  remainder runs eagerly with identical numbers. See `docs/cuda_graphs.md` for
  the verification protocol and why unverified families raise instead of
  falling back silently.
- Live and remote predict sources: webcams by index, RTSP and HTTP streams,
  screen capture, and `s3://` and `gs://` URLs, with `--stream`,
  `--stream-buffer`, `--vid-stride` and `--show`. Screen capture adds `mss` as
  a required dependency. See `docs/predict_sources.md`.

#### Kernels and quantization

- Library-wide kernel registry at `libreyolo/kernels/` (lifted from
  `libreyolo/quant/kernels/`), organized by purpose: `quant/simulate/`
  (fake-quant Triton, any device, STE backward), `quant/execute/`
  (finalized-only fp8 GEMM path and unpack kernels), and `attention/`.
  `LIBREYOLO_KERNELS` replaces `LIBREYOLO_QUANT_KERNELS` (still honored), and
  `libreyolo.quant.kernels` remains a working alias. See `docs/kernels.md`.
- Optional accelerated multi-scale deformable attention (`ms_deform_attn`
  slot): with `pip install libreyolo[hub-kernels]`, every
  Deformable-DETR-lineage family runs the compiled Apache-2.0 CUDA kernel from
  `kernels-community/deformable-detr` (forward and backward) instead of the
  portable `grid_sample` path: RF-DETR, LibreDeformableDETR, LibreDINO-DETR,
  LW-DETR, Grounding DINO, RT-DETR, RT-DETRv2, D-FINE (and RT-DETRv4), DEIM
  (and DEIMv2), EC and OV-DEIM. Installing the extra is the opt-in;
  `LIBREYOLO_HUB_KERNELS=0` disables it. Eager CUDA fp32 only; exports always
  keep the portable path; load or runtime failures fall back with one warning.
  The Hub artifact is pinned to an audited commit revision and a CUDA-only
  parity test (`test_hub_matches_portable_on_cuda`) gates revision bumps.
  Shapes the slot cannot express (a per-level sampling point count, or
  `method='discrete'`) also fall back. See **Changed** for the effect on
  RF-DETR outputs.
- Fused scaled-dot-product attention across the transformer families, using
  stock torch and no optional dependency. SegFormer, Depth Anything (and
  MoGe-2), BERT, Grounding DINO, SwinIR, PP-OCR, LibreViT and LibreDeiT use it
  by default. Families pinned to a byte-exact parity bar (Swin,
  LibreDINO-DETR's Swin backbone, BiRefNet, FeyNoBG, OWLv2, LW-DETR, SigLIP 2,
  ZipDepth, MobileSAM) keep manual attention by default and opt in with
  `libreyolo.kernels.attention.set_fused_attention(model)`, which trades
  byte-exact agreement with upstream for the fused kernel. Export graphs keep
  the primitive-op equation: the fallback triggers on ONNX export and on
  `torch.jit.trace`, so the TorchScript, CoreML and NCNN exporters record the
  same graph as before. Informal single-op timings on an RTX 5070 Ti under fp16
  autocast: 1.8x on Swin window attention (1.278 to 0.721 ms, 512 windows x 49
  x 384) and 3.7x on OWLv2 vision attention (6.483 to 1.735 ms, 3600 tokens x
  1024). No benchmark harness ships with these numbers; see `docs/kernels.md`
  for the shapes.
- Quantization support for the birefnet and feynobg families
  (fp16/bf16/fp8/int8/w4a16/w4a8/nvfp4/mxfp4; int2 is rejected because these
  families are inference-only and cannot heal). Pre-quantized fp16 and fp8
  LibreFeyNobg checkpoints are published on the LibreYOLO Hugging Face org,
  loadable by passing the downloaded `.pt` as the weights argument. An nvfp4
  variant was built, measured and withdrawn: no kernel path beats fp16 on these
  GEMM shapes and 4-bit noise can flip foreground selection on ambiguous
  scenes.
- Native fp8 execution tier: finalized fp8 `QuantLinear` runs on the fp8 tensor
  cores via `torch._scaled_mm` (Ada/Hopper/Blackwell); optional Triton kernels
  fuse activation conversion and the per-channel scale/bias epilogue, while
  validation-selected FeyNobg Swin stage-0 Linears use manifest-recorded
  tensorwise weight scales for a fully fused cuBLASLt epilogue. Finalized fp8
  `QuantConv2d` convolves in fp16 on cached dequantized weights, and
  fp16-remainder checkpoints get float32 I/O root hooks. On
  LibreFeyNobg/RTX 5070 Ti, fp8 is 123.1 versus 129.3 ms for batch-1 graphed
  predict and 515.4 versus 535.3 ms at batch 4, with a 275 versus 531 MB file.
- CUDA graph capture for the birefnet and feynobg families via encoder-only
  capture (the deformable decoder replays wrong under capture and stays eager;
  graphed output is bit-identical to eager). `GraphRunner` warms up on the
  capture stream so lazily-allocated cuBLASLt/cuDNN workspaces stop
  invalidating capture, and quant modules cache the calibration flag as a host
  bool (the per-forward `.item()` sync also invalidated capture).

#### Packaging, docs and tooling

- One new required runtime dependency: `mss>=9.0.1` (screen capture).
- 14 new optional extras: `stream`, `triton`, `executorch`, `coreai`, `midas`,
  `fast-eval`, `hub-kernels`, `modus`, `paddle`, `mnn`, `comet`, `clearml`,
  `neptune`, `dvclive` (with `dvc` as an alias). The `all` aggregate gained
  nine of them; `executorch`, `coreai` and `neptune` are excluded over torch-pin
  and protobuf conflicts, and `fast-eval` and `hub-kernels` are deliberately
  opt-in. A new `[tool.uv]` conflicts table declares `neptune` mutually
  exclusive with `tflite`, `litert` and `all`.
- 38 new documentation pages: 10 top-level guides (`cuda_graphs`, `deepstream`,
  `facial_recognition`, `kernels`, `libremodus`, `paddle`, `predict_sources`,
  `rknn`, `training_cuda_graphs`, `triton`), 22 provenance pages and 6 ADRs.
- Two new skills, `libreyolo-write-model-prd` and `run-rf100vl-benchmark`;
  14 existing skills updated.
- `libreyolo checks` now reports `paddlepaddle`, `x2paddle` and `mnn`.

### Changed

- **The faster-coco-eval COCO metrics backend is now the default**
  (`faster_coco_eval=True` on `ValidationConfig` and `TrainConfig`; CLI gains
  `--faster-coco-eval/--no-faster-coco-eval`, and `LIBREYOLO_FASTER_COCO_EVAL=0`
  still forces pycocotools). Decision based on measured parity across all 100
  RF100-VL test splits: 1381 of 1400 metric values bit-identical to
  pycocotools, maximum deviation 2.22e-16, headline deltas exactly 0, with
  15.6x faster evaluation overall and 56x on detection-dense datasets.
  pycocotools remains the automatic fallback when faster-coco-eval is not
  installed. The backend actually used is logged at INFO, surfaced as
  `model.last_eval_backend` after `val()` and as `COCOEvaluator.last_backend`,
  and included as `eval_backend` in the CLI JSON payload. Install with
  `pip install libreyolo[fast-eval]`.

- **YOLOX BatchNorm eps now survives the class-count rebuild.** eps=1e-3 and
  momentum=0.03 (the official YOLOX values) are applied by `LibreYOLOXModel` at
  construction rather than as a post-hoc fixup in the wrapper, so they survive
  the `_rebuild_for_new_classes()` that `train()` performs when the dataset `nc`
  differs from the checkpoint. Previously such a fine-tune trained and reported
  in-training validation at torch's default eps=1e-5 but was reloaded for
  inference at 1e-3: same tensors, different normalization. Regular-conv sizes
  barely move. Depthwise `n` has per-channel running_var small enough for eps to
  dominate: on RF100-VL `ball` the same nano checkpoint scores 0.566 mAP50-95
  evaluated at its trained eps and 0.151 after a stock reload. **Checkpoints
  trained before this fix carry eps=1e-5 semantics** and must be evaluated with
  BN eps overridden to 1e-5 (or have `sqrt((var+1e-3)/(var+1e-5))` folded into
  the BN weights) to report faithful numbers.

- **D-FINE training applies upstream's per-size multi-scale recipe** instead of
  a hardcoded `base_size_repeat=3`: n trains at fixed size, s uses 20, m 6,
  l 4, x 3. Only x matched before, so n/s/m/l now converge differently. The new
  `DFINEConfig.base_size_repeat` overrides the per-size default. DEIM still
  uses the hardcoded 3 (#675).

- **Rectangular-input results changed because they were wrong before.** Box
  coordinates, RTMDet instance-segmentation mask resizing, YOLO-NAS box and
  keypoint rescaling, and validator ground-truth rescaling now all use per-axis
  height and width instead of a single scalar. Square `imgsz` is bit-unchanged;
  any previously-run rectangular inference or validation was mis-scaled.
  YOLO-NAS now rejects rectangular `imgsz` outright rather than silently
  producing wrong numbers, and its internal resize is clamped to the canvas so
  boxes and pose keypoints scale correctly below the family resize constant
  (#649).

- **Metrics dictionaries gained keys.** `COCOEvaluator.compute()` and `val()`
  return `max_det`, `ar_max_det` and `AR_max_det`, and AR100 is recomputed
  rather than read from `coco_eval.stats[8]`. FOMO validation gained
  `metrics/loss` and `metrics/loss/ce` as aliases of the existing
  `metrics/val_loss`. Values at default settings are unchanged, but anything
  iterating metric keys (loggers, monitor overlays, CSV headers) sees new
  columns. Setting `eval_max_det` to anything other than 100 bypasses
  `summarize()` and recomputes all 12 stats at the requested cap, which moves
  every COCO number relative to v1.4.0.

- **`YOLO9.train(seed=N)` seeds before the class-head rebuild** rather than
  after, so a seeded run against a dataset whose class count differs from the
  checkpoint's starts from a different head initialization than v1.4.0.

- **With `libreyolo[hub-kernels]` installed on CUDA, RF-DETR and the other
  deformable-attention families now actually use the native MS-deform-attn
  kernel.** v1.4.0 gated it behind a condition RF-DETR never took, so the
  kernel never ran. Forward outputs now come from the compiled binary rather
  than the portable PyTorch path, so predictions and metrics can shift at float
  tolerance. Stock installs are unaffected.

- **`libreyolo predict` source handling.** Sources are classified before path
  existence is checked, so webcam indices and RTSP/stream URLs no longer fail
  as "Source not found"; remote prefixes now include `s3://` and `gs://`; and
  live sources implicitly enable streaming, which changes the JSON output shape
  to one record per frame. The CLI also filters all predict kwargs against the
  model's `__call__` signature, so an option a family does not accept is now
  dropped rather than raising `TypeError`.

- **`save_json=True`** (opt-in, off by default) now writes the COCO results
  JSON even when zero detections were accumulated, and writes it before
  `loadRes` mutates the result dicts, so on-disk entries no longer carry the
  `id`/`area`/`segmentation` fields pycocotools injected. The logged path is
  absolute.

- **ONNX pose export output naming.** `rfdetr-pose` (3 output tensors) and
  `yolonas-pose` (4) were previously misread as segmentation by an output-count
  heuristic, so the exported graph could carry segmentation output names.
  Re-exporting those two models now yields differently named outputs; existing
  `.onnx` files on disk are untouched.

- **On a torch-free install**, results containers hold numpy arrays instead of
  `torch.Tensor` and NMS runs through a numpy implementation, so `.boxes.data`
  returns a different type and tie-breaking may not match torchvision exactly.
  With torch installed, behavior is byte-for-byte unchanged.

- **`ValidationConfig` and `TrainConfig` validate more at construction.**
  `TrainConfig` gained a `__post_init__` where v1.4.0 had none, and both now
  raise `ValueError` for invalid `max_det`, `eval_max_det`, `edge_max_dist`,
  `edge_thresholds` and malformed `imgsz`. `TrainConfig.imgsz` widened to
  `int | tuple | list | str`; `ValidationConfig.imgsz` to `int | tuple` only.
  `ValidationConfig` serialization gained an `edge_thresholds` key, which
  breaks strict `ValidationConfig(**dump)` round-trips from a v1.4.0 dump.
  `libreyolo val` now autocasts with the configured `amp_dtype` instead of a
  bare fp16 autocast (the default preserves v1.4.0 behavior).

- **`ClassifyValidator`** gained an explicit `__init__` with a keyword-only
  `loss_adapter` and `ValidationLossMixin` in its MRO, and `_num_classes` is
  now the model's head width rather than the folder count, so confusion
  matrices sized from it change shape on an ImageNet subset.
  `BaseValidator._run_validation` calls a new `_update_batch_metrics` hook on
  the raw forward output; third-party validator subclasses inherit that call
  site.

- **CLI weight-name resolution** for families that require a task suffix now
  yields the suffixed filename (`segformer-b0` resolves to
  `LibreSegformerb0-sem.pt`), which fixes 404s but changes the mapping for any
  caller that hardcoded the old unsuffixed name.

- **The LICENSE no longer claims published weights are MIT or Apache-2.0.** It
  now states that weights licenses vary, that some are non-commercial or
  otherwise restricted, and that the repository's MIT License does not extend
  to them. Choosing a model means choosing its license.

- The pytest marker `experimental_backend` was renamed `extended_backend`, and
  `general_nightly` now means "curated native inference checks in the default
  nightly" rather than "broad nightly inference checks across all model
  families".

### Removed

These require a code change when upgrading from v1.4.0. No public model class
or function was removed: `__all__` grew from 101 to 142 names with zero
removals.

- **`allow_experimental=True` is gone from every `.train()` gate**, together
  with the `ddp_aware(experimental_key=...)` mechanism. EC, RTMDet, PicoDet and
  FOMO training and export previously required it. **Migration: delete the
  argument.** There is no deprecation shim; a call that still passes it raises
  `TypeError`.
- **`BaseModel.EXPERIMENTAL_WEIGHT_FILENAMES` is gone.** Subclasses that
  declared the frozenset no longer emit a preview-checkpoint warning.
  `get_download_notice()` survives as a hook and is still overridden by midas,
  segformer and yolo9_p2; only the base implementation returns `None`.
- **The export support tier `"experimental"` is gone.** `Tier` is now
  `Literal["validated", "available", "blocked"]` and `BaseExporter` no longer
  emits a `RuntimeWarning` for it. **Migration: code branching on the string
  `"experimental"` should use `"available"`.**
- **`pretrained=false` combined with `resume` now raises**
  `ValueError("pretrained=False cannot be combined with resume.")` instead of
  proceeding incoherently.
- **CLI `--imgsz` changed from int to str** on `predict`, `train` and `val` so
  it can accept `480x640` (the comma form still works, and `train`'s default is
  now the string `"640"`). Typing `--imgsz 640` on the command line is
  unaffected, as is `model.predict(imgsz=640)`; only code calling the CLI
  command functions directly in Python needs to pass a string. `export --imgsz`
  was already a string and `profile` is unchanged.
- **Checkpoint schema:** `imgsz` is no longer square-only. Rectangular
  checkpoints keep a scalar `imgsz = max(imgsz_h, imgsz_w)` for legacy readers
  and dual-write `imgsz_h`/`imgsz_w`; readers that understand the rectangular
  fields should prefer them.

### Fixed

#### Data loss and corruption

- Auto-converting an upstream checkpoint wrote the new `.pt` in place, so a
  crash, kill or full disk mid-save left a permanently unloadable truncated
  file. The write is now staged and atomically renamed (#740).
- Auto-conversion rewrote the checkpoint through a 0600 temp file, so a
  group- or world-readable shared weights file silently became owner-only after
  the first conversion. The original file mode is preserved (#740).
- Interrupted weight downloads could resume against a changed remote file and
  silently produce corrupt weights, and two concurrent processes could clobber
  the same download. Downloads now record an ETag/Last-Modified validator for
  `If-Range` resume and take a cross-process file lock (#644).
- If quantization calibration failed part-way, the model was left half-swapped
  with partially written observer ranges. Failure now rolls back to the
  original float modules (#656).

#### Silently wrong results

- Non-strict checkpoint loads (families with `_strict_loading() == False`, for
  example YOLOX) accepted a partially matching checkpoint in silence and then
  predicted with freshly initialized tensors for the dropped keys. Loads now
  warn with the counts and first names of missing and unexpected keys; healthy
  loads stay silent and full key lists are available at DEBUG. YOLO-NAS's
  custom loader bypassed that logging and now routes through it (#707).
- `LibreDINOv2` would claim it could load a LingBot-Vision checkpoint (their
  state dicts look alike) and silently load the wrong model. Rejection is now
  bidirectional, using the RoPE buffer as discriminator (#642).
- PicoDet passed the canvas size with height and width swapped, so boxes were
  clipped against the wrong axis; RTMDet segmentation resized masks to a square
  derived from width only, distorting masks and inflating memory at wide aspect
  ratios (#649).
- Faster R-CNN ONNX exports placed boxes wrong on non-square images: export
  forced a fixed square input while the graph does its own aspect-preserving
  resize, and the backend applied a single wrong inverse scale (#685).
- The Triton backend derived output ordering from `config.pbtxt` rather than
  server metadata, so when the two disagreed results were silently mapped to
  the wrong tensors (#721).
- SenseNova CUDA-graph inference returned wrong results when two different
  image packings produced the same token count, reusing stale position ids and
  `cu_seqlens`. Mismatched packings now run eagerly (#714).
- An exported surface-normal / MoGe-2 model run on an image whose aspect ratio
  differed from the fixed export canvas silently stretched the image and
  produced wrong normal directions. It now raises and points at the `.pt`
  model (#660).
- LW-DETR could return fewer detections than `max_det` and drop real ones,
  because top-K ran over all 91 head columns and unmapped COCO ids were
  discarded afterwards. Unmapped columns are now sliced out before top-K in
  both native and exported decode (#676).
- EfficientDet fine-tuned checkpoints with a different class count failed to
  load because the head was rebuilt at the wrong width, and 80-class custom
  models were wrongly remapped through the sparse COCO-90 label table (#709).
- 3D body-mesh renders looked like a flat silhouette because normals mixed
  pixel coordinates with metres, shading all triangles identically (#659).
- Quantizing matte models (BiRefNet family) produced broken results:
  training-only supervision heads left uncalibrated observers in the manifest,
  and deformable-conv weight containers were never quantized while
  finalization stripped the weights they read (#657).
- `dequantize_model` crashed with `StopIteration` on a bias-free quantized
  Linear, and a calibration batch that raised left all observers permanently
  active so every later forward kept widening quantization ranges (#656).
- RF-DETR validation-loss components were logged unweighted, so they did not
  sum to the reported total (#672).

#### Training reliability

- CUDA graph capture no longer races DataLoader pin-memory threads: training
  and inference/validation capture run with
  `capture_error_mode="thread_local"`, so a `cudaHostAlloc` from a pin-memory
  thread staging the next batch can no longer invalidate the capture and poison
  that thread. Previously the run died with "AcceleratorError ... in pin memory
  thread"; observed twice on an RF100-VL campaign (#681).
- CUDA-graph training warm-up ran extra forward passes that advanced BatchNorm
  running stats beyond one eager step, so validation, EMA and saved checkpoints
  drifted from an equivalent eager run. Buffers are snapshotted and restored
  around capture (#671).
- Graphed validation could silently lose an epoch's validation and ran 2.4x
  slower than eager, because capture raced pin-memory threads mid-loop and was
  retried with full warmup on every later batch after failing. Capture now
  happens once before the loop, shape misses run eager, and one failure latches
  permanent eager fallback (#677).
- CUDA graphs were captured and replayed on the wrong device, so a model on
  `cuda:1` silently fell back to eager, and a cached graph kept pointing at
  freed memory after quantize/dequantize/device changes (#645).
- A thread race could permanently leave an internal subclass installed as
  `torch.cuda.CUDAGraph` for the rest of the process when two captures
  overlapped. The swap is now lock-serialized (#681).
- CUDA-graph training could die with an out-of-memory error while snapshotting
  BatchNorm buffers just before capture; that allocation now sits inside the
  capture guard so the run falls back to eager instead of crashing (#716).
- Training on a YOLO-format dataset crashed when `imgsz` was a rectangular
  tuple, and `imgsz` input was never sanitized (#658).
- `LibreDINOv2.train(device=...)` crashed with "got multiple values for keyword
  argument 'device'" (#724).
- D-FINE, DEIM and EC-Pose GO-LSD training did roughly 1,200 GPU-to-CPU syncs
  per step building the matched-index union, stalling the GPU. One batched
  transfer now does the same work with identical numerics (#726).
- SwinIR kept its channel mean on CPU and rebuilt its attention mask on CPU on
  every call, forcing device transfers and repeated CPU work per inference
  (#714).

#### Weights and model resolution

- D-FINE, DEIM, DEIMv2 and EC refused to auto-download weights when given a
  plain weight name, raising `FileNotFoundError` instead of fetching. A
  genuinely failing download reports the real reason again (#738).
- CLI names for CLIP, SigLIP2, DepthAnything, ZipDepth and FOMO resolved to
  weight filenames missing their task suffix, so auto-download pointed at
  nonexistent files and 404'd; DINOv2 got no CLI aliases because lazy
  registration ran too late (#643). The same 404 class affected segformer,
  pidnet, eomt and lingbotvision default-task names (#642).
- The CLI's model-name lookup only saw eagerly registered classes plus RF-DETR,
  so lazily registered families could not be resolved by name (#736).
- Dome-DETR's weight-download hook answered for other families' filenames, so
  auto-downloading `LibreTEEDt-edge.pt` and `LibreDexiNedb-edge.pt` failed with
  a Dome-DETR error. A bare `LibreDOMEDETRs.pt` retried a nonexistent repo three
  times and ended in a generic "file not found"; it now fails immediately and
  names the valid suffixed alternatives (#729).
- Requesting `lingbotvision-g`, which has no published checkpoint, produced an
  HTTP failure against a repository that does not exist. It now raises with the
  reason and names the published sizes.

#### Export

- TorchScript, CoreML and NCNN exports embedded
  `aten::scaled_dot_product_attention` because the manual-attention fallback
  only checked for ONNX export. Traced exports now use the primitive-op
  attention path they were validated with (#713).
- DeepStream detection configs pointed `model-engine-file` at `<onnx>.engine`
  while DeepStream-Yolo writes `model_b<N>_gpu0_<mode>.engine`, so every launch
  rebuilt the TensorRT engine from scratch instead of reusing the cache (#728).
- Further DeepStream contract bugs: `deepstream=True` was silently accepted for
  non-ONNX formats; raw-tensor tasks (pose, depth, restoration) had their
  outputs collapsed into one tensor so apps could not decode them;
  aspect-ratio and padding keys were missing for classify; YOLO-NAS pose got
  detection's RGB and centered-pad preprocessing; the unsupported-task error
  listed a stale hardcoded task list; and a config was emitted for
  `depth_anything3`, which has no export implementation at all (#728).
- An RKNN export that failed parity verification still left the `.rknn` model
  and metadata at the final path, so automation could deploy a model that
  failed accuracy checks. The "requires Linux x86_64" guard also passed on
  Linux ARM. Re-exporting left stale `.parity.json` sidecars, and publish was
  not fully transactional (#723).
- Mask R-CNN ONNX export from a CUDA model crashed on a device mismatch because
  mask-pasting helpers created CPU tensors (#709).
- The Hub-hosted deformable-attention kernel failed to load under current
  `kernels` releases, so the accelerated path was unavailable (#724), and
  RF-DETR never reached the kernel slot at all because of a condition it always
  fails (#712).

#### CLI, predict and tasks

- `predict(..., classes=[0])` crashed with `ModuleNotFoundError` on a
  torch-free install because the class filter and the mask and keypoint
  wrapping still called torch (#737).
- `libreyolo predict` forwarded CLI options that a backend or model does not
  accept, raising `TypeError` (#721).
- Predicting on a list of in-memory images with `LibreEnsemble` gave every
  result the same save name, so `save=True` overwrote all outputs with the last
  image (#717).
- HRNet pose prediction did not accept a list of images, and the model
  inventory emitted tuple image sizes that broke JSON round-tripping (#709).
- MiDaS depth on extreme aspect-ratio images could resize a side to zero pixels
  and crash (#709).
- RT-DETRv2 `train()` raised a confusing `AttributeError` when `task` was unset
  instead of the intended OBB-unsupported error; predict and val raised
  `AttributeError` picking a preprocessor when the backend had no `task`
  attribute; and the OBB train guard hid `train()`'s real signature and
  docstring from help and introspection (#733).
- Embedding and gallery bugs: enroll wrongly enrolled every detected face
  instead of the most prominent one, breaking multi-face reference photos;
  `threshold=` was silently ignored on non-embed models; matching wrongly
  required a gallery fingerprint; and zero-row embedding payloads broke the
  dimension check (#661).
- Face recognition: enrolling into an existing gallery through a different
  model silently appended vectors that could never match, and a video source
  fell through to the image path and errored in `ImageLoader`. Passing
  `face_boxes` with a video source raised `RuntimeError` on every frame
  (#654).
- Mesh: passing `person_boxes` with a video source silently dropped the boxes
  and then raised a nonsensical error asking for `person_boxes`; a model
  constructed with `device="cpu"` on a GPU machine was silently forced onto the
  GPU and then crashed; `track()` produced garbage instead of refusing; a
  missing upstream `.faces` attribute raised `AttributeError`; and body-only
  inference crashed with a `KeyError` because hand parameters were assumed
  always present (#659).
- `imgsz` handling was duplicated and inconsistent across CLI, dataset,
  training and export. One shared normalizer now backs every entry point, the
  CLI rejects garbage values with a clear error instead of a raw traceback,
  `val` accepts `HxW`, rectangular training is rejected where it does not work,
  and tiled inference no longer silently accepts a rectangular `imgsz` it
  cannot use (#649, #658).
- Validating a classification model against a WNID/synset ImageFolder that is a
  subset of ImageNet-1k no longer raises; labels map through the canonical timm
  synset index.
- Depth Anything V2's `train()` told users to fine-tune upstream and convert,
  which does not actually work. The error now says training is unsupported and
  points to the pretrained checkpoints and the converter (#641).

### Contributors

- **juni3227**, first-time contributor: rectangular input resolution for the
  convolution-based detectors, and a fix for training with YOLO-format datasets
  at rectangular model sizes (#649, #658).
- **Xuban Ceccon**: everything else.

Thanks to the people whose issues closed in this window: juni3227 (#631, #652),
Octoslav (#542), kaiwen0901 (#484), JPABotermans (#455).

### Stats

600 commits, 902 files changed, +125,701 / -3,315 lines, 88 merged pull
requests (#639-#740), 8 issues closed. 174 new test modules (279 to 453,
+62%). 38 new documentation pages.

```
pip install --upgrade libreyolo
```

## [1.4.0] - 2026-07-24

LibreYOLO v1.4.0: 15 new model families, 3 new tasks (panoptic, matte, OCR), a quantization stack, two new trackers, and a multi-GPU training correctness overhaul.

### Added

- New model families:
  - LibreSegformer (SegFormer), semantic segmentation, sizes b0-b5 at 512px (b5 640px); code Apache-2.0, converted NVIDIA ADE20K weights non-commercial with a pre-download license notice (#589)
  - LibreSwinIR, x4 super-resolution (restore task), sizes s/m/l, Apache-2.0 code and weights (#571)
  - LibreRealESRGAN, super-resolution, sizes x4/x2 (RRDBNet) and x4t (compact SRVGG) (#549)
  - LibreBiRefNet, background removal with the new matte task, sizes t/l at 1024px; the t (lite) weights are not yet rehosted pending license confirmation (#549)
  - LibreZipDepth, depth, sizes b and bnpu (NPU-friendly decoder), 384px, MIT (#562)
  - LibreDepthAnything3, depth, size l at 504px, Apache-2.0; separate family from LibreDepthAnythingV2 (#577)
  - LibrePPOCR (PP-OCRv5), text detection + recognition with the new ocr task, sizes t/l at 960px, inference and validation only (#575, #587)
  - LibreSigLIP2, open-vocabulary zero-shot classification, sizes b16/so400m, native torch, inference only (#546)
  - LibreYOLO1, a YOLOv1 museum family, detect, sizes t/b, VOC 20 classes, fixed 448px; pretrained weights ship for b only (the tiny-yolov1 weights are lost upstream) (#549)
  - LibreSAM3 (SAM 3), promptable segmentation, size large at 1008px, transformers-backed; weights gated on Hugging Face under the Meta custom SAM License (#576)
  - LibreEdgeTAM, promptable segmentation, size edge at 1024px, image inference only, Apache-2.0 (#602)
  - LibrePicoSAM3, native 96px promptable ROI segmentation, ONNX-only export (#585)
  - LibreOMDetTurbo, open-vocabulary detection, size t, transformers-backed (#600)
  - LibreOVDEIM, open-vocabulary detection, sizes s/m/l, native NMS-free port via LibreOpenVocab("ov-deim"); code Apache-2.0, weights CC BY-NC 4.0, licensing confirmed by the upstream author (#607)
  - LibreSenseNovaVision, 7B unified multimodal checkpoint serving 7 tasks; weights CC BY-NC 4.0 non-commercial; not yet in __all__, the model inventory, CLI or UI (#618)
- Three new tasks: panoptic, matte, ocr, with result types PanopticSegmentation, Matte, OCRRegions and validators PanopticValidator (+ PanopticQuality), MatteValidator, OCRValidator (#557, #560, #549, #575)
- EoMT instance segmentation and panoptic: sizes s/b/l, 640px, new 1280 weight variant, panoptic checkpoints for s/b/l (#553, #557, #560)
- RTMDet-Ins instance segmentation, inference and validation, sizes t/s/m/l/x (training not implemented) (#572)
- D-FINE segmentation with published seg weights and automatic detect-to-segment transfer in CLI train (#537)
- NAFNet SIDD denoise weight variant (LibreNAFNetl-restore-sidd, l size only) (#549)
- Quantization subsystem: libreyolo quantize CLI and model.quantize()/quant_info()/dequantize()/save(); recipes fp16/bf16/fp8/int8/w4a16/w4a8/nvfp4/mxfp4/int2 (research); QAT/QAD via train() on quantized checkpoints; supported families yolo9 and rfdetr; in-tree Triton kernels with a pluggable registry and LIBREYOLO_QUANT_KERNELS override (#619, #623)
- BoT-SORT tracker (model.track(tracker="botsort"), BoTSortTracker/BoTSortConfig exported top-level) (#621)
- Deep OC-SORT ReID tracker with an OSNet-AIN embedder auto-downloaded from LibreYOLO/LibreReID-osnet; custom embedder callables supported (#580)
- YOLOv7 training (SimOTA loss); the family was inference-only in v1.3.1 (#538)
- LoRA fine-tuning extended to D-FINE, DEIM, DEIMv2, RT-DETR v1/v2/v4, EC and ConvNeXt; adapters merged on export (#622)
- DINOv2 foundation-teacher distillation (distill_model="dinov2", feat_mse loss, distill_normalize knob; yolo9 backbones) (#534)
- Test-time augmentation for semantic (PIDNet, SegFormer, EoMT, DINOv2) and panoptic (EoMT) segmentation (#601, #608)
- Multi-class keypoint training for YOLO-NAS pose (#530)
- Augmentations: classification auto_augment/erasing/mixup/cutmix, copy-paste for segmentation, perspective and flipud, rot90 for OBB, vflip+rot90 for restore, HSV jitter for semantic (#532)
- Declarative augmentation spec (libreyolo/data/augment/spec.py): a per-family used/mosaic-gated/ignored matrix for every TrainConfig augmentation knob, pinned to the real pipelines by tests; the CLI now warns for every family when an explicitly-set training parameter is ignored (previously RF-DETR only), and training warns when mixup_prob is set with mosaic_prob=0 in the mosaic-gated pipelines (#635)
- Spawn-path multi-GPU training for ResNet, ConvNeXt, EfficientNetV2, MobileNetV4 and NAFNet (#567)
- Canonical export-support matrix with validated/available/blocked tiers, docs page and ADR 0011 (#578, #587)
- TFLite inference backend (LibreYOLO("model.tflite") via ai-edge-litert, Python >= 3.12) (#587)
- "litert" export alias for tflite and libreyolo[litert] extra (#563)
- Semantic, depth and point export unblocked (PIDNet, FOMO, ZipDepth, Depth Anything V2 under a fixed-resolution batch-1 depth contract) (#562, #578, #587)
- CLI: enriched libreyolo models, libreyolo formats --family/--task, libreyolo info export_support, libreyolo predict --json ocr array (#578, #587, #575)
- UI support for gaze, panoptic and open-vocabulary models; non-downloadable models greyed out (#579)
- New optional extras: sensenova, siglip2, siglip2-convert, litert; timm added to sam and openvocab extras (#618, #546, #563, #602, #600)

### Changed

- D-FINE and RT-DETRv4 now evaluate and predict at sizes other than the native 640; v1.3.1 crashed at any non-native imgsz. Known residual: rectangular sizes with the same token count as the native size still reuse a wrong-aspect embedding. DEIM, DEIMv2, EC, RT-DETR and RT-DETRv2 get the same dynamic eval-size support via per-shape regenerated embeddings/anchors (#541, #630)
- PicoDet fine-tune defaults: lr0 0.1 -> 0.01, warmup_lr_start 0.01 -> 0.001; the old default destroyed COCO-pretrained weights (coco128 fine-tune 0.40 -> 0.14 before vs 0.40 -> 0.49 after) (#568)
- DEIM fine-tune defaults: lr0 4e-4 -> 1e-4, min_lr_ratio 0.5 -> 0.05; RT-DETRv4 inherits the min_lr_ratio change; pass the old values to reproduce the upstream COCO recipe (#622)
- DEIMv2-n flat_epochs 7800 -> 78 (iteration count misplaced as epochs; LR schedule shape changes) (#622)
- AdamW no longer applies weight decay to BatchNorm/bias parameter groups in the base trainer (#568)
- Semantic segmentation training applies HSV jitter by default (trained mIoU moves for PIDNet, DINOv2-semantic, RF-DETR-semantic) (#532)
- Restore training adds coupled vertical flip and rot90 (NAFNet training results move) (#532)
- SyncBatchNorm defaults on under multi-GPU DDP for YOLO9, YOLOX, YOLOv7, YOLO-NAS, PicoDet, RTMDet and FOMO (#531, #538, #567)
- DDP now shards correctly for DEIM, D-FINE and YOLO-NAS-pose (previously every rank trained the full dataset at the full batch), and loss normalizers are globally all-reduced to match single-GPU gradients (#605, #567)
- New DDP hard errors: non-divisible global batch, batch < 1 after AutoBatch, and non-sharding custom loaders all raise at setup (#605)
- model.train(profile=True) keeps training after the profiled window; profile_then_stop=True restores the old stop behavior (#590)
- Semantic and panoptic val/predict accept augment=True (previously raised) (#601, #608)
- YOLO-NAS multi-class pose checkpoints load with their real class count and return real class ids (previously forced to single-class person) (#530)
- Export gated by the support matrix: blocked combinations raise up front;
  callable combinations proceed without blanket warnings, with validation
  context recorded in the generated support documentation (#578, #587)
- RF-DETR imgsz validated early in predict/val/export with suggested valid sizes (#551)
- EC training config augmentation defaults zeroed to match the trainer's actual pass-through path (executed training unchanged) (#551)
- libreyolo models --json schema changed (task-suffixed cli_names, new keys); libreyolo formats/info JSON gained keys (#578)
- Checkpoints using the new task strings or finalized quant state are not loadable by v1.3.1 (#619, #575, #557)

### Removed

- libreyolo/models/omdet_turbo/ native graph (unreachable dead code at v1.3.1); replaced by the transformers-based LibreOMDetTurbo (#600)
- broadcast_ema_buffers internal helper (unused) (#567)
- No public API deprecations were added or removed; pre-existing deprecated aliases still warn

### Fixed

- libreyolo[openvocab] now installs ftfy and regex, required by OV-DEIM's CLIP prompt tokenizer at predict time; a clean openvocab-only install previously failed on the first prediction (#636)
- Results and LibreEoMT keep full v1.3 positional-argument compatibility: new v1.4 parameters (panoptic/matte/ocr/restore_scale; num_queries) moved after the complete v1.3 signatures, with compatibility tests (#636)
- Export never mutates the live model before the request is accepted: LoRA adapters are folded (and finalized int8 models re-prepared) only after format lookup, option preflight, and parameter resolution; quantized format='pt' export folds adapters on the checkpoint copy, leaving the live model trainable (#636)
- RTMDet fine-tune collapse from missing head init (~196,000x loss shock on re-heading; nc=1 rebuild 0.26 -> 0.709 mAP50-95) (#568)
- PicoDet/RTMDet AMP training crashes/NaN on CUDA (fp32 loss under AMP, SimOTA BCE outside autocast) (#568, #551)
- Pose validation under DDP: per-rank file clobbering and collective deadlock (#605)
- YOLO9 multi-GPU convergence degradation from per-rank BatchNorm stats (#531)
- DDP loss under-scaling on sparse batches for PicoDet/RTMDet (#567)
- Segmentation training RAM exhaustion on COCO-scale datasets with multiple workers (uint8 variable-length masks) (#529)
- profile=True silently truncating runs and corrupting resume state; stale stop flag on trainer reuse (#590)
- Atomic weight downloads (.part staging, Content-Length verification) (#587)
- Gaze face detection on OpenCV 5 (YuNet detector added) (#587)
- Depth models crashing on video input (#562)
- libreyolo models advertising names the factory refused to load (#600)
- OMDet-Turbo ignoring iou= (#600)
- RF-DETR loud warning on class-count head reinit; rfdetr accepted by the distillation config (#628)
- Security: NAFNet arch peek switched to torch.load(weights_only=True) (#550, #559)
- YOLOv1 decode guards survive python -O; batched predict loops per image (#550)
- D-FINE seg parity with ONNX/TensorRT; seg training auto-downloads published weights; tiled inference rejects segment models loudly (#537)
- YOLOv7 training color-space and fp16 overflow bugs (fine-tune mAP50 0.0 -> 0.92) (#538)
- YOLOX SimOTA crash when no anchor matches any ground truth (#538)
- SegFormer bit-exact reference parity, re-head init, hsv_prob actually applied (#589)
- Panoptic Quality crowd-region under-counting and bounds guards (#560)
- EoMT panoptic checkpoints validate instead of crashing val() (#553)
- Quantization: calibration device mismatch; NVFP4/MXFP4 scale buffers protected from fp16 cast (#619, #623)
- Deep OC-SORT respects the requested device (#587)
- Concurrent SwinIR tiling race (ContextVar) (#587)
- OV-DEIM device-switch crash on cached text features (#607)
- DINOv2 distillation teacher border cropping at non-14-multiple sizes (#534)
- OCR validator optimal one-to-one assignment (#575)
- Depth Anything 3 per-image sky quantile (#581)
- RTMDet-Ins box clamping (#581)
- Video writer sized from output frames; matte overlays on video (#549)
- SenseNova 16 GiB loading and task-state leaks (#618)
- SAM 3 text-prompt threshold semantics (#576)
- Classification square_resize + augment now raises; SigLIP2 fp32 softmax (#546)
- NCNN export on Windows tolerates the PNNX auxiliary-loader failure (#587)
- Export/inventory metadata corrections (AST-based classification, duplicate-entry errors, SwinIR weights published) (#587, #582, #581)

### Release stats

316 commits, 66 merged pull requests, 560 files changed, +97,139 / -3,130 lines, 58 new test modules. Contributors: datarocks0 (SegFormer fixes via #589), imagra93 (#553, #589, #601, #608), Xuban Ceccon (maintainer, 301 of 316 commits).
