<div align="center">

<img src="docs/readme/banner.png" alt="LibreYOLO，采用 MIT 许可证的计算机视觉库。pip install libreyolo" width="100%">

<br>

LibreYOLO 是一个采用 MIT 许可证的计算机视觉库，用于训练、运行和导出计算机视觉模型。

[![PyPI](https://img.shields.io/pypi/v/libreyolo)](https://pypi.org/project/libreyolo/)
[![PyPI Downloads](https://static.pepy.tech/badge/libreyolo)](https://pepy.tech/projects/libreyolo)
[![License](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.21534797-blue)](https://doi.org/10.5281/zenodo.21534797)
[![中文文档](https://img.shields.io/badge/docs-%E4%B8%AD%E6%96%87%E6%96%87%E6%A1%A3-blue)](https://www.libreyolo.com/zh/docs)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-LibreYOLO-yellow)](https://huggingface.co/LibreYOLO)
[![Greptile: The War on Bugs](https://www.greptile.com/badge.svg)](https://www.greptile.com/?utm_source=oss_badge&utm_medium=readme&utm_campaign=greptile_for_open_source)

[English](README.md) | [简体中文](README.zh-CN.md)

</div>

> [!IMPORTANT]
> **致中国的 LibreYOLO 用户：我需要你的帮助。**
>
> 你好！我身在西方国家，不太了解你们使用时会遇到哪些限制。我知道 Hugging Face 在中国无法访问，也许把模型权重镜像到 hf-mirror.com、modelscope.ai 或 modelscope.cn 会对你有帮助，又或者有更好的办法。
>
> PyPI 在国内可能也很慢或无法访问。我们是否应该在文档里推荐清华镜像，例如 `pip install libreyolo -i https://pypi.tuna.tsinghua.edu.cn/simple`？还是有更好的做法？
>
> 如果你知道怎样让 LibreYOLO 在中国更好用，请[开一个 issue](https://github.com/LibreYOLO/libreyolo/issues/new?title=%5B%E4%B8%AD%E5%9B%BD%E7%94%A8%E6%88%B7%5D%20%E5%A6%82%E4%BD%95%E8%AE%A9%20LibreYOLO%20%E5%9C%A8%E4%B8%AD%E5%9B%BD%E6%9B%B4%E5%A5%BD%E7%94%A8&body=%E4%BD%A0%E6%89%80%E5%9C%A8%E7%9A%84%E5%9C%B0%E5%8C%BA%20/%20%E7%BD%91%E7%BB%9C%E7%8E%AF%E5%A2%83%EF%BC%9A%0A%0A%E4%BD%BF%E7%94%A8%20LibreYOLO%20%E6%97%B6%E9%81%87%E5%88%B0%E7%9A%84%E9%97%AE%E9%A2%98%EF%BC%88%E4%BE%8B%E5%A6%82%20pip%20%E5%AE%89%E8%A3%85%E3%80%81%E6%A8%A1%E5%9E%8B%E6%9D%83%E9%87%8D%E4%B8%8B%E8%BD%BD%EF%BC%89%EF%BC%9A%0A%0A%E4%BD%A0%E5%B8%8C%E6%9C%9B%E7%9A%84%E6%96%B9%E6%A1%88%EF%BC%88%E4%BE%8B%E5%A6%82%E6%B8%85%E5%8D%8E%20PyPI%20%E9%95%9C%E5%83%8F%E3%80%81hf-mirror.com%E3%80%81ModelScope%20%E9%95%9C%E5%83%8F%EF%BC%8C%E6%88%96%E5%85%B6%E4%BB%96%E5%8A%9E%E6%B3%95%EF%BC%89%EF%BC%9A%0A)，告诉我们怎样改进。非常感谢！
>
> Xuban，LibreYOLO 维护者

> **注意：** 本中文 README 由 AI 翻译，可能包含不准确或不自然的表述。请以英文 README 为准。

> ⭐ **支持 LibreYOLO。** 帮助项目最好的方式是给仓库 **star**。如果你遇到问题或有建议，欢迎[打开 issue](https://github.com/LibreYOLO/libreyolo/issues/new)；也欢迎代码贡献（见 [CONTRIBUTING.md](CONTRIBUTING.md)）。如果你愿意在经济上支持项目，非常欢迎：请查看[赞助计划](SPONSORS.md)。

<p align="center"><img src="libreyolo/assets/guggenheim-bilbao_result.jpg" width="520" alt="LibreYOLO 在毕尔巴鄂古根海姆图片上的检测结果"></p>

## 安装

```bash
pip install libreyolo
```

<details>
<summary><b>可选扩展依赖</b></summary>

<br>

基础安装已覆盖 YOLOv9 与其他核心检测器、训练和推理。当你需要更重的模型系列
或某个导出后端时，再安装对应的扩展依赖即可。多个扩展用逗号组合，例如
`pip install "libreyolo[rfdetr,hub-kernels]"`。

| 分组 | 扩展依赖 |
| --- | --- |
| 导出 | `onnx`、`tensorrt`、`openvino`、`coreml`、`coreai`、`tflite`（别名 `litert`）、`ncnn`、`mnn`、`paddle`、`executorch`、`qnn` |
| 服务 | `triton` |
| 模型 | `rfdetr`、`vlm`、`sam`、`openvocab`、`clip`、`siglip2`、`eomt`、`midas`、`depthpro2`、`modus`、`sensenova`、`gaze`、`gen` |
| 训练 | `lora`、`plots`、`tensorboard`、`mlflow`、`wandb`、`comet`、`clearml`、`neptune`、`dvclive` |
| 提速 | `fast-eval`、`hub-kernels` |
| 输入源 | `stream` |
| 全部 | `pip install "libreyolo[all]"` |

`executorch`、`coreai`、`paddle`、`qnn` 和 `neptune` 被有意排除在 `all` 之外：它们对
torch、onnx、protobuf 或平台轮子的限制会拖累环境中的其他依赖。`fast-eval` 和
`hub-kernels` 也不在 `all` 中。完整列表和各后端说明见
[安装指南](https://www.libreyolo.com/zh/docs/install)。

</details>

<details>
<summary><b>从源码安装</b></summary>

<br>

```bash
git clone https://github.com/LibreYOLO/libreyolo.git
cd libreyolo
pip install -e .
```

普通克隆会检出 `release` 分支，即与已发布包一致的稳定分支。如需获取尚未发布的
内容，请使用 `git checkout dev`。

</details>

<details>
<summary><b>国内用户：模型下载</b></summary>

<br>

模型权重从 Hugging Face 下载。如果无法访问 huggingface.co，可设置标准的
`HF_ENDPOINT` 环境变量，改用镜像站下载。[hf-mirror.com](https://hf-mirror.com)
是社区维护的镜像，并非 Hugging Face 或 LibreYOLO 官方运营：

```bash
export HF_ENDPOINT=https://hf-mirror.com
```

也可以手动下载权重文件，例如
`https://hf-mirror.com/LibreYOLO/LibreYOLO9t/resolve/main/LibreYOLO9t.pt`，
然后传入本地路径：`LibreYOLO("path/to/LibreYOLO9t.pt")`。

</details>

## 训练

```python
from libreyolo import LibreYOLO

model = LibreYOLO("LibreYOLO9t.pt")
model.train(data="dataset.yaml", epochs=100, imgsz=640)
```

```bash
libreyolo train --model yolo9-t --data dataset.yaml --epochs 100
```

多 GPU、LoRA、层冻结、蒸馏、从零训练、断点续训、混合精度、早停和日志记录，
详见[训练指南](https://www.libreyolo.com/zh/docs/train)。

## 推理

```python
from libreyolo import LibreYOLO, SAMPLE_IMAGE

model = LibreYOLO("LibreYOLO9t.pt")
result = model(SAMPLE_IMAGE, save=True)
```

可以直接用 Hugging Face 仓库名加载任意模型：`LibreYOLO("LibreYOLO/LibreRFDETRn")`。

输入源不只是文件。它还可以是摄像头、RTSP 流、视频、目录、YouTube 链接或你的屏幕：

```bash
libreyolo predict --model yolo9-t --source 0 --show          # 摄像头
libreyolo predict --model yolo9-t --source rtsp://camera/1   # 网络摄像头
libreyolo predict --model yolo9-t --source screen            # 屏幕捕获
```

输入源、结果、阈值和性能，详见[推理指南](https://www.libreyolo.com/zh/docs/predict)。

## 导出

十四种格式：ONNX、TorchScript、TensorRT、OpenVINO、CoreML、Core AI、
TFLite（LiteRT）、NCNN、MNN、RKNN、Paddle、ExecuTorch、Axelera Metis 和
Qualcomm QNN。另支持 NVIDIA Triton 服务和 DeepStream 配置生成。

```bash
libreyolo export --model yolo9-t --format onnx
```

各格式说明见[导出指南](https://www.libreyolo.com/zh/docs/export)。支持范围因模型系列和任务而异，见[导出矩阵](https://www.libreyolo.com/zh/docs/reference/export-matrix)。

## 文档

- [文档](https://www.libreyolo.com/zh/docs)涵盖安装、任务、模型、训练、推理、导出和 CLI
- [基准测试](https://www.visionanalysis.org/)发布在 Vision Analysis 上
- [CHANGELOG.md](CHANGELOG.md) 记录版本变更

## 完整模型列表

LibreYOLO 按任务组织，例如检测、分割或分类。每个任务包含多个模型，每个模型又有
多个变体。例如 `LibreYOLO9t` 的任务是检测，模型是 YOLO9，变体是 `t`，即 tiny。

```mermaid
%%{init: {"flowchart": {"htmlLabels": true, "wrappingWidth": 270, "nodeSpacing": 14, "rankSpacing": 10, "padding": 10, "diagramPadding": 6, "curve": "basis"}}}%%
flowchart TB
  ROOT(["<big><big><b>LibreYOLO</b></big></big><br/><small>155 个模型族，23 个任务</small>"])
  subgraph C0[" "]
    direction TB
    H0(["<b>感知</b> (79)"])
    T0_0_0["<big><b>YOLO 系检测器</b></big> <small>(13)</small><br/><b>LibreYOLO26</b>, <b>YOLOv9</b>, <b>YOLOX</b>, <b>YOLO-#8288;NAS</b>, YOLOv7, YOLOv4, YOLOv3, YOLOv2, YOLOv1, RTMDet, PicoDet, PP-#8288;YOLOE, EfficientDet"]:::c0
    T0_0_1["<big><b>DETR 系检测器</b></big> <small>(14)</small><br/><b>RF-#8288;DETR</b>, <b>D-#8288;FINE</b>, <b>DEIM</b>, DEIMv2, RT-#8288;DETR, RT-#8288;DETRv2, RT-#8288;DETRv4, LW-#8288;DETR, DETR, Deformable#nbsp;DETR, DINO-#8288;DETR, EdgeCrafter, LoopDVR, GTR"]:::c0
    T0_0_2["<big><b>经典 CNN 检测器</b></big> <small>(6)</small><br/><b>Faster#nbsp;R-#8288;CNN</b>, Mask#nbsp;R-#8288;CNN, RetinaNet, SSD, FCOS, CenterNet"]:::c0
    T0_0_3["<big><b>开放词汇检测器</b></big> <small>(6)</small><br/><b>Grounding#nbsp;DINO</b>, <b>OWLv2</b>, OMDet-#8288;Turbo, OV-#8288;DEIM, LocateAnything, LibreMODUS"]:::c0
    T0_0_4["<big><b>VLM 检测器</b></big> <small>(12)</small><br/><b>Qwen3-#8288;VL</b>, <b>Florence-#8288;2</b>, Gemma#nbsp;4, Moondream, InternVL3, Kosmos-#8288;2, LFM2-#8288;VL, North#nbsp;Micro#nbsp;Vision, SmolVLM2, WeVisOne-#8288;VL, SenseNova-#8288;Vision, Falcon#nbsp;Perception"]:::c0
    T0_0_5["<big><b>专用检测器</b></big> <small>(3)</small><br/><b>TinyFormer</b>, Dome-#8288;DETR, PP-#8288;DocLayoutV3"]:::c0
    H0 ~~~ T0_0_0 ~~~ T0_0_1 ~~~ T0_0_2 ~~~ T0_0_3 ~~~ T0_0_4 ~~~ T0_0_5
    T0_1_0["<big><b>实例分割</b></big> <small>(19)</small><br/><b>LibreYOLO26</b>, <b>RF-#8288;DETR</b>, <b>SAM#nbsp;3</b>, <b>SAM#nbsp;2</b>, <b>EoMT</b>, D-#8288;FINE, EdgeCrafter, EdgeTAM, Falcon#nbsp;Perception, GTR, LoopDVR, Mask#nbsp;R-#8288;CNN, MobileSAM, PicoSAM3, RTMDet, SAM, SAM#nbsp;3.1, SenseNova-#8288;Vision, WeVisOne-#8288;VL"]:::c0
    T0_1_1["<big><b>语义分割</b></big> <small>(12)</small><br/><b>SegFormer</b>, <b>EoMT</b>, <b>DeepLabv3</b>, D-#8288;FINE, DDRNet, DINOv2, FCN, GTR, LingBot-#8288;Vision, PIDNet, PP-#8288;LiteSeg, U-#8288;Net"]:::c0
    T0_1_2["<big><b>全景分割</b></big> <small>(2)</small><br/>EoMT, SenseNova-#8288;Vision"]:::c0
    T0_1_3["<big><b>旋转框检测</b></big> <small>(6)</small><br/><b>LibreYOLO26</b>, <b>RF-#8288;DETR</b>, <b>RiO-#8288;DETRv2</b>, GTR, RT-#8288;DETRv2, YOLO-#8288;NAS"]:::c0
    T0_1_4["<big><b>姿态估计</b></big> <small>(10)</small><br/><b>LibreYOLO26</b>, <b>RF-#8288;DETR</b>, <b>HRNet</b>, <b>YOLO-#8288;NAS</b>, D-#8288;FINE, DEKR, EdgeCrafter, GTR, LoopDVR, SenseNova-#8288;Vision"]:::c0
    T0_1_5["<big><b>点定位</b></big> <small>(9)</small><br/><b>Molmo2</b>, <b>Qwen3-#8288;VL#nbsp;grounding</b>, <b>Moondream</b>, Florence-#8288;2#nbsp;grounding, FOMO, LocateAnything, SenseNova-#8288;Vision, ShowUI, WeVisOne-#8288;VL"]:::c0
    H0 ~~~ T0_1_0 ~~~ T0_1_1 ~~~ T0_1_2 ~~~ T0_1_3 ~~~ T0_1_4 ~~~ T0_1_5
  end
  subgraph C1[" "]
    direction TB
    H1(["<b>理解</b> (27)"])
    T1_0_0["<big><b>图像分类</b></big> <small>(16)</small><br/><b>LibreYOLO26</b>, <b>DINOv2</b>, <b>ConvNeXt#nbsp;V2</b>, <b>SigLIP2</b>, <b>ViT</b>, AlexNet, CLIP, ConvNeXt, DeiT, EfficientNetV2, MobileNetV4, Perception#nbsp;Encoder, ResNet, Swin#nbsp;Transformer, V-#8288;JEPA#nbsp;2, VGG"]:::c1
    T1_0_1["<big><b>嵌入</b></big> <small>(8)</small><br/><b>DINOv2</b>, <b>SigLIP2</b>, <b>CLIP</b>, LeVJEPA, LibreFaceEmbedder, Perception#nbsp;Encoder, Qwen3-#8288;VL-#8288;Embedding, V-#8288;JEPA#nbsp;2"]:::c1
    T1_0_2["<big><b>OCR</b></big> <small>(7)</small><br/><b>PP-#8288;OCRv5</b>, <b>GLM-#8288;OCR</b>, <b>DeepSeek-#8288;OCR</b>, Falcon#nbsp;OCR, PaddleOCR-#8288;VL, SenseNova-#8288;Vision, WeVisOne-#8288;VL"]:::c1
    T1_0_3["<big><b>视线估计</b></big> <small>(1)</small><br/>L2CS-#8288;Net"]:::c1
    H1 ~~~ T1_0_0 ~~~ T1_0_1 ~~~ T1_0_2 ~~~ T1_0_3
  end
  subgraph C2[" "]
    direction TB
    H2(["<b>几何</b> (29)"])
    T2_0_0["<big><b>深度估计</b></big> <small>(12)</small><br/><b>Depth#nbsp;Anything#nbsp;3</b>, <b>MoGe-#8288;3</b>, <b>Video#nbsp;Depth#nbsp;Anything</b>, Depth#nbsp;Anything#nbsp;V2, Depth#nbsp;Pro#nbsp;2, GTR, LibreMODUS, Marigold#nbsp;V2, MiDaS, SenseNova-#8288;Vision, Speridlabs#nbsp;Iris-#8288;Z, ZipDepth"]:::c2
    T2_0_1["<big><b>表面法线</b></big> <small>(4)</small><br/>LibreMODUS, Marigold#nbsp;V2, MoGe-#8288;2, MoGe-#8288;3"]:::c2
    T2_0_2["<big><b>反照率</b></big> <small>(1)</small><br/>Marigold#nbsp;V2"]:::c2
    T2_0_3["<big><b>边缘检测</b></big> <small>(3)</small><br/>DexiNed, LibreMODUS, TEED"]:::c2
    H2 ~~~ T2_0_0 ~~~ T2_0_1 ~~~ T2_0_2 ~~~ T2_0_3
    T2_1_0["<big><b>光流</b></big> <small>(8)</small><br/><b>SEA-#8288;RAFT</b>, <b>WAFT</b>, <b>RAFT</b>, DPFlow, FlowSeek, MEMFOF, NeuFlow#nbsp;v2, UniMatch"]:::c2
    T2_1_1["<big><b>3D 检测</b></big> <small>(4)</small><br/>3D-#8288;MOOD, DetAny3D, FCOS3D, WildDet3D"]:::c2
    T2_1_2["<big><b>人体网格</b></big> <small>(2)</small><br/>InstantHMR, SAM#nbsp;3D#nbsp;Body"]:::c2
    H2 ~~~ T2_1_0 ~~~ T2_1_1 ~~~ T2_1_2
  end
  subgraph C3[" "]
    direction TB
    H3(["<b>修复与生成</b> (26)"])
    T3_0_0["<big><b>图像复原</b></big> <small>(7)</small><br/><b>Real-#8288;ESRGAN</b>, <b>SwinIR</b>, <b>LaMa</b>, DDColor, HVI-#8288;CIDNet, NAFNet, QuickSRNet"]:::c3
    T3_0_1["<big><b>背景去除</b></big> <small>(5)</small><br/><b>BiRefNet</b>, <b>BEN2</b>, <b>ViTMatte</b>, FeyNobg, WeVisOne-#8288;VL"]:::c3
    T3_0_2["<big><b>图像生成</b></big> <small>(6)</small><br/><b>FLUX.2#nbsp;klein</b>, <b>Speridlabs#nbsp;Iris-#8288;Z</b>, <b>SANA-#8288;Sprint</b>, Open#nbsp;Vision#nbsp;Banana, PRX, PRXPixel"]:::c3
    T3_0_3["<big><b>3D 生成</b></big> <small>(8)</small><br/><b>TRELLIS.2</b>, <b>Speridlabs#nbsp;Idol</b>, <b>TripoSR</b>, CRM, Direct3D-#8288;S2, LGM, TRELLIS, TripoSplat"]:::c3
    H3 ~~~ T3_0_0 ~~~ T3_0_1 ~~~ T3_0_2 ~~~ T3_0_3
  end
  subgraph C4[" "]
    direction TB
    H4(["<b>机器人</b> (3)"])
    T4_0_0["<big><b>机器人策略</b></big> <small>(3)</small><br/>ACT, Diffusion#nbsp;Policy, SmolVLA"]:::c4
    H4 ~~~ T4_0_0
  end
  ROOT --> H0
  ROOT --> H1
  ROOT --> H2
  ROOT --> H3
  ROOT --> H4
  style ROOT fill:#1f2328,stroke:#8b949e,stroke-width:1px,color:#ffffff,font-size:20px
  classDef c0 fill:#fff8c5,stroke:#bf8700,stroke-width:1px,color:#1f2328,font-size:15px,text-align:left,rx:10,ry:10
  style C0 fill:transparent,stroke:#bf8700,stroke-width:2px,rx:14,ry:14
  style H0 fill:#bf8700,stroke:#bf8700,color:#ffffff,font-size:17px
  classDef c1 fill:#dafbe1,stroke:#1a7f37,stroke-width:1px,color:#1f2328,font-size:15px,text-align:left,rx:10,ry:10
  style C1 fill:transparent,stroke:#1a7f37,stroke-width:2px,rx:14,ry:14
  style H1 fill:#1a7f37,stroke:#1a7f37,color:#ffffff,font-size:17px
  classDef c2 fill:#fbefff,stroke:#8250df,stroke-width:1px,color:#1f2328,font-size:15px,text-align:left,rx:10,ry:10
  style C2 fill:transparent,stroke:#8250df,stroke-width:2px,rx:14,ry:14
  style H2 fill:#8250df,stroke:#8250df,color:#ffffff,font-size:17px
  classDef c3 fill:#ffeff7,stroke:#bf3989,stroke-width:1px,color:#1f2328,font-size:15px,text-align:left,rx:10,ry:10
  style C3 fill:transparent,stroke:#bf3989,stroke-width:2px,rx:14,ry:14
  style H3 fill:#bf3989,stroke:#bf3989,color:#ffffff,font-size:17px
  classDef c4 fill:#ddf4ff,stroke:#0969da,stroke-width:1px,color:#1f2328,font-size:15px,text-align:left,rx:10,ry:10
  style C4 fill:transparent,stroke:#0969da,stroke-width:2px,rx:14,ry:14
  style H4 fill:#0969da,stroke:#0969da,color:#ffffff,font-size:17px
```

<details open>
<summary><b>全部任务与模型</b></summary>

<br>

| 任务 | 模型 |
| --- | --- |
| **检测** | [LibreYOLO26](https://www.libreyolo.com/zh/docs/models/libreyolo26)、[YOLOv9](https://www.libreyolo.com/zh/docs/models/yolov9)、[RF-DETR](https://www.libreyolo.com/zh/docs/models/rf-detr)、[YOLOX](https://www.libreyolo.com/zh/docs/models/yolox)、[YOLO-NAS](https://www.libreyolo.com/zh/docs/models/yolo-nas)、[D-FINE](https://www.libreyolo.com/zh/docs/models/d-fine)、[DEIM](https://www.libreyolo.com/zh/docs/models/deim)、LoopDVR、[RT-DETR v1/v2/v4](https://www.libreyolo.com/zh/docs/models/rt-detr)、[RTMDet](https://www.libreyolo.com/zh/docs/models/rtmdet)、[PicoDet](https://www.libreyolo.com/zh/docs/models/picodet)、[PP-YOLOE](https://www.libreyolo.com/zh/docs/models/ppyoloe)、[YOLOv7](https://www.libreyolo.com/zh/docs/models/yolov7)、[EfficientDet](https://www.libreyolo.com/zh/docs/models/efficientdet)，以及经典模型：[DETR](https://www.libreyolo.com/zh/docs/models/detr)、[Deformable DETR](https://www.libreyolo.com/zh/docs/models/deformable-detr)、[DINO-DETR](https://www.libreyolo.com/zh/docs/models/dino-detr)、[LW-DETR](https://www.libreyolo.com/zh/docs/models/lw-detr)、[Faster R-CNN](https://www.libreyolo.com/zh/docs/models/faster-rcnn)、[RetinaNet](https://www.libreyolo.com/zh/docs/models/retinanet)、[SSD](https://www.libreyolo.com/zh/docs/models/ssd)、[FCOS](https://www.libreyolo.com/zh/docs/models/fcos)、[CenterNet](https://www.libreyolo.com/zh/docs/models/centernet) |
| **微小目标** | [TinyFormer](https://www.libreyolo.com/zh/docs/models/tinyformer)、[Dome-DETR](https://www.libreyolo.com/zh/docs/models/dome-detr)（航拍、无人机、遥感） |
| **实例分割** | [LibreYOLO26](https://www.libreyolo.com/zh/docs/models/libreyolo26)、[RF-DETR](https://www.libreyolo.com/zh/docs/models/rf-detr)、[RTMDet](https://www.libreyolo.com/zh/docs/models/rtmdet)、[D-FINE](https://www.libreyolo.com/zh/docs/models/d-fine)、LoopDVR、[Mask R-CNN](https://www.libreyolo.com/zh/docs/models/mask-rcnn) |
| **可提示分割** | [SAM](https://www.libreyolo.com/zh/docs/models/sam)、[SAM 2](https://www.libreyolo.com/zh/docs/models/sam-2)、[SAM 3](https://www.libreyolo.com/zh/docs/models/sam-3)、[MobileSAM](https://www.libreyolo.com/zh/docs/models/mobilesam)、[EdgeTAM](https://www.libreyolo.com/zh/docs/models/edgetam)、[PicoSAM3](https://www.libreyolo.com/zh/docs/models/picosam3) |
| **语义分割** | [SegFormer](https://www.libreyolo.com/zh/docs/models/segformer)、[PIDNet](https://www.libreyolo.com/zh/docs/models/pidnet)、[PP-LiteSeg](https://www.libreyolo.com/zh/docs/models/ppliteseg)、[U-Net](https://www.libreyolo.com/zh/docs/models/unet)、DDRNet、[DeepLabv3](https://www.libreyolo.com/zh/docs/models/deeplabv3)、[FCN](https://www.libreyolo.com/zh/docs/models/fcn)、[LingBot-Vision](https://www.libreyolo.com/zh/docs/models/lingbot-vision)、[DINOv2](https://www.libreyolo.com/zh/docs/models/dinov2)、[EoMT](https://www.libreyolo.com/zh/docs/models/eomt)、[D-FINE](https://www.libreyolo.com/zh/docs/models/d-fine) |
| **全景分割** | [EoMT](https://www.libreyolo.com/zh/docs/models/eomt) |
| **姿态** | [LibreYOLO26](https://www.libreyolo.com/zh/docs/models/libreyolo26)、[RF-DETR](https://www.libreyolo.com/zh/docs/models/rf-detr)、[YOLO-NAS](https://www.libreyolo.com/zh/docs/models/yolo-nas)、[HRNet](https://www.libreyolo.com/zh/docs/models/hrnet)、[DEKR](https://www.libreyolo.com/zh/docs/models/dekr)、[EC](https://www.libreyolo.com/zh/docs/models/edgecrafter)、[D-FINE](https://www.libreyolo.com/zh/docs/models/d-fine)、LoopDVR |
| **旋转框（OBB）** | [LibreYOLO26](https://www.libreyolo.com/zh/docs/models/libreyolo26)、[RF-DETR](https://www.libreyolo.com/zh/docs/models/rf-detr)、[RT-DETRv2](https://www.libreyolo.com/zh/docs/models/rt-detr)、RiO-DETRv2、[YOLO-NAS-R](https://www.libreyolo.com/zh/docs/models/yolo-nas) |
| **三维检测** | [WildDet3D](https://www.libreyolo.com/zh/docs/models/wilddet3d)、[3D-MOOD](https://www.libreyolo.com/zh/docs/models/3d-mood)、[FCOS3D](https://www.libreyolo.com/zh/docs/models/fcos3d)、[DetAny3D](https://www.libreyolo.com/zh/docs/models/detany3d)（独立运行环境） |
| **分类** | [LibreYOLO26](https://www.libreyolo.com/zh/docs/models/libreyolo26)、[MobileNetV4](https://www.libreyolo.com/zh/docs/models/mobilenetv4)、[ConvNeXt](https://www.libreyolo.com/zh/docs/models/convnext)、[EfficientNetV2](https://www.libreyolo.com/zh/docs/models/efficientnetv2)、[ResNet](https://www.libreyolo.com/zh/docs/models/resnet)、[ViT](https://www.libreyolo.com/zh/docs/models/vit)、[Swin](https://www.libreyolo.com/zh/docs/models/swin)、[DeiT](https://www.libreyolo.com/zh/docs/models/deit)、[VGG](https://www.libreyolo.com/zh/docs/models/vgg)、[AlexNet](https://www.libreyolo.com/zh/docs/models/alexnet)、[CLIP](https://www.libreyolo.com/zh/docs/models/clip)、[SigLIP2](https://www.libreyolo.com/zh/docs/models/siglip2)、[DINOv2](https://www.libreyolo.com/zh/docs/models/dinov2) |
| **深度估计** | [Depth Anything 3](https://www.libreyolo.com/zh/docs/models/depth-anything-3)、[Depth Anything V2](https://www.libreyolo.com/zh/docs/models/depth-anything-v2)、Video Depth Anything、Depth Pro 2、[ZipDepth](https://www.libreyolo.com/zh/docs/models/zipdepth)、[MiDaS](https://www.libreyolo.com/zh/docs/models/midas)、MoGe-3、Speridlabs Iris-Z |
| **表面法线** | MoGe-3、[MoGe-2](https://www.libreyolo.com/zh/docs/models/moge-2) |
| **深度、法线与反照率** | [Marigold V2](https://www.libreyolo.com/zh/docs/models/marigold-v2) |
| **边缘检测** | [DexiNed](https://www.libreyolo.com/zh/docs/models/dexined)、[TEED](https://www.libreyolo.com/zh/docs/models/teed) |
| **光流** | SEA-RAFT、NeuFlow v2、RAFT、WAFT、FlowSeek、DPFlow、UniMatch、MEMFOF |
| **嵌入** | [LibreFaceEmbedder](https://www.libreyolo.com/zh/docs/models/librefacerec)、[CLIP](https://www.libreyolo.com/zh/docs/models/clip)、[SigLIP2](https://www.libreyolo.com/zh/docs/models/siglip2)、[Perception Encoder](https://www.libreyolo.com/zh/docs/models/pe)（图像、文本、整段视频；亦支持零样本分类）、[DINOv2](https://www.libreyolo.com/zh/docs/models/dinov2) |
| **视频嵌入** | [V-JEPA 2](https://www.libreyolo.com/zh/docs/models/vjepa2)（片段嵌入及可训练分类探针）、[LeVJEPA](https://www.libreyolo.com/zh/docs/models/levjepa)（片段及分块嵌入；权重采用 CC BY-NC 4.0） |
| **人体网格** | [SAM 3D Body](https://www.libreyolo.com/zh/docs/models/sam-3d-body)、InstantHMR |
| **图像复原** | [DDColor](https://www.libreyolo.com/zh/docs/models/ddcolor)、[HVI-CIDNet](https://www.libreyolo.com/zh/docs/models/hvi-cidnet)、[LaMa](https://www.libreyolo.com/zh/docs/models/lama)、[NAFNet](https://www.libreyolo.com/zh/docs/models/nafnet)、[QuickSRNet](https://www.libreyolo.com/zh/docs/models/quicksrnet)、[Real-ESRGAN](https://www.libreyolo.com/zh/docs/models/real-esrgan)、[SwinIR](https://www.libreyolo.com/zh/docs/models/swinir) |
| **背景移除** | [BiRefNet](https://www.libreyolo.com/zh/docs/models/birefnet)、[FeyNobg](https://www.libreyolo.com/zh/docs/models/feynobg)、[BEN2](https://www.libreyolo.com/zh/docs/models/ben2)、[ViTMatte](https://www.libreyolo.com/zh/docs/models/vitmatte) |
| **OCR** | [PP-OCR](https://www.libreyolo.com/zh/docs/models/pp-ocrv5)、DeepSeek-OCR、DeepSeek-OCR-2、PaddleOCR-VL、GLM-OCR、Falcon OCR |
| **文档版面分析** | PP-DocLayoutV3（版面区域及阅读顺序） |
| **点检测** | [FOMO](https://www.libreyolo.com/zh/docs/models/fomo)、[LocateAnything](https://www.libreyolo.com/zh/docs/models/locate-anything) |
| **视线估计** | [L2CS](https://www.libreyolo.com/zh/docs/models/l2cs) |
| **开放词汇与 VLM** | [Grounding DINO](https://www.libreyolo.com/zh/docs/models/grounding-dino)、[OWLv2](https://www.libreyolo.com/zh/docs/models/owlv2)、[OmDet-Turbo](https://www.libreyolo.com/zh/docs/models/omdet-turbo)、[OV-DEIM](https://www.libreyolo.com/zh/docs/models/ov-deim)、[Florence-2](https://www.libreyolo.com/zh/docs/models/florence-2)、[Kosmos-2](https://www.libreyolo.com/zh/docs/models/kosmos-2)、[Qwen3-VL](https://www.libreyolo.com/zh/docs/models/qwen3-vl)、[InternVL3](https://www.libreyolo.com/zh/docs/models/internvl3)、[LFM2-VL](https://www.libreyolo.com/zh/docs/models/lfm2-vl)、[North Micro Vision](https://www.libreyolo.com/zh/docs/models/northmicrovision)、[SmolVLM2](https://www.libreyolo.com/zh/docs/models/smolvlm2)、[Gemma 4](https://www.libreyolo.com/zh/docs/models/gemma-4)、[Moondream](https://www.libreyolo.com/zh/docs/models/moondream)、[Molmo2](https://www.libreyolo.com/zh/docs/models/molmo2)、[WeVisOne-VL](https://www.libreyolo.com/zh/docs/models/wevisone-vl)、[MODUS](https://www.libreyolo.com/zh/docs/models/libremodus) |
| **机器人动作（VLA）** | [SmolVLA](https://www.libreyolo.com/zh/docs/models/librevla)、[ACT](https://www.libreyolo.com/zh/docs/models/librevla)、[Diffusion Policy](https://www.libreyolo.com/zh/docs/models/librevla) |
| **图像生成** | [FLUX.2 klein](https://www.libreyolo.com/zh/docs/models/flux2-klein)、[SANA-Sprint](https://www.libreyolo.com/zh/docs/models/sana-sprint)、PRX、PRXPixel、Speridlabs Iris-Z、Open Vision Banana |
| **3D 生成** | [Speridlabs Idol](https://www.libreyolo.com/zh/docs/models/speridlabs-idol)、TripoSplat、TRELLIS、TRELLIS.2、LGM、TripoSR、CRM、Direct3D-S2 |

</details>

各模型系列的尺寸、权重与一致性验证证据见[模型参考](https://www.libreyolo.com/zh/docs/models)。

## 关注我们

- [X (Twitter)](https://x.com/ehxuban11)
- [LinkedIn](https://www.linkedin.com/company/libreyolo/)
- [Reddit](https://www.reddit.com/r/LibreYOLO/)

## 贡献者

<a href="https://github.com/LibreYOLO/libreyolo/graphs/contributors">
  <img src="https://contrib.rocks/image?repo=LibreYOLO/libreyolo" alt="LibreYOLO 贡献者">
</a>

## 赞助

LibreYOLO 在业余时间开发。为了更进一步，我们希望训练新模型，例如 LibreYOLO26，
以及为权重许可受限的模型系列重新训练 MIT 权重。这需要租用 GPU，为此我们设立了
LibreYOLO 赞助计划。详情见[这篇文章](https://www.libreyolo.com/zh/sponsors)。

[![Sponsor](https://img.shields.io/badge/sponsor-Open%20Collective-7fadf2?logo=opencollective)](https://opencollective.com/libreyolo)

**赞助商。**

<a href="https://everxcloud.ai" title="EverXCloud"><img src="docs/readme/supporters/everxcloud.png" width="48" height="48" alt="EverXCloud"></a>

**支持者。** 感谢所有捐助过的朋友：

<a href="https://github.com/picjul" title="Mattia Di Giusto"><img src="docs/readme/supporters/picjul.png" width="48" height="48" alt="Mattia Di Giusto"></a> <a href="https://github.com/Magellol" title="Thomas Lefebvre (ma.ge)"><img src="docs/readme/supporters/Magellol.png" width="48" height="48" alt="Thomas Lefebvre"></a> <a href="https://opencollective.com/guest-7130697f" title="Lucas Mello"><img src="docs/readme/supporters/lucas-mello.png" width="48" height="48" alt="Lucas Mello"></a>

## 引用

如果 LibreYOLO 对您的工作有帮助，请引用它。该 DOI 适用于所有版本。
同时请引用您所用模型的作者，信息见其[文档页面](https://www.libreyolo.com/zh/docs/models)。

```bibtex
@software{libreyolo,
  title  = {LibreYOLO},
  author = {Ceccon, Xuban and {The LibreYOLO contributors}},
  doi    = {10.5281/zenodo.21534797},
  url    = {https://github.com/LibreYOLO/libreyolo}
}
```

## 许可证

- **代码：** MIT License。
- **权重：** 商用前请先查看具体 Hugging Face 仓库的许可证。每个 LibreYOLO Hugging Face 模型都会标明其许可证。
