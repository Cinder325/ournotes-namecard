# 主功能版来源与使用位置

此清单覆盖黑白剪影、可选人像、持有扫描和执行流程。研究分支、玩家参考图片、游戏美术、输入媒体与模型权重不随本发布分发。

| 编号 | 原始来源与许可 | 本工程使用位置与采用方式 |
| --- | --- | --- |
| R00 | 本工程独立实现；AGPL-3.0 | 工作台、库存合并、预算与执行状态机。没有调用聊天模型或自动诊断 AI。 |
| R01 | [fogleman/primitive](https://github.com/fogleman/primitive)，MIT；`primitive/model.go::Step/runWorkers`、`core.go::differencePartial` | `collage/silhouette.py::SilhouettePlanner.run/gain`：参考逐层候选、局部爬山及局部评分思想，自行实现；固定原始 RGBA，不复制 Go 源码或使用其求色。 |
| R02 | [danielballan/photomosaic](https://github.com/danielballan/photomosaic)，BSD-3-Clause；`partition/make_pool/simple_matcher` | 历史研究模块 `collage/regions.py::chromatic_profile/RegionPalettes`（未随本版分发）：参考按区域筛选同色素材的思想，自行实现；未移植 CAM02-UCS、四叉树、裁切或调色。 |
| R04 | [Correlation-Preserving Photo Collage](https://doi.org/10.1109/TVCG.2017.2703853)，Liu 等，IEEE TVCG 2018 | 历史研究模块 `RegionPalettes.allowed`（未随本版分发）：仅借鉴同类素材聚集概念，自行实现小色池约束；没有复制论文图像、实现其神经网络或声称审美等价。 |
| R07 | [OpenCV GrabCut](https://docs.opencv.org/4.x/d8/d83/tutorial_py_grabcut.html)，Rother、Kolmogorov、Blake；OpenCV 上游 Apache-2.0 | `collage/subject.py::graphcut/extract_subject/apply_hints`：直接调用已安装 OpenCV 实现；初始化和提示格式为自行包装。 |
| R08 | [U²-Net](https://github.com/xuebinqin/U-2-Net)，Apache-2.0；[rembg](https://github.com/danielgatis/rembg) ONNX 发布接口，MIT | `tools/fetch_subject_model.py`、`collage/subject.py::neural_mask`：使用可选 U2NETP 预训练权重，自行实现 OpenCV DNN 推理包装。权重和上游许可在用户本地下载，原图不上传。 |
| R09 | [W3C source-over 合成公式](https://www.w3.org/TR/compositing-1/#simplealphacompositing)，规范按 W3C 文档许可 | `collage/render.py`、`refine.py::InsertionContext`、`primitives.py::composite_bundle`：按公式自行实现完整素材合成和后层透过率；未复制规范文字或外部源码。 |
| R10 | 恋心ミルフィーユ，[プロフィールカードが楽しすぎて音ゲーが出来てない](https://note.com/matoiridrops/n/n17701b27a617)，玩家文章，无已确认的开源代码许可 | `primitives.py::rectangle_layers`、`refine.py`：参考黑背景与笔记纸微移做细线的文字说明；三层遮挡、扩盖和搜索自行实现，不分发文章图片、录像或布局。 |
| R11 | [MaaFramework](https://github.com/MaaXYZ/MaaFramework)，各组件以其上游许可为准 | `device.py`、`editor/device.py`、`offline_ocr.py`：实际调用独立设备控制、截图、OCR 和触控接口；不附带或修改模拟器。 |
| R13 | 等枫坠丶，[OurNotes抽象名片大合集(9)](https://www.bilibili.com/video/BV1YznV61EHP/) | `collage/silhouette.py`：仅观察黑白形状、负空间和原生素材遮挡的思路，自行实现黑底、局部候选和形状检查。合集发布者不等于全部作品原作者，不复制其作品或据成品推定真实层序。 |
| R35 | [hysts/anime-face-detector](https://github.com/hysts/anime-face-detector/tree/98a9fb480fa04bdd96acbe4d98da191a898267f3)、[YOLOv3](https://huggingface.co/hysts/anime-face-detector-yolov3)、[HRNetV2](https://huggingface.co/hysts/anime-face-detector-hrnetv2)，上游主项目及权重标记为 MIT，内置组件见其许可文件 | `tools/fetch_portrait_models.py` 核对源码和权重，`tools/plan_dialogue_video.py`、`collage/portrait_semantics.py` 在可选本地环境提取动漫脸和 28 点。 |
| R42 | 艾德瓦多，[愤怒仁菜](https://www.bilibili.com/video/BV1pFyHzZEqU/) 与 [壱雫空](https://www.bilibili.com/video/BV1Tdy3z6EPK/) | 观察文字局部露出、整张盖纸、眼部色块、留白和衣领表达。`collage/iris_light.py`、`collage/bust_hair.py`、`collage/upper_body.py` 和 `collage/portrait_card.py` 的拟合与图层求解独立实现。没有附带视频、玩家图、布局或作者代码。 |

`tools/refine_dialogue.py` 处理镜头、眼睑与口型时序。`tools/dialogue_preview.py` 生成离线媒体或把所选姿势交给实装素材匹配。`collage/portrait_card.py` 通过 OpenCV 模板匹配和实际遮挡范围搜索完整字条，`namecard_studio/engine.py` 用批准范围内的原始素材重新渲染，复用 `editor/plan.py` 与 `place_cards.py` 的执行路径。以上逻辑为 R00。

素材索引、下载规则、OCR 模型和 Python 依赖另见 [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md)。没有将调研过但未使用的项目列为实际依赖。

2026-11-07维护：共享profile、只读进程/独占锁、Set编号核对和旋转后选框预检为R00自行实现，继续使用已有Maa OCR与OpenCV，没有新增外部代码或模型。记录中的实测结果不代替修改后版本的再次验证。

工作台新增的取帧及续作逻辑为 R00。用于选择停留段中间原帧、判断混合过渡和分页解码的代码在 `namecard_studio/sampling.py`。双人候选用 `collage/subject.py` 中已有的 R07、R08，黑底与真实纸张的遮挡思路见 R10、R13，轮廓分带与插入层级优化在 `collage/silhouette_detail.py`。

原声视频导出在 `namecard_studio/video_export.py`，调用 [imageio-ffmpeg](https://github.com/imageio/imageio-ffmpeg) 提供的 [FFmpeg](https://ffmpeg.org/ffmpeg.html)，用本地 H.264、AAC 编码及音轨映射。源码包不包含编码器二进制或样例媒体。
