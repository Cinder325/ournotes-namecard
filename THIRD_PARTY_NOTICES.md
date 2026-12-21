# 来源与依赖

本版含可选人像转换代码，不附带第三方人脸检测源码或其权重。源代码适用 AGPL-3.0；游戏美术与用户输入另属各自权利人。

- [MaaFramework](https://github.com/MaaXYZ/MaaFramework)：设备控制、截图和 OCR，依赖固定为 5.14.0；安装包中的各组成部分以其许可证为准。
- [OurNotes-Auto](https://github.com/ChissaQAQ/OurNotes-Auto)，AGPL-3.0：初期模拟器环境与接口调查参考。正式设备适配独立实现，不导入或随附该工具，也不要求安装它。
- [bandori-sirius/master-db-en](https://github.com/bandori-sirius/master-db-en)：原生素材元数据；默认准备示例固定提交 7ba86460a12ade43d80f40fc25c26288a5242683。代码不附带游戏数据表和图片。
- [MoeNotes](https://github.com/StarMoe-org/moenotes)：素材 URL 组织方式参考；使用 `src/lib/degrees/data.ts`、`src/lib/assets/url.ts` 与 `src/lib/assets/release.ts` 的路径规则思路，下载工具自行实现。
- [MaaCommonAssets](https://github.com/MaaXYZ/MaaCommonAssets/tree/dabcd4681ac990dc4361de26416d986abd80e4aa/OCR/ppocr_v6/small)：PP-OCRv6 small 本地 ONNX 模型，下载器固定版本及校验值，并下载转换项目 MIT 与原始 PaddleOCR Apache-2.0 许可文本。模型不进入 Git。
- NumPy、OpenCV 和 Requests 通过依赖安装获取，分别遵守其上游许可证；不打包本机运行库。
- 可选 [U²-Net](https://github.com/xuebinqin/U-2-Net)（Apache-2.0）/ [rembg](https://github.com/danielgatis/rembg)（MIT）U2NETP 预训练 ONNX 权重：自行实现 OpenCV DNN 包装，不安装或复制 rembg；下载时保存两份上游许可，权重不进入 Git。

- 可选 [hysts/anime-face-detector](https://github.com/hysts/anime-face-detector)（MIT）及权重由本地下载器获取。其第三方组件分别适用上游许可，固定版本和文件指纹见 [人像清单](docs/portrait-model-pins.json)。本仓库不分发上游源码或模型。
- 可选推理环境依赖 PyTorch、torchvision、safetensors 和 Hugging Face Hub。视频编码通过 [imageio-ffmpeg](https://github.com/imageio/imageio-ffmpeg) 调用本地 FFmpeg，所装二进制及编码器按其各自许可使用。

算法思想、来源链接、许可和本工程使用文件见 [docs/SOURCES.md](docs/SOURCES.md)。引用玩家文章和公开视频仅用于学习制作思路，不分发作品或复制作者布局。
