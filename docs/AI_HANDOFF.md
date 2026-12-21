# 名片工作台工程原理与 AI 交接

适用于网页版本 1.0.0-rc.5。先阅读 [安装与恢复](SETUP.md)，再根据出错阶段定位。项目只在本机运行，不依赖云端 AI 服务。让 AI 阅读源码、解释报错或生成补丁，并不授权它登录、操作模拟器或公开本地文件。

## 一张卡从哪里来

| 阶段 | 代码入口 | 判断依据 |
| --- | --- | --- |
| 本机网页 | `launch_studio.py`、`studio.py`、`frontend/app.js` 的 `gates` | 服务只监听回环地址。凭据只在本机使用。刷新依靠地址栏的任务编号恢复状态，网络失败不重发写请求。 |
| 读取素材 | `scan_inventory.py`、`collage/assets.py`、`collage/portrait_stock.py` | 全图鉴和本账号持有分开。只使用可用量，整张素材算一次，跨多张共用限次库存。 |
| 分析原片 | `namecard_studio/sampling.py`、`Jobs.selected_source`、`Jobs.frame_batches`、`tools/dialogue_preview.py` | 帧号从 0 开始，采样不超过源帧率。手选帧号必须递增且唯一。智能模式区分代表帧与该段开始帧，原图浏览只按页临时解码。增强人像分窗追踪，不截掉后续选择。 |
| 原声视频 | `studio.py` 的 `/api/export-video` 和 `namecard_studio/video_export.py` | 重核源文件、版本及选中预览。原帧时间决定成品停留长度，第一条源音轨按片段裁切。FFmpeg 只映射拼贴视频和该音轨，不采集桌面声音。 |
| 规划图层 | `collage/silhouette.py`、`tools/dialogue_preview.py`、`collage/portrait_card.py` | 剪影用黑底和笔记纸。`collage/silhouette_detail.py` 在彩色近景上寻找眼口和发束的留白，仅修改规划目标。人像先在整段跟踪眼口、发型和姿态，保留关键镜头，再选输出帧。手动选帧保留原有跟踪采样并补入指定帧。离线人像稿需按已校准库存重排。 |
| 重放与批准 | `Jobs.generate`、`validate_preview`、`approve`、`execute`，`editor/plan.py` | 从底到顶使用整张原图，坐标和宽度归一化，角度逆时针，每张含遮挡层最多 200 层。对预览、布局、素材、库存及配置核验 SHA-256。批准绑定帧顺序、设备和页码范围。 |
| 实装 | `place_cards.py`、`editor/locks.py`、`editor/session.py`、`editor/executor.py` | 用户单独点击实装后，按设备地址互斥。先检索，再新建，核对空白后逐层摆放。保存后验证缩略图和此前的所有卡。后台不会自动重开未完成任务。 |

## 批量执行的边界

1. 网页目标包含 `profile` 和 `sets`。例如 `[3,5]` 表示 Set3 至 Set5。锁定本地配置不能检测游戏内换号。已有任务在操作时拒绝并发。CLI 和旧桌面单页入口遵循 `expected_set`。
2. `CardPageVision.current_page` 同时检查主页模板、页头 OCR 和侧栏居中标签。切页前单独读目标文字，切换后再验页。导航可能经过范围外的页签，只在批准范围里分配新卡。侧栏定位依据归一化 1280×720、中心纵坐标约 342、行距约 75 像素。先在脱敏截图上核对，不要直接对未知 UI 试点。
3. `CardSession.scan_pages` 依据唯一蓝底加号和连续排序计算容量。没看到加号的页面按零可用处理。双截图不一致或位置变化时停止。若第一个可新增位为第 8 格，该页还可排两张。整批够用才记录 `route`。其中 Set 从 1 开始，格号从 0 开始，表示新建入口的位置。实际保存后卡片可能重新排序，最终位置查看 `proof.saved_index`。
4. 只有明确的 `CapacityError`、未记录新建或保存意图、已保存数为零时，网页允许同一预览改选范围再确认。上次预检目录保留。其他停点先查现场，禁止直接重跑。确认后换页、换设备或改选帧都需要再次确认。

## 从中断位置继续

网页通过 `Jobs.status` 和 `Jobs.recoveries` 读取断点。`Jobs.resume` 要求当前记录时间、原清单指纹、选帧、配置和页码一致。已准备的会话进入 `place_cards.py continue`，工作台不会重新准备或重复新建。仅在离线准备中断且没有任何游戏操作记录时，才重新准备布局。原有 STOP 对本次同意有效，新暂停仍会生效。

`CardSession.verify_boundary` 与 `validate_saved_prefix` 核对已保存的连续前缀、顺序和位置。还在检索时重新检索，返回主页时复核剩余路线。摆放中先核对原空白草稿证据、实时层数、图层操作记录及已完成的画面。`PlacementExecutor.recover_live_layer` 要求四个实际可见的角标，结合已记录手势和贴纸画面证据判断能否继续变换。保存意图未结算时先查原主页的新旧缩略图，不会再次按保存。现场不符即停，不能保证丢失草稿后仍可续画。

## 给维修助手的排错顺序

先用网页的 **复制 AI 修复报告**。报告显示可获得的源码位置、异常类型、Set、张序、已保存数、图层 UID 和动作。分享前复核姓名、路径、令牌、账号和图像。截图、配置、素材和整个输出目录默认留在本机。没有自动上传或后台调用 AI。

- 网页任务在 `outputs/studio/<id>/state.json`，读 `status`、`approval`、`diagnostic` 和 `execution_session`。生成失败查 `options`、选帧时间、模型环境和库存。预览未确认时禁止创建实装任务。
- 执行会话中先对照 `session.json` 的冻结指纹和 `state.json` 的 `phase/index/saved/route`。当前子任务看 `card_NNN/state.json` 的 `inflight`、`completed` 和 `plan.json`。界面张序与图层从 1 开始，文件索引从 0 开始。
- 页码和加号问题查 `editor/session.py`、`editor/ocr.py`。拖动、旋转和四角定位查 `editor/vision.py`、`editor/view.py` 和 `editor/executor.py`。看最后一次已验证截图和当前局部截图。检查遮挡、截图比例、输入延迟及计数，再考虑调整参数。
- 处于 `new_intent`、`duplicate_intent` 或 `save_intent` 时，记录只能证明尝试过。不要猜成功或失败，不重放点击、不删锁、不清 STOP、不改写完成计数。保存后卡顿的处理见 [恢复说明](SETUP.md)。需要实机动作时先让操作者核实当前页和草稿。
- 最小修复后先执行下面的离线回归。源包附带模拟设备和空位测试，不会操作真实游戏。代码变更时保留旧作品、持有量及最终图层校验。不得将模拟测试描述为真实保存。

```text
.venv/Scripts/python -B -X utf8 -m unittest discover -s tests
```

该命令用于解压后的发布源码目录。研究工程的 tests 还包含其他实验，请只选本包清单里的测试。交还结果时说明出错阶段、改动文件、复现方法、通过的用例和仍需本人核对的部分。
