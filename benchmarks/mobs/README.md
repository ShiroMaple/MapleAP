# 怪物识别基准与训练

离线命令从项目根目录执行。基准和训练脚本使用 Profile 原始配置，跳过个人覆盖项。仅采集新画面需要启动游戏。

短时遮挡和身份跟踪使用 [V0.5 固定视角连续帧工作台](scene.md)。下方按秒去重的训练样本不适合评估轨迹连续性。

## 在桌面程序采集和复核

1. 选好 `mscw_classic`，保持自动运行关闭，点击主窗口标签栏右侧的「怪物采集与标注」。**不要点击「运行」**。可以先导入一组原尺寸 PNG 熟悉操作。历史调参图请选择「新场次 · 回放」。
2. 每次新建前选择用途。训练、验证、盲测应来自独立游玩场次。避免把同一段连续画面切成多次采集分到不同集合。盲测不提供候选框和姿态复用。保存后，修改下拉框只会影响下次新建。
3. 让游戏处于可见状态，点击「新建只读采集」。自行操作角色即可，工作台不发送游戏输入。约每秒取一帧，自动跳过游戏区域近似帧。达到 30 张或 45 秒即停，随时可以点击「停止并复核」。切换游戏窗口、尺寸不符或连续 5 秒没有有效新帧会中止。关闭工作台会停止由它开启的捕获，原来已开的预览仍然保留。当前 macOS 原图为 1366 × 796，含标题栏，不要缩放或裁剪。
4. 先核对物种，再检查所有可见怪物。候选框可能包含遮住的部分。拖动框体可以移动，拖四角修边，右键删框，拖空白处补框，Shift 拖动可以叠框。选中框后按 O 标记遮挡，截断也算遮挡。图上的星号表示已标记。没有候选框的图也要逐张看，真正没有怪物时点「确认空场」。不确定就「跳过」。
5. 新怪可以在左下输入新名称后拖框。确认有清晰姿态的画面后，在后续帧点「复用上张已审姿态」，工具会用最近一张已确认正样本中未遮挡的框重新匹配。仅对外观相似的姿态有效。背景可能造成误报，务必复核。
6. 按回车或「确认整帧并继续」跳到下一张未审帧。点击「打开场次目录」查看原图、自动保存的 `draft.json` 和仅含确认帧的 `reviewed.yaml`。修改已审帧会撤回该帧，重新确认后才恢复。没有已审帧时没有导出清单。通过「继续标注」选择包含草稿的场次目录，保留目录名和原图。

DEBUG 默认目录为 `~/Library/Application Support/MSAP Debug/captures/mobs/mscw_classic/`，源码运行位于项目下的 `captures/mobs/mscw_classic/`。截图可能含聊天和角色资料，保留在本机。工作台默认读取 [MSCW 项目模板库](../../assets/templates/profiles/mscw_classic/monsters/README.md) 中已验证的八类，缺失或不兼容时提示切换到手工标注。其他版本的模板仅用于候选提示。可点击 [NiaDB 怪物资料库](https://meowdb.com/msclassic/zh-cn/monsters) 人工核对名称或出没地点，程序不抓取数据、不上传图片。参阅[站方复用说明](https://meowdb.com/reuse)。

将下面的场次名替换为实际目录名，直接复用已确认清单。请将旧模板调参场次保留在回放组。

```sh
root="$HOME/Library/Application Support/MSAP Debug/captures/mobs/mscw_classic"
.venv/bin/python -m tools.benchmark_mobs "$root/盲测场次名/reviewed.yaml" --templates "assets/templates/profiles/mscw_classic/monsters/verified" --out build/mob-blind-report
.venv/bin/python -m tools.train_mobs "$root/训练场次名/reviewed.yaml" "$root/验证场次名/reviewed.yaml" --out build/mob-dataset
```

## 运行基准

仓库自带的 5 张局部样本可单独运行。测试时把它们居中放入当前 Profile 尺寸的黑色画布。此项适合防回归，不能代表实际全屏精度。

```sh
.venv/bin/python -m tools.benchmark_mobs benchmarks/mobs/fixtures.yaml --stress --out build/fixture-report
```

本机完整复测使用两张此前在 macOS 采集的施工现场原帧，以及项目内已验证的怪物姿态目录。原帧保存在受 Git 忽略的 `benchmarks/mobs/captures/`，包含游戏聊天和角色信息，留在本机。未验证的跨版本素材单独保存在 candidates 下。没有这些文件时，省去对应的清单或 `--templates` 参数。

```sh
.venv/bin/python -m tools.benchmark_mobs benchmarks/mobs/fixtures.yaml benchmarks/mobs/native.yaml \
  --templates "assets/templates/profiles/mscw_classic/monsters/verified" --stress --repeat 5 --out build/mob-benchmark
```

[首轮数据](baseline.md)保留了首次比较的结果。`report.md` 列出每类命中、误报、漏检、原始遮挡分组和耗时。`report.json` 还含模型、模板、原图的摘要，推理后端与版本、每帧的标注、结果框、来源、得分、匹配关系和耗时。每次实验使用独立输出目录，保留旧报告方便比较。

| 路径 | 统计内容 |
|---|---|
| yolo | 指定 ONNX 权重，复用项目的缩放、类别过滤和非极大值抑制，关闭物品改判 |
| opencv | 当前 Profile 的稀疏颜色模板，不运行网络 |
| v0.3 | 与局部模式相同的单帧混合检测。保留现有物品改判，重叠时优先模板。yolo_post 表示经过原有后处理的网络结果 |
| external | 可选的独立实验。按 Profile 候选目录加载原图及镜像，以色键排除绿底，通过颜色定位和前景采样验证候选，无缩放 |

使用标注框与预测框的交并比（IoU）衡量位置重合度。按得分从高到低一对一匹配，默认 IoU 至少 0.5，重复框计误报。只评估统一的 mob 类。负帧误报为有任何误检的空场帧数除以全部空场帧数。各组独立统计，重复计时不增加样本量。`--stress` 在每个有目标的样本上，分别从左、右、上、下用灰色覆盖所有标注框约 25%，仍以原框评分。合成遮挡与现场遮挡分列。计时不含读盘、加载权重、生成遮挡、打分和移步控制。

## 如何解释第一轮

两张原帧相隔 20 秒，同一场景，已经参与模板校准。部分局部图取自同一批画面。不能把各组相加当成独立样本。蘑菇后露出的蓝蜗牛也标为目标，因此局部组为 6 个目标。独立 MSCW 测试集仍待采集。原帧不含空场，只有一张涂鸦负样本，尚不能判断线上误报率、连续跟踪效果或空放率。

模板按文件字节在各物种内去重。早期基准只对有对应标注的五类做比较，见 `config/profiles/mscw_classic.yaml` 中的 `vision.detection.template_benchmark`。通过一次匹配只说明对应姿态有价值。未出现的类别都待验证。右边界截断的章鱼、被立柱遮住的花蘑菇和被其他怪物遮住的蓝蜗牛是后续需补充的情形。新增 MSCW 独有怪物时先采集实机帧并标注种类，可独立进入网络评估，不要求已有模板。

## 直接编辑清单的备选流程

1. 游戏可用时，用「运行事件日志」中的保存画面功能导出原尺寸 PNG。保留不同日期、地图和角色遮挡情况，另收集空场、掉落物和类似怪物的背景。先按独立采集场次分组，避免把相邻帧分入不同集合。
2. 参照 [native.yaml](native.yaml) 新建自己的清单。每张图片都要标注全部可辨认的怪物，框住可见范围，坐标为原图左上角起算的 `[左, 上, 右, 下]`，右、下不含边界。遮挡或画面边缘截断填 `occluded: true`。空场明确填 `objects: []`。不要把未标注的图片当空场。图片路径相对清单文件。
3. 为每个场次分配唯一 `session`。不同帧可以共用同一场次。用 `train` 学习，用 `val` 选择训练轮次和阈值，最后才打开 `test` 检查泛化。模板采样帧归入 `replay`，黑底局部图归入 `fixture`。一次提交的清单会拒绝跨组复用场次、重复图像、无效框、分辨率或版本不匹配。不同命令间不会自动识别近似帧，应统一维护分组。
4. 先执行数据准备，它会写出单类 mob 的归一化标签、样本索引和 data.yaml。仅导出 train 和 val，两个集合都必须包含正样本。目录必须是新的，避免旧数据混入。下文中的 `captures/my-data.yaml` 是将来采集后创建的清单。

```sh
.venv/bin/python -m tools.train_mobs captures/my-data.yaml --out build/dataset-review
```

## 训练和导出

使用与桌面程序隔离的可选环境。本机已准备好该环境，只有新机器需要安装。训练时显式加 `--train`。默认使用 YOLOv8n 网络结构从头训练，可用 `--weights` 指定本地可信的检测模型 .pt 微调。现有社区 ONNX 是推理文件，不能作为训练起点直接传入。

```sh
uv venv --python .venv/bin/python build/mob-train-env
uv pip install --python build/mob-train-env/bin/python -r benchmarks/mobs/requirements-train.txt
```

```sh
build/mob-train-env/bin/python -m tools.train_mobs captures/my-data.yaml \
  --train --epochs 30 --imgsz 640 --batch 4 --device cpu --out build/mob-exp01
```

训练后对验证集表现最好的权重导出静态 ONNX。用相同清单、相同匹配门槛比较新旧模型。自训模型只有 mob 类，替换桌面应用的多类模型会影响其他功能，工具不会自动替换。建议先用不含 test 的清单调试，定稿时再连同独立 test 清单一起校验。

```sh
.venv/bin/python -m tools.benchmark_mobs captures/my-data.yaml --out build/community-val
.venv/bin/python -m tools.benchmark_mobs captures/my-data.yaml \
  --model build/mob-exp01/run/weights/best.onnx --out build/exp01-val
```

已用本机生成的 4 张几何图形训练帧与 2 张验证帧在 CPU 上跑通 1 轮训练、验证、导出和重新推理。该模型仅供检查流程，实际 MSCW 训练尚未开始。标签、训练和导出接口详见 [Ultralytics 数据格式](https://docs.ultralytics.com/datasets/detect/)、[训练说明](https://docs.ultralytics.com/modes/train/)与 [ONNX 导出](https://docs.ultralytics.com/modes/export/)。
