# AM-Bench · JAX 训练与 MuJoCo 评测

**[106 个环境的 JEPA 实测](#106-个环境的-jepa-实测)**　全量场景策略成功 3,102/3,180。另有[原 ACT 和 DP 腕图示范重训](#用原来的腕图示范训练-jepa)、[六段操作回放](JEPA_SUITE.md#回放六个展示回合)和[复现命令](JEPA_SUITE.md)。

空中机械臂怎样找到按钮、飞到墙前并完成按压？下方的 UAQuad 按钮专用模型用 **INTACT-JEPA 高精度策略**规划航点，BPTT 伺服跟踪航点，MuJoCo 模拟旋翼、机械臂和实际接触。模型通过腕部相机估计按钮位置。高层只有 **688 个推理参数**，加上检测器与低层共 **3,895 个**。

[运行预训练策略](#取回和使用预训练权重) · [参数与成绩](#三种高层策略的配对评测) · [分层架构](#从相机到执行器) · [训练与复核](INTACT.md) · [任务展示](#更多任务展示) · [完整实验记录](RESULTS.md)

![高精度 JEPA 在扰动条件下按下按钮，外视、腕部图像和接触特写同步播放](docs/media/press.svg)

**MuJoCo 实录**　种子 324002，开启视觉随机化、推力限幅、阻力和 2 mm 观测噪声。中间是检测器实际接收的腕图，左右两路仅用于展示。仿真用时 8.62 秒，柱塞移动 4.01 mm，达到 4 mm 成功阈值。按 2 倍速回放。支持 SVG 动画的浏览器可直接观看，开启减少动态效果时显示按压终帧。

## 106 个环境的 JEPA 实测

**12 个任务族，5 种本体，106 个独立策略。** 每个注册 ID 用 80 条 MuJoCo 示范训练，20 条留作离线验证。每个策略在 30 个新场景中执行完整回合，合计 **3,102/3,180（97.55%）**，其中 88 个 ID 达到 30/30。该结果来自**场景 JEPA**，依赖任务专用标定、可见工件和复位时获取的固定相机深度图。原 ACT、DP 使用的腕部相机另做了[独立实验](#用原来的腕图示范训练-jepa)。

![JEPA 从腕图按下按钮，从固定相机规划擦窗、插销两项任务](docs/media/contact.svg)

左侧的 OmniHexa 按钮使用原始示范训练的腕图 JEPA，种子 371001。中间的 UAQuad 擦窗和右侧的 FAHexa 插孔使用场景 JEPA，种子 430001。擦窗必须接触力超过 1.25 N 并清除全部四个污点，插孔按销尖位置计分。

![场景 JEPA 执行采果、装框与开柜取罐](docs/media/transport.svg)

第二排都是场景 JEPA，种子 430001。左侧摘下黄果并松爪入筐，中间提起框架并对准四根销，右侧拉开柜门、提罐并放上柜顶。两排均从成功回合的 MuJoCo 状态渲染，按操作片段进度对齐，外部跟拍镜头只用于展示。[回放片段和完整命令](JEPA_SUITE.md#回放六个展示回合)

### 各任务成功次数

每个本体列显示标准末端绝对指令、PID、常规速度的 30 个回合。「扩展」合并其余 46 个 ID，包括 L1、MPC、Fast 和 BaseJoint。最后一列把定位特征固定为训练集均值，复用原权重、控制器和相同的 30 个种子。总计按回合汇总。

| 任务 | UAQuad | FAHexa | OmniHexa | UAHexa | EE | 扩展 | 全部 ID | 固定为均值 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 按钮 PressButton | 30 | 30 | 30 | 30 | 30 | 180/180 | **330/330** | 12/330 |
| 擦窗 WipeWindow | 30 | 30 | 30 | 30 | 30 | 90/90 | **240/240** | 0/240 |
| 滑块 PushSlider | 30 | 30 | 30 | 30 | 30 | 180/180 | 330/330 | 1/330 |
| 开门 OpenDoor | 30 | 30 | 30 | 30 | 30 | 90/90 | 240/240 | 161/240 |
| 扳杆 PullLever | 25 | 30 | 30 | 28 | 30 | 90/90 | 233/240 | 11/240 |
| 转阀 RotateValve | 30 | 11 | 28 | 29 | 30 | 156/180 | 284/330 | 0/330 |
| 插孔 PegInHole | 28 | 29 | 28 | 21 | 29 | 84/90 | 219/240 | 0/240 |
| 检测 NDT | 30 | 30 | 30 | 30 | 30 | 90/90 | 240/240 | 240/240 |
| 开柜取放 CabinetPickPlace | 30 | 30 | 29 | 30 | 30 | 90/90 | 239/240 | 133/240 |
| 装框 FrameAssembly | 30 | 30 | 30 | 30 | 30 | 90/90 | 240/240 | 14/240 |
| 采果 LemonHarvesting | 30 | 30 | 30 | 30 | 30 | 120/120 | 270/270 | 0/270 |
| 投球 TossBall | 30 | 30 | 30 | 27 | 30 | 90/90 | 237/240 | 34/240 |
| **合计** | **353/360** | **340/360** | **355/360** | **345/360** | **359/360** | **1,350/1,380** | **3,102/3,180** | **606/3,180** |

视野里每次出现的位置很重要。固定为均值后，插孔、擦窗和采果全部失败。NDT 的目标本来就固定，两组均为 240/240。转阀占 78 个失败回合中的 46 个，FAHexa 的常规 PID 和 BaseJoint PID 分别只成功 11 和 12 次。模型在重置时规划一次，接触后靠低层反馈，无法根据当前阀角重规划。

每份场景模型的推理网络有 **1,228–1,340** 个参数。计入轨迹基、时间索引和归一化常量后，每份共 **21,398–31,418** 个数值，另有三个部署校准设置。相机隐藏机器人几何以免遮挡，使用已知工件尺寸，柜内另有固定视角。这个消融只测量场景定位的贡献。[模型结构、全部训练步骤与逐回合核验](JEPA_SUITE.md)

### 用原来的腕图示范训练 JEPA

从 `research` 的 UAQuad、OmniHexa 按钮和擦窗原始记录各读出 100 条成功示范。四组均完成 JAX 训练，每个长训版本 20,000 步。高层接收两帧腕图和本体状态，结合已发指令与时间持续更新动作块。下表左侧回测沿用历史种子，右侧为调好部署配置后另测的新场景。历史结果来自原平台，JEPA 使用 MuJoCo 3.3.7，视角、接触模型、输入分辨率和训练预算有差异。

| 原始示范 | 历史 ACT / DP | 腕图 JEPA 历史种子回测 | 腕图 JEPA 新种子 | 训练 / 推理参数 |
| --- | --- | ---: | ---: | ---: |
| UAQuad 按钮 | 0/30 · 30/30 | 23/30 | **28/30** | 28,519 / 27,423 |
| UAQuad 擦窗 | 0/30 · 未完成 | 8/30 | **10/30** | 28,583 / 27,487 |
| OmniHexa 按钮 | 两项均未完成 | 30/30 | **30/30** | 28,519 / 27,423 |
| OmniHexa 擦窗 | 两项均未完成 | 0/30 | **0/30** | 28,583 / 27,487 |

相同的 JAX 图像策略入口下，ACT 推理用 194,856 个参数，带视觉规划和指令历史的 DP 用 1,187,861 个。腕图按钮 JEPA 分别少 **85.9%** 和 **97.7%**。历史 UAQuad 按钮 DP 仍有更高的成功次数。OmniHexa 擦窗从原示范迁移仍失败，改用本分支新采的腕图重训后成功 10/30。新示范的 FAHexa BaseJoint 按钮为 29/30。[原腕图训练](source/ambench_learn/ambench_jax_learn/WRIST_JEPA.md) · [所有腕图实验和参数核对](JEPA_SUITE.md#腕图策略的实验记录)

## 三种高层策略的配对评测

这里单独比较 UAQuad 按钮的分层控制策略。固定检测器、相机标定、BPTT 低层和成功判据。三种高层各训练 20,000 步，同一批 30 个留出场景各跑默认和扰动两种条件，共 180 个回合。

| 高层策略 | 高层训练参数 | 高层推理参数 | 全链路推理参数 | 成功次数 | 跟踪 RMSE | 平均控制步数 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **INTACT-JEPA 高精度** | **824** | **688** | **3,895** | **60/60** | **10.08 mm** | **997.3** |
| ACT | 57,188 | 39,108 | 42,315 | 60/60 | 20.31 mm | 1,125.5 |
| Diffusion Policy（DP） | 289,700 | 289,700 | 292,907 | 60/60 | 20.42 mm | 1,139.7 |

**三种策略成功次数相同，JEPA 在每个配对回合的跟踪误差都更低。** 高精度 JEPA 相比 ACT 和 DP 分别减少 **98.24% 和 99.76%** 的高层推理参数，平均跟踪误差分别降低 **50.34% 和 50.62%**。全链路计入共享的 81 参数检测器和 3,126 参数伺服。跟踪误差衡量末端位置与执行指令的距离，按回合计算 RMSE 后等权平均。[统计口径与复核命令](INTACT.md#复核三种高层的参数和成绩)

![种子 324002 的三种上层轨迹和指令跟踪误差，同步时间游标](docs/media/tracking.svg)

上图对照同一扰动场景中的三条轨迹。左列是末端在世界坐标 XZ 平面的轨迹，右列是三维指令跟踪误差。曲线从 120 Hz 的记录中按 30 Hz 抽样，统计使用全部控制步。圆点按相同的仿真时钟移动，按压成功后停在终点。每行数字为该回合的 RMSE 和耗时。[直接查看回放](docs/media/press.svg) · [单独查看轨迹](docs/media/tracking.svg)

## 从相机到执行器

![分层架构图，视觉定位输出目标位移，高层生成四帧动作块，低层伺服输出速度和加速度残差，夹爪单独送入控制器](docs/media/architecture.svg)

1. **视觉定位**　检测器从 192×192 腕图分割按钮。结合末端位姿、相机标定与多帧视线，得到相对起点的三维目标位移。
2. **高层规划**　将末端相对位置和夹爪宽度组成状态，将视觉位移和闭合宽度组成目标。用共享编码器将二者映射到同一空间，取编码之差作为意图，结合上一动作和时钟生成 4 个航点。每 2 个轨迹点重算一次，末段平滑收敛到视觉估计位置。
3. **低层控制**　伺服网络根据航点误差、实际跟踪误差与上一速度输出三维速度和加速度残差。速度积分得到位置指令，夹爪指令直接传递。逆运动学、旋翼分配和关节控制驱动 MuJoCo，产生下一次观测。

当前 `--pretrained` 只提供高精度 JEPA，适用于 `PressButton-Am-UAQuad-Abs-PID-Direct-v0`。这一版基于 AM-Bench `research@ca6fdc2`，在 Linux 用 Docker 管理 JAX、Flax、Optax 和原生 MuJoCo。基准覆盖 12 个任务族、5 种本体、106 个注册 ID。脚本专家在种子 42–44 共成功 318/318，学习策略单独计分。

<details>
<summary>其他任务和通用图像策略的历史结果</summary>

| UAQuad 任务和策略 | 成功次数 | 条件 |
| --- | ---: | --- |
| 按钮 · JAX 图像 DP，新示范 | **30/30、28/30** | 两次独立的默认 GPU 长训，终评种子 33001–33030。首轮达到历史成功次数，另测 133001–133030 为 28/30。 |
| 按钮 · 同一训练配置加 `--deterministic` | **30/30、30/30** | 两次 40 轮长训的 8 份检查点逐字节相同。第 14,660 步在 33001–33030 终评，另测 183001–183030 为 27/30。 |
| 按钮 · JAX 图像 DP，原始示范 | 28/30 | 原始网格、近似历史配色，另测 143001–143030 为 29/30。 |
| 按钮 · 像素分类器、高层 DP 和低层伺服 | 60/60 | 103001–103030 和 173001–173030，两批加入视觉随机化和推力限幅后也成功 60/60。 |
| 按钮 · 归档 π₀、π₀.₅ | 2/3、3/3 | 原网格、近似研究配色，种子 42–44，每次执行 16 个动作。8 步配置的种子 42 均超时。 |
| 擦窗 · JAX ACT，原始示范 | 0/30 | 与历史结果一致，尚未学会擦窗。 |

同一批种子的成功次数不能代表所有场景或所有策略。历史示范重训、独立新种子和失败记录见[实验记录与限制](RESULTS.md)。

</details>

首次使用先完成第 1 节。第 2 节介绍高低层联合推理与原 ACT、DP 对照。第 3 节提供通用图像 DP 的采集、短训、长训、选模、终评和 GUI 命令。

## 1. 配置和首次运行

在仓库根目录执行。Linux x86-64，Docker Engine 和 BuildKit，GUI 需要 X11 或 XWayland。GPU 训练还需要 NVIDIA 驱动、可用显卡和 NVIDIA Container Toolkit。先核对当前目录、Docker 存储目录与剩余空间。

```bash
df -h .
docker info --format '{{.DockerRootDir}}'
./am build
./am list
./am eval --steps 8
./am eval --seed 42 --out outputs/first
./am play
```

默认任务是 `PressButton-Am-UAQuad-Abs-PID-Direct-v0`。不传策略参数时运行脚本专家。终端打印每轮结果与汇总，带 `--out` 时保存 `results.json`。比较实验使用不同目录。同名训练、数据或锁定目录可能被拒绝。

```bash
nvidia-smi
./am --gpu 0 build
./am --gpu 0 python -c 'import jax; print(jax.devices())'
```

`./am` 选择 `ambench:jax-cpu` 或 `ambench:jax-cuda`。构建文件在 [docker/](docker/)，基础镜像固定到摘要，Python 3.12，JAX 0.8.1，MuJoCo 3.3.7。默认 CPU 评测走 OSMesa。使用 `--gpu N` 只开放卡 N，容器内对应 `CudaDevice(id=0)`。代码挂在 `/work`，默认只读。外部数据用 `./am --dataset-mount <目录> ...` 只读挂到 `/dataset`。

运行输出、临时目录、HOME 和编译缓存放在仓库 `outputs/` 中，均不入 Git。启动器将 `TMPDIR` 指向 `outputs/tmp`，容器内为 `/work/outputs/tmp`。GUI 只读挂载宿主的 `/tmp/.X11-unix` 显示套接字。镜像和构建缓存由 Docker 管理，运行前请确认上面查到的 Docker 存储路径有足够空间。

### 取回和使用预训练权重

**106 个环境的权重和腕图按钮模型**　服务器数据盘另存一套 [110 份推理文件的校验清单](source/ambench/ambench_jax/suite-jepa-v1.sha256)。下面两条路径分别运行外部相机擦窗和腕图按钮。两种模型都支持 `eval` 和 `play`。首次使用需要读取服务器的权限，或按[多任务训练说明](JEPA_SUITE.md)从头训练。

```bash
suite=outputs/pretrained/suite-jepa-v1
mkdir -p "$suite"
rsync -a "tencent-231:/diff/dzp_is_sb/ambench-jax/$suite/" "$suite/"
manifest="$PWD/source/ambench/ambench_jax/suite-jepa-v1.sha256"
(cd "$suite" && sha256sum -c "$manifest")
./am eval --task WipeWindow-Am-UAQuad-Abs-PID-Direct-v0 \
  --scene-jepa "$suite/scene/WipeWindow-UAQuad.npz" --seed 430001
./am play --task PressButton-Am-OmniHexa-Abs-PID-Direct-v0 \
  --checkpoint "$suite/wrist/PressButton-OmniHexa.npz" --size 64 --seed 371001
```

**UAQuad 按钮专用策略**　权重单独存放在服务器数据盘。已有 `outputs/pretrained/press-intact-v2` 可跳过同步。新工作区需要对该服务器有读取权限。无服务器访问权限也可按第 2 节和 [INTACT 训练说明](INTACT.md) 从头训练，并通过 `--motion`、`--detector`、`--low-level` 指定自己的权重。

```bash
bundle=outputs/pretrained/press-intact-v2
mkdir -p "$bundle"
rsync -a "tencent-231:/diff/dzp_is_sb/ambench-jax/$bundle/" "$bundle/"
manifest="$PWD/source/ambench/ambench_jax/press-intact-v2.sha256"
(cd "$bundle" && sha256sum -c "$manifest")
./am eval --pretrained --seed 324001 --episodes 3 --out outputs/intact-quick
./am play --pretrained --seed 324001
```

`--pretrained` 启动时核对[三份权重的 SHA-256](source/ambench/ambench_jax/press-intact-v2.sha256)。`motion.npz` 为高精度高层，`detector.npz` 和 `servo.npz` 为三种策略共用的检测器和伺服。窗口内空格暂停，方向键逐帧，C 切换镜头，M 接管，R 重置，Esc 退出。

复现开头的扰动场景并录制内置外视、基座和腕部三机位。README 的外视与接触特写另用了展示相机，未参与推理。

```bash
stress=(--visual-randomization --saturation --drag --observation-noise 0.002)
./am play --pretrained --seed 324002 "${stress[@]}"
./am eval --pretrained --seed 324002 "${stress[@]}" --video scene base ee \
  --video-size 384 --tracking --out outputs/press-demo-video
./am python -m ambench_jax.playback --input outputs/press-demo-video --gif
```

## 2. 最小完整实验

高精度策略的[采集、短训与长训](INTACT.md#采集短训与长训)使用 `./am intact-train`。下面保留 ACT 和 DP 基线及共用的检测器与伺服训练方式。

下面从空目录采集新轨迹并训练一个目标条件扩散策略。采集在 CPU 上运行，训练命令使用 GPU 0，可按需删除 `--gpu 0` 使用 CPU。两次训练独立初始化，避免短训的学习率计划影响长训。模型以完整轨迹划分，前 80 条训练，最后 20 条验证。训练结束检查日志里的 `validation_loss` 和实际步数。

```bash
./am record --seed 10001 --episodes 100 --no-rgb --out outputs/native100
# 核对采集汇总里的 successes 为 100
./am python -m ambench_jax_learn.canonical replay --input outputs/native100 --episode 0

./am --gpu 0 python -m ambench_jax_learn.trajectory --dataset outputs/native100 \
  --policy dp --steps 100 --out outputs/native-short
./am eval --motion outputs/native-short/motion-100.npz --steps 96

./am --gpu 0 python -m ambench_jax_learn.trajectory --dataset outputs/native100 \
  --policy dp --steps 20000 --out outputs/native-long
model=outputs/native-long/motion-20000.npz
./am eval --motion "$model" --seed 33001 --episodes 30 --out outputs/native-eval
./am eval --motion "$model" --seed 64001 --episodes 30 --visual-randomization \
  --saturation --out outputs/native-stress
./am eval --motion "$model" --seed 42 --tracking --size 192 \
  --video ee base scene --out outputs/demo
./am python -m ambench_jax.playback --input outputs/demo --gif
./am play --motion "$model"
```

本地打开 `outputs/demo/index.html` 即可同步回放三路录像。空格暂停，方向键逐帧，拖动时间轴定位。保留同目录的 MP4，浏览器需能播放 H.264。`--gif` 还会从第一条有视频的回合生成预览。

这个模型专用于 UAQuad 按钮。可用 `--policy act` 和独立的输出目录训练目标条件 ACT。示范动作经重采样得到 64 个时刻的前进比例、横向偏差和夹爪命令，条件为起终点位移。部署时，[腕部视觉跟踪器](source/ambench/ambench_jax/policy.py)用 192×192 RGB 红色区域、相机标定、多帧视线和本体姿态估计目标。策略没有使用按钮位置真值或专家动作。红色标记、朝向和工作空间先验限制了它的适用范围。训练只需要示范动作，所以这里可省去录制 RGB。具体网络与相对动作的定义见 [trajectory.py](source/ambench_learn/ambench_jax_learn/trajectory.py)。

另一条可复现路径可直接训练视觉伺服。它使用随机化的二阶末端响应模型做 BPTT，10 Hz 网络同时输出末端目标速度和低层加速度残差。部署时用 120 Hz 插值和实际旋翼控制。训练代理没有模拟完整多刚体接触，最终成功必须在 MuJoCo 中重新测量。

```bash
./am --gpu 0 servo-train --steps 100 --out outputs/servo-short
./am --gpu 0 servo-train --steps 10000 --out outputs/servo-long
./am eval --servo outputs/servo-long/servo-10000.npz --seed 33001 --episodes 30 --out outputs/servo-eval
./am play --servo outputs/servo-long/servo-10000.npz
```

### 可选的学习式检测与高低层联合推理

用带图示范训练像素分类器，替代红色阈值。训练时把示范终点投影到之前的腕部画面，按远近采样前景和背景。使用相机标定固定、动作以夹持中心为基准的原生示范。直接混用历史连杆坐标会造成投影偏差。下列 `rgb100` 还可用于[通用图像策略长训](RESULTS.md)。

```bash
./am record --seed 10001 --episodes 100 --size 64 --out outputs/rgb100
./am python -m ambench_jax_learn.detector --dataset outputs/rgb100 --out outputs/learned-mask

motion=outputs/native-long/motion-20000.npz
detector=outputs/learned-mask/detector.npz
servo=outputs/servo-long/servo-10000.npz
./am eval --motion "$motion" --detector "$detector" \
  --seed 83001 --episodes 30 --out outputs/motion-detector

# Bash 数组供评测和 GUI 复用
combined=(--motion "$motion" --detector "$detector" --low-level "$servo")
./am eval "${combined[@]}" --seed 23001 --episodes 10 --out outputs/combined-check
./am eval "${combined[@]}" --seed 33001 --episodes 30 --out outputs/combined-filtered
./am eval "${combined[@]}" --seed 103001 --episodes 30 --out outputs/combined-fresh
./am eval "${combined[@]}" --seed 103001 --episodes 30 --visual-randomization --saturation \
  --out outputs/combined-stress
./am eval "${combined[@]}" --seed 173001 --episodes 30 --out outputs/combined-independent
./am eval "${combined[@]}" --seed 173001 --episodes 30 --visual-randomization --saturation \
  --out outputs/combined-independent-stress
./am eval "${combined[@]}" --seed 183001 --episodes 30 --out outputs/combined-paired
./am play "${combined[@]}" --seed 103001
```

以上命令复用本节的长训结果。[实测组合](RESULTS.md)使用本机独立训练的 `outputs/docker-long/motion-20000.npz`。要对照该次实验，把第 2 节 20,000 步 DP 训练命令的输出目录改为 `outputs/docker-long`，并在构造数组前修改 `motion`。对照 `results.json` 的 `summary` 中的 `sha256`、`detector_sha256` 和 `low_level_sha256`，可核实三份权重。

- `--detector` 可配合 `--motion` 或独立的 `--servo`。启用分类器时，定位器在深度拟合中降低远处小轮廓的权重。省略时沿用红色阈值和未加权拟合。
- `--low-level` 需要 `--motion`。高层给出移动航点和夹爪命令，低层 BPTT 网络每秒更新 10 次速度和加速度残差。跟踪移动航点时，速度取 35% 新预测和 65% 上次速度，按 120 Hz 积分。省略低层模型时直接平滑航点指令。
- 这三个模型分别训练。组合策略仍依赖相机标定和显式定位，成功率只适用于 UAQuad 按钮专用流程。下节通用图像 DP 的输入和训练目标不同。

## 3. 通用图像模仿学习与远程大模型

JEPA 使用 `./am train --policy jepa`。[原始腕图与命令坐标](source/ambench_learn/ambench_jax_learn/WRIST_JEPA.md)和[新采腕图重训](JEPA_SUITE.md#腕图策略的实验记录)分别给出具体配置。通用模型用 `--checkpoint`，接受腕部 RGB 和本体状态。可先小规模训练验证安装。正式实验应重新采集完整训练集，改用空输出目录。默认预测 16 步，动作间隔 50 ms，执行前 8 步后重新规划，即每 0.4 秒一次。按 120 Hz 插值执行。`record` 和 `play` 加 `--base-rgb` 可以同步录制基座与腕部画面，主模型只用腕部画面。

```bash
./am record --seed 51 --episodes 3 --size 64 --out outputs/rgb-demo
./am python -m ambench_jax_learn.canonical export --input outputs/rgb-demo --out outputs/press-v3
./am python -m ambench_jax_learn.canonical validate --input outputs/press-v3
./am python -m ambench_jax_learn.canonical replay --input outputs/press-v3 --episode 0
./am --gpu 0 train --dataset outputs/press-v3 --policy dp --image-size 64 \
  --batch-size 8 --steps 100 --out outputs/press-short
./am eval --checkpoint outputs/press-short/latest.npz --size 64 --steps 96
```

### 用腕部相机、实测状态和上一条控制指令训练 DP

使用第 2 节的 `outputs/rgb100`。如果已采集，跳过下方第一行。这个版本在上一条指令上预测增量，减少机械臂滞后对插值起点的影响。训练时随机调整图像亮度和颜色，额外学习从当前位置到示范终点的位移。部署只读取相隔 6 个控制步的两张腕部 RGB、实测状态、已经发出的指令和回合计时。无需相机标定、检测器或目标真值。

```bash
./am record --seed 10001 --episodes 100 --size 64 --out outputs/rgb100
history=(train --policy dp --visual-plan --command-history --image-size 64
         --batch-size 64 --dataset outputs/rgb100 --train-episodes 80)
./am --gpu 0 "${history[@]}" --color-jitter --steps 100 --out outputs/color-short
./am eval --checkpoint outputs/color-short/latest.npz --size 64 --seed 13104 --steps 128
./am --gpu 0 "${history[@]}" --color-jitter --epochs 40 --save-every 7330 --log-every 500 --out outputs/color-dp
./am python -m ambench_jax_learn.select --run outputs/color-dp --size 64 --require-eight --out outputs/color-select
./am python -m ambench_jax_learn.audit --input outputs/color-select

policy=outputs/color-select/selected.npz
./am eval --checkpoint "$policy" --size 64 --seed 133001 --episodes 30 --out outputs/color-fresh
./am eval --checkpoint "$policy" --size 64 --seed 183001 --episodes 30 --out outputs/color-paired
./am eval --checkpoint "$policy" --size 64 --seed 123001 --episodes 30 --out outputs/color-matched
./am eval --checkpoint "$policy" --size 64 --seed 123001 --episodes 30 \
  --saturation --visual-randomization --out outputs/color-stress
./am eval --checkpoint "$policy" --size 64 --seed 34002 \
  --video scene base ee --video-size 192 --out outputs/color-video
./am python -m ambench_jax.playback --input outputs/color-video --gif
./am play --checkpoint "$policy" --size 64 --seed 34002
```

这批数据每轮 1,466 次更新，每 5 轮保存一次。换数据集时按 `config.json` 的 `epoch_steps` 调整保存间隔。选模用 23001–23010，比较八份快照，先比成功数，再比留出损失。程序写入 `locked.json` 后才在 33001–33030 终评。检查 `results.json` 的 `summary` 和逐回合记录。`audit` 检查摘要、排名与计分，`--require-success` 额外要求所有终评回合成功。在浏览器打开 `outputs/color-video/index.html` 查看种子 34002 的独立录像。

如需保存全部 30 条终评录像，用已锁定的权重重新执行相同的种子，逐帧解码并比对结果。在浏览器打开 `outputs/color-final-video/index.html` 可以切换回合。下面最后一步额外检查能否复现首轮的 30 次成功。如果重训出现超时，去掉 `--require-success` 可单独核验录像和报告。

```bash
./am eval --checkpoint outputs/color-select/selected.npz --size 64 --seed 33001 --episodes 30 \
  --video scene base ee --video-size 192 --out outputs/color-final-video
./am python -m ambench_jax.playback --input outputs/color-final-video --gif
./am python -m ambench_jax_learn.audit --input outputs/color-select \
  --reference outputs/color-final-video/results.json --require-success
```

### 在固定硬件上复核 GPU 训练

即使数据、随机种子、代码和镜像相同，GPU 选用的计算方法仍可能导致两次训练结果不同。可在 `train` 前加 `--deterministic`，关闭 XLA GPU 算法自动调优，限制非确定性算子，并固定 cuBLAS 工作区设置。此选项在本地镜像测试，可能降低吞吐量。使用原来的 `history` 数组、数据和 GPU，先在两个独立容器中核对短训检查点。

```bash
for run in 1 2; do
  ./am --gpu 0 --deterministic "${history[@]}" --color-jitter --steps 1000 \
    --save-every 500 --log-every 100 --out "outputs/fixed-$run"
done
sha256sum outputs/fixed-{1,2}/step-*.npz
cmp outputs/fixed-{1,2}/step-0001000.npz
./am eval --checkpoint outputs/fixed-1/latest.npz --size 64 --seed 13506 --steps 128
./am --gpu 0 --deterministic "${history[@]}" --color-jitter --epochs 40 \
  --save-every 7330 --log-every 500 --out outputs/fixed-dp
./am python -m ambench_jax_learn.select --run outputs/fixed-dp --size 64 --require-eight --out outputs/fixed-select
./am python -m ambench_jax_learn.audit --input outputs/fixed-select
./am eval --checkpoint outputs/fixed-select/selected.npz --size 64 --seed 183001 --episodes 30 \
  --out outputs/fixed-fresh
./am play --checkpoint outputs/fixed-select/selected.npz --size 64
```

若需复核完整长训，在同一台机器上用新容器重新训练，逐个比较 8 份检查点。这里的 `cmp` 核对文件的每个字节。没有输出且退出码为 0 表示相同。

```bash
./am --gpu 0 --deterministic "${history[@]}" --color-jitter --epochs 40 \
  --save-every 7330 --log-every 500 --out outputs/fixed-repeat
(
  set -e
  cmp outputs/fixed-dp/config.json outputs/fixed-repeat/config.json
  files=(outputs/fixed-dp/step-*.npz)
  test "${#files[@]}" -eq 8
  for file in "${files[@]}"; do
    cmp "$file" "outputs/fixed-repeat/${file##*/}"
  done
)
```

本机首次确定性训练满 40 轮后选中了第 14,660 步。用重复训练中对应的文件直接复测，比较每回合的步数、成功、超时、跟踪误差和柱塞行程。若重新训练选中了其他步数，请以本次 `locked.json` 为准。

```bash
./am eval --checkpoint outputs/fixed-repeat/step-0014660.npz --size 64 \
  --seed 33001 --episodes 30 --out outputs/fixed-confirm
./am python -m ambench_jax_learn.audit --input outputs/fixed-select \
  --reference outputs/fixed-confirm/results.json --require-success
```

### 对照颜色增强并核验完整终评录像

复用上方 Bash 数组，去掉 `--color-jitter`。录像分辨率独立于策略输入。终评开始前固定录像参数，使用相同的权重和种子再做无录像对照。

```bash
./am --gpu 0 "${history[@]}" --steps 100 --out outputs/history-short
./am eval --checkpoint outputs/history-short/latest.npz --size 64 --steps 128

./am --gpu 0 "${history[@]}" --epochs 40 --save-every 7330 --log-every 500 --out outputs/history-dp
./am python -m ambench_jax_learn.select --run outputs/history-dp --size 64 \
  --require-eight --out outputs/history-select --final-video scene base ee --video-size 192
./am python -m ambench_jax.playback --input outputs/history-select --gif

policy=outputs/history-select/selected.npz
./am eval --checkpoint "$policy" --size 64 --seed 33001 --episodes 30 --out outputs/history-no-video
./am python -m ambench_jax_learn.audit --input outputs/history-select \
  --reference outputs/history-no-video/results.json
./am eval --checkpoint "$policy" --size 64 --seed 123001 --episodes 30 --out outputs/history-fresh
./am eval --checkpoint "$policy" --size 64 --seed 123001 --episodes 30 \
  --saturation --visual-randomization --out outputs/history-stress
./am play --checkpoint "$policy" --size 64 --seed 123001
```

在浏览器打开 `outputs/history-select/index.html` 查看每次尝试。核验会逐帧解码三路视频，比较有无录像时的步数、成功、超时和物理指标。

### 只用实测状态与图像的对照组

同样使用示范终点辅助监督，省去历史指令和计时。用以下命令复现前一版实验。

```bash
train=(train --policy dp --visual-plan --dataset outputs/rgb100 --train-episodes 80
       --image-size 64 --batch-size 64)
./am --gpu 0 "${train[@]}" --steps 100 --out outputs/plan-short
./am eval --checkpoint outputs/plan-short/latest.npz --size 64 --steps 100
./am --gpu 0 "${train[@]}" --steps 40000 --save-every 5000 --log-every 1000 --out outputs/plan16
./am python -m ambench_jax_learn.select --run outputs/plan16 \
  --size 64 --require-eight --out outputs/plan16-select
./am play --checkpoint outputs/plan16-select/selected.npz --size 64
```

筛选和终评使用相同协议。用 `--size 64` 匹配训练图像，避免默认的 384 像素渲染再缩放改变小物体的边缘。

用 `--execute` 可在评测、录制或 GUI 中覆盖每次执行的动作数。数值应在 1 和模型预测长度之间，省略时使用训练配置。以下对照保持权重不变，将重新规划间隔从 0.4 秒改为 0.6 秒。

```bash
for k in 8 12; do
  ./am eval --checkpoint outputs/plan16-select/selected.npz --size 64 --execute "$k" \
    --seed 113001 --episodes 30 --out "outputs/plan16-execute-$k"
done
./am play --checkpoint outputs/plan16-select/selected.npz --size 64 --execute 12
```

[学习与数据手册](source/ambench_learn/ambench_jax_learn/README.md)包含 ACT、DP 的完整命令、恢复训练、筛选快照、LeRobot v3 合并和验证、[中断录制恢复](source/ambench_learn/ambench_jax_learn/RECOVERY.md)、UMI Zarr 转换、20 Hz v2.1 导出、π₀ 和 π₀.₅ 多任务训练与单任务微调、HTTP 与 WebSocket 推理。OpenPI 需要单独的 Docker 镜像、固定的 `ext/openpi`、基础权重和词表。只在需要该镜像时运行 `git submodule update --init ext/openpi`。主流程不需要初始化子模块。

外部模型服务建议只绑定回环地址。本机通过 SSH 转发，在容器中加 `--host-network`，使用 `--checkpoint http://127.0.0.1:8123` 或 `--openpi 127.0.0.1:18137`。服务负责高层推理，本地 MuJoCo 负责低层控制、物理和 GUI。历史 EE 示范的连杆状态需加 `--research-state`。新示范使用夹持中心，无需该选项。默认语言提示随任务变化，可用 `--prompt` 覆盖。

## 4. 本地交互与人工示范

默认使用轻量几何。需要原始本体外形时按[原始本体网格](source/ambench/ambench_jax/assets/README.md#原始本体网格)从 Git 历史离线提取，在 `play`、`eval` 或 `record` 后加 `--robot-meshes outputs/scorpion-meshes`。外形会改变腕部观测。评测视觉策略时请记录是否启用网格。

```bash
./am play --task RotateValve-Am-OmniHexa-Abs-PID-Direct-v0
./am play --hold --seed 4201 --size 64 --out outputs/teleop
```

第二条命令让机器人悬停，仿真计时继续。进入窗口可先按空格暂停，在实时画面的最新帧按 M 接管，再按空格继续。按钮任务 20 秒超时，按 R 重开。带 `--out` 时每个成功回合保存一份 NPZ，包含控制前的实测状态、动作、低层残差、种子、配置和可选腕部 RGB。跳过和超时的回合不写示范。回放使用独立显示状态，不会重复写帧。打开已有记录时请换新目录或种子。

| 操作 | 快捷键 |
| --- | --- |
| 暂停、逐帧后退或前进、从头回放 | 空格、← / →、Backspace |
| 新种子、变速、退出 | R 或 N、− / +、Esc |
| 切换自由 / 场景 / 腕部 / 基座镜头、恢复跟随、轨迹 | C、F、T |
| 旋转、平移、缩放 | 鼠标左拖、右拖、滚轮 |
| 接管或归还、前后、左右、高度、夹爪 | M、W/S、A/D、E/Q、G |
| 滚转、俯仰、偏航 | U/O、I/K、J/L |

X11 需有可用的 `DISPLAY` 和 `XAUTHORITY`。启动脚本只读映射显示套接字和授权文件。手柄通过 `./am --gamepad /dev/input/by-id/<手柄的-event-joystick> play --hold` 单独传入可读事件设备，按 M 激活。左摇杆平移，RT/LT 升降，LB/RB 滚转，右摇杆俯仰与偏航，A 控制夹爪。六轴居中设备可在 `play` 后加 `--raw-axes`。设备需能被 GLFW 识别。已测模拟输入，实体设备尚待验证。

## 5. 任务、控制与诊断

### 更多任务展示

![脚本专家的旋转阀门、向上扳杆和投球入筐回放](docs/media/tasks.svg)

三个片段均为 **UAQuad 脚本专家**在种子 42 上的真实 MuJoCo 轨迹。按操作片段进度对齐，三个任务的完整用时依次为 15.83、19.42 和 6.35 秒。脚本专家可读取任务状态，这些回合独立于上方的视觉策略评测。

```bash
./am play --task RotateValve-Am-UAQuad-Abs-PID-Direct-v0 --seed 42
./am play --task PullLever-Am-UAQuad-Abs-PID-Direct-v0 --seed 42
./am play --task TossBall-Am-UAQuad-Abs-PID-Direct-v0 --seed 42
```

### 任务定义与诊断

[任务说明](source/ambench/ambench_jax/tasks/README.md)逐项列出场景、判据、时间上限和已知失败。[本体与控制器](source/ambench/ambench_jax/assets/README.md)给出质量、坐标、URDF 来源、逆运动学、推力分配、PID、L1、MPC 与近似。支持 EE、UAQuad、UAHexa、FAHexa、OmniHexa。默认脚本能读取目标状态，不能用其成功率替代学习策略结果。

```bash
./am matrix --steps 8
./am matrix --seed 42 --episodes 3 --out outputs/matrix
./am python -m ambench_jax.matrix outputs/matrix/results.json --output outputs/matrix-merged.json \
  --expect-count 318 --expect-families 12
./am eval --task PressButton-Am-FAHexa-BaseJoint-Abs-PID-Direct-v0 --tracking --out outputs/base
./am eval --task PressButton-Am-FAHexa-Abs-MPC-Direct-v0 --ik bounded --saturation
./am eval --servo outputs/servo-long/servo-10000.npz --seed 44001 --episodes 6 \
  --saturation --drag --wall-effect --ground-effect --observation-noise .002 --action-noise .0001
./am test -q
```

- 合并工具可接收多份独立报告，保留每次试验和文件摘要，拒绝重复的任务与种子组合。提前截断时成功率留空。用 `--require-success` 在出现超时或截断时让命令返回非零状态。
- 每个控制步默认两次 `mj_step`。调整 `--substeps` 保持控制频率不变。默认解析 IK 与理想分配允许超出实际旋翼能力。用 `--saturation` 限制推力，`--response-time` 和 `--acceleration-limit` 加入转速响应，`--wind X Y Z` 添加世界系力，单位 N。
- `--tracking` 输出逐步 JSONL、统计和曲线。三路视频每 4 步采样一次，30 fps。`--steps` 提前截断仅用于调试，截断不计成功或任务超时。
- 在容器内 `import ambench` 后调用 `gymnasium.make(task_id)`，读取 `obs["policy"]`。直接用 `ambench_jax.env.Environment` 时读取扁平字典。动作是绝对 8 维 EE 或 12 维 BaseJoint，四元数 WXYZ，夹爪 −1 闭合、+1 张开。奖励沿用零值。成功由 `terminated` 表示，超时由 `truncated` 表示。命名子任务有当步和曾达成记录。终局保留到显式重置。
- 评测和录制使用单环境。批量吞吐来自训练阶段的 JAX 向量化以及独立的评测进程。脚本录像、实验记录和模型都留在 `outputs/`。论文引用见 [CITATION.cff](CITATION.cff)。

## 6. 在数据盘上训练

以下命令在本机执行。两端需要 `rsync`，示例数据来自第 2 节的 `outputs/native100`。确认项目目录和 Docker 存储都在服务器数据盘，只用实际空闲且已授权的卡。服务器的历史实验目录不需要覆盖。

```bash
root=/diff/dzp_is_sb/ambench-jax
ssh tencent-231 "mkdir -p $root/outputs/tmp && df -h $root && docker info --format '{{.DockerRootDir}}'"
ssh tencent-231 'nvidia-smi -i 6,7'
```

以下示例假定驱动正常且 6 号卡空闲。

```bash
root=/diff/dzp_is_sb/ambench-jax
rsync -aR --exclude=__pycache__ am docker source pyproject.toml README.md RESULTS.md \
  "tencent-231:$root/"
rsync -aR outputs/native100 "tencent-231:$root/"

ssh tencent-231 "cd $root && bash -se" <<'REMOTE'
export TMPDIR="$PWD/outputs/tmp"
nvidia-smi -i 6,7
./am build
./am --gpu 6 build
./am --gpu 6 python -m ambench_jax_learn.trajectory --dataset outputs/native100 \
  --steps 20000 --out outputs/remote-long
REMOTE
```

有现成的 Crazyflow 镜像时可用 `./am --gpu 6 --image crazyflow:dani-yopo ...`。若宿主 NVML 用户库与已加载的内核模块版本不匹配，先用 `LD_PRELOAD="/usr/lib/x86_64-linux-gnu/libnvidia-ml.so.$(cat /sys/module/nvidia/version)" nvidia-smi -i 6,7` 核实。仅在已安装匹配版本库的 x86-64 主机上加 `--matched`，启动器按 GPU UUID 解析实际设备号。不同镜像的实测版本、额外依赖与命令见[实验记录](RESULTS.md)。

在本机取回训练结果后即可在窗口里播放。

```bash
root=/diff/dzp_is_sb/ambench-jax
mkdir -p outputs/remote-long
rsync -a "tencent-231:$root/outputs/remote-long/motion-20000.npz" outputs/remote-long/
./am play --motion outputs/remote-long/motion-20000.npz
```
