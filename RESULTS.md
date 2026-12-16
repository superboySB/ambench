# 迁移与实验记录

基准为本库 `research@ca6fdc2d32c1a033c5d246483df0fd3dbb4e56f0`。可用 `git show research:usage.md`、`git show research:uaquad.md`、`git show research:tilting.md` 和 `git show research:extensions.md` 复核原始协议和成绩。下表报告本次实跑的结果，原分支与新分支的几何、图像、动力学、随机序列和部分策略架构不同。相同种子编号不保证生成相同场景。成功次数相同只支持该任务和该批次上的观察，不能证明跨引擎或全套模型精度等价。

## 迁移边界

| Crazyflow 本地分支 | 参考内容与本分支做法 |
| --- | --- |
| `research@595b426` | 查阅函数式动力学、控制与子步、扰动、辨识、MJX 与原生渲染、BPTT、PPO、TD3、竞速与传感器示例。AM-Bench 采用 JAX 批量学习和独立的原生 MuJoCo 接触评测。 |
| `dani@7285978` | 参考视觉观测、可微控制训练、`mj_step` 和播放交互。该分支 Dockerfile 位于 `.devcontainer/`。 |
| `dani-appo@8863ec4` | 参考长训运行管理、日志和恢复。通用 ACT 与 DP 完整保存优化器和随机状态。 |
| `dani-crazyrl@ad34cee` | 查阅 ToF 观测与并行 PPO 的训练和评测分离方式。 |
| `dani-jepa@e354595` | 参考成对示范、固定留出集与 `docker/run-matched-driver`。 |
| `dani-yopo@961dea9` | 参考视觉轨迹学习和梯度检查，复用这台服务器上的 GPU 镜像。 |
| `dani-zuanfeng@150ad40` | 参考单目图像矩、闭环控制和命令行评测。 |

后五个分支把镜像定义放在 `docker/`。这里采用它们的运行方式和训练/评测分工。实际使用 AM-Bench 的机器人、任务和学习模块。未引入 Crazyflow 代码包作为运行依赖，也没有把导航、竞速等无关任务并入 AM-Bench 注册表。

- `research` 中的 106 个 ID 与 `./am list` 逐项相同。按字节排序、逐行加换行符后的 SHA-256 为 `20373b8e773abd2290c361f92328592e404a5641a91855e94b93f532e05d1cf8`。
- [五种本体](source/ambench/ambench_jax/assets/README.md)按质量、运动链、初始夹持中心、相机和动作坐标校核。三份 Scorpion URDF 与基准字节一致。碰撞和渲染采用参数化几何，六旋翼偏航惯量作可行性修正，Omni 的旋转夹爪用对称滑动指近似。机械臂逆解和全身 MPC 重新实现。完整上游材质库、场景网格、自碰撞、原求解器及全部驱动约束未逐项复刻。
- [12 类任务](source/ambench/ambench_jax/tasks/README.md)的默认脚本种子 42、43、44 为 106/106、105/106、105/106。两次超时均为 UAHexa PullLever，种子 43 和 44。UAQuad 51/52、OmniHexa 61/62 的 12 族 PID 脚本合计 48/48。种子 42 换成 `--ik bounded` 为 89/106。
- `59ef3ce` 的脚本在 42–44 共通过 314/318。将 UAHexa 投掷起止点向筐移动 0.17 米、FAHexa 按筐的位置调整起止点后，之前超时的两次投球均成功，重测全部环境共通过 316/318。UAHexa PID 和 FAHexa PID、L1、MPC 四组投球脚本在种子 0–9、42–44、51、52、61、62、89、99、100 从 62/80 提升到 80/80。额外测试 1000–1019 成功 78/80，UAHexa 在 1003、1008 投过了目标。
- 默认理想分配可产生负推力或高于 23 N 的推力。例如 FAHexa PID PullLever 种子 42 的 1,067 步中，31.4% 存在越界。跟踪日志区分限幅开关、接触或越过推力界限、实际越界。不能把默认成功率当作实机成绩。
- 本地完整 Docker 评测用 MuJoCo 3.3.7、CPU OSMesa。服务器上筛选通用模型用 MuJoCo 4.0.0、CPU OSMesa 和单卡 JAX。所有按钮任务均以实际柱塞行程至少 4 mm 为成功，2,400 个控制步超时。网络不读取场景目标真值，脚本专家可读取。

## UAQuad PressButton · 专用策略

每个区间均含首尾。训练和采样的策略种子为 42，网络输入和坐标系见 [README](README.md)。每项都先短训 100 步，再从头长训。测试使用指定的最终快照。每条记录的误差指逐步指令与实际位置之间距离的均方根，再跨回合取平均。它衡量跟踪，不能替代任务成功率。数字取整至 0.1 mm。

| 策略及训练输入 | 长训步数 | 测试种子 | 成功 | 平均跟踪 RMSE |
| --- | ---: | --- | ---: | ---: |
| 脚本专家 | — | 33001–33030 | 30/30 | 29.3 mm |
| 目标条件 DP，历史示范，GPU 6 | 20,000 | 33001–33030 | 30/30 | 32.8 mm |
| 目标条件 DP，新示范，GPU 6 | 20,000 | 33001–33030 | 30/30 | 26.8 mm |
| 同一新示范 DP，加视觉随机化和限幅 | 20,000 | 64001–64030 | 30/30 | 24.6 mm |
| 目标条件 ACT，新示范，GPU 7 | 20,000 | 33001–33030 | 30/30 | 30.6 mm |
| BPTT 视觉伺服，GPU 7 | 10,000 | 33001–33030 | 30/30 | 40.1 mm |
| 同一伺服，加限幅 | 10,000 | 55001–55030 | 30/30 | 40.3 mm |

历史示范 DP 和伺服在 23001–23010 各成功 10/10。伺服附加推力限幅、阻力、近壁与地面效应、位置观测噪声 2 mm 和位置动作噪声 0.1 mm，在 44001–44006 成功 6/6。视觉随机化实验给定位器提供当轮真实的相机安装标定，未测未知外参误差。伺服训练的二阶响应代理上的末端横向 RMSE 约 0.40 mm，不能当作实际接触精度。

本地 RTX 4070 使用仓库 Dockerfile 的 JAX 0.8.1 从零重训目标条件 DP。100 步验证损失 0.16310，20,000 步验证损失 0.02128，33001–33030 成功 30/30。可选像素分类器用同批 100 条带图示范训练 2,000 步，前 80 条训练、其余 20 条验证。

### 学习式检测与深度拟合

旧版 `59ef3ce` 使用像素分类器和**未加权**深度拟合。搭配目标条件 DP 时，73001–73030 为 30/30，33001–33030 为 29/30，33013 超时。搭配目标条件 ACT 时，两批均为 28/30，超时种子为 33013、33016、73021、73028。

新版复用相同分类器。仅当启用 `--detector` 时，对每帧深度拟合残差乘以 `1 / max(abs(s), 1)²` 再做最小二乘，其中 `s` 是视线向量的 X 分量除以按钮像素半径。这样可以减小远处小轮廓的边界误差对深度估计的影响。默认颜色阈值仍用未加权拟合。下表均未组合低层航点跟踪。

| 结果目录 | 策略 | 种子 | 成功 | 平均跟踪 RMSE | 超时种子 |
| --- | --- | --- | ---: | ---: | --- |
| `weighted-dp-33001` | 目标条件 DP | 33001–33030 | 29/30 | 26.6 mm | 33013 |
| `weighted-dp-83001` | 目标条件 DP | 83001–83030 | 30/30 | 25.9 mm | 无 |
| `weighted-act-33001` | 目标条件 ACT | 33001–33030 | 29/30 | 30.3 mm | 33013 |
| `weighted-act-83001` | 目标条件 ACT | 83001–83030 | 28/30 | 27.6 mm | 83001、83013 |
| `gpu-visual-dp` | 目标条件 DP | 93001–93030 | 30/30 | 25.3 mm | 无 |
| `gpu-visual-servo` | 独立 BPTT 伺服 | 93001–93030 | 30/30 | 41.1 mm | 无 |

### 像素分类器、高层 DP 与低层 BPTT 伺服

以下实验固定 `learned-mask`、`docker-long` 和 `servo-long` 三份快照，使用加权深度拟合。高层生成移动航点与夹爪命令，低层用针对固定目标训练的伺服网络跟踪航点。最初直接积分网络预测速度，连续更新航点时容易引起方向反复变化。调整后每个 10 Hz 更新周期取 35% 新预测速度和 65% 上周期速度，再以 120 Hz 积分。加速度残差直接使用网络输出。此平滑只用于 `--motion` 与 `--low-level` 的组合。

| 结果目录 | 速度处理与评测条件 | 种子 | 成功 | 平均跟踪 RMSE |
| --- | --- | --- | ---: | ---: |
| `combined-selection` | 未平滑 | 23001–23010 | 1/10 | 165.4 mm |
| `combined-final` | 未平滑 | 33001–33030 | 1/30 | 165.6 mm |
| `combined-check` | 平滑后复核 | 23001–23010 | 10/10 | 20.8 mm |
| `combined-filtered` | 平滑后复核 | 33001–33030 | 30/30 | 20.5 mm |
| `combined-fresh` | 平滑，新种子 | 103001–103030 | 30/30 | 20.4 mm |
| `combined-stress` | 平滑，同批视觉随机化与推力限幅 | 103001–103030 | 30/30 | 20.4 mm |

调整前已经查看 23001 和 33001 开头两批结果，因此将复核和新种子分开报告。两组 103001 开头的试验共享种子。该方案依赖相机标定、显式定位和轨迹参数化，不能用这些成绩推断下文通用图像 DP 的精度。复现命令见 [README 第 2 节](README.md)。

### 快照核验

对应本次实测的文件在工作区 `outputs/` 下，服务器长训结果在数据盘同名工作目录。文件名相同的本地独立复现实验使用 `docker-long` 目录。未将数据集、权重、日志或媒体提交到版本库。以下校验值供核对已有快照，跨机器或库版本重新训练可能得到不同权重。

| 相对 `outputs/` 的文件 | SHA-256 |
| --- | --- |
| `native-long/motion-20000.npz` | `0e16ebf5f5d2733b363f3e4ad18cf3d856bb495ddf6b58a32f62935542b4f5a0` |
| `docker-long/motion-20000.npz` | `8f9b73d891f41e450503f8e1e2b066a1efabfdcfe79ec5cdd4ef4c49a8d29000` |
| `native-act-long/motion-20000.npz` | `815ecb47944840a52aff8a2234a8ab67b9dd2d1a14baa6684e1016326394e5f6` |
| `motion-long/motion-20000.npz` | `f9faa5b90bb6261b2d50bdb3a9fed92bdb6f3ca42a4196299e9c17633cb6417d` |
| `servo-long/servo-10000.npz` | `8d6a252c1e0dcb9c282330c7995c75b0bf39164a874eb89daad75f87e5a4dd5f` |
| `learned-mask/detector.npz` | `6c29ec9127b6907a5376b8b2855662e37bae29e0f6fb2dbc1868f77b63a5bed2` |

## UAQuad PressButton · 通用图像策略

历史基准来自 `research:usage.md`。ACT 使用 ImageNet ResNet18，DP 使用 CLIP ViT-B/16 和完整 U-Net。新通用模型使用 64×64 腕部图和从头训练的紧凑卷积编码器，均重新训练。目标条件模型有独立的显式视觉定位步骤，不能将其成绩归于通用模型。

两批数据都是前 80 个回合用于训练、后 20 个用于验证。每个模型分别用 8 个候选在 23001–23010 各跑 10 次，先按成功数、再按留出损失排序。固定所选检查点及其哈希，再跑 33001–33030。不同模型复用种子，以便逐项对照。多个实验均已查看这些种子的结果，不应将整个开发过程视为一次盲测。

| 模型 | 数据 | 训练预算 | 选中步数 | 最终成功 |
| --- | --- | ---: | ---: | ---: |
| 历史 ACT | 原始图像 | 40,000 | 40,000 | 0/30 |
| 历史 DP | 原始图像 | 46,480 | 18,592 | 30/30 |
| JAX ACT | 历史示范 | 40,000 | 25,000 | 1/30 |
| JAX DP | 历史示范 | 46,480 | 27,888 | 0/30 |
| JAX ACT | 新 MuJoCo 示范 | 40,000 | 40,000 | 4/30 |
| JAX DP | 新 MuJoCo 示范 | 58,880 | 36,800 | 6/30 |

新示范 ACT 选模 2/10，终评成功种子为 33013、33015、33023、33025。DP 选模 4/10，终评成功种子为 33006、33009、33017、33021、33022、33023。四组实验的 `selection.json`、`locked.json`、`results.json` 和快照摘要已经逐一交叉核验。新渲染的数据提升了通用模型的成绩，仍有明显精度损失。任务专用模型依赖显式定位和运动参数化，不可用于替代通用图像策略的横向比较。

| `outputs/` 下的快照 | SHA-256 |
| --- | --- |
| `rgb-selection-act/selected.npz` | `086a1d09d751e935eedbcf6aa64b204d443ac60e7f156c0a6a1b4af1853a5b9e` |
| `rgb-selection-dp/selected.npz` | `594497dc7b5ca25f1e279ba8633a68a0d226fd8894f29f76ae96930e1bc537bf` |
| `research-selection-act/selected.npz` | `2942c4a1be8671b78c460868502a43815691717f64097b6de876f3b3c484458c` |
| `research-selection-dp/selected.npz` | `f1134b53ca14db72af6d147a5817e6fa882a302582eff32198ec01b46dd5188f` |

在选模前，历史示范训练的两项 JAX 模型还做了最终步快照的本地诊断，两者都是 1/30。历史数据来自服务器原研究归档中的 UAQuad PressButton LeRobot，100 条、102,307 帧、120 Hz，384×384 降至 64×64。训练末期验证损失 ACT 0.033159、DP 0.001741。新数据在本地用 `./am record` 采集，100 条、125,820 帧、120 Hz、64×64，种子 10001–10100。末期验证损失 ACT 0.054122、DP 0.001174。不同策略损失含义不同。

### 通用图像 DP 加入示范终点辅助监督

采用相同的 100 条新示范、80/20 划分和两帧视觉输入。网络学习像素注意力和动作序列。训练时额外监督末帧与当前帧的实测位置差，推理时只需要腕部 RGB 和本体状态。详见[模型与数据](source/ambench_learn/ambench_jax_learn/README.md)。这里的图像 DP 不调用按钮检测器或脚本专家。

短训 100 步，留出损失 0.07468，推理 100 个控制步检查数值。随后分别在卡 6、7 从零训练 40,000 步，每 5,000 步保存一次。沿用 8 份快照、每份 10 次筛选、锁定后 30 次终评的协议。服务器筛选和终评用 `crazyflow:dani-yopo` 中的 CPU JAX、OSMesa 和 MuJoCo 4.0.0。命令见 [README 第 3 节](README.md)，在服务器上对训练命令使用下文的 GPU 参数，对评测和筛选用 `./am --image crazyflow:dani-yopo`。

| 输出 | 预测步数 / 步幅 / 执行步数 | 训练窗口数 | 选中步数 | 筛选 | 终评 33001–33030 | 跟踪 RMSE |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `plan16` | 16 / 6 / 8 | 94,173 | 10,000 | 10/10 | 25/30 | 43.9 mm |
| `plan32` | 32 / 12 / 4 | 71,613 | 25,000 | 8/10 | 19/30 | 67.1 mm |

第二组在长训命令中加 `--horizon 32 --stride 12 --execute 4` 并更换训练和筛选目录。第一组中 10,000、30,000、40,000 步快照均为 10/10，按验证损失选中 10,000 步。选中的权重摘要分别为 `0a890bfcff5516e3f00223ba259e173ae5075ba9c7581239c108e54fffd78f68` 和 `5ae263a611fe0b8f1ceaaa9a74dead4e09fd6fcd5649d2c2e0fc80ac2d5df8c8`。

诊断首段动作时，将每条留出示范的首帧复制两次作为历史，以种子 42 调用 `Policy.chunk`，比较预测索引 7 与原示范第 42 个控制步的 Y 坐标。20 条示范中有 12 条为负。原始卷积 DP 全部预测为正，相关系数 −0.127，RMSE 7.26 mm。新模型 10,000 步时预测 13 条为负，相关系数 0.934，RMSE 4.04 mm。40,000 步时为 0.951 和 1.88 mm。单步误差改善不保证整个接触过程成功。

再用同一份 `plan16` 选中权重考察重新规划频率。先在 13001–13010 对照执行 8 步、12 步和两种平滑，成功数依次为 9、10、9、6。随后在新种子对比 8 与 12 步，并复核已查看的原终评组。这项额外调整单独报告。

| 执行步数 | 种子 | 成功 | 超时种子 |
| ---: | --- | ---: | --- |
| 8 | 33001–33030 | 25/30 | 33002、33004、33005、33022、33030 |
| 12 | 33001–33030 | 27/30 | 33002、33013、33026 |
| 8 | 113001–113030 | 24/30 | 113005、113007、113016、113022、113023、113030 |
| 12 | 113001–113030 | 29/30 | 113027 |

本地 `ambench:jax-cpu` 的 JAX 0.8.1 和 MuJoCo 3.3.7 用同一份已锁定的 10,000 步权重重测。执行 8 步时，23001–23010 为 9/10，33001–33030 为 24/30。执行 12 步时，33001–33030 为 28/30，超时种子为 33013、33030。这里没有在本地重新选模。镜像、硬件和库版本会影响同一策略的闭环结果。通用视觉 DP 在原协议下仍有精度差距。

### 复现实跑

本次服务器使用 `crazyflow:dani-yopo`，镜像 ID `sha256:f5680e4a1da25b23d39dc7da0252c35db68fa691db71f4f4022247a3d5cb291f`，JAX 0.12.0.1、Flax 0.12.12、Optax 0.2.9、NumPy 2.5.5、MuJoCo 4.0.0。额外的 PyArrow 和 PyAV 放到容器可见的 `outputs/packages`。使用本仓库自建的 CUDA 镜像时已经包含这些依赖，删除下面的 `--image crazyflow:dani-yopo` 即可。驱动正常的机器再省去 `--matched`。

```bash
# 本地先按 README 生成 outputs/rgb100，然后同步到数据盘
rsync -aR outputs/rgb100 tencent-231:/diff/dzp_is_sb/ambench-jax/

# 在服务器项目根目录执行，先确认两卡均空闲
gpu6=(./am --gpu 6 --matched --image crazyflow:dani-yopo)
gpu7=(./am --gpu 7 --matched --image crazyflow:dani-yopo)
# 仅在复用的镜像缺少这两项时执行
./am --image crazyflow:dani-yopo python -m pip install --no-deps --target /work/outputs/packages \
  pyarrow==26.0.1 av==19.1.0

"${gpu6[@]}" train --policy dp --dataset outputs/rgb100 --train-episodes 80 --image-size 64 \
  --epochs 40 --batch-size 64 --save-every 7360 --log-every 500 --out outputs/rgb-dp
"${gpu7[@]}" train --policy act --dataset outputs/rgb100 --train-episodes 80 --image-size 64 \
  --steps 40000 --batch-size 8 --save-every 5000 --log-every 500 --out outputs/rgb-act
"${gpu6[@]}" python -m ambench_jax_learn.select --run outputs/rgb-dp \
  --size 64 --require-eight --out outputs/rgb-selection-dp
"${gpu7[@]}" python -m ambench_jax_learn.select --run outputs/rgb-act \
  --size 64 --require-eight --out outputs/rgb-selection-act
```

上面的 DP 保存间隔根据这批 94,173 个训练窗口、每批 64 条计算，每 5 轮保存一次。换数据时应根据实际窗口数调整。首次通用短训使用历史示范的前 3 条，2 条训练、1 条验证，每个模型 100 步，随后分别推理 98 步检查数值。

如有原研究归档，可以复核历史示范实验。归档与本仓库同级。只读挂载原始数据，评测时加 `--research-state`，目标条件 DP 则只读取历史动作。

```bash
data=../ambench-research/datasets/act-absolute-full40k-gen01/uaquad_pressbutton_fulltrain_v1/lerobot
./am --image crazyflow:dani-yopo --dataset-mount "$data" python -m ambench_jax.demos \
  --dataset /dataset --out outputs/train64 --workers 10
"${gpu6[@]}" train --policy dp --dataset outputs/train64 --train-episodes 80 --image-size 64 \
  --epochs 40 --batch-size 64 --save-every 4648 --log-every 500 --out outputs/full-dp
"${gpu7[@]}" train --policy act --dataset outputs/train64 --train-episodes 80 --image-size 64 \
  --steps 40000 --batch-size 8 --save-every 5000 --log-every 500 --out outputs/full-act
"${gpu6[@]}" python -m ambench_jax_learn.select --run outputs/full-dp --out outputs/research-selection-dp \
  --size 64 --research-state --require-eight \
  --checkpoints outputs/full-dp/step-{0009296,0013944,0018592,0023240,0027888,0032536,0037184,0046480}.npz
"${gpu7[@]}" python -m ambench_jax_learn.select --run outputs/full-act --out outputs/research-selection-act \
  --size 64 --research-state --require-eight
"${gpu6[@]}" python -m ambench_jax_learn.trajectory --dataset outputs/train64 \
  --steps 20000 --out outputs/motion-long
```

## 远程大模型、数据和 GUI

- 用数据盘归档镜像在 GPU 7 上依次恢复真实的 π₀ 和 π₀.₅ 单任务 20,000 步模型，SSH 回环转发至本地原生 MuJoCo。各运行 50 次推理、2,400 步、种子 42。两次都超时，跟踪 RMSE 分别为 145.4 和 127.4 mm。无新大模型训练。详见[归档复现与清单哈希](source/ambench_learn/ambench_jax_learn/README.md)。
- FAHexa BaseJoint 双相机录制 1,123 帧。LeRobot v3 导出后两路 RGB 逐像素相同，重放成功，状态最大绝对差 1.19×10⁻⁷，UMI Zarr v2 导出与验证通过。v2.1 转换已用合成数据验证，尚未通过完整上游 LeRobot 集成测试。
- 本地 X11 窗口已启动实际策略，含高层 DP 与低层伺服组合。Docker Xvfb 用按键测试暂停、步进、回放、换机位、手动接管、夹爪、重置、变速和退出。交互录制 1,110 帧后导出再重放成功，状态最大绝对差 2.38×10⁻⁷。三路 MP4 各解码 274 帧，已生成离线页面和 92 帧 GIF。Chrome 143 无头浏览器实测三路同步播放、空格暂停、进度跳转、变速和右方向键步进。跳至 2 秒并前进一帧后，三路均为 2.033332 秒。未验证实体手柄。
- 独立 OpenPI 镜像在 RTX 4070 上成功加载两种配置并执行 JAX 0.5.3 GPU 计算，训练、服务命令均可加载。主 CPU 和 CUDA 镜像也已实际构建。相机、力控、JAX 梯度、可复现重置、ACT/DP 续训、HTTP、数据和播放工具等检查使用 `./am test -q`，共 91 项通过。训练时间和库版本随硬件而变，跨版本的数值及渲染顺序可能影响闭环。
