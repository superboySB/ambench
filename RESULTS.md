# 迁移与实验记录

新增 [106 个注册环境的场景 JEPA 评测与腕图重训](JEPA_SUITE.md)。按每个 ID 30 回合汇总，标定场景组为 3,102/3,180，固定视觉特征均值为 606/3,180。[按任务与本体分解](README.md#各任务成功次数)和[腕图 JEPA 对照](JEPA_SUITE.md#腕图策略的实验记录)分别记录结果。下方按原实验协议保留历史记录。

基准为本库 `research@ca6fdc2d32c1a033c5d246483df0fd3dbb4e56f0`。可用 `git show ca6fdc2:usage.md`、`git show ca6fdc2:uaquad.md`、`git show ca6fdc2:tilting.md` 和 `git show ca6fdc2:extensions.md` 复核原始协议和成绩。下表报告本次实跑的结果，原分支与新分支的几何、图像、动力学、随机序列和部分策略架构不同。相同种子编号不保证生成相同场景。成功次数相同只支持该任务和该批次上的观察，不能证明跨引擎或全套模型精度等价。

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
- [五种本体](source/ambench/ambench_jax/assets/README.md)按质量、运动链、初始夹持中心、相机和动作坐标校核。三份 Scorpion URDF 与基准字节一致。默认以参数化几何做碰撞和渲染。加 `--robot-meshes outputs/scorpion-meshes` 使用原始外观网格。转换器检查了 75 个实例的包围盒，误差不超过 1 μm。五种 PID 本体在按钮种子 42 的逐步广义位置与默认渲染完全相同。六旋翼偏航惯量作可行性修正，Omni 的旋转夹爪用对称滑动指近似接触。机械臂逆解和全身 MPC 重新实现。完整上游材质库、场景网格、自碰撞、原求解器及全部驱动约束未逐项复刻。
- [12 类任务](source/ambench/ambench_jax/tasks/README.md)的默认脚本在种子 42、43、44 均为 106/106，累计 **318/318**。合并验证无缺失、重复、超时或截断，平均跟踪 RMSE 为 34.2 mm。UAHexa PullLever 曾在 43、44 超时。调整插入深度、进杆速度和腕部路径后，原判据、碰撞和随机分布不变。额外种子 88000–88009、89000–89009 共 19/20，88003 在 38.37° 超时。第二组平均跟踪 RMSE 408.6 mm，持续施力时指令与末端偏差较大。此前版本的 UAQuad 51/52、OmniHexa 61/62 的 12 族 PID 脚本合计 48/48。此前版本的种子 42 换成 `--ik bounded` 为 89/106。
- `59ef3ce` 的脚本在 42–44 共通过 314/318。将 UAHexa 投掷起止点向筐移动 0.17 米、FAHexa 按筐的位置调整起止点后，之前超时的两次投球均成功，重测全部环境共通过 316/318。UAHexa PID 和 FAHexa PID、L1、MPC 四组投球脚本在种子 0–9、42–44、51、52、61、62、89、99、100 从 62/80 提升到 80/80。额外测试 1000–1019 成功 78/80，UAHexa 在 1003、1008 投过了目标。
- 默认理想分配可产生负推力或高于 23 N 的推力。例如 FAHexa PID PullLever 种子 42 的 1,067 步中，31.4% 存在越界。跟踪日志区分限幅开关、接触或越过推力界限、实际越界。不能把默认成功率当作实机成绩。
- 本地完整 Docker 评测用 MuJoCo 3.3.7、CPU OSMesa。服务器上筛选通用模型用 MuJoCo 4.0.0、CPU OSMesa 和单卡 JAX。所有按钮任务均以实际柱塞行程至少 4 mm 为成功，2,400 个控制步超时。网络不读取场景目标真值，脚本专家可读取。

## INTACT-JEPA 高精度发布版

发布权重 `press-intact-v2` 只含高精度模型 `d4h12`、检测器和低层伺服。高层由之前 32 个候选在开发集上按成功次数、跟踪误差、平均步数、摘要依次排序选出。开发集为 314001–314012，每种条件各 12 回合，高精度版成功 24/24，平均跟踪 RMSE 10.18 mm。开发集排名摘要为 `dc6292ce07f96f29b04eed8fc2be9f5998448f72287de41dbde185a0b226c6f0`。发布前复测沿用已留出的 324001–324030。两个条件使用相同场景种子，每种方法有 30 个独立场景和 60 个回合。

### 同条件参数量与成绩

[复测与统计命令](INTACT.md#复核三种高层的参数和成绩)使用 UAQuad 按钮任务和 `--motion` 接口。每个高层长训 20,000 步。三者共用同一份 81 参数检测器和 3,126 参数低层伺服。全链路训练参数是三个模块独立训练的参数总和。推理参数按实际部署的模块统计，计入偏置与可学习的归一化参数。

| 方案 | 高层训练 | 高层推理 | 全链路训练 | 全链路推理 | 默认成功 | 扰动成功 | 默认 RMSE | 扰动 RMSE | 平均步数 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **INTACT-JEPA 高精度** | **824** | **688** | **4,031** | **3,895** | 30/30 | 30/30 | **9.57 mm** | **10.60 mm** | **997.27** |
| ACT | 57,188 | 39,108 | 60,395 | 42,315 | 30/30 | 30/30 | 20.24 mm | 20.37 mm | 1,125.50 |
| DP | 289,700 | 289,700 | 292,907 | 292,907 | 30/30 | 30/30 | 20.42 mm | 20.43 mm | 1,139.67 |

扰动同时打开视觉随机化、推力限幅、阻力和 2 mm 观测噪声。按压成功要求柱塞实际移动至少 4 mm。每个控制步比较已执行的末端位置指令和步末真实工具位置，按时间对三维欧氏距离计算均方根，再对各回合等权平均。所有回合均成功。JEPA 在全部 60 对逐回合比较中都比另外两种策略更准确地跟踪指令。相较 ACT、DP，平均 RMSE 分别降低 10.22、10.34 mm。高层观测、滚动重规划和末段修正也有差异，结果反映整套策略的特性。这里没有比较计算延迟或实机性能。

### 权重与复核

- [发布清单](source/ambench/ambench_jax/press-intact-v2.sha256)记录三个文件的摘要。基线使用[快照核验](#快照核验)中 `native-act-long` 和 `docker-long` 的最终权重。重新用本地 RTX 4070 Ti SUPER、Docker、`--deterministic` 训练高精度模型 20,000 步，文件与发布版逐字节相同。
- `outputs/press-v2/paired` 下存放六份评测报告，`comparison/locked.json` 保存三种方法的配对汇总。这个汇总用于比较固定权重，发布选模仍使用 `outputs/intact/accuracy/locked.json`。
- 高精度版的两次复测均验证了原始开发集锁定摘要、三份权重摘要、场景种子与条件。本地 60/60，10.08 mm。服务器 6 号卡默认和 7 号卡扰动共 60/60，10.05 mm。两份复核报告为 `outputs/press-v2/verified-cpu/results.json` 和 `outputs/press-v2/verified-gpu/results.json`。两台机器使用同一批场景。
- README 的同步回放与对照曲线均来自种子 324002 的扰动场景。JEPA、ACT、DP 分别在第 1,034、1,126、1,142 个控制步结束，对应的柱塞位移为 4.01、4.32、4.86 mm。外视、接触特写和曲线只作展示。策略通过腕部图像和本体观测闭环控制。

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
| `combined-independent` | 独立复测 | 173001–173030 | 30/30 | 20.2 mm |
| `combined-independent-stress` | 独立复测，同批视觉随机化与推力限幅 | 173001–173030 | 30/30 | 20.1 mm |

调整前已经查看 23001 和 33001 开头两批结果，因此将复核和新种子分开报告。103001 和 173001 开头的两批各自复用了相同种子测试视觉随机化和推力限幅。该方案依赖相机标定、显式定位和轨迹参数化，不能用这些成绩推断下文通用图像 DP 的精度。复现命令见 [README 第 2 节](README.md)。

### 快照核验

对应本次实测的文件在工作区 `outputs/` 下，服务器长训结果在数据盘同名工作目录。文件名相同的本地独立复现实验使用 `docker-long` 目录。数据集、权重、日志与原始录像留在版本库外。以下校验值供核对已有快照，跨机器或库版本重新训练可能得到不同权重。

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

### 通用图像 DP 加入已发指令与回合计时

在同一组 MuJoCo 示范上比较有无颜色增强。数据摘要 `b9840e48d656ceb0ad2afb082b6f1addb3cdb108505bcbcc73e73404d6938222`。按完整回合划分为 93,773 个训练窗口和 22,547 个验证窗口。每个窗口以刚发出的指令为起点，监督随后 16 个插值段的末端动作。网络仍需从图像定位目标。两组均在本地 RTX 4070 Ti SUPER 的 CUDA 容器中先短训 100 步、推理 128 步，再从头连续训练 40 轮，共 58,640 次更新。每 7,330 步保存一次。选模与终评均使用本地 CPU 镜像，策略种子固定 42。完整命令见 [README 第 3 节](README.md)。

| 配置 | 100 步验证损失 | 末轮验证损失 | 选中步数 | 选中验证损失 | 筛选 23001–23010 | 终评 33001–33030 | 终评跟踪 RMSE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 原色 `history-dp` | 0.06953 | 0.004501 | 7,330 | 0.001867 | 10/10 | 29/30 | 65.0 mm |
| 颜色增强 `color-dp` | 0.07105 | 0.004128 | 7,330 | 0.001829 | 10/10 | **30/30** | 39.0 mm |

| 选中模型 | 测试种子 | 环境 | 成功 | 跟踪 RMSE | 超时种子 |
| --- | --- | --- | ---: | ---: | --- |
| 原色 | 123001–123030 | 默认 | 30/30 | 36.4 mm | 无 |
| 颜色增强 | 123001–123030 | 默认 | 30/30 | 77.1 mm | 无 |
| 原色 | 123001–123030 | 视觉随机化和推力限幅 | 22/30 | 151.2 mm | 123001、123003、123015、123016、123018、123020、123021、123023 |
| 颜色增强 | 123001–123030 | 视觉随机化和推力限幅 | 29/30 | 58.4 mm | 123020 |
| 颜色增强 | 133001–133030 | 独立新种子，默认 | 28/30 | 93.7 mm | 133008、133017 |

原色模型在 33008 超时，另用原始外观网格测试 13101–13103 为 2/3，13102 超时。颜色增强模型在 34002 独立复测为 1/1，1,219 步，按压 5.17 mm。相同的 30/30 表示这批闭环的成功次数达到历史值。全新种子、图像风格和跟踪误差仍有差异。

两个模型的权重 SHA-256 分别为 `7e885f5185492256d52e8926252d52d3706eedc5c6bd4e380f7f156e781b02f5` 和 `f57fab6d6fdc31cfcf815b61819438810f026ee90d30fb0b1f32957e00652088`。原色模型终评的 90 段 192×192 H.264 共 26,031 帧已逐帧解码。无录像复跑的 30 次结果一致。核验工具检查筛选报告、锁定文件、选中快照与终评报告之间的摘要、排名、种子、逐回合判据和汇总。要比对外部保存的终评摘要，可加 `--results-sha256`。本次颜色增强模型的 `results.json` 为 `395520952226c2745463f8a46297091b9b15a9f9e1732104b0f9e3ee6a4812c5`。不同软件版本、记录字段或路径都会改变文件摘要。

在 `outputs/color-final-video` 用颜色增强模型单独补录 33001–33030，三路共 90 段、25,770 帧，全部通过核验，逐回合步数、成功、超时、跟踪误差和柱塞行程与锁定终评一致。补录的结果文件 SHA-256 为 `608856e2259d33f3c420504eb20123c53e95637b561306fcf627cff03f922b63`。

本次用 `ambench_jax_learn.audit` 核验了 12 组选模与终评报告。每组含 8 个候选各 10 次筛选和 30 次锁定终评，合计 1,320 回合，均无提前截断。两套三机位录像共 180 段、51,801 帧。核验通过表示记录和计分一致，其中包含超时失败的回合。

### 重复训练与数值差异

将待提交文件导出到空目录，训练集只读挂载，重复一次颜色增强模型的 40 轮训练。两次 `config.json` 字节相同，8 份快照的参数均有差异。重新筛选后第二次锁定第 29,320 步，筛选 10/10，终评 28/30，平均跟踪 RMSE 38.0 mm，33008、33013 超时。重复训练选中权重的 SHA-256 为 `81625a13ea4b46ce102c1d654550d392da513366ee28948fe567ebd168b84612`。首次 30/30 不能用作每次重训的保证。

用 [README 第 3 节](README.md) 的 `--deterministic` 复核，在两个独立的 GPU 容器中各训练 1,000 步，第 500 和 1,000 步快照分别逐字节相同。1,000 步快照 SHA-256 为 `a03c5d89bbaf7b7f56eb0bf225f682f94a82b89c7d3b30eb8f92c080bc7c091f`，验证损失 0.007319。

随后从头训练 40 轮，共 58,640 次更新，最后一步验证损失 0.004467。按同一规程筛选 8 份快照，锁定第 14,660 步，验证损失 0.004024，筛选 10/10。33001–33030 终评 **30/30**，平均跟踪 RMSE 31.2 mm。选中权重 SHA-256 为 `b2b4e71ace47cfa75b5c5a30956662a6a04b92f2c2a546bc6d783a5c29db646c`。

在独立容器中再从头训练 40 轮，输出到 `outputs/fixed-repeat`。用 `cmp` 核对，配置和全部 8 份检查点逐字节相同。用重复训练的第 14,660 步权重执行相同终评，仍为 **30/30**。逐回合核验通过。两次训练均使用同一台 RTX 4070 Ti SUPER、同一镜像、同一数据集与种子，未验证跨硬件或跨版本逐字节复现。

另取 183001–183030，在同一批场景中比较三份已锁定的策略。显式定位的组合策略与两份图像 DP 的观测和控制逻辑不同。结果表明，固定 GPU 算法仍需单独评估新场景下的成功率。

| 结果目录 | 按钮策略 | 成功 | 平均跟踪 RMSE | 超时种子 |
| --- | --- | ---: | ---: | --- |
| `fixed-fresh` | 确定性训练的图像 DP | 27/30 | 65.9 mm | 183002、183027、183029 |
| `color-paired` | 首轮默认 GPU 训练的图像 DP | 30/30 | 38.1 mm | 无 |
| `combined-paired` | 像素分类器、高层 DP、低层伺服 | 30/30 | 20.0 mm | 无 |

### 复现实跑

本次服务器使用 `crazyflow:dani-yopo`，镜像 ID `sha256:f5680e4a1da25b23d39dc7da0252c35db68fa691db71f4f4022247a3d5cb291f`，JAX 0.12.0.1、Flax 0.12.12、Optax 0.2.9、NumPy 2.5.5、MuJoCo 4.0.0。额外的 PyArrow 和 PyAV 放到容器可见的 `outputs/packages`。若在服务器上用 `./am build` 和 `./am --gpu 6 build` 构建了 CPU 和 CUDA 镜像，两者都已包含这些依赖，删除下面的 `--image crazyflow:dani-yopo` 即可。驱动正常的机器再省去 `--matched`。

```bash
# 本地先按 README 生成 outputs/rgb100，然后同步到数据盘
rsync -aR outputs/rgb100 tencent-231:/diff/dzp_is_sb/ambench-jax/
```

按 [README 第 6 节](README.md) 确认两张卡空闲后，以下步骤在服务器项目根目录执行。

```bash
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

## 用研究归档复核动作坐标与训练

以下实验也使用本地 Docker 中的 CUDA 训练和 CPU 评测。原始归档只读。复现时先在服务器项目根目录运行下列两次解码。旧按钮数据的 `outputs/train64` 如果已由上节生成，直接复用。擦窗的 100 条轨迹跨 95 个文件，解码按实际轨迹索引进行。

```bash
press=../ambench-research/datasets/act-absolute-full40k-gen01/uaquad_pressbutton_fulltrain_v1/lerobot
wipe=../ambench-research/datasets/extensions-20261015/uaquad_wipe_window_fulltrain_framev2_v1/lerobot
./am --image crazyflow:dani-yopo --dataset-mount "$press" python -m ambench_jax.demos \
  --dataset /dataset --out outputs/train64 --workers 10
./am --image crazyflow:dani-yopo --dataset-mount "$wipe" python -m ambench_jax.demos \
  --dataset /dataset --out outputs/wipe64 --workers 12
```

本机取回两批数据，按[本体网格说明](source/ambench/ambench_jax/assets/README.md#原始本体网格)完成转换，再运行以下命令。

```bash
root=/diff/dzp_is_sb/ambench-jax
rsync -az "tencent-231:$root/outputs/train64" "tencent-231:$root/outputs/wipe64" outputs/
./am python -m ambench_jax.demos --dataset outputs/train64 --out outputs/train64-tool \
  --size 64 --link-to-tool UAQuad
legacy=(train --policy dp --visual-plan --command-history --image-size 64 --batch-size 64
        --dataset outputs/train64-tool --train-episodes 80 --color-jitter)
appearance=(--size 384 --research-visuals --robot-meshes outputs/scorpion-meshes)
./am --gpu 0 "${legacy[@]}" --steps 100 --out outputs/legacy-short
./am eval --checkpoint outputs/legacy-short/latest.npz "${appearance[@]}" --seed 13105 --steps 128
./am --gpu 0 "${legacy[@]}" --epochs 40 --save-every 5780 --log-every 500 --out outputs/legacy-dp
./am python -m ambench_jax_learn.select --run outputs/legacy-dp "${appearance[@]}" \
  --require-eight --out outputs/legacy-select
./am python -m ambench_jax_learn.audit --input outputs/legacy-select
./am eval --checkpoint outputs/legacy-select/selected.npz "${appearance[@]}" \
  --seed 143001 --episodes 30 --out outputs/legacy-fresh
./am play --checkpoint outputs/legacy-select/selected.npz "${appearance[@]}"
```

### UAQuad 按钮 DP

原数据的实测姿态相对于连杆，命令姿态已在工具坐标系中。转换时分别处理两者的位置和姿态。全部 102,307 帧 RGB 和夹爪宽度逐值不变，转换动作相对 `Robot.link_action_to_tool` 的最大绝对差为 7.16×10⁻⁸。已转换模型在推理时不要再加 `--research-state`。按历史相机分辨率渲染后缩到 64×64，使用原始本体网格和近似的历史墙面与按钮配色。新渲染的指尖在 384 像素腕部图的第 263 行出现，历史视频约为 268 行，默认方盒为 317 行。相机标定保持一致。

100 步验证损失 0.08035。训练 73,953 个窗口，每轮 1,156 次更新，40 轮 46,240 次更新，末轮验证损失 0.001415。与最早的 46,480 次更新差异来自每个窗口的最后一个目标需要完整的 6 个控制步。筛选锁定第 28,900 步，验证损失 0.001393，筛选 10/10。权重 SHA-256 为 `9f04e5c2d21e4304d0c393ba077f38d754745b8f42a8bf3720ee9f04e0b819d7`。

33001–33030 终评成功 28/30，平均跟踪 RMSE 171.7 mm。33011、33013 超时。新种子 143001–143030 为 29/30，平均跟踪 RMSE 96.1 mm，143018 超时。失败时末端高度偏离，指令越过墙面，接触阻止机器人继续前进，三个超时回合的跟踪 RMSE 都超过 1.9 m。另在 153001–153020 对照每次执行 4、6、8、12、16 步，分别成功 18、16、20、16、16 次。保留默认每次执行 8 步。

#### 测量噪声和两个模型的联合推理

用相同示范再训练一份模型，给归一化后的实测状态加标准差 0.12 的高斯噪声。短训 100 步验证损失 0.08055。长训 46,240 步，选中第 17,340 步，验证损失 0.001367，筛选 10/10，原终评 28/30，跟踪 RMSE 136.5 mm，33001、33014 超时。权重 SHA-256 为 `8042965ca425670b55ae60a5f95d1eebe1ddf85c76fc66f57236a68127e52ce5`。

两份已锁定的模型使用相同的观测、随机种子和已执行指令。分别解码到世界坐标系后取平均，旋转使用最短弧中点。两个模型的结构、动作布局和时序必须一致。两者联合推理的开发集 153001–153020 为 20/20，平均跟踪 RMSE 从第一份模型的 30.7 mm 降到 26.9 mm。另测 135 mm 目标距离上限，开发集 19/20。该上限取前 80 条示范中指令到实测位置距离第 99.9 百分位的近似值，每个 120 Hz 控制步约束位置指令。默认关闭。

| 模型组合 | 33001–33030 | 143001–143030 | 新种子 163001–163030 | 合计 | 跟踪 RMSE |
| --- | ---: | ---: | ---: | ---: | ---: |
| 两个模型等权平均 | 29/30 | 30/30 | 29/30 | 88/90 | 98.4 mm |
| 同一组合加 135 mm 上限 | 29/30 | 29/30 | 25/30 | 83/90 | 30.4 mm |

以上均为锁定单模型之后的补充对照，两个模型的结果不能用作单个模型的成绩。复用本节的 Bash 数组。

```bash
./am --gpu 0 "${legacy[@]}" --state-noise 0.12 --steps 100 --out outputs/noise-short
./am eval --checkpoint outputs/noise-short/latest.npz "${appearance[@]}" --seed 13505 --steps 128
./am --gpu 0 "${legacy[@]}" --state-noise 0.12 --epochs 40 --save-every 5780 --log-every 500 --out outputs/noise-dp
./am python -m ambench_jax_learn.select --run outputs/noise-dp "${appearance[@]}" --require-eight --out outputs/noise-select
./am python -m ambench_jax_learn.audit --input outputs/noise-select
pair=(--checkpoint outputs/legacy-select/selected.npz "${appearance[@]}" --ensemble-with outputs/noise-select/selected.npz)
for seed in 33001 143001 163001; do
  ./am eval "${pair[@]}" --seed "$seed" --episodes 30 --out "outputs/paired-$seed"
  ./am eval "${pair[@]}" --max-target-distance 0.135 --seed "$seed" --episodes 30 --out "outputs/bounded-pair-$seed"
done
./am python -m ambench_jax.matrix outputs/paired-{33001,143001,163001}/results.json \
  --expect-count 90 --expect-families 1 --output outputs/paired-all.json
./am play "${pair[@]}" --seed 143001
```

### UAQuad 擦窗 ACT

使用原始连杆坐标，运行时加 `--research-state`。100 条轨迹共 186,870 帧，训练 24,726 个窗口，留出 6,379 个。100 步短训验证损失 0.48120，128 步推理正常。40,000 步长训后，8 个候选在 43001–43010 均为 0/10。按留出损失选中第 40,000 步，损失 0.05634。53001–53030 终评为 **0/30**，全部超时，无污点被清除，跟踪 RMSE 134.4 mm。与 `research:extensions.md` 的历史结果相同，两者都没有学会擦窗。权重 SHA-256 为 `41a3ab577c4174382ff84649654abeb3a2bb7529a57e10da8eb064c39ad1fe1d`。

```bash
wipe_task=WipeWindow-Am-UAQuad-Abs-PID-Direct-v0
act=(train --dataset outputs/wipe64 --train-episodes 80 --policy act --image-size 64 --batch-size 8)
./am --gpu 0 "${act[@]}" --steps 100 --out outputs/wipe-short
./am eval --task "$wipe_task" --checkpoint outputs/wipe-short/latest.npz \
  --research-state --size 64 --seed 19001 --steps 128
./am --gpu 0 "${act[@]}" --steps 40000 --save-every 5000 --log-every 500 --out outputs/wipe-act
./am python -m ambench_jax_learn.select --task "$wipe_task" --run outputs/wipe-act \
  --research-state --require-eight --size 64 --selection-seed 43001 --final-seed 53001 --out outputs/wipe-select
./am python -m ambench_jax_learn.audit --input outputs/wipe-select
```

## 远程大模型、数据和 GUI

- 用数据盘归档镜像在 GPU 7 上依次恢复真实的 π₀ 和 π₀.₅ 单任务 20,000 步模型，SSH 回环转发至本地原生 MuJoCo。最初的协议各运行 50 次推理、2,400 步、种子 42。两次都超时，跟踪 RMSE 分别为 145.4 和 127.4 mm。随后按回合重置采样密钥，修正首段插值，在服务器 CPU 上复测。原始网格、历史配色、每次执行 16 个动作时，两个模型都在 42 按下按钮。此次未训练大模型。详见[归档复现与清单哈希](source/ambench_learn/ambench_jax_learn/README.md)。
- FAHexa BaseJoint 双相机录制 1,123 帧。LeRobot v3 导出后两路 RGB 逐像素相同，重放成功，状态最大绝对差 1.19×10⁻⁷，UMI Zarr v2 导出与验证通过。v2.1 转换已用合成数据验证，尚未通过完整上游 LeRobot 集成测试。
- 本地 X11 窗口已启动实际策略，含高层 DP 与低层伺服组合。Docker Xvfb 用按键测试暂停、步进、回放、换机位、手动接管、夹爪、重置、变速和退出。交互录制 1,110 帧后导出再重放成功，状态最大绝对差 2.38×10⁻⁷。三路 MP4 各解码 274 帧，已生成离线页面和 92 帧 GIF。Chrome 143 无头浏览器实测三路同步播放、空格暂停、进度跳转、变速和右方向键步进。跳至 2 秒并前进一帧后，三路均为 2.033332 秒。未验证实体手柄。
- 独立 OpenPI 镜像在 RTX 4070 Ti SUPER 上成功加载两种配置并执行 JAX 0.5.3 GPU 计算，训练、服务命令均可加载。主 CPU 和 CUDA 镜像也已实际构建。相机、力控、JAX 梯度、可复现重置、ACT/DP 续训、HTTP、数据和播放工具等检查使用 `./am test -q`，共 188 项通过。训练时间和库版本随硬件而变，跨版本的数值及渲染顺序可能影响闭环。

## 历史实验 · JEPA-ACT 高层替换

[训练、推理与复核命令](JEPA.md)对应本次新增实验。比较仅覆盖 UAQuad PressButton。固定同一批 100 条原生腕图示范、80/20 划分、动作表示、MuJoCo 接触判据、相机标定、检测器与 BPTT 低层伺服。常规和扰动各运行一遍同一批种子，扰动同时打开视觉随机化、推力限幅、阻力和 2 mm 位置观测噪声。两种条件的回合数相加，不能把同一个种子当作两个独立场景。跟踪 RMSE 按回合等权平均，计入超时。

### 训练与消融

在服务器数据盘复用 `crazyflow:dani-yopo`，6 号卡做表征预训练、迁移微调与静态对齐，7 号卡做联合训练、直接模仿、位移均方误差与去除额外图像分支对照。另在本机 CUDA 镜像加载同一预训练文件，独立微调一次。当前 `./am --gpu 0 --deterministic jepa-train` 关闭 Triton 矩阵乘法，避开 JAX 0.8.1 在停用自动调优时对宽度 48 的注意力计算编译失败的问题。原 DP 训练选项不变。

- 数据 SHA-256 为 `31e45215fda7fcbaf3e0232caedeeaacfc4d6a0083ec8e6fb1471c49fe58d6ba`，覆盖重采样后的状态、腕图、目标、动作、时长与种子。
- 100 步短训已完成。100 步联合模型在种子 210001 的两种条件都超时。5,000 步预训练的留出集位移余弦相似度 0.811，线性 CKA 0.849，表征有效秩 14.10。再微调 20,000 步后分别为 0.833、0.871、16.31，归一化动作 MAE 0.04466。
- 首轮种子 214001–214012，共 24 个候选、576 回合。表中每格为两种条件合计成功数及平均跟踪 RMSE，单位 mm。空格表示未测试。每行使用同一份原始模型导出不同的末段约束，K 为约束帧数。分数不同于端到端无标定图像策略。

| 实验 | 无约束 | K=8 | K=16 |
| --- | ---: | ---: | ---: |
| 旧 ACT | 24/24 · 18.87 | — | — |
| 旧 DP | 24/24 · 19.97 | — | — |
| 同架构只用 ACT 模仿损失 | 22/24 · 17.08 | 23/24 · 18.40 | — |
| 对齐静态未来表征 | 19/24 · 14.38 | 24/24 · 20.18 | — |
| 位移均方误差 | 21/24 · 15.22 | 24/24 · 17.71 | — |
| 混合损失，10,000 步快照 | 22/24 · 15.35 | — | — |
| 混合损失，20,000 步 | 23/24 · 15.50 | 24/24 · 17.81 | 24/24 · 17.20 |
| 混合损失，40,000 步 | 22/24 · 17.46 | 23/24 · 19.66 | 24/24 · 17.75 |
| 去掉上层原始腕图分支 | 24/24 · 17.43 | 24/24 · 17.63 | — |
| 预训练后微调 20,000 步 | 17/24 · 15.16 | 24/24 · 17.42 | 24/24 · 17.29 |
| 本机重复微调 20,000 步 | — | 24/24 · 17.57 | — |
| 预训练后微调 40,000 步 | 24/24 · 16.10 | 24/24 · 17.56 | 24/24 · 17.65 |

初筛锁定文件摘要为 `143d6b0a21a65c673bd8595a202e6b6e4c1fbb11fdb977799e1d5fd9a100b727`。同一模型的有无约束对照表明，末段约束对成功率有明显影响。去掉额外腕图分支也能满分，仍使用检测器的视觉定位。不能把全部差异归于 JEPA 或预训练本身。

### 初选、复测与发布选模

1. 首轮前五名和旧 ACT、DP 加测 215001–215012。合计每个模型 48 回合。从头联合训练的 `hybrid16` 与预训练后微调的 `transfer16` 均成功 48/48，平均误差 15.978 与 15.981 mm。按预设顺序锁定 `hybrid16`，摘要 `9c8df783c18af3e3928095e305757ccca2e1c47b4ae6236b66874e32c86d41fe`。两者差距很小。
2. 在 234001–234030，`hybrid16` 为 59/60，扰动条件下 234004 超时。`transfer16` 与 DP 各 60/60，ACT 为 59/60，默认 234023 超时。另测 244001–244012，`hybrid16` 在本地和服务器均为 23/24，默认 244004 超时。失败回合结束时，事后比较视觉估计和场景位置，两个超时案例的深度估计分别偏浅约 13 和 15 mm。其余三组本地均为 24/24。
3. 以上两批结果已被查看，于是把四批共 66 个场景全部作为发布版选模数据，保留初选报告。按同一规则重新锁定，随后才使用 254001–254030 独立评测。发布选模摘要为 `7cc44dd11c42b9e28ea48cc498dee2f4198fa16067780b993f413cde48e4daa3`。

| 发布候选 | 成功次数 | 平均跟踪 RMSE | 平均步数 |
| --- | ---: | ---: | ---: |
| **transfer16** | **132/132** | **16.08 mm** | 1074.0 |
| 旧 DP | 132/132 | 19.94 mm | 1142.3 |
| 旧 ACT | 131/132 | 19.39 mm | 1141.6 |
| hybrid16 | 130/132 | 16.68 mm | 1065.6 |

发布模型由 5,000 步预训练、20,000 步微调和 K=16 约束组成。[文件摘要](source/ambench/ambench_jax/press-jepa-v2.sha256)包含高层、无约束模型、预训练参数、初选模型、检测器、低层。后两项与迁移前一版 JAX 基线逐字节一致。


### 独立发布终评

在本机 `ambench:jax-cpu` 评测，种子 254001–254030，每个模型分别测试默认、扰动条件各 30 次。模型在测量前已锁定，以下成绩不再参与排序。

| 高层 | 默认 | 扰动 | 平均跟踪 RMSE | 平均步数 |
| --- | ---: | ---: | ---: | ---: |
| **transfer16** | 30/30 | 30/30 | **15.49 mm** | 1046.9 |
| hybrid16 | 30/30 | 30/30 | 16.00 mm | 1032.8 |
| 旧 ACT | 30/30 | 30/30 | 19.30 mm | 1131.2 |
| 旧 DP | 30/30 | 30/30 | 20.29 mm | 1144.7 |

与原 ACT 和 DP 相比，发布版同批平均跟踪误差分别降低约 19.8% 和 23.7%，平均步数分别减少约 7.5% 和 8.5%。本批没有观察到任务成功次数的差别。跟踪误差衡量实际末端相对执行指令的偏差，受运动速度和路径影响，不能当作定位精度。没有在其他任务、实机或未知标定上验证。

服务器 `crazyflow:dani-yopo` 复测同一批种子，GPU 6 默认条件 30/30，GPU 7 扰动条件 30/30，合计平均误差 15.30 mm，平均步数 1046.9。两端都通过 `motion_study verify`，来自相同种子的重复测量不计为额外独立样本。单独录制种子 254001，本机 1,080 步、柱塞行程 4.99 mm，三路视频分别解码 270 帧。用同一份发布权重启动 X11 窗口并运行 120 步。

本次本地 5 批配对实验共 1,320 回合，分布为 576、168、240、96、240。服务器复测 24 和 60 回合。权重与完整记录在本机及服务器数据盘的项目目录内。关键文件为 `outputs/jepa/first/locked.json`、`study/locked.json`、`release-study/locked.json` 和 `release-verified{,-gpu}/results.json`，后三项同样位于 `outputs/jepa/`。

## 历史实验 · INTACT 容量消融

以下保留 `press-intact-v1` 的选模记录。表中的“默认版”特指当时的 60 参数候选。当前 `--pretrained` 只部署[高精度模型](#intact-jepa-高精度发布版)。

[历史实验配置](https://github.com/superboySB/ambench/blob/28ec1234767485b474871ce3e156776bc1e87b45/INTACT.md)与[原权重摘要](source/ambench/ambench_jax/press-intact-v1.sha256)。任务为 `PressButton-Am-UAQuad-Abs-PID-Direct-v0`。四个上层使用相同的腕图检测器、标定跟踪器和低层伺服。两种 INTACT 均采用单任务空间目标和分块直接推理，无额外图像主干。计数包含高层的全部可学习投影、偏置和仿射参数，检测器 81、低层 3,126 个参数另计。

### 独立终评

种子 324001–324030，默认环境和扰动环境各运行一次。扰动同时启用视觉随机化、推力限幅、阻力和 2 mm 观测噪声。每行是 30 个配对场景，共 60 个回合。跟踪 RMSE 是各回合跟踪指令的均方根误差再等权平均，计入所有超时。按下成功由 MuJoCo 中柱塞实际移动 4 mm 判断。

| 高层 | 训练参数 | 推理参数 | 默认成功 | 扰动成功 | 平均 RMSE (mm) | 平均控制步数 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ACT，原 `--motion` | 57,188 | 39,108 | 30/30 | 30/30 | 20.31 | 1,125.50 |
| JEPA-ACT，`transfer16` | 177,346 | 128,578 | 30/30 | 30/30 | 15.40 | 1,061.65 |
| **INTACT 默认版**，`d1h4l1t3` | **94** | **60** | **30/30** | **30/30** | **13.63** | **1,015.57** |
| INTACT 低误差版，`d4h12` | 824 | 688 | 30/30 | 30/30 | 10.08 | 997.27 |
| 默认版移除末段约束 | 94 | 60 | 27/30 | 27/30 | 13.05 | 1,185.03 |

默认版比原 ACT 少 99.85% 的上层推理参数。按场景对两种条件先取平均，两版 INTACT 在 30 个场景中的跟踪误差都低于 ACT。平均差值分别为 −6.68 和 −10.22 mm。这组结果仅适用于当前本体、定位方式、动作表示和任务。

末段约束属于部署逻辑。只将 `terminal_frames` 从 16 改为 0，默认版在开发集仍为 24/24，但终评默认条件的 324006、324007、324019 和扰动条件的 324006、324007、324008 超时。较小的跟踪误差也可能来自未完成按压的轨迹，因此选模先比较成功次数。默认版和低误差版均保留该约束。

### 开发集、选模和复现

固定 100 条示范，训练 80 条，留出 20 条检查动作误差。先短训验证，再分别长训各候选 20,000 步。开发集种子 314001–314012，默认和扰动各 12 回合。32 个候选合计 768 回合，另做两份固定权重关闭末段约束的对照，共 48 回合。下列为代表性结果。

| 候选 | 训练参数 | 推理参数 | 成功 | 平均 RMSE (mm) |
| --- | ---: | ---: | ---: | ---: |
| `d1h3l1t3`，最少训练参数 | 79 | 49 | 24/24 | 24.94 |
| `d1h3l1s17`，49 参数中满成功且误差最低 | 83 | 49 | 24/24 | 18.93 |
| `d1h4l1`，4 帧动作块 | 98 | 60 | 24/24 | 15.12 |
| `d1h4l1s7`，改变训练种子 | 98 | 60 | 24/24 | 14.05 |
| `d1h4l1s17`，改变训练种子 | 98 | 60 | 21/24 | 18.01 |
| `d1h4l1t3`，3 帧动作块 | 94 | 60 | 24/24 | 13.75 |
| `d1h4l1t3`，关闭末段约束 | 94 | 60 | 24/24 | 13.42 |
| `d1h3`，3 层宽 3 | 119 | 85 | 19/24 | 18.46 |
| `d2h6`，3 层宽 6 | 292 | 226 | 24/24 | 11.36 |
| `d4h8`，3 层宽 8 | 532 | 412 | 24/24 | 11.16 |
| `d4h12`，3 层宽 12 | 824 | 688 | 24/24 | 10.18 |
| `d4h12`，关闭末段约束 | 824 | 688 | 24/24 | 10.07 |

7 个 49 参数候选都未同时达到 24/24 和 15.5 mm 的筛选条件。60 是本次搜索中达标的最小部署参数量。默认版和低误差版各自锁定，在独立终评前已固定权重。不同深度的主实验使用不同 GPU，不能把所有差值归因于深度。

- 服务器 7 号卡对默认版重复 20,000 步，两个文件 SHA-256 都为 `6a7a1942c1be8601d93e61446e79569d6c5a2c3a028918692509092b0b4b6cd2`。本地 RTX 4070 Ti SUPER 重训得到不同的文件摘要，开发集 24/24，13.72 mm。
- 服务器用发布权重和相同终评种子复测。6 号卡运行默认条件，7 号卡运行扰动条件，共 60/60，13.63 mm，平均 1,015.50 控制步。两次终评复用场景，不能相加为 120 个独立样本。
- 记录在项目的 `outputs/intact/`。完整排名与条件见 `compact/locked.json`、`accuracy/locked.json`。终评复核见 `verified-compact/results.json`、`verified-accuracy/results.json` 和 `verified-compact-gpu/results.json`。原 ACT、JEPA-ACT 与移除约束的终评对照见 `comparison/`。预训练包保存在本机和服务器数据盘的 `outputs/pretrained/press-intact-v1`，训练产物均不入 Git。
