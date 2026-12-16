# JAX 高层策略与演示数据

腕图动作块使用 `./am train --policy jepa` 和 `./am eval --checkpoint`，见[原始数据、训练与推理](WRIST_JEPA.md)。固定相机规划使用 `scene_train` 和 `./am eval --scene-jepa`，见[106 个注册环境的复现说明](../../../JEPA_SUITE.md)。两者使用不同数据和相机，不能互换权重。

以下命令从仓库根目录执行。先按根 README 构建 Docker 镜像。每个训练和导出任务使用独立的空输出目录。

UAQuad 按钮任务的 `./am intact-train`、预训练权重、模型大小约束和闭环评测见[高精度 INTACT-JEPA](../../../INTACT.md)。同一任务的三种高层均可用 `./am python -m ambench_jax_learn.motion_params` 核对训练和推理参数量。

## 记录、合并、验证与重放

```bash
./am record --task PressButton-Am-UAQuad-Abs-PID-Direct-v0 \
  --episodes 3 --seed 42 --size 64 --out outputs/press-demo
./am python -m ambench_jax_learn.canonical export \
  --input outputs/press-demo --prompt 'press the button' \
  --successful-only --out outputs/press-v3
./am python -m ambench_jax_learn.canonical validate --input outputs/press-v3
./am python -m ambench_jax_learn.canonical replay --input outputs/press-v3 --episode 0
```

原生 NPZ 每个文件一条成功轨迹，按 120 Hz 记录动作前的状态、绝对指令、低层残差和可选腕部 RGB。重放读取任务 ID、物理配置与种子，将原动作和残差重新施加到 MuJoCo，报告实际成功、步数和动作前状态最大绝对差值。该误差混合了不同单位。脚本生成的原始指令在存盘时转成 float32，接触轨迹可能因此产生细小差异。

合并时在 `--input` 后按顺序列出多个 NPZ 目录或导出的会话目录。导出器要求任务和图像尺寸一致，拒绝重复的原录制文件。输出目录包含 `lerobot/`、`episode_outcomes.json` 与 `checksums.json`。图像为 Parquet 内嵌的无损 PNG，`control.residual` 单独保留低层三维修正量。每条轨迹有单独的统计和全局帧索引。仅训练状态模型时，录制可加 `--no-rgb`，训练加 `--image-size 0`。

录制中断时可按[轨迹恢复说明](RECOVERY.md)从仍然完整的内嵌图像或纯状态 Parquet 分片中取回有成功记录的轨迹。恢复程序保留原会话，在新路径重建元数据。完整归档可以用 `python -m ambench_jax.demos` 并行缩放腕部图像。它先读取每个分片的轨迹索引，支持一份文件含多条轨迹，或同一条轨迹跨多份文件。

## 可选 UMI Zarr v2 数据交换

```bash
./am python -m ambench_jax_learn.zarr_data export --input outputs/press-v3 \
  --out outputs/press.zarr.zip --image-size 64
./am python -m ambench_jax_learn.zarr_data validate --input outputs/press.zarr.zip --image-size 64
./am python -m ambench_jax_learn.zarr_data import --input outputs/press.zarr.zip --out outputs/press-npz
./am train --policy dp --dataset outputs/press.zarr.zip --out outputs/press-zarr-dp \
  --steps 100 --batch-size 8 --image-size 64
```

可直接从录制 NPZ 或 LeRobot v3 导出，输出路径也可用 `.zarr` 目录。导出默认将腕部 RGB 缩放到 224 像素。双相机数据在导出、验证和导入时均加 `--base-camera`，保留 `camera1_rgb`。训练只读取腕部 `camera0_rgb`。导出按原帧率保留轨迹，以旋转向量存储姿态，EE 和 BaseJoint 动作分别为 7 维与 11 维。导入时恢复 WXYZ 四元数，等价姿态的符号可能发生变化。

新文件使用标准无损分块压缩，Pillow 可读取历史 UMI 的单帧 JPEG 2000 块。仅保留当前策略所需的状态字段，不填充缺失的机体姿态。验证检查轨迹边界、首尾姿态、数组形状和有限性。导入的 NPZ 仅用于训练，UMI 数据没有完整的任务、种子、低层残差及物理配置，精确重放请保留原文件。

## 训练、推理与断点恢复

```bash
./am train --policy dp --dataset outputs/press-v3 --out outputs/press-dp \
  --steps 100 --batch-size 8 --save-every 50 --image-size 64
./am train --policy act --dataset outputs/press-demo --out outputs/press-act \
  --steps 100 --batch-size 8 --save-every 50 --image-size 64
./am eval --checkpoint outputs/press-dp/latest.npz --size 64 --seed 123 --episodes 1
./am play --checkpoint outputs/press-act/latest.npz --size 64 --seed 123
```

支持 8 维 EE 和 12 维 BaseJoint，在 EE 或机体局部坐标系中学习动作，输出还原为绝对世界坐标。四元数顺序为 WXYZ。末位状态为夹爪宽度，动作末位为归一化开合指令。训练采用 120 Hz 原始轨迹，20 Hz 策略，16 步预测和 8 步执行。已按 20 Hz 存盘的 NPZ 需加 `--sample-stride 6`，保留默认 `--stride 6`。推理原有 research 数据训练的 EE 策略需加 `--research-state`，以测得的 link 姿态作为输入并转换输出命令。

- DP 使用两帧状态和腕部图像、6D 姿态表示、条件一维 U-Net、50 步余弦加噪、16 步 DDIM 与 EMA。每个完整动作窗口使用原生索引 0、6、…、90，预测插值到 96 帧并执行前 48 帧。
- ACT 使用条件 VAE、Transformer 动作查询和带掩码的 L1 与 KL 损失。推理固定零潜变量，按 SLERP 将动作还原到原生频率。
- 两者默认采用可训练的紧凑卷积视觉编码器和完整实测状态。架构、归一化、观测处理与历史预训练视觉骨干有所不同。原 Torch 权重不能直接载入，两个模型的验证损失也不适合互相比较。
- DP 加 `--visual-plan` 时，网络在原图分辨率上学习八张空间注意力图，提取坐标的一、二阶矩和区域大小。辅助目标为示范最后一次实测位置与当前实测位置之差，按训练集逐轴标准差缩放。训练损失是干净动作序列的均方误差加 0.1 倍的辅助均方误差。每批约四分之一的窗口从最大噪声步去噪，减小模型依赖输入动作的倾向。推理仅使用两帧图像和本体状态。DDIM 根据预测的干净动作反算噪声，不使用终点标签、标定参数或按钮颜色规则。这个选项需要 RGB，无法与 ACT 或纯状态模型组合。
- DP 加 `--command-history` 时，每帧在实测状态后追加上一次发出的动作和回合时间，8 维 EE 变为 17 维，12 维 BaseJoint 变为 25 维。第 0 帧用当前实测姿态和零夹爪命令初始化。以最近一次已发指令为起点，预测每段最后一个控制步的目标。在 120 Hz 原始数据上以步幅 6 训练时，目标索引是 5、11、…、95。部署将前 8 个目标插值成 48 步，下一窗口从已发出的第 48 步接续。该选项可叠加 `--visual-plan`，也可用于纯状态 DP。
- 训练 RGB 模型时可加 `--color-jitter`。每个样本的历史图像使用相同的随机饱和度、曝光、通道增益与亮度偏移，约 20% 保留原色。可另加 `--state-noise 0.12`，对归一化后的实测状态加入标准差 0.12 的独立高斯噪声，不扰动历史指令或计时。两种增强只在训练阶段启用。随机状态和训练配置均参与断点恢复。
- 默认将按文件名自然排序或 LeRobot 索引排列的前 80% 轨迹用于训练，至少使用一条。其余整条留作验证。只有一条时，日志不含验证指标。输入数据会按选定分辨率整体缓存到内存。
- `--train-episodes 80` 明确选择前 80 条。DP 长训可用 `--epochs 40 --batch-size 64`，ACT 可用 `--steps 40000 --batch-size 8`。短训和长训各用新目录。GPU 训练在 `./am` 后加 `--gpu <空闲卡号>`。
- `config.json` 保存训练配置和输入摘要，`metrics.jsonl` 保存训练损失及每个保存点的全量留出损失。`latest.npz` 指向最近的完整快照。将同一命令附加 `--resume` 可恢复参数、优化器、EMA 和随机状态。输入摘要、数据划分与原始步数预算必须一致。

## 筛选快照与独立终评

训练结束后可在同一轮 ACT 或 DP 训练的全部 `step-*.npz` 中筛选。原生演示使用以下命令，历史 EE 数据训练的模型加 `--research-state`。渲染分辨率应与录制时一致。

```bash
./am python -m ambench_jax_learn.select --run outputs/press-dp \
  --out outputs/press-dp-selection --size 64 \
  --selection-seed 23001 --selection-episodes 10 --final-seed 33001 --final-episodes 30
```

只比较指定快照时，在 `--checkpoints` 后列出同一轮训练的文件路径。加 `--require-eight` 可要求恰好八个候选，例如 ACT 训练 40000 步且每 5000 步保存一次。没有验证集时跳过损失排序。每个候选复用相同的十个场景种子和固定策略种子（默认 42），依次按成功数降序、验证损失升序、训练步数降序、SHA256 升序排序。终评种子区间必须与筛选区间互斥，录制时也请避开这两段种子。

`selection.json` 保存候选清单及逐次筛选结果。进入终评前程序复制胜出的 `selected.npz`，将快照和筛选报告的摘要写入 `locked.json`。随后仅对该快照进行 30 次终评。`results.json` 保存锁定文件摘要、每次成功与超时、跟踪误差及汇总。输出目录必须是新路径。加 `--steps 2 --selection-episodes 1 --final-episodes 1` 只用于流程检查，提前截断的回合单独计入 `capped`。

终评可加 `--final-video scene base ee --video-size 192`。编码使用进程内 PyAV，输出 30 fps 的 H.264，分辨率必须为偶数。策略仍按 `--size` 渲染。用 `./am python -m ambench_jax.playback --input outputs/press-dp-selection --gif` 创建本地回放页面。

## 远程 ACT 和 DP

在服务器用实际空闲卡和已有快照启动服务，再在本机第二个终端建立 SSH 转发。HTTP 端口只监听回环地址。客户端按环节缓存图像与指令，每次重新规划传输一个窗口，校验服务器权重摘要。

```bash
# 服务器
./am --gpu 7 --host-network python -m ambench_jax_learn.serve \
  --checkpoint outputs/press-dp/latest.npz --port 8123

# 本机，单独的终端
ssh -N -L 127.0.0.1:8123:127.0.0.1:8123 tencent-231

# 本机，另一个终端
./am --host-network eval --checkpoint http://127.0.0.1:8123 --seed 123 --size 64
```

## OpenPI π₀ 和 π₀.₅

OpenPI 使用单独的锁定环境。模型与优化器在 JAX 上运行。上游 LeRobot 数据加载和归一化统计仍依赖 PyTorch。主镜像只需 WebSocket 和 MsgPack 客户端。初次构建单独的镜像需要较大的依赖下载，已有兼容镜像时可以复用。

```bash
# 构建上下文为已初始化的 ext/openpi，固定至 cdbd1b86834799893b5af1e34fbc113961fe6ad1
git -C ext/openpi rev-parse HEAD
docker build -t ambench:openpi -f source/ambench_learn/ambench_jax_learn/openpi.Dockerfile ext/openpi
```

正式协议要求同一机型的 384×384 腕部图像、EE/PID、每项任务前 80 条可核验的成功演示。建议每项收集至少 100 条，保留 80–99 作为验证集。多任务训练先准备两项或以上的独立会话和不同的任务提示词。下面假定 `outputs/press384` 和 `outputs/wipe384` 为 120 Hz 的导出会话。用 64×64 图像做格式测试时，正式训练验证会拒绝分辨率不匹配的数据。

```bash
./am python -m ambench_jax_learn.canonical openpi \
  --input outputs/press384 outputs/wipe384 --out outputs/openpi/datasets \
  --repo-id am_bench/ua_mt --train-episodes 80
```

转换器将每条演示按整数倍率降到 20 Hz，保留独立的任务映射、来源文件哈希、成功证明与逐条帧数，输出适配 OpenPI 的 LeRobot v2.1 Parquet。失败轨迹会触发错误。单任务微调应另行导出各自的数据并单独计算归一化统计。

以下为 π₀.₅ 双卡完整多任务训练配置。预先将对应基础权重的 `params/` 放在 `outputs/openpi/base/pi05_base/`，将词表放在 `outputs/openpi/cache/openpi/big_vision/paligemma_tokenizer.model`。先运行统计与验证。训练需要两张空闲 GPU 和充足的检查点存储空间。

```bash
mkdir -p outputs/openpi/{home,tmp}
run=(docker run --rm --init --user "$(id -u):$(id -g)" --shm-size 8g
     --gpus '"device=6,7"' -v "$PWD/source:/work/source:ro" -v "$PWD/outputs/openpi:/data"
     -e HOME=/data/home -e TMPDIR=/data/tmp -e JAX_PLATFORMS=cuda,cpu ambench:openpi)
train=(-m ambench_learn.policies.pi.train
       --variant pi05 --stage mt --mode full --fsdp-devices 2 --seed 42
       --repo-id am_bench/ua_mt --asset-id am_bench/ua_mt
       --dataset-home /data/datasets
       --export-report /data/datasets/am_bench/ua_mt/ambench_openpi_export_report.json
       --norm-directory /data/norm --checkpoint-base-dir /data/checkpoints
       --exp-name ua_mt_pi05 --initial-checkpoint /data/base/pi05_base --openpi-root /opt/openpi)
"${run[@]}" "${train[@]}" --action stats
"${run[@]}" "${train[@]}" --action validate
"${run[@]}" "${train[@]}" --action train
```

切换 π₀ 时同时替换变体、基础权重、新运行名和归一化目录。完整 MT 训练 40,000 次更新。单任务 ST 训练 20,000 次更新，另设 `--stage st`、`--parent-manifest`、对应 MT 的已验证 `--initial-checkpoint`、独立的 repo 和 asset ID。用保存的真实优化器步数核实预算。服务要求完整训练清单及原配置、权重、归一化和源码哈希。应保留训练时容器内的路径映射。历史 2026-10-15 扩展使用提交 `3eb9ac9` 的两个包装脚本，可先用 `git archive` 单独提取到工作目录并作为只读挂载。切勿改写校验清单。

```bash
# 服务器
manifest=/data/checkpoints/provenance/pi05_am_bench_multitask_openpi_original_20hz_h50_ee_local_relative_ua_mt_pi05.json
docker run --rm --init --network host --user "$(id -u):$(id -g)" \
  --gpus device=7 -v "$PWD/source:/work/source:ro" -v "$PWD/outputs/openpi:/data" \
  -e HOME=/data/home -e TMPDIR=/data/tmp -e JAX_PLATFORMS=cuda,cpu ambench:openpi \
  -m ambench_jax_learn.seeded_openpi --manifest "$manifest" --host 127.0.0.1 --port 18137

# 本机，单独的终端
ssh -N -L 127.0.0.1:18137:127.0.0.1:18137 tencent-231

# 本机
./am --host-network eval --openpi 127.0.0.1:18137 \
  --task PressButton-Am-UAQuad-Abs-PID-Direct-v0 --prompt 'press the button' --seed 42
```

服务恢复原 research 的 EE 模型时，本机评测必须附加 `--research-state`。驱动和运行时的版本需分别核对。若宿主驱动库需要手工匹配，OpenPI 的 `LD_LIBRARY_PATH` 只保留与已加载内核一致的驱动库目录，使用锁定环境中的 CUDA 用户态库。

### 复现历史 OpenPI 模型的 MuJoCo 闭环

在服务器上将工作目录放在数据盘。下例假定当前仓库旁有只读的 `ambench-research` 原始实验归档。归档包含 `images/`、`sources/extensions-20261015/`、`cache/openpi/big_vision/` 和 `checkpoints/extensions-20261015/openpi/uaquad/`。这是已有实验的输入，公共代码仓库不附带归档或权重。先检查 GPU 7 空闲，并确认 Docker 的存储目录也在数据盘。已加载相同镜像时跳过 `docker load`，避免替换已有标签。

```bash
archive=$(realpath ../ambench-research)
runner=source/ambench_learn/ambench_jax_learn/serve_archive.sh
docker info --format '{{.DockerRootDir}}'
docker image inspect ambench:research-policy
# 仅当没有这个标签时加载归档
docker load -i "$archive/images/ambench-policy-3c5858e7ea74ed6b.tar.zst"

# tencent-231 使用已加载内核匹配的驱动库。常规 NVIDIA Container Toolkit 主机省略 --matched。
"$runner" pi05 7 "$archive" outputs/openpi-pi05 --matched
# 完成第一个客户端测试并 Ctrl+C 停止服务后，串行启动另一个模型。
"$runner" pi0 7 "$archive" outputs/openpi-pi0 --matched
```

在本机保持上文的 SSH 隧道。每次只连一项服务，先等待服务打印 `server listening`。同一服务只接一个客户端，避免不同客户端交错使用同一个采样器。原始实验协议为每个试次重启服务。

```bash
variant=pi05  # 第二次改成 pi0
./am --host-network eval --task PressButton-Am-UAQuad-Abs-PID-Direct-v0 \
  --openpi 127.0.0.1:18137 --research-state --prompt 'press the button' \
  --seed 42 --policy-seed 42 --execute 8 --episodes 1 --size 384 --out "outputs/seeded-${variant}-seed42"
```

新入口复用原训练清单和服务端校验。客户端在每回合首次请求时将 `--policy-seed` 发给支持该字段的服务端，重置 JAX 采样密钥。后续每个动作窗口沿用连续的随机序列。环境种子 `--seed` 独立。`results.json` 的 `summary.openpi` 包含服务端元数据、提示词、步幅、执行长度和每回合采样种子。未声明重置能力的旧服务端仍可连接，此时采样种子记作 `null`。

原始 UAQuad 训练数据使用 `press the button`，腕部单相机、连杆原点、实测连杆 WXYZ 和两指开口之和。服务端将位姿变换到局部坐标系，模型只看到零位置、单位姿态、夹爪宽度、图像及语言条件。服务端返回的绝对动作已包含世界系连杆目标和任务系指令姿态。客户端只将位置平移到工具中心。首次插值从复位时的连杆位置、工具姿态和归一化夹爪指令 0 开始，此后从上次指令插值。每步执行时间为 1/120 秒。

### 本次验证边界

测试使用本地 CPU Docker 的 MuJoCo 和服务器 GPU 7 的 JAX OpenPI 服务，通过回环 SSH 转发完成一次完整闭环。服务读取的是历史 ST 模型，目录 `19999` 内保存了 20,000 次实际更新。每个模型新启一次服务，各在 UAQuad PressButton 的 seed 42 运行一次。输入为 384×384 腕部图像与实测 EE link 状态。每次重新规划执行 8 个逻辑步，50 次推理覆盖 2,400 个仿真步。

| 模型 | 终止 | 末端位置跟踪 RMSE | 训练清单 SHA-256 |
| --- | --- | --- | --- |
| π₀ | 超时 | 0.145403 m | `61438aac70a289198bf25841a7952adfe485e1400879410cf1b20a60bf5f0c62` |
| π₀.₅ | 超时 | 0.127355 m | `d808c28025a812c84d567f4f80bb95d6c17e37651dd8e84f9f94b880ca527ab5` |

两条试次都没有按下按钮，样本不足以比较精度。上表记录的是修正前的协议（客户端及启动脚本见提交 `2b92b97`）。旧服务工厂使用默认 JAX 密钥 0，旧客户端首 6 帧保持首个预测指令。

修正服务端种子与首段插值后，使用相同归档模型和上文的 Docker 启动脚本，改用 CPU 执行 JAX。在两张 GPU 都忙时，可以分配互不重叠的 CPU 核并使用两个端口。以下 CPU 编号适用于本次 256 核服务器，应先用 `lscpu` 核对可用编号。分别在两个服务器终端启动。

```bash
"$runner" pi05 cpu "$archive" outputs/cpu-pi05 --cpu-list 80-103 --port 18137
"$runner" pi0  cpu "$archive" outputs/cpu-pi0  --cpu-list 192-215 --port 18138
```

按[网格转换说明](../../ambench/ambench_jax/assets/README.md#原始本体网格)在本机生成网格。在本机单独打开 SSH 隧道，再启动客户端。

```bash
ssh -N -L 127.0.0.1:18137:127.0.0.1:18137 -L 127.0.0.1:18138:127.0.0.1:18138 tencent-231

# 在另一个本机终端执行
for pair in pi05-18137 pi0-18138; do
  ./am --host-network eval --openpi "127.0.0.1:${pair#*-}" --research-state \
    --prompt 'press the button' --seed 42 --policy-seed 42 --execute 8 --size 384 \
    --robot-meshes outputs/scorpion-meshes --out "outputs/seeded-${pair%-*}-mesh-seed42"
done
```

这次两份 `results.json` 确认了 20,000 次训练更新、原清单 SHA-256 和本轮采样种子 42。启用原始本体网格后，π₀ 与 π₀.₅ 均在 2,400 步超时，跟踪 RMSE 分别为 154.0 和 113.5 mm。原训练集首条轨迹与 MuJoCo 复位连杆状态一致，原始网格改善了手指轮廓，墙面、标记颜色与光照仍有差别。

再加上近似历史配色后，种子 42、每次执行 8 步时，π₀ 和 π₀.₅ 仍超时，跟踪 RMSE 分别为 131.7 和 101.3 mm。保留相同权重、采样种子与画面，改成每次执行 16 步，在 42 测试后再追加 43、44。下表按每回合 120 Hz 控制步计数。该对照改变了重规划频率，样本量不足以外推总体成功率。

| 归档模型 | 种子 42 | 种子 43 | 种子 44 | 成功 |
| --- | --- | --- | --- | ---: |
| π₀ | 1,408 步 | 2,400 步超时 | 1,178 步 | 2/3 |
| π₀.₅ | 1,582 步 | 1,327 步 | 1,171 步 | 3/3 |

```bash
for pair in pi05-18137 pi0-18138; do
  for k in 8 16; do
    episodes=1
    if [[ $k == 16 ]]; then episodes=3; fi
    ./am --host-network eval --openpi "127.0.0.1:${pair#*-}" --research-state \
      --prompt 'press the button' --policy-seed 42 --seed 42 --episodes "$episodes" \
      --execute "$k" --size 384 --research-visuals --robot-meshes outputs/scorpion-meshes \
      --out "outputs/replication-${pair%-*}-k$k"
  done
done
```

π₀.₅ 首次使用混合 CUDA 用户态库时在首次推理退出 139，改为仅挂载对应驱动库后两条闭环均正常完成。历史模型闭环使用已归档的策略镜像。新 OpenPI 镜像在本地另行构建，已通过两种配置加载、JAX 0.5.3 GPU 计算和训练与服务入口帮助检查。新镜像未执行大模型训练或加载原始权重。

本地还通过了 ACT 和 DP 的训练、断点续训、推理与 HTTP 传输测试，以及合并、失败样本拒绝和校验和测试。合成样本的 v3 和 v2.1 Parquet 已用 Hugging Face Datasets 4.1.1 解码。80 条 384×384 的合成轨迹转换后通过原训练入口的 `dataset_proof` 格式校验。UAQuad PressButton 的 32×32 腕部 RGB 演示在 seed 42 完成 1,111 步，存为 v3 后重放仍成功，记录与重放的状态最大绝对差值约为 2.43×10⁻⁷。尚未使用上游 LeRobot 全套 API 验收这些新导出。
