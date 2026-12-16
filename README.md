# AM-Bench · JAX 训练与 MuJoCo 评测

`jax` 基于 AM-Bench `research@ca6fdc2`。在 Linux 上用 Docker 管理依赖，用 JAX、Flax、Optax 训练，用原生 MuJoCo 进行接触仿真、评测、录制和交互。主流程只需本仓库和 Docker。无需在宿主安装 Python 环境、仿真 SDK 或下载训练数据。

**先看验证范围**　12 个任务族、5 种本体、106 个注册 ID。种子 42 默认脚本成功 106/106，42–44 合计 316/318。UAQuad 按钮任务从新示范训练的目标条件 DP 在 33001–33030 成功 30/30。组合像素分类器、高层 DP 和低层伺服后，在新种子 103001–103030 上成功 30/30，同批加入视觉随机化和推力限幅也成功 30/30。直接从腕部图像和本体状态预测动作的通用 DP 加入辅助监督后，在 33001–33030 从 6/30 提高到 25/30，仍低于历史的 30/30。详见[实验记录与限制](RESULTS.md)。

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

`./am` 选择 `ambench:jax-cpu` 或 `ambench:jax-cuda`。构建文件在 [docker/](docker/)，基础镜像固定到摘要，Python 3.12，JAX 0.8.1，MuJoCo 3.3.7。默认 CPU 评测走 OSMesa。使用 `--gpu N` 只开放卡 N，容器内对应 `CudaDevice(id=0)`。代码挂在 `/work`，默认只读。运行输出、临时目录、HOME 和编译缓存放在仓库 `outputs/` 中，均不入 Git。外部数据用 `./am --dataset-mount <目录> ...` 只读挂到 `/dataset`。镜像构建缓存由 Docker 管理。

## 2. 最小完整实验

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
./am play "${combined[@]}" --seed 103001
```

以上命令复用本节的长训结果。[实测组合](RESULTS.md)使用本机独立训练的 `outputs/docker-long/motion-20000.npz`。要对照该次实验，把第 2 节 20,000 步 DP 训练命令的输出目录改为 `outputs/docker-long`，并在构造数组前修改 `motion`。对照 `results.json` 的 `summary` 中的 `sha256`、`detector_sha256` 和 `low_level_sha256`，可核实三份权重。

- `--detector` 可配合 `--motion` 或独立的 `--servo`。启用分类器时，定位器在深度拟合中降低远处小轮廓的权重。省略时沿用红色阈值和未加权拟合。
- `--low-level` 需要 `--motion`。高层给出移动航点和夹爪命令，低层 BPTT 网络每秒更新 10 次速度和加速度残差。跟踪移动航点时，速度取 35% 新预测和 65% 上次速度，按 120 Hz 积分。省略低层模型时直接平滑航点指令。
- 这三个模型分别训练。组合策略仍依赖相机标定和显式定位，成功率只适用于 UAQuad 按钮专用流程。下节通用图像 DP 的输入和训练目标不同。

## 3. 通用图像模仿学习与远程大模型

通用模型用 `--checkpoint`，接受腕部 RGB 和本体状态。可先小规模训练验证安装。正式实验应重新采集完整训练集，改用空输出目录。默认模型预测 16 步、执行 8 步，按 20 Hz 规划、120 Hz 应用。`record` 和 `play` 加 `--base-rgb` 可以同步录制基座与腕部画面，主模型只用腕部画面。

```bash
./am record --seed 51 --episodes 3 --size 64 --out outputs/rgb-demo
./am python -m ambench_jax_learn.canonical export --input outputs/rgb-demo --out outputs/press-v3
./am python -m ambench_jax_learn.canonical validate --input outputs/press-v3
./am python -m ambench_jax_learn.canonical replay --input outputs/press-v3 --episode 0
./am --gpu 0 train --dataset outputs/press-v3 --policy dp --image-size 64 \
  --batch-size 8 --steps 100 --out outputs/press-short
./am eval --checkpoint outputs/press-short/latest.npz --size 64 --steps 96
```

要复现增加示范终点辅助监督的图像 DP，用第 2 节采集的 `rgb100` 运行以下命令。模型直接从腕部 RGB 和本体状态预测局部动作。只在训练和离线计算验证损失时读取示范末帧的位置。推理不需要检测器、相机外参或目标真值。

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

筛选程序先用 23001–23010 评估 8 份快照，保存选中模型的摘要，再用 33001–33030 做终评。直接查看 `outputs/plan16-select/results.json` 中的 `summary` 和逐轮记录。用 `--size 64` 匹配训练图像，避免默认的 384 像素渲染再缩放改变小物体的边缘。

用 `--execute` 可在评测、录制或 GUI 中覆盖每次执行的动作数。数值应在 1 和模型预测长度之间，省略时使用训练配置。以下对照保持权重不变，将重新规划间隔从 0.4 秒改为 0.6 秒。

```bash
for k in 8 12; do
  ./am eval --checkpoint outputs/plan16-select/selected.npz --size 64 --execute "$k" \
    --seed 113001 --episodes 30 --out "outputs/plan16-execute-$k"
done
./am play --checkpoint outputs/plan16-select/selected.npz --size 64 --execute 12
```

[学习与数据手册](source/ambench_learn/ambench_jax_learn/README.md)包含 ACT、DP 的完整命令、恢复训练、筛选快照、LeRobot v3 合并和验证、UMI Zarr 转换、20 Hz v2.1 导出、π₀ 和 π₀.₅ 多任务训练与单任务微调、HTTP 与 WebSocket 推理。OpenPI 需要单独的 Docker 镜像、固定的 `ext/openpi`、基础权重和词表。只在需要该镜像时运行 `git submodule update --init ext/openpi`。主流程不需要初始化子模块。

外部模型服务建议只绑定回环地址。本机通过 SSH 转发，在容器中加 `--host-network`，使用 `--checkpoint http://127.0.0.1:8123` 或 `--openpi 127.0.0.1:18137`。服务负责高层推理，本地 MuJoCo 负责低层控制、物理和 GUI。历史 EE 示范的连杆状态需加 `--research-state`。新示范使用夹持中心，无需该选项。默认语言提示随任务变化，可用 `--prompt` 覆盖。

## 4. 本地交互与人工示范

```bash
./am play --task RotateValve-Am-OmniHexa-Abs-PID-Direct-v0
./am play --hold --seed 4201 --size 64 --out outputs/teleop
```

第二条命令悬停等待接管，进入窗口按 M。按空格可暂停。带 `--out` 时每个成功回合保存一份 NPZ，包含控制前的实测状态、动作、低层残差、种子、配置和可选腕部 RGB。跳过和超时的回合不写示范。回放使用独立显示状态，不会重复写帧。打开已有记录时请换新目录或种子。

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

[任务说明](source/ambench/ambench_jax/tasks/README.md)逐项列出场景、判据、时间上限和已知失败。[本体与控制器](source/ambench/ambench_jax/assets/README.md)给出质量、坐标、URDF 来源、逆运动学、推力分配、PID、L1、MPC 与近似。支持 EE、UAQuad、UAHexa、FAHexa、OmniHexa。默认脚本能读取目标状态，不能用其成功率替代学习策略结果。

```bash
./am matrix --steps 8
./am matrix --seed 42 --episodes 3 --out outputs/matrix
./am eval --task PressButton-Am-FAHexa-BaseJoint-Abs-PID-Direct-v0 --tracking --out outputs/base
./am eval --task PressButton-Am-FAHexa-Abs-MPC-Direct-v0 --ik bounded --saturation
./am eval --servo outputs/servo-long/servo-10000.npz --seed 44001 --episodes 6 \
  --saturation --drag --wall-effect --ground-effect --observation-noise .002 --action-noise .0001
./am test -q
```

- 每个控制步默认两次 `mj_step`。调整 `--substeps` 保持控制频率不变。默认解析 IK 与理想分配允许超出实际旋翼能力。用 `--saturation` 限制推力，`--response-time` 和 `--acceleration-limit` 加入转速响应，`--wind X Y Z` 添加世界系力，单位 N。
- `--tracking` 输出逐步 JSONL、统计和曲线。三路视频每 4 步采样一次，30 fps。`--steps` 提前截断仅用于调试，截断不计成功或任务超时。
- 在容器内 `import ambench` 后调用 `gymnasium.make(task_id)`，读取 `obs["policy"]`。直接用 `ambench_jax.env.Environment` 时读取扁平字典。动作是绝对 8 维 EE 或 12 维 BaseJoint，四元数 WXYZ，夹爪 −1 闭合、+1 张开。奖励沿用零值。成功由 `terminated` 表示，超时由 `truncated` 表示。命名子任务有当步和曾达成记录。终局保留到显式重置。
- 评测和录制使用单环境。批量吞吐来自训练阶段的 JAX 向量化以及独立的评测进程。脚本录像、实验记录和模型都留在 `outputs/`。论文引用见 [CITATION.cff](CITATION.cff)。

## 6. 在数据盘上训练

以下演示把代码同步到服务器独立目录。确认 Docker 存储也在数据盘，只用实际空闲且已授权的卡。服务器的历史实验目录不需要覆盖。

```bash
root=/diff/dzp_is_sb/ambench-jax
ssh tencent-231 "mkdir -p $root/outputs/tmp && df -h $root && docker info --format '{{.DockerRootDir}}'"
rsync -aR --exclude=__pycache__ am docker source pyproject.toml README.md RESULTS.md \
  "tencent-231:$root/"
rsync -aR outputs/native100 "tencent-231:$root/"

# 以下命令在服务器的上述目录执行
export TMPDIR="$PWD/outputs/tmp"
nvidia-smi -i 6,7
./am --gpu 6 build
./am --gpu 6 python -m ambench_jax_learn.trajectory --dataset outputs/native100 \
  --steps 20000 --out outputs/remote-long
```

有现成的 Crazyflow 镜像时可用 `./am --gpu 6 --image crazyflow:dani-yopo ...`。若宿主 NVML 用户库与已加载的内核模块版本不匹配，先用 `LD_PRELOAD="/usr/lib/x86_64-linux-gnu/libnvidia-ml.so.$(cat /sys/module/nvidia/version)" nvidia-smi -i 6,7` 核实。仅在已安装匹配版本库的 x86-64 主机上加 `--matched`，启动器按 GPU UUID 解析实际设备号。不同镜像的实测版本、额外依赖与命令见[实验记录](RESULTS.md)。

在本机取回训练结果后即可在窗口里播放。

```bash
mkdir -p outputs/remote-long
rsync -a "tencent-231:$root/outputs/remote-long/motion-20000.npz" outputs/remote-long/
./am play --motion outputs/remote-long/motion-20000.npz
```
