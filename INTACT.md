# UAQuad 按钮任务的 INTACT-JEPA 高精度策略

在仓库根目录使用 Bash。先按 [README 第 1 节](README.md) 构建 Docker 镜像。使用已发布模型只需取回 `press-intact-v2`，执行 `./am play --pretrained`。下面的训练与选模均使用新目录，已有相应产物时跳过该步。参见[实测成绩](RESULTS.md)。

![高层动作头、视觉前端与低层伺服的输入输出](docs/media/architecture.svg)

## 哪些参数参与推理

[INTACT 论文](https://arxiv.org/abs/2607.26056)和[参考动作头](https://github.com/zju3dv/INTACT-JEPA/blob/f0907464299f29a19844fdcae835f8a47749e5d9/module.py#L199-L263)提供了共享动作网络和双意图的做法。[open_solved_jepa](https://github.com/vanwayplus/open_solved_jepa/tree/3a7036db025ad09b702d9ace633b92fe1ec4b553)及[上一版实验](JEPA.md)提供了动作分块和单任务对照的参考。本仓库的 [Flax 模型](source/ambench_learn/ambench_jax_learn/intact.py)针对固定朝向的 UAQuad PressButton 专门设计，无法据此推断通用视觉或语言模型的大小与性能。

- 保留 192×192 腕部图像、像素分类器、多帧标定定位和 BPTT 低层伺服。高层只使用标定结果、本体状态、上次发出的动作和时钟，省去第二个图像编码器、文本塔和 ACT 解码器。
- 当前状态为末端相对初始位置及实测夹爪宽度，目标状态为目标位移及闭合夹爪。目标在训练时来自示范末指令，部署时来自实时视觉估计。推理不读任务目标真值、专家动作或未来帧。
- [训练](source/ambench_learn/ambench_jax_learn/intact_train.py)共享编码器和动作头。物理意图为 `z(t+H) − z(t)`，目标意图为 `stop_gradient(z_goal) − z(t)`，其中 H 是动作块帧数。输入为当前编码、意图、逐元素乘积和历史编码。历史编码含上一条动作、查询时刻和块内偏移。所有时刻复用同一 MLP。两条分支等权使用对角高斯负对数似然，限制 log 标准差在 [−5, 2]。动作条件的线性残差预测器学习后续编码，目标端停止梯度。预测均方误差权重 0.05，16 投影 SIGReg 权重 0.001。
- 部署用[目标分支](source/ambench/ambench_jax/policy.py)直接预测四维动作均值，包括沿起终点连线的进度、两个横向偏移和夹爪指令。用新观测滚动重规划，省去隐空间多步预测和搜索。全程 64 帧，按训练集时长中位数 1,113 个控制步展开。每次预测 4 帧，每 2 帧重算一次，约 3.40 Hz。重叠的两个点分别沿用旧计划和取新旧均值。低层仍以 10 Hz 更新，120 Hz 积分。
- 默认沿用 JEPA-ACT 的末段几何约束。全程最后 16 个帧间隔用 `u²(3−2u)` 渐进收敛到视觉目标，保留夹爪命令。

| 高层模块 | 推理参数 | 训练参数 |
| --- | ---: | ---: |
| 状态与目标共享编码器，4 → 4 | 20 | 20 |
| 上一动作、相位和前瞻，6 → 4 | 28 | 28 |
| 动作头首层，16 → 12，含 LayerNorm | 228 | 228 |
| 其余两层，各 12 → 12，含 LayerNorm | 360 | 360 |
| 均值，12 → 4 | 52 | 52 |
| 对数标准差，12 → 4 | 0 | 52 |
| 未来编码残差，20 → 4 | 0 | 84 |
| **合计** | **688** | **824** |

部署高层的 float32 张量共 2,752 字节。文件还包括归一化统计、时长和配置。加上检测器 81 和低层伺服 3,126 个参数，全链路部署共 **3,895** 个。训练时保留的高斯对数标准差头和动力学预测器在推理文件中已移除。

## 复核三种高层的参数和成绩

使用同一个 `--motion` 接口。ACT 和 DP 按视觉位移一次生成 64 个轨迹点，JEPA 还利用当前末端状态和历史命令滚动重规划。共同条件是同一套物理、相机、检测器、低层和评测种子。各高层获得的观测、规划方式和末段修正有所不同，成绩差异不能单独归因于训练损失。

下面的[参数统计工具](source/ambench_learn/ambench_jax_learn/motion_params.py)核对权重形状、训练和部署模块。计数包含偏置与可学习的归一化参数，共享模块只算一次。ACT 部署不使用后验编码器，保留输入恒零的隐变量投影层，其中 512 个核权重不影响输出。DP 去噪多次仍只计一套权重。JEPA 的两个训练专用头根据通过核验的模型配置还原。全链路训练参数为三个独立训练模块的合计。

```bash
bundle=outputs/pretrained/press-intact-v2
./am python -m ambench_jax_learn.motion_params \
  --motion "$bundle/motion.npz" outputs/native-act-long/motion-20000.npz outputs/docker-long/motion-20000.npz \
  --detector "$bundle/detector.npz" --low-level "$bundle/servo.npz"
```

ACT 和 DP 快照使用 [RESULTS 的快照核验表](RESULTS.md#快照核验)中的版本。如需从头训练两份基线，先按 README 第 2 节采集 `outputs/native100`。JEPA 及共用模块按下节准备。若全程自行训练，请在上方统计命令及下方评测命令中使用自己的三份高层文件、检测器和低层伺服路径。

```bash
./am --gpu 0 python -m ambench_jax_learn.trajectory --policy act --dataset outputs/native100 \
  --steps 20000 --out outputs/native-act-long
./am --gpu 0 python -m ambench_jax_learn.trajectory --policy dp --dataset outputs/native100 \
  --steps 20000 --out outputs/docker-long
```

复核 [README](README.md) 的表格时使用空的输出目录。以下命令按评测条件与种子配对，逐份检查模型摘要与回合结果。三种方案在这批场景上只做固定权重比较。JEPA 的权重由后文的开发集选模决定。

```bash
set -e
root=outputs/press-v2
bundle=outputs/pretrained/press-intact-v2
candidates=()
for name in intact act dp; do
  case "$name" in
    intact) model="$bundle/motion.npz" ;;
    act) model=outputs/native-act-long/motion-20000.npz ;;
    dp) model=outputs/docker-long/motion-20000.npz ;;
  esac
  for mode in default stress; do
    flags=()
    if [[ "$mode" == stress ]]; then
      flags=(--visual-randomization --saturation --drag --observation-noise 0.002)
    fi
    dest="$root/paired/$name-$mode"
    ./am eval --motion "$model" --detector "$bundle/detector.npz" --low-level "$bundle/servo.npz" \
      --seed 324001 --episodes 30 "${flags[@]}" --out "$dest"
    candidates+=(--candidate "$name=$dest")
  done
done
./am python -m ambench_jax_learn.motion_study rank --out "$root/comparison" "${candidates[@]}"
./am python - <<'PY'
import json
from pathlib import Path
report = json.loads(Path("outputs/press-v2/comparison/locked.json").read_text())
for item in report["candidates"]:
    m = item["summary"]
    print(item["name"], f"{m['successes']}/{m['trials']}",
          f"{1e3*m['mean_tracking_rmse_m']:.2f} mm", f"{m['mean_steps']:.1f} steps")
PY
```

## 采集、短训与长训

已有 `outputs/rgb100`、检测器和伺服时可跳过第一段。读取与 JEPA-ACT 相同的原生记录以核对数据指纹，图像用于训练独立检测器。100 条示范按整条轨迹划分为 80 条训练、20 条验证，仅训练集用于估计归一化参数。未加载外部预训练权重。

```bash
./am record --seed 10001 --episodes 100 --size 64 --out outputs/rgb100
./am python -m ambench_jax_learn.detector --dataset outputs/rgb100 --out outputs/learned-mask
./am --gpu 0 servo-train --steps 10000 --out outputs/servo-long
```

在本机用 0 号 GPU，或去掉 `--gpu 0 --deterministic` 在 CPU 运行。云端使用 `/diff/dzp_is_sb/ambench-jax`，同步流程见 [README 第 6 节](README.md)。服务器复用已有镜像时，将下面的 `./am --gpu 0` 换成 `./am --gpu 7 --matched --image crazyflow:dani-yopo`。高精度发布权重在本机 RTX 4070 Ti SUPER 训练，服务器 6、7 号卡用于复测。重复训练使用不同的 `--out`。不同 GPU 和镜像的浮点结果可能有差异。

```bash
train=(./am --gpu 0 --deterministic intact-train --dataset outputs/rgb100 --train-episodes 80 --seed 42)
shared=(--detector outputs/learned-mask/detector.npz --low-level outputs/servo-long/servo-10000.npz)
architecture=(--latent 4 --hidden 12 --depth 3 --horizon 4 --replan 2)
"${train[@]}" "${architecture[@]}" --steps 100 --out outputs/intact-demo-short
./am eval --motion outputs/intact-demo-short/motion-100.npz "${shared[@]}" --steps 120
"${train[@]}" "${architecture[@]}" --steps 20000 --out outputs/intact-demo-long
model=outputs/intact-demo-long/motion-20000.npz
./am eval --motion "$model" "${shared[@]}" --seed 324001 --episodes 30 --out outputs/intact-demo-default
./am eval --motion "$model" "${shared[@]}" --seed 324001 --episodes 30 --visual-randomization \
  --saturation --drag --observation-noise 0.002 --out outputs/intact-demo-stress
./am play --motion "$model" "${shared[@]}"
```

`intact-train` 的默认架构与上面的显式配置一致。训练采用批量 64、全局梯度范数裁剪 1、AdamW、初始学习率 0.0015 和余弦衰减。每 5,000 步保存指数移动平均权重。`metrics.jsonl` 中的 `mae` 是留出示范上归一化动作的平均绝对误差，闭环跟踪 RMSE 和成功率须经 MuJoCo 实测。

## 重做 32 个候选的配对实验

全部候选只训练高层，每项 20,000 步，均用最后一个快照。`d` 为编码维度，`h` 为隐藏宽度，`l` 为层数，`s` 为训练随机种子，`t` 为动作块帧数。省略后缀时为 3 层、种子 42、4 帧。实际三层组在本机训练，一、二层组在服务器两张卡上训练。训练使用同一批原生示范，其数据摘要为 `31e45215fda7fcbaf3e0232caedeeaacfc4d6a0083ec8e6fb1471c49fe58d6ba`。不同机器重训时按新产物重新锁定。

以下命令串行复现实验。先完成上文的采集、检测器及低层训练。若取回了 `outputs/intact` 和对应的原始权重，直接跳至核验命令。`verify` 的 `--out` 必须指向不存在的目录，已有核验结果时请换用新的输出目录。

```bash
set -e
train_motion() {
  local name="$1" latent="$2" hidden="$3" depth="$4" seed="$5" horizon="$6" replan="$7"
  ./am --gpu 0 --deterministic intact-train --dataset outputs/rgb100 --steps 20000 \
    --latent "$latent" --hidden "$hidden" --depth "$depth" --seed "$seed" \
    --horizon "$horizon" --replan "$replan" --out "outputs/intact/$name"
}
for name in d1h3 d1h4 d1h5 d2h3 d2h4 d2h6 d4h8 d4h12; do
  train_motion "$name" "${name:1:1}" "${name#*h}" 3 42 4 2
done
for name in d1h3 d1h4 d1h5 d1h6 d2h3 d2h4; do
  for depth in 1 2; do
    train_motion "${name}l$depth" "${name:1:1}" "${name#*h}" "$depth" 42 4 2
  done
done
for width in 3 4; do
  for seed in 7 17 27; do
    train_motion "d1h${width}l1s$seed" 1 "$width" 1 "$seed" 4 2
  done
  train_motion "d1h${width}l1t3" 1 "$width" 1 42 3 1
  for frames in 8 16; do
    train_motion "d1h${width}l1t$frames" 1 "$width" 1 42 "$frames" 4
  done
done
```

开发集种子 314001–314012，默认和扰动各运行一遍。成功以柱塞位移达到 4 mm 为准，2,400 步超时。先最大化成功次数，再依次比较平均跟踪 RMSE、平均控制步数与模型摘要。选模结束记录锁定摘要，再运行种子 324001–324030 的独立终评。

```bash
evaluate_pair() {
  local name="$1" model="$2" phase="$3" seed="$4" count="$5"
  local dest="outputs/intact/$phase/$name"
  local flags=(--motion "$model" --low-level outputs/servo-long/servo-10000.npz
               --detector outputs/learned-mask/detector.npz --seed "$seed" --episodes "$count")
  ./am eval "${flags[@]}" --out "$dest-default" || return 1
  ./am eval "${flags[@]}" --visual-randomization --saturation --drag --observation-noise 0.002 \
    --out "$dest-stress"
}
set -e
root=outputs/intact
names=(d1h3 d1h4 d1h5 d2h3 d2h4 d2h6 d4h8 d4h12
       d{1h3,1h4,1h5,1h6,2h3,2h4}l{1,2} d1h{3,4}l1s{7,17,27} d1h{3,4}l1t{3,8,16})
candidates=()
for name in "${names[@]}"; do
  evaluate_pair "$name" "$root/$name/motion-20000.npz" dev 314001 12
  for mode in default stress; do
    dir="$root/dev/$name-$mode"
    test -s "$dir/results.json"
    candidates+=(--candidate "$name=$dir")
  done
done
./am python -m ambench_jax_learn.motion_study rank --out "$root/accuracy" "${candidates[@]}"
lock="$root/accuracy/locked.json"
motion=$(./am python -c 'import json,sys; print(json.load(open(sys.argv[1]))["selected"]["models"]["motion"])' "$lock")
evaluate_pair accuracy "$motion" final 324001 30
```

复核时从原评测工作目录执行。脚本重新计算所有模型文件、开发报告与锁定排名，检查终评的模型、条件、成功判据和种子。以下为本次锁定摘要。重做实验请传入自己在终评前记录的摘要，并使用新输出目录。

```bash
./am python -m ambench_jax_learn.motion_study verify \
  --study outputs/intact/accuracy \
  --lock-sha256 dc6292ce07f96f29b04eed8fc2be9f5998448f72287de41dbde185a0b226c6f0 \
  --final outputs/intact/final/accuracy-default \
  --final outputs/intact/final/accuracy-stress \
  --out outputs/intact/recheck-accuracy
```

用相同的高精度权重复核云端高低层联合推理。在服务器项目目录分别执行。`--matched` 挂载匹配当前驱动的只读库。复测使用相同的 30 个场景。

```bash
export TMPDIR="$PWD/outputs/tmp"
LD_PRELOAD="/usr/lib/x86_64-linux-gnu/libnvidia-ml.so.$(cat /sys/module/nvidia/version)" nvidia-smi -i 6,7
./am --gpu 6 --matched --image crazyflow:dani-yopo eval --pretrained \
  --seed 324001 --episodes 30 --out outputs/press-v2/gpu/card6
./am --gpu 7 --matched --image crazyflow:dani-yopo eval --pretrained \
  --seed 324001 --episodes 30 --visual-randomization --saturation --drag \
  --observation-noise 0.002 --out outputs/press-v2/gpu/card7
```
