# UAQuad 按钮任务的轻量 INTACT

在仓库根目录使用 Bash。先按 [README 第 1 节](README.md) 构建 Docker 镜像。使用已发布模型只需取回 `press-intact-v1`，执行 `./am play --pretrained`。下面的训练与选模均使用新目录，已有相应产物时跳过该步。参见[实测成绩](RESULTS.md)。

## 哪些参数参与推理

[INTACT 论文](https://arxiv.org/abs/2607.26056)和[参考动作头](https://github.com/zju3dv/INTACT-JEPA/blob/f0907464299f29a19844fdcae835f8a47749e5d9/module.py#L199-L263)提供了共享动作网络和双意图的做法。[open_solved_jepa](https://github.com/vanwayplus/open_solved_jepa/tree/3a7036db025ad09b702d9ace633b92fe1ec4b553)及[上一版实验](JEPA.md)提供了动作分块和单任务对照的参考。本仓库的 [Flax 模型](source/ambench_learn/ambench_jax_learn/intact.py)针对固定朝向的 UAQuad PressButton 专门设计，无法据此推断通用视觉或语言模型的大小与性能。

- 保留 192×192 腕部图像、像素分类器、多帧标定定位和 BPTT 低层伺服。高层只使用标定结果、本体状态、上次发出的动作和时钟，省去第二个图像编码器、文本塔和 ACT 解码器。
- 当前状态为末端相对初始位置及实测夹爪宽度，目标状态为目标位移及闭合夹爪。目标在训练时来自示范末指令，部署时来自实时视觉估计。推理不读任务目标真值、专家动作或未来帧。
- [训练](source/ambench_learn/ambench_jax_learn/intact_train.py)共享编码器和动作头。物理意图为 `z(t+H) − z(t)`，目标意图为 `stop_gradient(z_goal) − z(t)`，其中 H 是动作块帧数。输入为当前编码、意图、逐元素乘积和历史编码。历史编码含上一条动作、查询时刻和块内偏移。所有时刻复用同一 MLP。两条分支等权使用对角高斯负对数似然，限制 log 标准差在 [−5, 2]。动作条件的线性残差预测器学习后续编码，目标端停止梯度。预测均方误差权重 0.05，16 投影 SIGReg 权重 0.001。
- 部署用[目标分支](source/ambench/ambench_jax/policy.py)直接预测四维动作均值，包括沿起终点连线的进度、两个横向偏移和夹爪指令。用新观测滚动重规划，省去隐空间多步预测和搜索。全程 64 帧，按训练集时长中位数 1,113 个控制步展开。默认每次预测 3 帧，每 1 帧重算，2 帧交叠过渡。低层仍以 10 Hz 更新，120 Hz 积分。
- 默认沿用 JEPA-ACT 的末段几何约束。全程最后 16 个帧间隔用 `u²(3−2u)` 渐进收敛到视觉目标，保留夹爪命令。`--terminal-frames 0` 取消该约束。`raw.npz` 与默认模型仅这一字段不同。

| 可学习模块 | 推理参数 | 训练参数 |
| --- | ---: | ---: |
| 状态与目标共享投影，4 → 1 | 5 | 5 |
| 上一动作与两个时钟特征，6 → 1 | 7 | 7 |
| 动作头线性层，4 → 4 | 20 | 20 |
| LayerNorm | 8 | 8 |
| 均值，4 → 4 | 20 | 20 |
| log 标准差，4 → 4 | 0 | 20 |
| 未来编码残差，13 → 1 | 0 | 14 |
| **合计** | **60** | **94** |

上表按标量计数，含偏置、归一化层的可学习仿射参数。数据均值、尺度、时长和元数据不计入网络参数。部署时 60 个 float32 权重占 240 字节，完整 NPZ 还包括文件头、统计量和配置。三份网络合计 60 + 81 + 3,126 = **3,267** 个部署参数。旧版 `--motion` ACT 同口径的上层推理参数为 39,108。模型初始化前限制训练总量不超过该值，导出时核对训练树与部署树，加载时逐项核对推理所需权重的名称、形状和数值。

```bash
bundle=outputs/pretrained/press-intact-v1
./am python - <<'PY'
from pathlib import Path
import numpy as np
from ambench_jax_learn.compact_study import parameter_counts
from ambench_jax_learn.select import checksum
for name in ("motion", "accuracy", "raw"):
    path = Path("outputs/pretrained/press-intact-v1", name + ".npz")
    deployed, trained = parameter_counts(path, checksum(path))
    with np.load(path) as data:
        print(name, "inference", deployed, "training", trained, data["config"].item())
        print({k: data[k].size for k in data.files if k.startswith("w/")})
PY
./am eval --pretrained --seed 324001 --episodes 3 --out outputs/intact-demo
./am play --motion "$bundle/accuracy.npz" --detector "$bundle/detector.npz" --low-level "$bundle/servo.npz"
```

## 采集、短训与长训

已有 `outputs/rgb100`、检测器和伺服时可跳过第一段。读取与 JEPA-ACT 相同的原生记录以核对数据指纹，图像用于训练独立检测器。100 条示范按整条轨迹划分为 80 条训练、20 条验证，仅训练集用于估计归一化参数。未加载外部预训练权重。

```bash
./am record --seed 10001 --episodes 100 --size 64 --out outputs/rgb100
./am python -m ambench_jax_learn.detector --dataset outputs/rgb100 --out outputs/learned-mask
./am --gpu 0 servo-train --steps 10000 --out outputs/servo-long
```

在本机用 0 号 GPU，或去掉 `--gpu 0 --deterministic` 在 CPU 运行。云端使用 `/diff/dzp_is_sb/ambench-jax`，同步流程见 [README 第 6 节](README.md)。服务器复用已有镜像时，将下面的 `./am --gpu 0` 换成 `./am --gpu 7 --matched --image crazyflow:dani-yopo`。默认发布权重在 7 号卡训练。重复训练使用不同的 `--out`。不同 GPU 和镜像的浮点结果可能有差异。

```bash
train=(./am --gpu 0 --deterministic intact-train --dataset outputs/rgb100 --train-episodes 80 --seed 42)
shared=(--detector outputs/learned-mask/detector.npz --low-level outputs/servo-long/servo-10000.npz)
small=(--latent 1 --hidden 4 --depth 1 --horizon 3 --replan 1)
"${train[@]}" "${small[@]}" --steps 100 --out outputs/intact-demo-short
./am eval --motion outputs/intact-demo-short/motion-100.npz "${shared[@]}" --steps 120
"${train[@]}" "${small[@]}" --steps 20000 --out outputs/intact-demo-long
model=outputs/intact-demo-long/motion-20000.npz
./am eval --motion "$model" "${shared[@]}" --seed 324001 --episodes 30 --out outputs/intact-demo-default
./am eval --motion "$model" "${shared[@]}" --seed 324001 --episodes 30 --visual-randomization \
  --saturation --drag --observation-noise 0.002 --out outputs/intact-demo-stress
./am play --motion "$model" "${shared[@]}"
```

低误差版用 `--latent 4 --hidden 12 --depth 3 --horizon 4 --replan 2` 替换 `small` 数组中的选项。默认训练采用批量 64、全局梯度范数裁剪 1、AdamW、初始学习率 0.0015 和余弦衰减。每 5,000 步保存指数移动平均权重。`metrics.jsonl` 中的 `mae` 是留出示范上归一化动作的平均绝对误差，闭环跟踪 RMSE 和成功率须经 MuJoCo 实测。


## 重做 32 个候选的配对实验

全部候选只训练高层，每项 20,000 步，均用最后一个快照。`d` 为编码维度，`h` 为隐藏宽度，`l` 为层数，`s` 为训练随机种子，`t` 为动作块帧数。省略后缀时为 3 层、种子 42、4 帧。实际三层组在本机训练，一、二层组在服务器两张卡上训练。训练使用同一批原生示范，其数据摘要为 `31e45215fda7fcbaf3e0232caedeeaacfc4d6a0083ec8e6fb1471c49fe58d6ba`。不同机器重训时按新产物重新锁定。早期三层检查点的配置未写出默认的 `depth=3`，同权重重新导出也可能改变文件摘要。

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

开发集种子 314001–314012，默认和扰动各运行一遍。成功以柱塞位移达到 4 mm 为准，2,400 步超时。两种排名都先最大化成功次数。轻量版在该组中选择平均跟踪 RMSE 不超过 15.5 mm 的最小部署模型，相同大小依次比较 RMSE、平均步数和权重摘要。若没有达标者，保留该组最佳 RMSE 的 1.05 倍以内的模型再比大小。此次有 9 个达标候选。低误差版直接比较 RMSE、平均步数和摘要。选模结束记录两份锁定摘要，再运行种子 324001–324030 的独立终评。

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
./am python -m ambench_jax_learn.compact_study rank --out "$root/compact" "${candidates[@]}"
./am python -m ambench_jax_learn.motion_study rank --out "$root/accuracy" "${candidates[@]}"
for rule in compact accuracy; do
  lock="$root/$rule/locked.json"
  motion=$(./am python -c 'import json,sys; print(json.load(open(sys.argv[1]))["selected"]["models"]["motion"])' "$lock")
  evaluate_pair "$rule" "$motion" final 324001 30
done
```

复核时从原评测工作目录执行。脚本重新计算所有模型文件、开发报告与锁定排名，检查终评的模型、条件、成功判据和种子。以下为本次锁定摘要。重做实验请传入自己在终评前记录的摘要，并使用新输出目录。

```bash
./am python -m ambench_jax_learn.compact_study verify \
  --study outputs/intact/compact \
  --lock-sha256 46bc2de83723c20df33556f589adf7639d1e9395ff177c1398a79dd7d58a0ba6 \
  --final outputs/intact/final/compact-default \
  --final outputs/intact/final/compact-stress \
  --out outputs/intact/recheck-compact
./am python -m ambench_jax_learn.motion_study verify \
  --study outputs/intact/accuracy \
  --lock-sha256 dc6292ce07f96f29b04eed8fc2be9f5998448f72287de41dbde185a0b226c6f0 \
  --final outputs/intact/final/accuracy-default \
  --final outputs/intact/final/accuracy-stress \
  --out outputs/intact/recheck-accuracy
```

默认版云端高低层联合推理可用以下命令复核。在服务器项目目录分别执行。`--matched` 挂载匹配当前驱动的只读库。复测使用相同的 30 个场景。

```bash
export TMPDIR="$PWD/outputs/tmp"
LD_PRELOAD="/usr/lib/x86_64-linux-gnu/libnvidia-ml.so.$(cat /sys/module/nvidia/version)" nvidia-smi -i 6,7
./am --gpu 6 --matched --image crazyflow:dani-yopo eval --pretrained \
  --seed 324001 --episodes 30 --out outputs/intact/gpu/card6
./am --gpu 7 --matched --image crazyflow:dani-yopo eval --pretrained \
  --seed 324001 --episodes 30 --visual-randomization --saturation --drag \
  --observation-noise 0.002 --out outputs/intact/gpu/card7
```
