# UAQuad PressButton 的 JEPA 上层策略

本页记录旧版 `press-jepa-v2`。当前 `--pretrained` 入口见[高精度 INTACT-JEPA](INTACT.md)。要复现下文的 JEPA-ACT，先取回旧版权重。

```bash
bundle=outputs/pretrained/press-jepa-v2
mkdir -p "$bundle"
rsync -a "tencent-231:/diff/dzp_is_sb/ambench-jax/$bundle/" "$bundle/"
manifest="$PWD/source/ambench/ambench_jax/press-jepa-v2.sha256"
(cd "$bundle" && sha256sum -c "$manifest")
./am play --motion "$bundle/motion.npz" --detector "$bundle/detector.npz" --low-level "$bundle/servo.npz"
```

本页与[快速开始](README.md)配套。所有命令在项目根目录用 Bash 执行，已建好 Docker 镜像。训练与评测不要覆盖旧目录。记录和权重在 `outputs/`，不提交到 Git。

## 方法与边界

参考 [open_solved_jepa 的固定版本](https://github.com/vanwayplus/open_solved_jepa/tree/3a7036db025ad09b702d9ace633b92fe1ec4b553)和 Crazyflow 的 `dani-jepa@e354595`。这里实现的是单任务、单意图版本。示范没有相反语言指令或多任务文本，故用标定腕图估计的三维目标位移作为带方向的条件。没有使用上游 LIBERO 权重、SigLIP 文本塔或完整 SADL 容量匹配，不能据此判断语言理解能力或跨任务迁移能力。

- **数据**　100 条成功示范，种子 10001–10100，前 80 条训练、后 20 条验证。以整条轨迹为单位划分。每条在首尾之间重采样 64 帧，末尾不足一个动作块时保持最后一条命令。训练集统计量用于归一化。训练目标是前进比例、相对起终点连线的两个横向偏移和夹爪命令。训练用示范末指令定义目标，推理用视觉估计替代。
- **表征**　[网络](source/ambench_learn/ambench_jax_learn/jepa.py)从 32×32 腕图的空间注意力、相对初始位移和夹爪宽度得到 48 维表征 `z`。训练时另将当前表征和未来 8 个示范命令送入动力学预测器，拟合冻结梯度的未来表征。用 64 个随机投影的 SIGReg 约束表征分布。
- **意图**　用停止梯度的当前表征、位移绝对值和时间进度生成 48×3 矩阵，乘以带符号的目标位移得到 `m`。给定位姿和时刻，位移取反时预测意图也会取反。[混合损失](source/ambench_learn/ambench_jax_learn/jepa_losses.py)将它与 `z(t+8) - z(t)` 对齐，方向、平滑 L1、模长、线性 CKA、批内成对位移的权重依次为 1、1、0.5、0.5、0.5。对照[参考公式](https://github.com/vanwayplus/open_solved_jepa/blob/3a7036db025ad09b702d9ace633b92fe1ec4b553/src/cka_losses.py)，6 组合成输入的返回项最大绝对误差为 1.19×10⁻⁷。
- **上层**　ACT 的四组输入为当前表征、预测意图、二者的逐元素乘积、上一条航点与时间进度的编码。训练用示范历史，推理用实际发出的上层命令，初始为零进度、零偏移和张开夹爪。推理将 CVAE 隐变量置零，每次输出 16 帧，每 4 帧重规划，前 3 帧与旧计划交叠过渡。64 帧用训练集时长中位数 1,113 个控制步展开，每次重规划约间隔 0.59 秒。推理不读未来帧、示范终点、专家动作或场景目标真值。
- **低层**　保留原来的 192×192 检测器和标定定位器，10 Hz 更新视觉目标。用既有 BPTT 伺服追踪插值航点，10 Hz 速度与加速度残差、35% 新速度混合和 120 Hz 积分未改变。完整模型对腕图还有独立的视觉编码分支。所有消融固定检测器与伺服权重。
- **可选的末段约束**　`jepa_export` 可在最后 K 帧用 `u²(3−2u)` 逐渐将进度和横向偏移收敛到 `(1, 0, 0)`，即视觉估计的终点。夹爪保持模型输出。该几何先验属于部署逻辑。导出文件记录 K 和原始模型的 SHA-256。评测同时保留无约束对照。

## 采集、预训练和微调

已有 `outputs/rgb100` 时跳过采集。预训练只保存编码器、意图头与预测器。微调从这些参数开始，重新初始化 ACT 解码器和优化器，训练后保存指数移动平均权重。数据指纹、训练划分或模型配置不匹配会拒绝加载。只有 `motion-*.npz` 可直接部署。

```bash
./am record --seed 10001 --episodes 100 --size 64 --out outputs/rgb100
train=(./am --gpu 0 --deterministic jepa-train --dataset outputs/rgb100 --train-episodes 80)
runs=outputs/jepa/train
"${train[@]}" --pretrain --steps 100 --out "$runs/pt-short"
"${train[@]}" --steps 100 --out "$runs/hybrid-short"
"${train[@]}" --pretrain --steps 5000 --out "$runs/pretrain"
init="$runs/pretrain/pretrain-5000.npz"
"${train[@]}" --init "$init" --steps 100 --out "$runs/transfer-short"
./am eval --motion "$runs/transfer-short/motion-100.npz" --steps 240 --seed 210001
"${train[@]}" --init "$init" --steps 20000 --out "$runs/transfer"
"${train[@]}" --init "$init" --steps 40000 --out "$runs/long"
```

服务器实跑为 `tencent-231` 的 `/diff/dzp_is_sb/ambench-jax`，同步方式见 [README 第 6 节](README.md)。服务器上在同一目录使用下面的数组替换上面的 `train`，按实际卡号选用。所有数据和镜像层位于数据盘。容器内每次只看到一张卡。服务器镜像版本见[实验记录](RESULTS.md)。本地额外做了一次 `--deterministic` 的 20,000 步微调，加载服务器同一份预训练权重。不同版本、设备和随机算法不保证逐字节相同。

```bash
# 仅在服务器项目目录，核对卡号和数据盘
cd /diff/dzp_is_sb/ambench-jax || exit 1
export TMPDIR="$PWD/outputs/tmp"
LD_PRELOAD="/usr/lib/x86_64-linux-gnu/libnvidia-ml.so.$(cat /sys/module/nvidia/version)" nvidia-smi -i 6,7
train=(./am --gpu 6 --matched --image crazyflow:dani-yopo jepa-train --dataset outputs/rgb100 --train-episodes 80)
```

## 受控比较

沿用上面的训练数组、同一批示范、固定种子 42 和批大小 64。每 5,000 步保存一次。每行实验从独立输出目录开始。下列 `bc` 保留同样的四组输入和网络结构，只优化 ACT。其余模式另用动力学预测和 SIGReg。`frame` 对齐未来静态表征，`delta` 只用均方误差对齐变化量，`hybrid` 用完整混合损失。`--no-rgb` 去掉上层学习的图像分支，仍保留目标定位。

```bash
runs=outputs/jepa/train
for mode in bc frame delta hybrid; do
  "${train[@]}" --mode "$mode" --steps 20000 --out "$runs/$mode"
done
"${train[@]}" --no-rgb --steps 20000 --out "$runs/state"
"${train[@]}" --steps 40000 --out "$runs/scratch40"
./am python -m ambench_jax_learn.jepa_export --motion "$runs/transfer/motion-20000.npz" \
  --terminal-frames 16 --out outputs/jepa/export/transfer16.npz
```

对照组名中 `8`、`16` 表示末段约束长度，`hybrid10` 指联合训练第 10,000 步的原始快照。`long` 是预训练后微调 40,000 步，`scratch40` 是从头训练 40,000 步。`act`、`dp` 为原版一次性生成 64 帧航点的模型。

## 原生 MuJoCo 评测和锁定

下面给出独立重做对照所需的 Bash 命令。先在本机按本页开头取回固定版本的权重包，或训练自己的检测器和低层伺服。固定两者，使用校准的视觉目标和相同随机种子。所有回合按 4 mm 柱塞行程判成功，2,400 个控制步超时。统计包括超时回合。

```bash
runs=outputs/jepa/train
bundle=outputs/pretrained/press-jepa-v2
shared=(--detector "$bundle/detector.npz" --low-level "$bundle/servo.npz")
stress=(--visual-randomization --saturation --drag --observation-noise 0.002)
paired_motion_eval() {
  local name="$1" model="$2" phase="$3" seed="$4" count="$5"
  local dir="outputs/jepa/$phase"
  ./am eval --motion "$model" "${shared[@]}" --seed "$seed" --episodes "$count" \
    --out "$dir/$name-default" || return 1
  ./am eval --motion "$model" "${shared[@]}" --seed "$seed" --episodes "$count" \
    "${stress[@]}" --out "$dir/$name-stress"
}
# 复用已发布的两个模型，或换成自己训练并导出的快照
for name in hybrid16 transfer16; do
  model="$bundle/motion.npz"
  if [[ "$name" == hybrid16 ]]; then model="$bundle/hybrid16.npz"; fi
  paired_motion_eval "$name" "$model" dev 214001 12
  paired_motion_eval "$name" "$model" screen 215001 12
done
```

把其他候选同样传给 `paired_motion_eval`。第一轮 24 个候选各评 12 个种子，含默认与扰动两个条件。第二轮只保留第一轮前五名及旧 ACT、DP，再各评 12 个新种子。下例演示两候选流程，复核完整实验时把 `names` 替换成实际入围名单。锁定后禁止换权重。核验时原结果文件和权重路径都需可读。

```bash
names=(hybrid16 transfer16)
candidates=()
for name in "${names[@]}"; do
  for phase in dev screen; do
    for mode in default stress; do
      candidates+=(--candidate "$name=outputs/jepa/$phase/$name-$mode")
    done
  done
done
study=outputs/jepa/study
./am python -m ambench_jax_learn.motion_study rank --out "$study" "${candidates[@]}"
digest=$(sha256sum "$study/locked.json" | cut -d' ' -f1)
winner=$(./am python -c 'import json, sys; print(json.load(open(sys.argv[1]))["selected"]["models"]["motion"])' "$study/locked.json")
paired_motion_eval selected "$winner" final 234001 30
./am python -m ambench_jax_learn.motion_study verify --study "$study" --lock-sha256 "$digest" \
  --final outputs/jepa/final/selected-default --final outputs/jepa/final/selected-stress \
  --out outputs/jepa/verified
./am play --motion "$winner" "${shared[@]}" --seed 234001
```

排序先看成功次数，再看每回合跟踪 RMSE 的均值，再看平均步数，最后用模型摘要打破完全相同的分数。核验会重新计算开发集排名、比对三份模型摘要、逐一检查两组评测条件和独立终评种子。第一次运行应把 `rank` 输出的摘要另存，日后核验直接传该值。具体成绩、失败种子、版本和本次锁定摘要见[实验记录](RESULTS.md)。

## 在服务器上复核联合推理

按 README 同步代码和权重到数据盘。以下示例分别在 6 号卡跑默认条件、7 号卡跑扰动条件。两组都用本地发布终评的 30 个种子，便于跨镜像比较。

```bash
ssh tencent-231 'cd /diff/dzp_is_sb/ambench-jax && bash -se' <<'REMOTE'
bundle=outputs/pretrained/press-jepa-v2
release=(--motion "$bundle/motion.npz" --detector "$bundle/detector.npz" --low-level "$bundle/servo.npz")
export TMPDIR="$PWD/outputs/tmp"
LD_PRELOAD="/usr/lib/x86_64-linux-gnu/libnvidia-ml.so.$(cat /sys/module/nvidia/version)" nvidia-smi -i 6,7
./am --gpu 6 --matched --image crazyflow:dani-yopo eval "${release[@]}" \
  --seed 254001 --episodes 30 --out outputs/jepa/release-gpu/card6
./am --gpu 7 --matched --image crazyflow:dani-yopo eval "${release[@]}" \
  --seed 254001 --episodes 30 --visual-randomization --saturation --drag \
  --observation-noise 0.002 --out outputs/jepa/release-gpu/card7
REMOTE
```


## 复核发布版选择

实际实验把两轮选择分开保存。初选的独立评测出现超时，遂将这批和额外跨机器复测的本地结果纳入发布版选模，再划一批全新的终评种子。评测文件在服务器项目下的 `outputs/jepa/`，保留每次核验用的目录名与模型相对路径。下表列出本地条件与对应的连续种子。

| 目录 | 每条件种子 | 用途 |
| --- | --- | --- |
| `dev` | 214001–214012 | 24 个候选的第一次筛选 |
| `screen` | 215001–215012 | 前五名与旧 ACT、DP 对照 |
| `final` | 234001–234030 | 初选终评，之后并入发布选模 |
| `cross` | 244001–244012 | 交叉复测，之后并入发布选模 |
| `holdout` | 254001–254030 | 发布版独立终评 |

如需用新生成的数据和权重重跑发布流程，在执行过本页 `paired_motion_eval` 定义的 Bash 中运行下列代码。下面两个原始对照路径对应本次工作区。新环境按 README 第 2 节将新示范的 ACT 和 DP 分别训练 20,000 步，使用对应的输出目录。每次重做请用空的实验目录，保留旧选模依赖的记录。

```bash
bundle=outputs/pretrained/press-jepa-v2
declare -A models=(
  [hybrid16]="$bundle/hybrid16.npz"
  [transfer16]="$bundle/motion.npz"
  [act]=outputs/native-act-long/motion-20000.npz
  [dp]=outputs/docker-long/motion-20000.npz
)
candidates=()
for name in hybrid16 transfer16 act dp; do
  for spec in "dev 214001 12" "screen 215001 12" "final 234001 30" "cross 244001 12"; do
    read -r phase seed count <<< "$spec"
    paired_motion_eval "$name" "${models[$name]}" "$phase" "$seed" "$count"
    for mode in default stress; do
      candidates+=(--candidate "$name=outputs/jepa/$phase/$name-$mode")
    done
  done
done
study=outputs/jepa/release-study
./am python -m ambench_jax_learn.motion_study rank --out "$study" "${candidates[@]}"
digest=$(sha256sum "$study/locked.json" | cut -d' ' -f1)
selected=$(./am python -c 'import json, sys; print(json.load(open(sys.argv[1]))["selected"]["name"])' "$study/locked.json")
for name in hybrid16 transfer16 act dp; do
  paired_motion_eval "$name" "${models[$name]}" holdout 254001 30
done
./am python -m ambench_jax_learn.motion_study verify --study "$study" --lock-sha256 "$digest" \
  --final "outputs/jepa/holdout/${selected}-default" --final "outputs/jepa/holdout/${selected}-stress" \
  --out outputs/jepa/release-verified
```

重新运行会改变模型路径和报告摘要，需在该轮开始终评前记录新摘要。
