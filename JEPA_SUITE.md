# 用 JEPA 重训 AM-Bench 的高层策略

[返回成绩表](README.md#各任务成功次数) · [腕图原理与 UAQuad 配置](source/ambench_learn/ambench_jax_learn/WRIST_JEPA.md) · [专用按钮策略](INTACT.md) · [判分规则](source/ambench/ambench_jax/tasks/README.md)

## 如何选模型

- 复现 ACT、DP 的腕部视觉输入用 `--checkpoint`。腕图 JEPA 在飞行中持续更新指令。历史数据的按键和擦窗各做了 UAQuad 和 OmniHexa 两组，另用新采数据训练六组。每个模型只负责一个环境。
- 想在任一注册环境运行学习策略，用 `--scene-jepa` 加对应权重。场景 JEPA 从标定外部相机提取初始位置，一次生成全程计划。抓取、接触和动作跟踪由 MuJoCo 与既有控制器执行。这个条件下的成绩与原腕图论文基线分开统计。
- `--pretrained` 保留 UAQuad 按钮的腕图检测器、688 参数 INTACT 和 BPTT 伺服。新实验没有改动它的权重、任务成功判据或低层动力学。

### 两条新路径的输入输出

```mermaid
flowchart TB
  subgraph A["腕图 JEPA · 持续重规划"]
    W["当前和前一帧腕图<br/>64 × 64 RGB"] --> V["空间矩与视觉目标预测"]
    S["8D 末端或 12D 基座关节状态<br/>上一指令与时间"] --> V
    S --> E["当前位置编码 z"]
    V --> I["预测目标编码减 z"]
    E --> I
    I --> H["共享动作头<br/>16 个 20 Hz 目标"]
    S --> H
    H --> Q["执行前 8 或 12 个<br/>插值到 120 Hz"]
  end
  subgraph B["场景 JEPA · 每次复位规划一次"]
    C["固定相机深度图<br/>擦窗和采果再用 RGB"] --> P["几何定位<br/>2 到 9 个量"]
    P --> M["预测未来表征<br/>与初始表征相减"]
    S0["初始三维位置"] --> M
    M --> D["共享动作头<br/>12 个轨迹系数"]
    D --> B1["训练集轨迹基<br/>恢复 120 Hz 指令"]
  end
  Q --> U["8D 末端绝对命令或 12D 基座关节命令"]
  B1 --> U
  U --> L["原环境 PID / L1 / MPC<br/>机械臂与旋翼"]
  L --> F["MuJoCo 240 Hz 物理积分"]
  F --> L
  F --> S
  F --> W
```

这两种实现沿用 [INTACT 的双分支思路](INTACT.md)。训练时，真实后续状态与当前状态的编码差经过动作头，推理时可获得的视觉意图也经过同一个动作头。动作条件预测器学习下一表征，目标分支停止梯度，SIGReg 用于限制表征退化。场景模型训练的是整段轨迹在基底上的坐标，腕图模型训练的是短时动作块。两者都没有在部署时读取专家指令、场景种子、奖励或物体真实位姿。

## 回放六个展示回合

先按[本地 Docker 与权重说明](README.md#取回和使用预训练权重)获取 `suite-jepa-v1`。`scene/` 逐 ID 保存 106 份策略，`wrist/` 提供四份成功率较高的按钮推理模型。其他腕图试验保存于实验目录，便于复核失败原因。每份权重的 SHA-256 见[清单](source/ambench/ambench_jax/suite-jepa-v1.sha256)。

```bash
suite=outputs/pretrained/suite-jepa-v1
./am play --task PressButton-Am-OmniHexa-Abs-PID-Direct-v0 \
  --checkpoint "$suite/wrist/PressButton-OmniHexa.npz" --size 64 --seed 371001
for pair in WipeWindow-UAQuad PegInHole-FAHexa LemonHarvesting-UAQuad FrameAssembly-FAHexa CabinetPickPlace-OmniHexa
do
  ./am play --task "${pair/-/-Am-}-Abs-PID-Direct-v0" \
    --scene-jepa "$suite/scene/$pair.npz" --seed 430001
done
```

每个窗口 Esc 退出后进入下一项。C 切换相机，空格暂停，左右键浏览历史，R 重置。场景模型在手动接管后切回时沿原计划时钟继续，若物体被挪动可用 R 重新采图。展示图使用单独的跟拍相机，默认 GUI 镜头角度不同。六段回放各取 30 帧，起止控制步依次为 610–1055、400–1943、550–1046、700–2792、740–2895、340–2689。

常规 PID 权重名为 `任务-本体.npz`。BaseJoint、非 PID、快速任务依次追加 `-BaseJoint`、`-L1` 或 `-MPC`、`-Fast`。程序校验完整 ID，避免误用其他本体或指令维度。另两个例子如下。

```bash
./am eval --task PushSlider-Am-FAHexa-BaseJoint-Abs-L1-Direct-v0 \
  --scene-jepa "$suite/scene/PushSlider-FAHexa-BaseJoint-L1.npz" --seed 430001
./am eval --task PressButton-Am-FAHexa-BaseJoint-Abs-PID-Direct-v0 \
  --checkpoint "$suite/wrist/PressButton-FAHexa-BaseJoint.npz" --size 64 --seed 490001
```

## 从示范到 106 份权重

在仓库根目录使用 Bash 与 `./am`。先按[构建说明](README.md#1-配置和首次运行)准备镜像。下面用本地 GPU 0 举例，CPU 也能训练。选空目录，所有大文件放在数据卷的 `outputs/`。本次服务器实跑在 `/diff/dzp_is_sb/ambench-jax`，使用 GPU 6 和 7。服务器已有镜像 `crazyflow:dani-yopo` 自带 MuJoCo 4.0.0，初次采集 UAQuad 转阀 0/150。弃用那批数据后，容器内使用本项目 Docker 镜像的 MuJoCo **3.3.7**，重新采集并核验全部环境。复现时直接用本项目镜像即可。

### 先跑通单个任务

```bash
nvidia-smi
root=outputs/scene-check
task=WipeWindow-Am-UAQuad-Abs-PID-Direct-v0
dir="$root/data/WipeWindow-UAQuad"
./am record --task "$task" --seed 410001 --episodes 100 --no-rgb --out "$dir"
./am python -m ambench_jax_learn.scene_data --dataset "$dir" --out "$root/features" --workers 4
./am --gpu 0 python -m ambench_jax_learn.scene_train --dataset "$dir" \
  --features "$root/features" --out "$root/short" --steps 100
./am eval --task "$task" --seed 420001 --scene-jepa "$root/short/WipeWindow-UAQuad.npz"
```

短训用于核对采集、训练和部署接口。本次短训使用 UAQuad 按钮与擦窗。全量长训从头开始，不从短训恢复。单任务也可将下方 `--dataset` 换成上面的 `"$dir"`，并沿用它的 `root` 和特征缓存，跳过重新采集与配对。

### 全量采集和训练

```bash
root=outputs/scene-repeat
./am python -m ambench_jax.scene_record --out "$root/data" --seed 410001 --episodes 100 --workers 6
./am python -m ambench_jax_learn.scene_data --dataset "$root"/data/* --out "$root/features" --workers 4
./am --gpu 0 python -m ambench_jax_learn.scene_train --dataset "$root"/data/* \
  --features "$root/features" --train-episodes 80 --steps 4000 --seed 42 --out "$root/full"
```

采集对每个环境从 410001 起依次尝试，失败顺延，最多尝试 500 次。10,694 次尝试留下 10,600 条成功轨迹。首批 63 个常规 PID 组中有 94 次失败，另 43 个 L1、MPC 和 Fast 组均一次集齐。每组按文件名顺序前 80 条训练，后 20 条只做离线验证。训练覆盖 106 × 4,000 次全批次 JAX 更新。多卡可按完整目录分组，在各自 `./am --gpu N` 进程传互不相交的 `--dataset` 列表。

[相机特征](source/ambench/ambench_jax/scene_features.py)只在复位采集，使用固定标定和已知几何，关闭阴影，隐藏 group 2 中的机器人，模拟入场前观察工位。柜中取罐采用隔板下的俯视相机。相机不读取物体 ID 或分割真值。严重重叠的污点可能无法分开。完全失去目标时保持初始姿态，不切换专家。场景模式只支持本分支标准外观。训练中用记录的种子重建视图并核对数据摘要，部署只使用图像测量和初始本体位置。

[场景训练](source/ambench_learn/ambench_jax_learn/scene_train.py)先统一四元数半球，在仍有至少 20% 训练示范的时间范围内，以仍在执行的示范和定位特征回归缺失尾段。对中心化指令求主成分，取最多 12 个方向并用不超过 192 个公共时间点压缩。网络从初始位置、场景特征预测 12 个系数，以示范的 12 个后续位置构成训练表征。验证 RMSE 比较预测与示范在共有时间内的前三个指令分量，和实机状态跟踪误差含义不同。

每份权重推理网络 1,228–1,340 个参数，训练额外 464 个预测器参数。逐个计入均值轨迹、基底、时间索引和归一化后，部署 21,398–31,418，训练 21,862–31,882。106 份部署张量合计 2,331,044 个数值。校准设置和元数据单列。单份模型未超过原分层 ACT 的 39,108 推理参数预算。

### 校准和独立评测

```bash
./am python -m ambench_jax_learn.scene_select --input "$root/full" --out "$root/calibrated" \
  --seed 420001 --episodes 10 --workers 6
trials=(python -m ambench_jax_learn.scene_eval --checkpoints "$root"/calibrated/*.npz
        --seed 430001 --episodes 30 --workers 6)
./am "${trials[@]}" --out "$root/test"
./am "${trials[@]}" --mean-scene --out "$root/ablation"
./am python -m ambench_jax_learn.scene_audit --weights "$root/calibrated" \
  --results "$root/test" --ablation "$root/ablation"
```

开发时在 420001–420010 检查了接触不足、时长和横向误差，随后用[公开网格](source/ambench_learn/ambench_jax_learn/scene_select.py)依次尝试原计划、延长末端速度 8 或 24 步、世界 X 偏移 +2 或 +8 mm、时间倍率 0.965 或 1.02、X 偏移 ±40 mm。每次只改一个量，试满分后早停，否则成功数最高且最早的候选胜出。校准前后分别为 1,005/1,060 和 1,047/1,060。92 个模型保留原计划，7 个延长终段，4 个调速，3 个改变深度。开发成绩不能用作独立终评。

锁定后在 430001–430030 对每个 ID 评测，默认无风、无额外扰动、无提前截断。原生 120 Hz 指令，每步两次物理积分。成功后立即结束，否则计超时。正常组 3,102/3,180，固定场景均值组 606/3,180。`--mean-scene` 把视觉投影的核清零，等价于输入归一化之前的训练集均值，保留偏置和状态分支。这不是对 JEPA 损失的独立消融。固定相机、确定性的初始姿态和相同任务几何使一次规划较容易，不能由此推断在移动目标、未见工件或真实无人机上的表现。

核验工具按完整注册表检查校准排名、模型和记录的 SHA-256、配对种子、终局、回合数及聚合值。单任务调试可以只用前面三个命令。原始评测结果位于服务器项目的 `outputs/suite/{calibrated,test,ablation}`。下列命令取回复核，不涉及重训。

```bash
mkdir -p outputs/suite
for name in calibrated test ablation
do
  rsync -a "tencent-231:/diff/dzp_is_sb/ambench-jax/outputs/suite/$name" outputs/suite/
done
./am python -m ambench_jax_learn.scene_audit --weights outputs/suite/calibrated \
  --results outputs/suite/test --ablation outputs/suite/ablation
```

| `locked.json` 所在目录 | 本次 SHA-256 |
| --- | --- |
| `calibrated` | `6f95d65a37082d700f06b6b3924bc4b69ba8fab04490eb09a49bdd1fe61e759f` |
| `test` | `bb7223f8ae59e8c213cb90618095b4026d3a375171ccd0203737643a6587ee6d` |
| `ablation` | `d8786a9904bab4feedfb85cb1088289189c397c54b162a77c49114435b9bd8a5` |

## 腕图策略的实验记录

`research@ca6fdc2` 的 `trained_models.md` 和 `extensions.md` 将 ACT、DP 的正式任务集中在 UAQuad、OmniHexa 的 PressButton 与 WipeWindow。已有完整结果是 UAQuad 按钮 ACT 0/30、DP 30/30 和擦窗 ACT 0/30。其余模型在该快照中尚未完成。这里从历史示范重新训练，保留腕图和本体输入，不导入原网络权重。早期 EE 与 FAHexa BaseJoint 的单条接口示范不足以做 80/20 划分，这两项用新数据补齐。

### 原始示范与迁移

[腕图说明](source/ambench_learn/ambench_jax_learn/WRIST_JEPA.md)给出 UAQuad 的两批原始数据、坐标、消融和复现。OmniHexa 使用 gen03 归档，100 条按钮共 99,907 帧，100 条擦窗共 194,806 帧。两批转换到工具坐标后训练，推理不加 `--research-state`。原归档须从有权限的机器只读挂载。

```bash
root=outputs/omni-repeat
archive=../ambench-research/outputs/extensions-20261015/omni-data/fixture-gen03-instrumentation02/datasets/canonical
for item in press_button wipe_window
do
  folder="$archive/omni_${item}_20261015_v1/lerobot"
  ./am --dataset-mount "$folder" python -m ambench_jax.demos --dataset /dataset \
    --out "$root/omni-$item" --size 64 --link-to-tool OmniHexa --workers 6
done
common=(train --policy jepa --train-episodes 80 --command-history --wrist-contrast
        --lr 0.001 --steps 20000 --save-every 2500 --log-every 500)
./am --gpu 0 "${common[@]}" --dataset "$root/omni-press_button" --state-noise 0.2 --out "$root/press"
./am --gpu 0 "${common[@]}" --dataset "$root/omni-wipe_window" --world-actions --state-noise 0.12 --out "$root/wipe"
for name in press wipe
do
  if [[ "$name" == press ]]; then
    task=PressButton
    dev=361001
    test=371001
  else
    task=WipeWindow
    dev=461001
    test=472001
  fi
  ./am python -m ambench_jax_learn.select --task "$task-Am-OmniHexa-Abs-PID-Direct-v0" \
    --run "$root/$name" --out "$root/$name-select" --size 64 --require-eight \
    --selection-seed "$dev" --final-seed "$test" --workers 2
  ./am python -m ambench_jax_learn.audit --input "$root/$name-select"
done
```

每个长训配置固定前 80 条训练、后 20 条离线验证，8 份 EMA 快照间隔 2,500 步，每个候选在相同 10 个种子上跑完，再用锁定权重跑 30 个独立种子。以下各行按「筛选首个种子 → 终评首个种子」标出连续区间。不同实验用了不同的终评集。

| OmniHexa 原示范 | 配置 | 种子 | 选中步 | 终评 | 平均跟踪 RMSE | 服务器 `outputs/suite/` 下的选模目录 |
| --- | --- | --- | ---: | ---: | ---: | --- |
| 按钮 | 学习注意力 | 63001 → 73001 | 5,000 | 6/30 | 57.34 mm | `wrist-press_button-select` |
| 按钮 | 红色对比度 | 361001 → 371001 | 17,500 | 30/30 | 4.12 mm | `contrast-press_button-20000-select` |
| 擦窗 | 学习注意力 | 64001 → 74001 | 20,000 | 0/30 | 27.83 mm | `wrist-wipe_window-select` |
| 擦窗 | 红色对比度 | 461001 → 471001 | 20,000 | 0/30 | 105.03 mm | `contrast-wipe_window-20000-select` |
| 擦窗 | 红色对比度、绝对动作 | 461001 → 472001 | 20,000 | 0/30 | 27.48 mm | `world-omni-select` |

学习注意力对照移除 `--wrist-contrast` 与 `--world-actions`，使用 `--color-jitter --state-noise 0.04`，分别先短训 100 步并检查 128 步推理，再做长训。红色对比度和相对动作组合使用 `--state-noise 0.2`。绝对动作模型增加时钟特征。历史视觉外观、夹爪开度和工具安装点可能影响迁移，未单独确认各因素的贡献。低跟踪误差只表示机器人接近指令，无法保证指令本身能完成操作。

为便于与研究记录核对，固定配置后还在历史种子区间复跑。下表和 README 的历史种子列对应同一批 MuJoCo 结果。历史种子已有其他实验观测，不能当作首次盲测。UAQuad 按钮采用独立部署调参选出的第 20,000 步，执行 12 个动作并限制目标距离为 0.08 m。其余均执行 8 个动作，不限幅。UAQuad 擦窗清掉 58/120 个污点。

| 回测 | 首个种子 | 成功 | 另测首个种子 | 另测成功 |
| --- | ---: | ---: | ---: | ---: |
| UAQuad 按钮 | 33001 | 23/30 | 380001 | 28/30 |
| UAQuad 擦窗 | 53001 | 8/30 | 470001 | 10/30 |
| OmniHexa 按钮 | 73001 | 30/30 | 371001 | 30/30 |
| OmniHexa 擦窗 | 74001 | 0/30 | 472001 | 0/30 |

```bash
suite=outputs/pretrained/suite-jepa-v1
./am eval --checkpoint "$suite/wrist/PressButton-UAQuad.npz" --execute 12 --max-target-distance 0.08 \
  --size 384 --research-visuals --robot-meshes outputs/scorpion-meshes --episodes 30 --seed 33001
./am eval --task WipeWindow-Am-UAQuad-Abs-PID-Direct-v0 --research-state --size 64 \
  --checkpoint outputs/wrist-jepa/wipe-world-select/selected.npz --episodes 30 --seed 53001
./am eval --task PressButton-Am-OmniHexa-Abs-PID-Direct-v0 --size 64 \
  --checkpoint "$suite/wrist/PressButton-OmniHexa.npz" --episodes 30 --seed 73001
./am eval --task WipeWindow-Am-OmniHexa-Abs-PID-Direct-v0 --size 64 \
  --checkpoint outputs/omni-repeat/wipe-select/selected.npz --episodes 30 --seed 74001
```

### 用新采的腕图重训

这些额外实验与场景模型共享示范种子，策略只接收腕图和本体历史。除 UAQuad 按钮保留 120 Hz 原始数据外，其余五组按同一原生种子重建并逐步核对全部 703,322 个状态和指令，取每六步的第一帧状态、腕图和最后一条命令，去掉尾部不完整的区间。五组共 117,012 帧，每个模型独立训练 20,000 步。开发与终评种子各从 480001 和 490001 开始。

| 任务和本体 | 训练采样 | 选中步 | 成功 | 跟踪 RMSE | 训练 / 推理参数 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 按钮 · UAQuad | 120 Hz | 20,000 | 27/30 | 618.55 mm | 28,519 / 27,423 |
| 按钮 · OmniHexa | 20 Hz | 20,000 | 30/30 | 3.93 mm | 28,519 / 27,423 |
| 按钮 · EE | 20 Hz | 20,000 | 30/30 | 3.69 mm | 28,519 / 27,423 |
| 按钮 · FAHexa BaseJoint | 20 Hz | 7,500 | 29/30 | 17.12 mm | 34,407 / 32,799 |
| 擦窗 · UAQuad | 20 Hz | 2,500 | 12/30 | 218.22 mm | 28,583 / 27,487 |
| 擦窗 · OmniHexa | 20 Hz | 20,000 | 10/30 | 17.93 mm | 28,583 / 27,487 |

计入超时后，UAQuad 按钮的相对位移在失败回合继续累积，平均误差偏高。FAHexa BaseJoint 的相对动作版本在筛选期间第 2,082 步发生数值失稳，停止该次筛选，换绝对动作重新训练，表内为完整通过核验的绝对动作版。新擦窗示范两组共清除 79/120、81/120 个污点。保留相同阈值，清除不足四个仍计失败。

```bash
root=outputs/scene-repeat
./am record --task PressButton-Am-UAQuad-Abs-PID-Direct-v0 --episodes 100 --seed 410001 \
  --size 64 --out "$root/rgb/PressButton-UAQuad"
./am python -m ambench_jax.scene_wrist --workers 4 --out "$root/rgb20" \
  --dataset "$root"/data/{PressButton-OmniHexa,WipeWindow-UAQuad,WipeWindow-OmniHexa,PressButton-EE,PressButton-FAHexa-BaseJoint}

for pair in PressButton-UAQuad PressButton-OmniHexa PressButton-EE PressButton-FAHexa-BaseJoint WipeWindow-UAQuad WipeWindow-OmniHexa
do
  frames=rgb20
  stride=6
  if [[ "$pair" == PressButton-UAQuad ]]; then frames=rgb; stride=1; fi
  mode=(--state-noise 0.2)
  if [[ "$pair" == WipeWindow-* || "$pair" == *-BaseJoint ]]; then
    mode=(--world-actions --state-noise 0.12)
  fi
  run="$root/image-$pair"
  ./am --gpu 0 train --policy jepa --dataset "$root/$frames/$pair" --sample-stride "$stride" \
    --train-episodes 80 --command-history --wrist-contrast "${mode[@]}" --lr 0.001 \
    --steps 20000 --save-every 2500 --log-every 500 --out "$run"
  ./am python -m ambench_jax_learn.select --task "${pair/-/-Am-}-Abs-PID-Direct-v0" \
    --run "$run" --out "$run-select" --size 64 --workers 2 --require-eight \
    --selection-seed 480001 --final-seed 490001
  ./am python -m ambench_jax_learn.audit --input "$run-select"
done
```

服务器本次结果位于 `outputs/suite/`。UAQuad 按钮是 `native-ua-select`，FAHexa BaseJoint 按钮是 `base-world-select`，其余四项为 `rgb-<任务>-<本体>-select`。`results.json` 包含逐回合记录，`selected.npz` 为实际部署快照。

### 从权重核对参数并导出

```bash
./am python -m ambench_jax_learn.image_export --checkpoint outputs/wipe-select/selected.npz
./am python -m ambench_jax_learn.image_export --checkpoint outputs/legacy-select/selected.npz
./am python -m ambench_jax_learn.image_export --checkpoint outputs/wrist-jepa/press-contrast-20000/step-0020000.npz \
  --out outputs/press-direct.npz
```

以上命令分别使用[已有的 ACT、DP 训练](RESULTS.md#用研究归档复核动作坐标与训练)和[腕图 JEPA 训练](source/ambench_learn/ambench_jax_learn/WRIST_JEPA.md)。`image_export` 用实际 Flax 前向路径核对张量形状。JAX 图像 ACT 训练 258,920，推理 194,856。JAX 带视觉规划和指令历史的图像 DP 训练和推理均 1,187,861。学习注意力版本的腕图 JEPA 训练 33,199，推理 32,103。发布的腕图模型剔除动作条件预测器、优化器和恢复状态，保留训练统计，四组导出前后的同输入动作块均逐值相等。图像模型只计网络参数。场景模型额外将整份轨迹基和数值常量计入预算。
