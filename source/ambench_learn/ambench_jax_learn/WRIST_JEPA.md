# 腕部 RGB 与本体状态的 JEPA 策略

在仓库根目录用 Bash 执行。先按[主说明](../../../README.md)构建 Docker 镜像。`./am train --policy jepa` 使用[通用训练入口](train.py)，部署走 `--checkpoint`。每个任务单独训练。控制器只接收腕部 RGB、实测状态、可选的已发指令和计时，不需要目标真值、脚本专家、额外检测器或独立低层权重。

## UAQuad 历史示范

本节用 `research` 分支采集的两批历史示范。原始 LeRobot 归档和权重不在 Git 内。[解码与动作坐标说明](../../../RESULTS.md#用研究归档复核动作坐标与训练)给出两批源路径、并行解码及工具坐标转换命令。按钮还需要[原始本体网格](../../ambench/ambench_jax/assets/README.md#原始本体网格)。

| 任务 | 训练目录 | 120 Hz 原始帧 | 训练窗口 | 验证窗口 | 评测坐标与渲染 |
| --- | --- | ---: | ---: | ---: | --- |
| PressButton | `outputs/train64-tool` | 102,307 | 73,953 | 18,854 | 已转换至工具坐标，384 像素、原始网格和历史配色 |
| WipeWindow | `outputs/wipe64` | 186,870 | 140,955 | 36,415 | 保留连杆坐标，`--research-state --size 64` |

每批 100 条轨迹，序号 0–79 训练，80–99 留出。统计量仅用训练部分估计。每个 NPZ 包含 `state`、`action`、`rgb`。也可用[数据手册](README.md)支持的完整 LeRobot 数据集或原生记录。重新采集的工具坐标数据评测无需 `--research-state`。换数据会改变窗口数量、训练统计和成绩。

## 模型和计数

[窗口](data.py)采样当前与前一个 20 Hz 时刻的观测，第一帧重复。每个窗口预测 16 个动作，每个动作间隔 6 个 120 Hz 控制步。启用 `--command-history` 时，观测包括上一次实际发出的指令和已过秒数。第一条指令使用实测位置、单位四元数和零夹爪命令作初值。前 8 个预测动作在 48 步内插值执行，再用新观测重规划。

[WristJEPA](models.py)从图像和状态预测动作块末端位置，并用示范终点位移作辅助监督。当前、未来和预测位置共用同一线性编码器。共享动作头输入当前编码、意图、两者的逐元素乘积及历史特征。训练用两种意图，分别为真实未来编码减当前编码、停止梯度的预测目标编码减当前编码。前者只在训练时出现。两支动作均方误差等权，加上位置回归、动作条件的未来编码预测和 SIGReg 正则。验证只计算直接预测分支的归一化动作均方误差。该指标不能换算为跟踪误差或成功率。

| 高层模型，8D EE，含指令历史 | 训练参数 | 推理模块参数 |
| --- | ---: | ---: |
| 学习像素注意力，局部相对命令 | 33,199 | 32,103 |
| 红色对比度，局部相对命令 | 28,519 | 27,423 |
| 红色对比度，绝对命令与时钟特征 | 28,583 | 27,487 |

计入全部高层网络权重、偏置及归一化仿射参数，同一网络的多次调用只计一次。可恢复快照保留训练树。推理省去 `params/predictor/` 的 1,096 个参数。统计量、EMA 的重复副本、优化器和固定控制律不计入可学习参数。默认学习注意力结构在 12D BaseJoint 和指令历史下按模型形状计为 39,023 / 37,415。12D 另做了小尺寸合成训练和重载测试，未测该接口的任务成功率。

- `--wrist-contrast` 针对红色标记，使用红通道相对绿蓝的优势和绿蓝差抑制橙色工具，计算空间矩和面积。夹爪观测的归一化尺度下限为 0.02 m，减少不同夹爪开度偏差的放大。换颜色时需重新验证。默认版以学习的像素权重计算空间矩。
- `--world-actions` 需要 `--command-history`，用绝对位置和姿态取代局部相对命令，加入时钟的正余弦特征。此模式的 `--state-noise` 同时扰动历史命令位置，帮助从偏差中恢复。其他模式只扰动归一化后的测量值。

## 训练与评测命令

先检查显存。以下每批先独立短训 100 步，再从头训练 20,000 步。有同名结果时先更换 `root`。中断后在相同长训命令上加 `--resume`，保留原始数据、划分、超参数与总步数。

```bash
nvidia-smi
root=outputs/wrist-jepa
common=(./am --gpu 0 train --policy jepa --train-episodes 80 --command-history
        --width 64 --image-size 64 --horizon 16 --execute 8 --stride 6
        --seed 42 --batch-size 64 --lr 0.001 --save-every 2500 --log-every 500)
press=(--dataset outputs/train64-tool --wrist-contrast --state-noise 0.2)
wipe=(--dataset outputs/wipe64 --wrist-contrast --world-actions --state-noise 0.12)
for n in 100 20000
do
  "${common[@]}" "${press[@]}" --steps "$n" --out "$root/press-contrast-$n"
  "${common[@]}" "${wipe[@]}" --steps "$n" --out "$root/wipe-world-$n"
done
```

每次长训保留 8 个 EMA 快照。`select` 用相同 10 个种子逐个评测，先按成功次数排序，同分优先验证损失低、训练步数高的快照。锁定 `selected.npz` 和 `locked.json` 后再测试不重叠的 30 个种子。用 `audit` 复核摘要、排名、种子、计分和文件哈希。

```bash
button=(--size 384 --research-visuals --robot-meshes outputs/scorpion-meshes)
window=(--task WipeWindow-Am-UAQuad-Abs-PID-Direct-v0 --size 64 --research-state)
select_cmd=(./am python -m ambench_jax_learn.select --require-eight --workers 1)
"${select_cmd[@]}" --run "$root/press-contrast-20000" --out "$root/press-contrast-select" \
  "${button[@]}" --selection-seed 360001 --final-seed 370001
"${select_cmd[@]}" --run "$root/wipe-world-20000" --out "$root/wipe-world-select" \
  "${window[@]}" --selection-seed 460001 --final-seed 470001
./am python -m ambench_jax_learn.audit --input "$root/press-contrast-select"
./am python -m ambench_jax_learn.audit --input "$root/wipe-world-select"
./am play --checkpoint "$root/press-contrast-select/selected.npz" "${button[@]}"
./am play --checkpoint "$root/wipe-world-select/selected.npz" "${window[@]}"
```

本机正式批次使用单进程 CPU。CPU 资源充足时可把 `--workers 1` 换为 `--workers 2` 并行跑不同回合，按原种子顺序汇总。多个 worker 仅支持 CPU Docker，各自占用 JAX 和渲染资源。两进程实测完成 2 条筛选、2 条终评的 100 步截断检查，`audit` 标记 `smoke_only=true`。正式评测不传 `--steps`。

## 选模与独立终评

| 任务和模型 | 筛选种子起点 | 锁定步数 | 筛选成功 | 终评种子起点 | 终评成功 | 跟踪 RMSE (mm) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 按钮，学习注意力 | 23001 | 5,000 | 7/10 | 33001 | 10/30 | 2,292.03 |
| 擦窗，学习注意力 | 43001 | 20,000 | 0/10 | 53001 | 0/30 | 76.11 |
| 按钮，红色对比度 | 360001 | 5,000 | 10/10 | 370001 | 25/30 | 475.12 |
| 擦窗，红色对比度与绝对命令 | 460001 | 17,500 | 4/10 | 470001 | 10/30 | 203.64 |

每行按顺序取连续种子。所有超时均计入跟踪误差，先按回合算 RMSE，再等权平均。按钮相对动作在未按中时可能继续累加，个别超时回合误差达到米级。擦窗绝对命令版在 30 回合中清除 64/120 个污点，其中 10 回合全部清除。开发期间先比较了新筛选区间的前六个种子，再选定方案。不同方案终评使用不同场景，成功次数不能直接视为配对提升。

学习注意力对照沿用上面的 `common` 和两个数据集，移除 `--wrist-contrast`、`--world-actions`，改用 `--color-jitter --state-noise 0.04`。短训目录为 `press-short`、`wipe-short`，长训为 `press`、`wipe`，选模为 `press-select`、`wipe-select`。表内正式评测均未额外限制位置目标距离。

## 位置限幅和执行长度

以下为单独的部署设置实验。按钮用红色对比度的相对动作模型，擦窗用红色对比度的绝对动作模型。每个控制步可通过 `--max-target-distance` 限制目标到实测位置的距离，单位为米。`--execute` 改变下次查询前执行的动作数。开发集按钮为 360101–360108，擦窗为 460101–460108。下表对应 `dev2-press-{a,b,c,d}` 和 `dev2-wipe-{a,b,c,d}`，先按成功数、同分再按平均跟踪误差选部署设置。

| 组别 | 按钮步数 | 擦窗步数 | 限幅 (m) | 执行动作数 | 按钮成功与 RMSE | 擦窗成功与 RMSE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| a | 15,000 | 20,000 | 关闭 | 8 | 7/8，362.91 mm | 3/8，183.35 mm |
| b | 15,000 | 20,000 | 0.135 | 8 | 6/8，65.07 mm | 2/8，116.36 mm |
| c | 20,000 | 17,500 | 0.135 | 8 | 7/8，58.96 mm | 4/8，117.76 mm |
| d | 20,000 | 17,500 | 0.080 | 12 | 7/8，36.75 mm | 2/8，74.34 mm |

选定按钮 d 和擦窗 c 后分别评测 30 个新种子。此处使用 `eval`，检查每个 `results.json` 的 `config`、`summary.sha256` 和逐回合记录。它们与上节由 `select` 锁定的八候选实验分开统计。

```bash
press_ckpt="$root/press-contrast-20000/step-0020000.npz"
wipe_ckpt="$root/wipe-world-20000/step-0017500.npz"
press_opts=(--checkpoint "$press_ckpt" "${button[@]}" --execute 12 --max-target-distance 0.08)
wipe_opts=(--checkpoint "$wipe_ckpt" "${window[@]}" --max-target-distance 0.135)
./am eval "${press_opts[@]}" --seed 380001 --episodes 30 --out "$root/final2-press"
./am eval "${wipe_opts[@]}" --seed 480001 --episodes 30 --out "$root/final2-wipe"
./am play "${press_opts[@]}" --seed 380001
./am play "${wipe_opts[@]}" --seed 480001
```

| 任务 | 种子 | 成功 | 超时 | 平均跟踪 RMSE | 平均控制步数 |
| --- | --- | ---: | ---: | ---: | ---: |
| 按钮 | 380001–380030 | 28/30 | 2 | 35.58 mm | 1,112.17 |
| 擦窗 | 480001–480030 | 7/30 | 23 | 120.11 mm | 2,294.27 |

擦窗共清除 60/120 个污点，每回合清除 0、1、2、3、4 个的次数依次为 7、6、4、6、7。只有全部清除才计任务成功。两份权重的 SHA-256 分别为 `ae6ab293a6b0c8a9b436596a2b4d7dc80d36734d4d23be4a17389293ad17cc2b` 和 `daf4ef8eab0115a6bbca3b9eed1ef0a3fa1fbd025857516b5606817a2aa66275`。使用其他设备或重新训练时，应按自己的文件重新验算。
