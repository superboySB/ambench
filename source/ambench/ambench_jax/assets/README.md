# 飞行器与末端坐标

本目录的三份 Scorpion URDF 来自本仓库 `research` 分支的 `ca6fdc2`，保留原始字节。运行时由 [morphology.py](../morphology.py) 读取关节树、轴、质量、惯量和连杆变换，生成 MuJoCo 场景。默认使用参数化几何体渲染与碰撞，不依赖 URDF 中的外部网格路径。需要原始外观时可单独启用下文的本体网格。

## 原始本体网格

从本地 Git 历史提取原机器人文件，在 CPU 容器内做一次离线转换。需要完整的 `ca6fdc2` 版本、已构建的 CPU 镜像和约 400 MB 空闲空间。OpenUSD 仅安装到独立的转换目录。转换器要求新的输出目录，已生成网格可直接跳到下一组命令。

```bash
export TMPDIR="$PWD/outputs/tmp"
git archive ca6fdc2d32c1a033c5d246483df0fd3dbb4e56f0:source/ambench/ambench/assets/robots '*.usd' |
  ./am bash -c 'mkdir -p outputs/scorpion-source && tar -x -C outputs/scorpion-source'
./am python -m pip install --no-deps --target outputs/scorpion-usd usd-core==25.11
./am bash -c 'PYTHONPATH=/work/outputs/scorpion-usd:$PYTHONPATH python -m ambench_jax.mesh_export --source outputs/scorpion-source --out outputs/scorpion-meshes'
```

生成的 `outputs/scorpion-meshes/` 约 35 MiB，包括各机型清单和按内容哈希命名的 MuJoCo MSH 文件。只需保留或同步该目录。运行环境无需安装 OpenUSD。以下用法也支持 `--visual-randomization`。录制会保存网格目录路径，跨机器回放时请保持相同的相对路径。

```bash
./am eval --robot-meshes outputs/scorpion-meshes --seed 42
./am play --robot-meshes outputs/scorpion-meshes --task PressButton-Am-OmniHexa-Abs-PID-Direct-v0
./am record --robot-meshes outputs/scorpion-meshes --task PressButton-Am-EE-Abs-PID-Direct-Fast-v0 \
  --size 64 --seed 42 --out outputs/scorpion-record
./am python -m ambench_jax_learn.canonical replay --input outputs/scorpion-record --episode 0
./am test -q source/ambench/tests/jax/test_meshes.py
```

| 机型 | 原始文件 | 可见网格数 | 三角面数 |
| --- | --- | ---: | ---: |
| EE | `end_effector.usd` | 3 | 2,634 |
| UAQuad | `quad_scorpion.usd` | 13 | 306,808 |
| UAHexa | `hexa_scorpion_uac.usd` | 21 | 692,108 |
| FAHexa | `hexa_scorpion.usd` | 21 | 692,108 |
| OmniHexa | `omni_scorpion.usd` | 17 | 401,054 |

[转换器](../mesh_export.py) 读取各 `visuals` 节点的三角面和层级变换，保留 UAQuad 指尖沿局部 X 轴 1.8 倍、OmniHexa 腕部和夹爪沿局部 Z 轴 1.65 倍的缩放。按各连杆零位换算到 MuJoCo 局部坐标。转换会核对三角面数，在 MuJoCo 中重新编译，并将每个网格零位的世界坐标包围盒与原文件逐项比较，容差 1 μm。两种固定六旋翼原左指向负 Y 运动，映射时按实际滑动方向配对。

[加载器](../meshes.py) 将原始外观网格设为无质量、无碰撞，与飞行器简化碰撞体共用运动链。OmniHexa 的显示夹爪依据实测开口绕原舵机轴转动，接触仍由等效滑动指处理。桨叶保持原文件中的静止相位，材质采用近似颜色，法线由 MuJoCo 重建。末端视觉尺寸可能超出碰撞体，尤其是 UAQuad 的加长指尖。种子 42 下，五种 PID 本体各自以相同的脚本动作运行 PressButton，启用网格与默认模型的每步广义位置完全一致，均按压成功。图像观测会改变，视觉策略需要单独复测。

## 本体校准

下表的质量来自原始 USD 刚体质量求和，单位为 kg。各机型在基座位置 `(0, 0, 1)`、单位四元数、初始关节角下的夹持中心坐标单位为 m。质量不含任务外挂。

| 本体 | 质量 | 夹持中心 XYZ | 旋翼 | 关节 |
| --- | ---: | --- | --- | --- |
| EE | 6.020000 | (0.180000, 0, 1.000000) | 无 | 平行夹爪 |
| UAQuad | 4.406926 | (0.351602, -0.000098, 0.742499) | 4 个固定竖直轴 | 偏航、3 个俯仰 |
| UAHexa | 6.635000 | (0.407000, 0, 1.123750) | 6 个固定竖直轴 | 3 个俯仰、滚转 |
| FAHexa | 6.635000 | (0.407000, 0, 1.123750) | 6 个固定倾角轴 | 3 个俯仰、滚转 |
| OmniHexa | 3.345000 | (0.080378, 0, 1.206622) | 6 个独立倾转铰链 | 3 个俯仰 |

UAQuad 电机力臂为 0.30 m，螺旋桨半径 0.190 m。两种固定六旋翼共用机械臂 URDF，电机位置和倾角取自各自的研究配置。OmniHexa 沿用 URDF 的旋翼铰链轴和桨毂位置，3 个臂关节初始角为 `(-π/4, 3π/4, 0)`。六旋翼气动半径为 0.152 m，所有飞行器的反扭矩与推力比为 0.02 m。

独立 EE 的主体质量为 6 kg，主惯量为 `(0.5, 0.5, 0.7)` kg·m²。UAHexa 和 FAHexa 的原始机身主惯量为 `(0.198, 0.198, 0.460)` kg·m²，其中偏航惯量超过另外两项之和。MuJoCo 要求刚体惯量满足三角不等式，加载器保留两项横向惯量，将偏航惯量修正至 0.396 kg·m²。

摄像机沿用原研究配置的相对位姿，焦距 19.6，水平孔径 20.955，方形成像。ROS 光学坐标转为 MuJoCo 相机坐标时绕局部 X 轴旋转 π。

## 动作与数据

- `ee_pos` 和 `ee_quat` 表示夹持中心和任务坐标系。局部 +X 朝向指尖，两指沿 ±Y 开合。绝对末端动作格式为 `[xyz, wxyz, gripper]`。夹爪命令 −1 闭合，+1 张开。基座关节模式格式为 `[base_xyz, base_wxyz, arm_angles..., gripper]`。
- `research` 的记录状态采用原始连杆位姿。读取历史策略状态请使用 `[link_pos, link_quat, link_gripper_width]`。历史动作的位置是连杆原点，四元数已经在任务坐标系中。`Robot.link_action_to_tool` 仅将旋转后的偏移加到位置上。该接口接受单条或批量 8 维动作。
- UAQuad 的连杆局部夹持中心偏移为 `(0.011, -0.032, -0.075)`，任务到连杆的四元数为 `(0.5, -0.5, -0.5, 0.5)`。OmniHexa 的偏移为 `(0, 0, 0.0445)`，绕 Y 轴转 π/2。其余机型偏移为 `(0.18, 0, 0)`，两个坐标系的轴一致。
- UAQuad 开口范围为 0–100 mm，EE 与两种固定六旋翼为 2–90 mm。OmniHexa 的原始夹爪由一个旋转舵机驱动，这里用两个对称滑动指等效表示，总质量维持 50 g。其 `gripper_width` 表示两指开口，`link_gripper_width` 按开口线性映射回原舵机的 −0.5 至 0 rad。此映射未校准非线性连杆传动。

## 评测动力学

[robot.py](../robot.py) 在独立的运动学数据上求解臂姿态和基座目标，利用当前质量矩阵、重力和科氏项计算广义力。实际机体和关节由 `mj_step` 积分，任务接触由 MuJoCo 求解。低层残差前三维为世界系线加速度，后三维可选，表示机体系角加速度。这样可以同时验证机体自由落体、悬停、关节反作用和实际工具接触。

[rotors.py](../rotors.py) 根据桨毂位置、推力方向和旋向构造分配矩阵。默认沿用研究分支的理想分配，固定桨可产生有符号推力，倾转桨按命令方向即时施力，可能超出实物能力。开启 `saturation` 后，每个桨的推力限制在 0–23 N，OmniHexa 依实际铰链角施力。此时还可在 `Robot` 上配置转速一阶响应和归一化加速度上限。地效、近壁效应基于每个桨的射线检测，机体阻力系数为 0.1。

关节含等效电机转动惯量，机械臂指令限速 5 rad/s。UAHexa 臂关节力矩上限 20 N·m，其他机型 1000 N·m。FAHexa 和 OmniHexa 的等效滑动指力上限为 1000 N，其余机型 20 N。OmniHexa 的旋翼铰链力矩上限为 100 N·m。倾转和欠驱动臂关节另有限加速度保护。机体各简化几何体之间禁用自碰撞。模型保留了质量、主要尺寸和运动链，但碰撞体、动力学求解器和关节传动的差异可能影响视觉、接触轨迹和策略精度。

## 逆运动学与控制器

默认 `--ik analytic` 用平滑展开的肘部姿态和正运动学反解基座位姿。欠驱动平台直接调节偏航，横向加速度通过机身倾角产生。PID 增益针对 MuJoCo 积分器重新设置。L1 使用一步速度预测和 0.3 Hz 低通补偿。

`--ik bounded` 使用 [kinematics.py](../kinematics.py) 的浮基约束逆运动学。求解器从上次解出发，利用 `mj_jacBody` 的空间雅可比矩阵做投影阻尼最小二乘。最多迭代 10 次，限制基座高度、朝向、障碍物前的 X 坐标和 URDF 与物理模型的关节范围交集。FAHexa 固定全部基座转角，UAQuad 和 UAHexa 固定滚转、俯仰，OmniHexa 保留三个转动自由度。对墙、窗和门的基座间距分别取 UAQuad 0.15 m、FAHexa 0.85 m、UAHexa 0.80 m、OmniHexa 0.30 m，柜门另留 0.15 m。距离约束只作用于目标基座，实际运动仍受惯性和接触影响。独立 EE 无机械臂，直接跟踪目标。

有些脚本的距离或角度在这些约束下不可达，此时可检查 `env.robot.solver.error` 的世界系位置和旋转残差。以种子 42、脚本策略、默认推力模型运行 `./am matrix --ik bounded --seed 42` 时，106 个配置有 89 个成功，17 个超时。超时出现在 CabinetPickPlace、OpenDoor、PegInHole、PullLever、PushSlider 和 RotateValve。比较实验时应同时报告逆运动学模式和推力限制。

FAHexa 的 MPC 配置使用 [mpc.py](../mpc.py) 的全身模型预测控制。每 25 ms 从测量位姿和速度重新规划 0.8 秒的 32 个时段。基座和四个臂关节的目标修正量在连续 3、5、8、16 个时段内分别保持不变。预测器使用逆动力学补偿后的二阶闭环响应，在每一步通过 MuJoCo 计算非线性末端位姿和空间雅可比矩阵。位置和朝向代价权重为 6000 和 200，同时惩罚偏离参考姿态和相邻控制量变化。每次规划执行一次带边界投影的 Gauss–Newton 更新，经过非线性代价复核与回溯后只应用第一组修正量。可用 `env.robot.mpc.plan` 和 `env.robot.mpc.cost` 查看控制序列和更新前后的代价。

该求解器的优化变量为基座和机械臂参考值，与原 acados 的力、力矩及关节参考值方案不同。预测模型省略接触、气动扰动和电机饱和，实际积分按评测选项处理这些作用。机身朝向在局部切空间预测。为兼容高处检测和远距离作业，未使用原 MPC 对所有场景统一设置的固定空间上界。

## PressButton 历史相机配色

在历史视觉策略评测或本地查看时，可用 `--research-visuals` 或 `Environment(..., research_visuals=True)`。该选项只适用于单个 PressButton 环境，与 `--visual-randomization` 互斥。[research_visuals.py](../research_visuals.py) 以固定光照、低饱和度红色按钮和白色指尖近似历史图像。混凝土砌块纹理由回合种子在本地生成。相机内外参、碰撞体、按钮位置和成功条件均保持不变。`--servo` 和 `--motion` 的阈值跟踪器在此选项下将红色优势比从 3 调为 1.45。单独训练的像素分类器不随配色调整，应使用匹配训练数据的外观。

下表对照 `ca6fdc2` 中 `usage_assets/animations/uaquad_pressbutton_seed{51,52}_ee_camera.mp4` 和 MuJoCo 的 UAQuad 腕相机首帧。历史视频去掉 36 像素标题栏后，将 320 像素的行号按比例折算到 384 像素。RGB 取各区域中位数。MuJoCo 使用种子 42，物体布局独立采样。

| 画面 | 墙面 RGB | 按钮 RGB | 白色指尖首行 |
| --- | --- | --- | ---: |
| 历史视频 51 | 147, 142, 145 | 218, 107, 109 | 约 268 |
| 历史视频 52 | 150, 148, 149 | 218, 109, 113 | 约 268 |
| 历史配色与简化模型 | 150, 146, 149 | 219, 107, 112 | 317 |
| 历史配色与原始本体网格 | 150, 146, 149 | 219, 107, 112 | 263 |

若策略依赖指尖轮廓，建议同时启用 `--robot-meshes`。历史视频和新渲染仍有轮廓、阴影、纹理和压缩差异，需要单独评测策略精度。种子 42 的五种 PID 本体使用相同脚本动作，启用历史配色和原始网格后每步广义位置与默认配置一致，均按压成功。

```bash
./am eval --task PressButton-Am-UAQuad-Abs-PID-Direct-v0 --research-visuals --seed 42
./am play --task PressButton-Am-UAQuad-Abs-PID-Direct-v0 --research-visuals --robot-meshes outputs/scorpion-meshes
./am test -q source/ambench/tests/jax/test_research_visuals.py
```

## 视觉域随机化

默认使用固定材质、光照和相机标定。在采集、评测或 GUI 中添加 `--visual-randomization`，或以 `Environment(..., visual_randomization=True)` 创建环境。每次重置时，[visuals.py](../visuals.py) 从回合种子派生独立随机流，整回合保持同一套视觉参数。相同环境、种子和渲染后端可以复现图像。开启该选项不会改变物体位置、质量、摩擦、碰撞或动作噪声的采样。使用图像的策略可能因此输出不同动作。

地板与墙、门、柜体的大块表面共用一张程序生成的颗粒、瓷砖或木纹贴图，各自随机着色。材质还会改变纹理重复尺度、镜面反射和光泽。灯光变化包括主光方向、亮度和轻微暖冷色偏移。按钮、标记、夹爪和可操作物保留原始颜色。采用本地纹理近似研究分支的室内材质随机化，不依赖外部材质库。

相机内参固定。末端、机身和场景相机在各自父坐标系内的每轴位置扰动范围依次为 ±3 mm、±5 mm 和 ±40 mm，绕局部随机轴的转角最多为 1°。光照和外参范围为本次迁移选择的测试条件，未使用实测标定误差分布。

```bash
./am eval --task PressButton-Am-UAQuad-Abs-PID-Direct-v0 --visual-randomization --seed 42
./am test source/ambench/tests/jax/test_visuals.py -q
```

## 物理回归测试

在仓库根目录运行以下命令，检查质量、初始姿态、镜头方向、历史动作转换、断电下落、悬停、主动倾转、转速响应、气动作用、雅可比矩阵有限差分、约束逆解、MPC 重规划，以及五种机型的按钮接触。第二条命令同时开启约束逆解、推力限制和全身预测控制。

```bash
./am test source/ambench/tests/jax/test_robot.py -q
./am eval --task PressButton-Am-FAHexa-Abs-MPC-Direct-v0 --seed 42 --ik bounded --saturation
```
