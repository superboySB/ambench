# 选择性恢复 120 Hz LeRobot v3 演示

录制中断后，若部分 Parquet 分片已完整关闭、原始成功记录仍在，可用 `recovery` 将指定轨迹写入新会话。运行前停止原录制进程。原始目录无需修补，缺失或损坏的 `meta/episodes`、`meta/stats.json` 和未选数据分片可以保留。源文件必须可以逐字节读取，以便在恢复前后校验 SHA-256。

## 在本机 CPU 容器中恢复

以下命令从仓库根目录执行，使用默认的 CPU 版 `./am`。示例假定已有 `outputs/basejoint-v3` 会话。若需要从头准备双相机样本，可在全新路径运行以下两条命令。

```bash
./am record --task PressButton-Am-FAHexa-BaseJoint-Abs-PID-Direct-v0 \
  --seed 42 --episodes 1 --size 32 --base-rgb --out outputs/basejoint-stereo
./am python -m ambench_jax_learn.canonical export \
  --input outputs/basejoint-stereo --out outputs/basejoint-v3 --successful-only
```

先查看 `episode_outcomes.json` 中已导出的成功记录，再选择相应分片。示例按 `canonical` 默认的一条轨迹一个分片布局，选择编号 0。

```bash
./am sh -ec 'cat outputs/basejoint-v3/episode_outcomes.json; ls outputs/basejoint-v3/lerobot/data/chunk-000'
./am sh -ec 'set -C; cat > outputs/selection.json' <<'JSON'
{
  "source_root": "basejoint-v3/lerobot",
  "episodes": [
    {"episode_index": 0, "data_file": "data/chunk-000/file-000.parquet"}
  ]
}
JSON
./am python -m ambench_jax_learn.recovery \
  --selection-json outputs/selection.json \
  --output-root outputs/basejoint-recovered/lerobot \
  --repo-id ambench/basejoint-recovered
./am python -m ambench_jax_learn.canonical validate --input outputs/basejoint-recovered
./am python -m ambench_jax_learn.canonical replay --input outputs/basejoint-recovered --episode 0
```

- `source_root` 可指向会话目录或其中的 `lerobot` 目录。相对路径以选择文件所在目录为准。外部数据可用 `./am --dataset-mount /原始会话目录 python ...` 只读挂载，在选择文件中填 `"/dataset/lerobot"`。
- `episode_index` 使用原 Parquet 中的编号，对应成功记录的 `exported_episode_index`。多条记录按原编号严格递增。允许跳过失败或损坏的轨迹。选择同一分片内的多条完整轨迹时，可重复填写该文件路径。
- `data_file` 必须相对于 `lerobot`，位于 `data/` 下。每项可加 `data_sha256` 指定此前保存的分片摘要。源会话含 `checksums.json` 时自动核对选中分片、成功记录、任务表和必要配置文件。没有原始摘要时只能确认数据在本次恢复期间未变。
- `--output-root outputs/basejoint-recovered/lerobot` 等价于 `--out outputs/basejoint-recovered`。整个新会话目录必须尚不存在，且位于源会话外。`--repo-id` 可省略，仅写入恢复后的元数据，命令不会上传文件。

## 校验和输出

工具读取 `meta/info.json`、`meta/tasks.parquet` 和会话根目录的 `episode_outcomes.json`。支持单任务、120 Hz、绝对 EE 或 BaseJoint 指令、可选低层残差、无图像或内嵌腕部 RGB 及同步机体 RGB。未支持外部图像路径、视频、跨分片的单条轨迹、插补缺帧或从动作猜测成败。

每条选中的轨迹必须有独立的成功记录，帧数与 `step_count` 一致。工具检查帧号、全局索引、任务编号、时间戳、图像尺寸、四元数和数值范围，并用当前项目的 PyArrow 写入器重建分片、连续索引、统计量和任务表。输出保留原录制配置、可用的逐条种子和原始录制文件摘要。若只有会话种子，它仅用于溯源，重放需要明确的逐条种子。

`recovery_report.json` 列出新旧轨迹编号、源分片和输入输出 SHA-256。`checksums.json` 还覆盖报告及重建后的 `episode_outcomes.json`。工具在目标目录的同级临时目录中写入，完成验证并复核源文件后，通过同一文件系统内的重命名发布。任一选中轨迹有错误时整次恢复失败，不留下半成品会话。恢复过程没有运行物理仿真，`replay` 另行检查实际闭环结果。

本次在 `outputs/basejoint-v3` 验证了 12 维 BaseJoint 双相机样本。种子 42 的恢复会话与原记录均在第 1,123 步成功，重放时动作前状态最大绝对误差约为 1.19 × 10⁻⁷。该数值混合各状态分量的单位。

```bash
./am test source/ambench_learn/tests/jax/test_recovery.py -q
```
