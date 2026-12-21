# KinChord-VLA 数据与实验指南

[返回首页](../README.md) · [模型架构](architecture.md)

按目标选择入口。快速开始只需 CPU 环境。完整训练使用 Linux、CUDA 版 JAX、π0.5 权重和独立准备的数据。`route_a` 是本项目沿用的 Python 包名，所有命令从仓库根目录运行。

## 1. CPU 诊断

按首页安装依赖并运行 `route_a.assets` 后，可分别执行以下命令。

```powershell
.venv/Scripts/python -m route_a.checkpoint --variant D
.venv/Scripts/python -m route_a.probe
.venv/Scripts/python -m route_a.baseline
```

第一条推演参数形状。若要加载实际权重，可在内存充足的机器上附加 `--params <pi05_base/params>`。[微扰实验](../route_a/probe.py) 从同一仿真快照施加正负关节扰动。[离线基线](../route_a/baseline.py) 用仿真轨迹比较运动预测特征。若另有按种子、组别和场景保存的历史回放，可用 `python -m route_a.replay --root <handoff目录> --out outputs/replay.json` 复核。

## 2. Alicia-D 公开示教

[原始数据](https://huggingface.co/datasets/scaling-robotics/alicia-dataset-test) 提供双相机视频和七维状态、动作。下载器固定仓库版本，按文件大小和内容哈希验收。数据与缓存合计约 43 GB，另需为原厂模型库和临时文件留出空间。请先核实数据使用条款。

在首页的 Windows 虚拟环境中执行以下命令。原厂模型库只需克隆一次。

```powershell
uv pip install --python .venv/Scripts/python.exe -r requirements-phase9.txt
git clone https://github.com/Synria-Robotics/Synria-Robot-Descriptions.git .cache/synria
git -C .cache/synria checkout --detach bb385a77a1f4a8bafca864a615d09018c43057a9
.venv/Scripts/python -m route_a.fetch_alicia_d
.venv/Scripts/python -m route_a.alicia_video
.venv/Scripts/python -m route_a.alicia_d
.venv/Scripts/python -m route_a.audit_alicia_files
.venv/Scripts/python -m route_a.audit_alicia_d
.venv/Scripts/python -m route_a.smoke_alicia_d
```

- 转换器按 [Alicia-D 驱动](https://github.com/Synria-Robotics/lerobot/blob/0b6fe608063308e2e038b4d9e6a05975250dd2a3/src/lerobot/robots/alicia_d_follower/alicia_d_follower.py) 约定将前六维从度转为弧度，夹爪沿用 0–1000。按轨迹划分训练和验证，训练集单独拟合归一化参数。
- 20 Hz 的第 k 次决策选择 30 Hz 原序列中第 `floor(3k/2)` 帧。速度使用相邻选中帧的真实时间差。命令与反馈沿用原始时序，轨迹尾部按有效步计分。
- 原任务文本保存在本地清单，模型采用中性动作提示。运动学使用 Alicia-D v5.6 的名义几何，部分第三轴反馈低于模型标称范围。适配器保留实测值，`--zero-edges` 可检验几何特征对迁移的影响。
- 已转换的数据位于 `datasets/alicia_d/rgb20` 和 `datasets/alicia_d/transfer_v1`。两者一起复制后，在目标环境运行 `python -m route_a.audit_alicia_files --converted-only` 复核。

## 3. Alicia-M 训练数据

首页示教用于验证接口。完整训练队列读取 `datasets/alicia_v1/` 中的 `manifest.json`、`norm_stats.json` 和逐轨迹数组。当前协议使用静态、移动各 100 条仿真轨迹，每条提供 108 个训练锚点，按来源组隔离训练和验证。

[归档构建器](../route_a/build_dataset.py) 面向已有的 TsFile 采集归档，依赖独立的 `multimodal_ingest` 读取库以及 Python 3.11、MuJoCo 2.3.7 环境。使用者需另行提供读取库，并在 `datasets/phase3_sources/{static,moving}/` 下准备 `generation.json` 和 `clean/` 物理副本。为避免读取库写入原归档的索引或租约，请使用工作副本。已导出数组的验收和训练直接运行在模型环境中。

```bash
export PYTHONPATH="$PWD/vendor/openpi/src:$PWD"
# 仅从已有归档重新构建时使用独立导出环境
PYTHONPATH="/path/to/reader/src:$PYTHONPATH" /path/to/export-env/bin/python -m route_a.build_dataset --out datasets/alicia_v1
```

构建时应将读取库加入 Python 模块搜索路径。切回带 JAX 和 MuJoCo 的模型环境后运行 `bash scripts/phase3.sh audit`，将输出的验收文件路径赋给 `VLA_PHASE3_AUDIT`。队列启动前会再次核查文件摘要、训练目标计数和分组隔离。

## 4. Linux 单卡训练

按显卡与驱动安装对应版本的 JAX。准备 [OpenPI](../vendor/openpi/README.md) 的 π0.5 基座参数，来源为 `gs://openpi-assets/checkpoints/pi05_base`。模型环境需能读取 Orbax 格式，并能找到首页自检中缓存的分词器与机械臂资产。

| 环境变量 | 设定 |
| --- | --- |
| `VLA_PYTHON` | 模型环境的 Python 路径，默认 `python3` |
| `VLA_BASE_PARAMS` | 包含 `_METADATA` 的参数目录，默认 `weights/pi05_base/params` |
| `VLA_EXPERIMENT_LOCK` | 现有的共享实验锁文件，与同机实验使用同一路径 |
| `VLA_PHASE3_AUDIT` | 本机数据验收生成的 `phase3.json` |
| `VLA_UPSTREAM_PI0` | 仅完整权重对齐检查使用，指向固定上游版本的原始 `pi0.py` |

在独立工作目录准备环境后，按依赖顺序执行。GPU 包装脚本会检查实验锁、GPU 进程和可用显存，并响应各运行目录下的 `STOP` 文件。

```bash
bash scripts/phase45.sh
bash scripts/pilot_gpu.sh outputs/reserve6 route_a.check_prefix
bash scripts/phase678.sh
```

第一个队列训练 A/B/C/D 并运行闭环评估。第二步验证屏蔽前缀时的等价性。最后一个队列读取 D 检查点，执行前缀对齐、LoRA 微调及历史干预。队列输出位于 `outputs/`，恢复运行需保持原有代码、数据与参数摘要一致。

### 可选的跨本体迁移

完成 D 组训练和 Alicia-D 验收后，下面的方案用等量更新步数比较跨本体前缀迁移与纯仿真对齐。第二步只迁移 V4 关节前缀模块，使用 Alicia-M 的数据统计和新优化器。

```bash
bash scripts/pilot_gpu.sh outputs/public_d route_a.train_prefix V4 --steps 600 --alicia-d
bash scripts/pilot_gpu.sh outputs/transfer_m route_a.train_prefix V4 --steps 600 --init-alicia-v4 outputs/public_d/V4
bash scripts/pilot_gpu.sh outputs/control_m route_a.train_prefix V4 --steps 1200
```

对照时固定评估场景和随机种子，分别报告成功率、共同成功轨迹平顺性和速度预测误差。
