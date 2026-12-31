# KinChord-VLA · 弦动

**Joint coordination and execution response prediction for robot manipulation**

KinChord-VLA 在 [OpenPI π0.5](vendor/openpi/README.md) 上研究关节协同与执行响应的关系。机械臂在连续抓放时，怎样利用最近的关节运动，预测下一段动作会产生怎样的执行响应？

当前联合模型读取双视角图像、任务指令、当前状态和 **32 帧关节历史**。物理编码器生成六个关节 token 和一个全局 token，同时送入视觉语言模型和动作专家。策略生成 **20 步动作**，响应解码器预测同期六轴角速度与执行器力矩。闭环验证关注六类任务的成功率、实际执行误差和动作块切换处的平顺性。

![Alicia-M 在 MuJoCo 中接近、抓起并放下红色方块。上排是全局视角，下排是腕部视角。](docs/preview.png)

*图中为 MuJoCo 场景 41006 的逆运动学专家示教。上排为全局相机，下排为腕部相机。*

[设计与验证](docs/design.md) · [实验进度](docs/progress.md) · [真机采数交接](REAL_CAPTURE_HANDOFF.md) · [快速开始](#快速开始) · [早期架构](docs/architecture.md) · [数据与实验](docs/experiments.md) · [上游代码与许可](vendor/openpi/README.md)

## 当前进展 · 2026-12-31

**已知未来指令时，新物理模型更能预测常规响应。改变一根关节的指令后，其他关节如何响应仍是难点。** 在 320 个配对验证窗口上，retain97 相对 physics01 的速度与力矩 MAE 分别下降约 40% 和 81%。在 240 对反事实回放中，受扰轴速度差分误差下降 9.3%，其余五轴却上升 2.85%，五个验证布局方向一致。

本次冻结的是独立物理预训练权重。此前 F 组联合训练第 5,760 步的动作 MAE 只下降了 0.69%。两项实验都未证明闭环成功率提升。F 组按第三轮后暂停的安排收尾。原版 π0.5 与完整 KinChord-VLA 的同数据、同预算闭环主对照待四卡环境可用后开展。

在新增的 [J2 与 J3 双向干预实验](docs/results/coupling_eval/README.md)中，自动生成了 960 对训练样本和 120 对开发验证样本。两个方向的跨轴速度差分预测均落后于训练集平均曲线，力矩差分预测则更准。差分损失已通过梯度检查，未用它训练模型。

[完整结果与四张图](docs/results/encoder_eval/README.md) · [复算脚本](scripts/encoder_eval/README.md) · [实验进度](docs/progress.md) · [增强与物理预训练](scripts/response97/README.md) · [F 组单卡训练](scripts/joint98/README.md)

## 快速开始

以下命令使用 Windows PowerShell、Python 3.12 和 uv。CPU 自检使用缩小版随机初始化模型，可从空目录开始。首次运行需要联网获取原厂机械臂资产和 PaliGemma 分词器，程序会核对 SHA-256。

```powershell
git clone https://github.com/dongh1-cell/KinChord-VLA.git
Set-Location KinChord-VLA
uv venv --python 3.12 .venv
uv pip install --python .venv/Scripts/python.exe -r requirements.txt
$env:PYTHONPATH = (Resolve-Path vendor/openpi/src).Path
$env:JAX_PLATFORMS = "cpu"

.venv/Scripts/python -m route_a.assets
.venv/Scripts/python -m pytest -q
```

### 从一次抓放到模型采样

```powershell
.venv/Scripts/python -m route_a.environment --episodes 1 --seed-start 41006 --preview-out outputs/preview.png
.venv/Scripts/python -m route_a.data --seed 41006 --rgb
.venv/Scripts/python -m route_a.smoke outputs/expert_41006.npz
```

第一步生成双视角预览。第二步记录相机、关节反馈和动作。第三步检查两次梯度更新，最后输出 `sample (1, 20, 32)`。其中前七维是六轴关节和夹爪动作，其余维度用于匹配 π0.5 的接口。自检使用[合成归一化范围](tests/synthetic_stats.json)，实际训练按各域的训练集计算分位数。

## 实验设计

当前的 [tune94 实验配置](route_a/queue94.py) 使用六个全参数训练组，依次比较原版 π0.5、关节历史、轨迹损失、动力学监督、平滑示教和恢复窗口。单卡实验 joint98 固定最后一组 F 的训练设置，只改变物理分支初值。各组的训练预算和闭环判据见[设计文档第 6 节](docs/design.md)。

### 早期 LoRA 实验

| 对照组 | 关节历史输入 | 速度监督 | 研究问题 |
| --- | --- | --- | --- |
| A | 关闭 | 关闭 | 动作专家 LoRA 基线表现如何？ |
| B | 开启 | 关闭 | 近期关节协同关系对动作生成有什么影响？ |
| C | 关闭 | 开启 | 预测执行响应能否改善平顺性？ |
| D | 开启 | 开启 | 两种信号组合后如何影响成功率和运动质量？ |

在 D 的基础上，前缀实验先对齐关节编码器和投影层，再微调 VLM 的注意力 LoRA。关闭前缀、替换历史和关闭动作专家直接输入这三种干预，可以分别检查模型对不同信息路径的依赖。详见[模型架构](docs/architecture.md)。

## 代码导航

| 入口 | 用途 |
| --- | --- |
| [environment.py](route_a/environment.py) · [moving.py](route_a/moving.py) | Alicia-M 静态与移动目标抓放仿真 |
| [data.py](route_a/data.py) · [inputs.py](route_a/inputs.py) | 构造关节历史、动作与反馈标签，适配图像和文本 |
| [model.py](route_a/model.py) · [prefix.py](route_a/prefix.py) | 关节编码器、动作专家条件分支、速度头与 VLM 前缀 |
| [pilot.py](route_a/pilot.py) · [train_prefix.py](route_a/train_prefix.py) | 动作专家微调、前缀对齐和跨本体迁移 |
| [closed_loop.py](route_a/closed_loop.py) · [eval_prefix.py](route_a/eval_prefix.py) | 闭环评估与历史替换实验 |
| [alicia_d.py](route_a/alicia_d.py) · [audit_alicia_d.py](route_a/audit_alicia_d.py) | 公开 Alicia-D 示教的转换和逐窗检查 |
| [teach93.py](route_a/teach93.py) · [recovery93.py](route_a/recovery93.py) · [dataset93.py](route_a/dataset93.py) | 生成平滑示教与偏差恢复样本，按相邻窗口配对 |
| [learn93.py](route_a/learn93.py) · [physics93.py](route_a/physics93.py) | 轨迹约束、运动响应和接触监督 |
| [queue94.py](route_a/queue94.py) · [report94.py](route_a/report94.py) | 六组固定预算配置和配对闭环评测 |
| [tests](tests) · [scripts](scripts) | 回归测试和 Linux 实验入口 |

## 数据、权重与来源

仓库提供模型源码、仿真环境、数据转换工具和测试。数据集、预训练参数、训练检查点、实验日志和机器配置保存在使用者本地。[数据与实验指南](docs/experiments.md) 说明了各阶段所需的文件和环境变量。

- [OpenPI 源码子集](vendor/openpi/README.md) 保留上游版本记录、[Apache 2.0 许可](vendor/openpi/LICENSE) 和 [Gemma 条款](vendor/openpi/LICENSE_GEMMA.txt)。
- [Synria 机械臂模型](https://github.com/Synria-Robotics/Synria-Robot-Descriptions) 由[资产脚本](route_a/assets.py) 按固定版本获取，[哈希清单](route_a/assets.sha256.json) 用于复核。
- [Alicia-D 公开示教](https://huggingface.co/datasets/scaling-robotics/alicia-dataset-test) 可通过独立脚本获取。使用数据或发布衍生权重前，请向发布者核实对应的授权范围。
