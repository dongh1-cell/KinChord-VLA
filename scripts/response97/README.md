# augment96 增强与 response97 物理预训练

这里保留了生成 40 个训练布局增强轨迹、继续训练物理模型和复核冻结权重的脚本。全程使用仿真数据，预训练只更新物理编码器、响应解码器和遮挡重建头。选中的模型通过既有接口把前两个模块交给 F 组。实验结果见[项目进度](../../docs/progress.md)。

## 工作目录和输入

使用已有的 Linux 单卡环境。实测使用 Python 3.11、NumPy 1.26.4、MuJoCo 2.3.7、SciPy、Pillow、JAX 0.5.3、Flax 0.10.2、Optax 0.2.4 及项目的 OpenPI 依赖。数据、机器人资源、预训练权重和运行记录需另备。在项目根目录运行下列命令，把脚本和只读输入链接到独立目录，避免影响已有作业。

```bash
repo="$PWD"
mkdir -p outputs
run=$(mktemp -d "$repo/outputs/response97.XXXXXXXX")
cp -R scripts/response97/. "$run/"
cd "$run" || exit 1
mkdir datasets reports checkpoints
for dir in route_a vendor .cache pretrained incoming; do
    ln -s "$repo/$dir" "$dir"
done
for set in m1_reference alicia_m_{smooth93,feedback92,drag92,recovery93}; do
    ln -s "$repo/datasets/$set" "datasets/$set"
done
export PYTHONPATH="$PWD:$PWD/vendor/openpi/src"
export MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false
```

- `.cache/alicia` 存放模型资源，`datasets/m1_reference/norm_stats.json` 提供归一化参数。四组源数据使用原始清单、轨迹、载荷及对应的索引。
- `pretrained/physics01/` 需要源模型的 `best.msgpack` 和 `config.json`。将原物理数据的清单作为 `incoming/legacy.json`，在同一目录准备 `0000.npz` 到 `0007.npz`、`0018.npz`、`0038.npz`。
- 运行 GPU 作业前，设置 `VLA_EXPERIMENT_LOCK` 指向本机已有的共享实验锁。独占工作站上可用 `touch run.lock && export VLA_EXPERIMENT_LOCK="$PWD/run.lock"`。设置 `export VLA_RESIDENT_PID=-1` 可拒绝其他 GPU 任务。守护脚本针对 Linux、单张 NVIDIA 显卡和 `nvidia-smi`。在工作目录放置 `STOP` 可请求停止。

## 生成和核验

以下命令沿用上述工作目录。若已有原版增强数据，直接将它链接到 `datasets/alicia_m_augment96` 并跳过全量生成。生成器 v1.1 逐条重放并筛选，预期通过 3,200 条，保留 5,760 个窗口。抽屉只从第 72 步监督最后 8 个有效动作。

```bash
python -B generator96/test_augment96.py
python -B generator96/augment96.py
python -Bu generator96/guard96.py
```

`pack97.py` 按原实验的文件摘要校验清单和窗口。不同渲染环境重新生成的文件可能与原归档不同。若摘要校验失败，请核对原始归档及生成环境。仅用相同参数重新运行，不能保证产物逐字节一致。

## 继续预训练与复核

```bash
JAX_PLATFORMS=cpu python -Bu pack97.py
JAX_PLATFORMS=cpu python -Bu fork97.py
python -Bu replay97.py
python -Bu probe97.py
python -Bu retain97.py --train --epochs 3
```

前三步生成任务响应、同历史的正负指令微扰和旧分片复习数据。预期训练 50,203 窗，验证 6,352 窗。原模型冻结验证通过才可训练，每轮 785 步，断点按轮保存。续训时对相同计划增加 `--resume`。仅当验证达到保留条件且优于基线时才会生成 `checkpoints/retain97/best.msgpack`。与同目录 `config.json` 一起使用。

存在合格模型时可执行下列复核。压力测试使用留出的验证布局，交叉组合只替换编码器或响应解码器，用于分析双方的贡献。结果分别写入 `reports/final97.json` 和 `reports/cross97.json`。

```bash
JAX_PLATFORMS=cpu python -Bu challenge97.py
python -Bu inspect97.py retain97
python -Bu cross97.py
```

可选运行 `python -Bu wide97.py` 生成 1,920 条大偏差候选轨迹，按原评分重放并统计通过数。这批数据未计入上述预训练或当前 F 组动作示教。
