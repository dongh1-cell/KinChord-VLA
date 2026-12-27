# joint98 · 单卡 F 组物理初始化对照

旧组使用 physics01，新组使用 retain97。两组都迁移物理编码器和响应解码器，Physical93 初值保持相同。原 F 组的种子 8801、全局批量 4、六轮采样顺序和每组 34,560 次全参数更新保持不变。单卡依次训练两组，FP32 主权重和 Adam 状态保存在主存。第 100 步和第一轮末的对照见[进度记录](../../docs/progress.md)。

## 复核固定窗口指标

在仓库根目录运行以下命令。只需要 Python 标准库。

```bash
python3 -B scripts/joint98/early98.py docs/results/joint98-100.json --step 100
python3 -B scripts/joint98/early98.py docs/results/joint98-5760.json --step 5760
```

结果来自相同的 240 个采样验证窗口。相对差按（新组 − 旧组）/ 旧组计算。第一轮快照中的 `step` 是采集时的训练步数，`checkpoint` 是最近保存的断点。复算只读取两组 `validation` 中相同步数的指标。任务成功率要看固定终点的闭环评测。

## 准备独立运行目录

完整训练依赖本地数据、模型和 Linux 单卡环境。实测使用 RTX 5090、CUDA 12 运行库、Python 3.11、支持 GPU 的 JAX 和 jaxlib 0.5.3、Flax 0.10.2、NumPy 1.26.4、Optax 0.2.4、Orbax Checkpoint 0.11.13、MuJoCo 2.3.7。还需项目的 OpenPI 依赖、`google-crc32c`、支持 OpenMP 的 g++、`flock` 和 `nvidia-smi`。每个断点约 32.2 GiB。两个分支同时保留断点，写入时还需临时副本和最终模型的空间。建议在有 160 GiB 以上可用空间的数据盘运行。队列启动检查要求至少 56 GiB 可用主存。

设置 `JOINT98_INPUTS` 指向按以下相对路径组织的只读输入根目录，并设置 `VLA_PYTHON` 指向已安装依赖的 Python 可执行文件的绝对路径。复制项目代码，使按源码路径定位的分词器与仿真资产也落在独立目录下。以下命令从仓库根目录执行，只在新的运行目录创建链接和文件。

```bash
set -eu
umask 077
repo="$PWD"
inputs="$(realpath "${JOINT98_INPUTS:?Set JOINT98_INPUTS}")"
mkdir -p "$repo/outputs"
run="$(mktemp -d "$repo/outputs/joint98-run.XXXXXXXX")"
printf 'Run directory: %s\n' "$run"
cp "$repo"/scripts/joint98/{*.py,*.sh,adam98.cpp,original94.json} "$run/"
cp -R "$repo/route_a" "$run/"
mkdir "$run/vendor"
cp -R "$repo/vendor/openpi" "$run/vendor/"
cd "$run"
mkdir logs runs .tmp .cache
for path in \
  datasets/alicia_m_smooth93 datasets/alicia_m_recovery93 datasets/m1_reference/norm_stats.json \
  weights/pi05_base weights/pi05_base.manifest.json \
  pretrained/physics01 checkpoints/retain97 outputs/study93/augmented \
  .cache/alicia .cache/paligemma_tokenizer.model
do
  test -e "$inputs/$path"
  mkdir -p "$(dirname "$path")"
  ln -s "$inputs/$path" "$path"
done
```

两个物理权重目录各需 `best.msgpack` 和对应的 `config.json`。Physical93 目录需 `best.msgpack`。主干参数位于 `weights/pi05_base/params`，文件清单为含 `name`、`size`、`crc32c` 的 JSON 数组。数据根目录需保留生成时的清单、轨迹与载荷文件。`original94.json` 保存 F 组参考配置和输入指纹，`verify98.py` 核验两套物理权重、20 个主干文件、数据和六轮采样。

## 验证与启动

共享主机将 `VLA_EXPERIMENT_LOCK` 设为已有调度锁的绝对路径。脚本只检查该锁和已有 GPU 计算进程。默认遇到其他计算进程时等待。仅在明确允许与常驻的 LeRobot 推理服务共用时，才把 `VLA_RESIDENT_PID` 设为该服务的 PID。专用主机若无共享调度锁，可在运行目录执行 `touch logs/experiment.lock`，再执行 `export VLA_EXPERIMENT_LOCK="$PWD/logs/experiment.lock"`。

```bash
source ./environment.sh
g++ -O3 -march=native -fopenmp -ffp-contract=off -fno-math-errno -fPIC -shared adam98.cpp -o adam98.so
JAX_PLATFORMS=cpu "$VLA_PYTHON" -Bu cpu98.py
JAX_PLATFORMS=cpu "$VLA_PYTHON" -Bu verify98.py
"$VLA_PYTHON" -Bu stream98.py
bash launch98.sh
"$VLA_PYTHON" -B status98.py --short
```

`launch98.sh` 将队列放到后台。查看 `logs/queue.log` 和各阶段日志确认状态。第 5 步、第 100 步与每轮结束时轮换组别，训练期间每 1,440 步另存断点。需要暂停时，在该运行目录创建空文件 `STOP`，等待训练进程完成当前步骤并检查断点。恢复时移走标记，在原目录使用相同环境再次运行 `bash launch98.sh`。断点校验包含源码和输入摘要，重新检出的代码、换行格式或不同来源的文件都可能导致校验失败。保留原运行目录用于续训。

- `runs/{old,new}/full/val_*.json` 记录采样验证，`restart98.bin` 保存可恢复的训练状态，`best.zip` 保存固定第 34,560 步的模型。
- 在两个分支到达相同验证节点后，可执行 `"$VLA_PYTHON" -B status98.py > logs/snapshot.json` 和 `"$VLA_PYTHON" -B early98.py logs/snapshot.json --step 100`。调整步数可检查后续共同节点。
- 每组最终在验证分区和回归分区各运行 240 场。队列调用 `compare98.py` 核对场景、权重和随机种子，生成 `logs/paired98.json`。
