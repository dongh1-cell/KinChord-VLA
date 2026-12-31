# KinChord 冻结物理模型评测

在仓库根目录运行。Linux CPU 测试使用仓库 ca90469、Python 3.11、MuJoCo 2.3.7、JAX 0.5.3、Flax 0.10.2、NumPy 1.26.4，以及 scikit-learn、Matplotlib、UMAP、Noto CJK 字体。具体版本见结果中的 audit.json。测试不会训练或更新物理模型。只对输入特征拟合 Ridge 读出器和无监督降维。

## 无需权重即可复核本次报告

在仓库根目录运行 `python3 scripts/verify_encoder_eval.py`。脚本只依赖 Python 3.9+ 标准库，验证[发布文件](../../docs/results/encoder_eval/README.md)的摘要和逐对统计，生成 `outputs/encoder_eval_published.html`。Linux 原回执的 11 个 Python 文件末尾各有一个额外空行。发布时只移除该空行，校验器还原原字节后核对 SHA-256。以下命令用于重新执行模型推理。

## 输入与复算

- 使用项目的 OpenPI 依赖、原版模拟器资源与归一化设置。数据路径为 datasets/alicia_m_smooth93、datasets/alicia_m_drag92、datasets/alicia_m_recovery93。原始归档和模型由持有者提供，未随报告打包。
- 旧模型放在 pretrained/physics01/best.msgpack，新模型放在 checkpoints/retain97/best.msgpack。infer.py 固定了两个文件的 SHA-256。新模型是物理预训练 retain97 的第 3 轮，不能与 F 联合训练的第 3 轮等同。
- 以下命令以干净工作目录为起点。结果写入 outputs/encoder_eval。重复运行前先保留需要的结果。UMAP 依赖可装入当前虚拟环境或 outputs/encoder_eval/plots_lib。

```bash
set -eu
export PYTHONPATH="$PWD/scripts/response97:$PWD/vendor/openpi/src:$PWD:$PWD/outputs/encoder_eval/plots_lib"
export JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=2
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl EGL_PLATFORM=surfaceless
p=scripts/encoder_eval
python -Bu "$p/pack.py" base
python -Bu "$p/pack.py" fork
python -Bu "$p/pulse.py"
python -Bu "$p/contact.py" pack
python -Bu "$p/infer.py" base timeline fork variations contact pulse
python -Bu "$p/contact.py" read
python -Bu "$p/probes.py" base pulse
python -Bu "$p/diagnostics.py" fork sens
python -Bu "$p/cross.py"
python -Bu "$p/maps.py" base pulse
python -Bu "$p/figures.py" maps timeline gain
python -Bu "$p/audit.py"
```

本次文字解读保存在 [notes.json](../../docs/results/encoder_eval/notes.json)。报告生成器从 outputs/encoder_eval/notes.json 读取复核后的解读。原始指标已审核后，可执行 `python scripts/encoder_eval/report.py` 从表格、图片与解读生成单文件网页。如调整条件或更换数据，须按新结果更新文字。

## 设计和限制

1. 使用布局 00–39 拟合，40–44 验证，45–49 不读取轨迹。主数据每条 smooth93 轨迹在 24、36、48、60、72 中取一个锚点，轻重载配对。另为画八字、制动补齐第 24 步与 recovery93 比较。drag92 在第 0 步取相同试探指令后的 33 步历史。多项测试共享同一轨迹，窗口不能当作独立场景。
2. 探针只看决定时刻及以前。逐列减训练均值、除以训练标准差，删除标准差不超过 1e-6 的列，再除以活跃维数平方根。Ridge 使用截距，alpha 为 0.1。分类使用独热目标和最高分，二分类 AUC 使用两类得分差。正例 F1 使用类别 1。只有一个真实类别的子集不报告 AUC。运动标签取相邻两个 150 ms 窗口的六轴速度 RMS 的时间均值。末段小于 0.015 rad/s 为停稳，其余按速度差超过正负 0.015 划分加速、减速或平稳运动。
3. drag92 的阻尼测试固定耦合符号为负，比较低阻和高阻。符号测试固定高阻，成对比较相反方向。接触标签只用过去最后一个 50 ms 区间。常规任务与时刻容易泄露接触标签，额外使用插入任务 t=66。指令偏移与末端外力是两个不同实验。外力重放使用相同指令、随机水平方向的 2.5 N 力，施加于 t=20–23，t=24 拟合与验证，再于 t=30 跨时间验证。每对样本共享同一场景配置。
4. 反事实回放复用 challenge97.probe。每对前 5 步改变一个关节的候选指令，计算两路预测之差与真实响应之差的距离。零变化基线对差分永远报零。gain.json 是物理响应增益，不能视为网络注意力。
5. 历史扰动固定候选指令和首步微分边界。交换时整段替换配对历史，包含配对轨迹的当前物理状态。打乱不移动最后两行。短历史仅保留最后 8 个节点时刻，导数仍会用到边界前的两次读数。去力矩同时移除测量标志，保留质量矩阵。去指令遮挡编码器的 3 个指令派生通道。去边清零边输入，仍允许关节间注意力。物理 token 置零只测试响应解码器。
6. PCA 和 UMAP 在训练布局拟合、在验证布局变换。图中只显示验证点。分布局范围枚举全部 3125 种有放回抽样，对每个布局的成对差值等权平均。只表示 5 个验证布局的变化，未覆盖随机种子、真机或未知物理环境。没有正式策略的闭环收益结论。
