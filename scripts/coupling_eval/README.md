# J2 与 J3 的双向干预和差分损失

这项实验接续[六轴反事实测试](../../docs/results/encoder_eval/README.md)。当两个不同的候选指令只有一根关节不同，另一根关节的响应能否预测准确？本目录只运行仿真、冻结推理与梯度检查，不调用优化器，不生成策略模仿标签。

[结果、对照与统计口径](../../docs/results/coupling_eval/README.md) · [核对已发布结果](verify.py)

## 复现

沿用[物理编码器评测](../encoder_eval/README.md)的 Linux 环境、两份冻结权重和 smooth93 原始归档。在项目根目录执行。首次运行需空的 `outputs/coupling_eval` 目录。生成器拒绝覆盖已有数据。可放置 `outputs/coupling_eval/STOP` 请求在下一次检查时退出。

```bash
set -eu
export PYTHONPATH="$PWD/scripts/response97:$PWD"
export JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl EGL_PLATFORM=surfaceless
p=scripts/coupling_eval
python -Bu "$p/test_differential.py"
python -Bu "$p/generate.py" --workers 8
python -Bu "$p/evaluate.py"
python -Bu "$p/reference.py"
python -Bu "$p/push_audit.py"
python -Bu "$p/verify.py" outputs/coupling_eval
```

## 数据构造

1. 选取六项任务，每个布局与任务按固定公式选一个分支及对应的轻重载双胞胎。以 00–39 构造训练分区，40–44 作开发验证。两部分均衡覆盖两个幅值。布局 45–49 不取轨迹。分支和时刻选择见 [plan](generate.py)，未根据模型误差筛样。
2. 每条源示教完整重放一次作为同后端参照，再以同一历史分别施加 J2 负、正和 J3 负、正脉冲。单侧幅值 0.004 或 0.008 rad，连续五步乘以 [0.25, 0.625, 1, 0.625, 0.25]。两个方向共享历史与幅值。该波形与此前 challenge97 的 0.75 肩部不同，仍在已用于开发的布局上。
3. 同平台五路干预前状态逐值一致。四路历史、成对指令差、候选有效步、无裁剪、模拟器警告、内容摘要与分区交集均检查。源归档与当前模拟器重放在接触任务中可能有浮点或动力学差异，单独记录原档前缀与本机无扰动前缀的最大六轴角度差。所有历史与目标均由当前回放产生。
4. 输出 `train.npz` 和 `val.npz`。每条历史 `h` 为 34 × 92。目标 `y` 为 2 个施加轴 × 2 个方向 × 20 步 × 30 列，最后一维沿用 [pack97.labels](../response97/pack97.py)。布局、任务、分支、锚点、幅值、跨平台偏差分别在 g、k、b、t、amp、drift。生成的脉冲动作不用于 π0.5 动作训练。

## 损失和参照

[差分损失](differential.py)只统计前 5 步。对 J2 两条候选指令的 J3 响应取正减负，反向则在 J3 干预时读取 J2。对速度和力矩分别计算预测响应差与实测响应差的残差。用训练分区对应方向和通道的平均绝对响应差归一化，应用阈值 1 的 Huber 损失，四项等权。损失对两路共同加上的偏差不敏感，因此只适合作为辅助项，仍需要常规绝对响应监督。

- **零变化**始终预测差分为零，衡量测得的响应信号强度。
- **训练集均值**按干预方向、通道和步号平均训练布局的单位幅值响应，再按当前脉冲幅值缩放。该参照不读历史、任务、验证标签或真实力矩。只评价两路差分。
- **新旧模型**读取同一历史和给定的候选指令。按各自配套的编码器与解码器预测，冻结权重。新模型沿用物理预训练第三轮 retain97。训练分区每项任务取一段历史验证反向传播。记录梯度范数，核对前后权重文件摘要。未调整模型参数、训练配置或验证集。

分方向报告 MAE、相对零变化的改善率和有符号投影系数。投影系数为预测差分与真实差分内积除以真实差分平方和。接近 1 只说明沿真实响应方向的整体尺度接近，不保证每步预测准确。abs_ratio 比较绝对幅值，不区分符号。不能把本专项与六轴平均误差拼在一起计算改善率。
