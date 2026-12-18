# Be Friends With Latency — Flappy Bird (200Hz Causal Transformer) Archive

本归档仅包含 **200Hz Flappy Bird + Latency-Aware Causal Transformer** 完整实验链路的必要可复现代码、模型权重、最终 200 水管评测图表与原始数据。

---

## 目录结构

```text
FlappyTransformer_Archive/
├── README.md                  # 本说明与完整复现指南
├── code/                      # 核心可复现脚本
│   ├── env.py                 # 200Hz (dt=5ms) 向量化 Flappy Bird 环境 + LosslessDelayChannel
│   ├── expert.py              # 0ms 完美专家 (DiversePerfectExpert)
│   ├── model.py               # LatencyTransformer (0.95M, 4层 Pre-LN Causal Transformer + AdaLN-Zero)
│   ├── train.py               # 静态延迟模仿学习 (0~70ms, 15档延迟, 195k 样本)
│   ├── eval_all_200.py        # 200水管基准套件：15x15热力图、抖动/缓冲扫频、Power-Hinge振幅相变图
│   ├── eval_blind_tau.py      # 拆掉上帝视角：Buf60(盲飞) vs Oracle vs Lag50ms vs EMA vs Fixed35
│   ├── train_ppo_antifragile.py # 方案A：BC热启动 + PPO反脆弱训练 (0 -> 120 updates, ~2M步)
│   ├── train_ppo_continue.py  # PPO断点续训 (120 -> 620 updates, ~10M步)
│   └── train_ppo_2000.py      # 高吞吐 BF16+256环境 PPO续训 (620 -> 2000 updates, ~55M步)
├── weights/                   # 模型权重 (PyTorch state_dict)
│   ├── flappy_transformer.pt          # 静态模仿学习主模型 (0~70ms 全满200管)
│   ├── flappy_transformer_ppo.pt      # PPO-120 updates 权重
│   ├── flappy_transformer_ppo_620.pt  # PPO-620 updates 权重
│   └── flappy_transformer_ppo_2000.pt # PPO-2000 updates 权重
├── figures/                   # 最终 200 水管核心图表
│   ├── transformer_200_15x15_heatmap.png       # 15x15 静态延迟对角线热力图
│   ├── transformer_200_jitter_buffer.png       # 抖动频率扫频 + 缓冲深度扫频
│   ├── transformer_200_amplitude_vs_score.png  # 延迟波动幅度 vs 得分 (Power-Hinge 拟合, A0≈11.73ms)
│   ├── transformer_200_blind_tau.png           # 拆掉上帝视角：盲飞60ms缓冲 vs 真实估计器
│   └── transformer_200_ppo2000_vs_buffer.png   # PPO Scaling (120/620/2000轮) vs 60ms Jitter Buffer
└── data/                      # 对应图表的 .npz 原始评测数据
```

---

## 环境与硬件要求

- **Python**: 3.13 (测试环境：`E:\cnn-llm\.venv\Scripts\python.exe`)
- **核心依赖**: `torch` (CUDA 12.8), `numpy`, `matplotlib`
- **硬件**: 建议 NVIDIA GPU（本实验在 RTX 5070 Ti 16GB 上完成）

---

## 复现步骤

> 注意：脚本内部默认路径指向工作目录 `E:/BeFriendsWithLatency/flappy_transformer`。如需在 `code/` 目录独立复现，请将脚本顶部的 `BASE_DIR` 修改为当前路径，并将 `weights/*.pt` 置于 `BASE_DIR` 下。

### 1. 训练静态 Latency-Aware Causal Transformer
```bash
python train.py
```
产出 `flappy_transformer.pt`（15 epochs，约 195,055 条专家样本，0~70ms 全静态延迟达到 200/200 满分）。

### 2. 运行 200 水管核心基准套件（热力图 + 抖动/缓冲扫频 + Power-Hinge 振幅散点）
```bash
python eval_all_200.py
```
产出 `transformer_200_15x15_heatmap.png`、`transformer_200_jitter_buffer.png`、`transformer_200_amplitude_vs_score.png`。

### 3. 运行「拆掉上帝视角」实验（盲飞 60ms 缓冲 vs 真实延迟估计器）
```bash
python eval_blind_tau.py
```
产出 `transformer_200_blind_tau.png`。

### 4. 运行反脆弱 PPO 强化学习 Scaling 实验（2M -> 10M -> 55M 步）
```bash
python train_ppo_antifragile.py   # 0 -> 120 updates (~2M steps)
python train_ppo_continue.py      # 120 -> 620 updates (~10M steps)
python train_ppo_2000.py          # 620 -> 2000 updates (~55M steps, BF16 + 256 envs)
```
产出 `transformer_200_ppo2000_vs_buffer.png`。

---

## 核心实验结果摘要 (200 水管上限，320 只鸟/点)

| 抖动周期 | **Buf60 (盲飞)** | **PPO-2000 (~55M步)** | PPO-620 (~10M步) | PPO-120 (~2M步) | Oracle (上帝视角) | Lag 50ms | EMA | BC Fixed35 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **25ms** | **200.0** | 6.7 ± 1.3 | 8.5 | 4.0 | 12.7 | 0.5 | 1.8 | 1.3 |
| **0.2s** | **200.0** | 4.8 ± 0.7 | 4.4 | 3.2 | 66.2 | 3.0 | 4.0 | 1.2 |
| **0.5s** | **200.0** | 6.0 ± 0.5 | 5.9 | 4.4 | 124.8 | 8.5 | 8.4 | 0.8 |
| **1.0s** | **200.0** | 14.5 ± 2.4 | 13.8 | 9.3 | 152.7 | 17.4 | 16.8 | 0.8 |
| **2.0s** | **200.0** | 25.0 ± 2.4 | 22.2 | 13.6 | 178.3 | 40.4 | 32.6 | 1.6 |
| **5.0s** | **200.0** | 53.1 ± 9.7 | 43.7 | 27.4 | 188.6 | 76.9 | 68.4 | 3.3 |

**核心结论**：
1. 静态延迟并非瓶颈（0~70ms 均可达 200/200），真正摧毁控制策略的是**超过相变阈值（`A0 ≈ 11.73ms`）的随机抖动**。
2. 拆掉上帝视角后，真实 RTT 估计器（Lag 50ms / EMA）在 1s 抖动下暴跌至 ~17 管；即使砸入 **5,500 万步 PPO 强化学习**，中高频抖动仍触及渐近线（`4.8 ~ 14.5` 管）。
3. **60ms Jitter Buffer** 无需任何延迟估计（全程盲飞固定喂 `60ms`），通过牺牲少量确定性延迟换取零估计误差与亚阈值波动，在全频段实现 **`200.0 ± 0.0`** 满贯。
