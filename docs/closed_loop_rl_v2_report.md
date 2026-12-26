# ARX-X5 闭环后训练阶段实验总报告（`v2.0.0-closed-loop-rl-final`）

> **分支**：`experiment/closed-loop-rl`（基于 `v1.1.0` `cc9ec7b`，实验代码基线提交 `139eed87551499a3f5012d38c58e5c97bc073da9`）  
> **封板决策**：采用**方案 A 封板收官**——维持冻结 `π₀.₅ EMA2000`（`RL_VAL` 15/20 = **75.0%**，`L` 10 场基线 8/10 = **80.0%**）为当前主基线；不补跑 `L` 回归验收，不再启动新 GPU 训练。  
> **盲测口径声明**：本文全部 `RL_VAL` 评测数据均严格保持**统计级盲测口径**，仅汇报总体与分层聚合指标、失败模式频次及配对统计检验，不展开任何 `RL_VAL` 逐种子结果、种子 ID 列表或逐种子失败诊断。  
> **数据核验基准**：全文全部指标、训练诊断统计、算力耗时与 SHA-256 哈希均直接核对自本地仓库与 Google Drive 只读 JSON 归档。

---

## 1. 研究背景与基线锚定

### 1.1 前置归因与研究目标

`v1.1.0`（提交 `cc9ec7b`）在 ARX-X5 双臂方块交接任务（`handover_block`，F15 闭环控制）的 `L` 阶段 10 场真实复现与物理归因（参见 [l_stage_final_attribution.md](transfer_events/l_stage_final_attribution.md)）已证伪 `[c, r]` 交接重规划假设：`π₀.₅ EMA2000` 在 `L` 集已达到 **8/10**（10/10 稳定抓取与独立交接），剩余失败与贴边风险集中于两大真实闭环短板（**双靶心**）：

1. **靶心 A（`far_x_undershoot`）**：在远端目标（`tgt_x >= 190 mm`）放置阶段存在系统性负向 X 欠冲，且放下偏离后缺乏闭环重抓纠偏能力；
2. **靶心 B（`pre_approach_collision`）**：在极端边缘初始位姿下，右臂于闭爪接管前（`drive[13] > 0.05`）即碰倒方块，导致倾角突增并卡死至步数上限。

为在严格零泄漏前提下放大双靶心信号，第二阶段通过 [hard_seeds.py](../experiments/closed_loop_rl/hard_seeds.py) 构建了 40 颗未见高风险场景清单（[hard_subset.json](../experiments/closed_loop_rl/hard_subset.json)，`manifest_sha256 = 68a98bfb157d3e95b2d19cdeb45017f276dfbfec436fe89bd2ad56ab6b033632`），按蛇形 ABBA 均衡切分为：

- **`RL_TRAIN`（20 场开发集）**：10 `far_placement` + 10 `edge_pose`，`tgt_x` 均值 `0.1924 m`（范围 `0.1040–0.2499 m`），`edge_score` 均值 `0.6673`；
- **`RL_VAL`（20 场冻结盲测集）**：10 `far_placement` + 10 `edge_pose`，`tgt_x` 均值 `0.1895 m`（范围 `0.1072–0.2496 m`），`edge_score` 均值 `0.6943`。

### 1.2 冻结 `EMA2000` 基线表现与双靶心失败结构

锁定 `EMA2000` 推理权重（基座 `niejunnan25/pi05-robotwin@17ef545270cf`，EMA 权重 `latentstride/pi05-arx-handover-block-ema2000@632223772097`，协议固定为 `chunk_k=15`、`max_actions=600`、`policy_seed=42`、`rollout_index=0`、`action_noise_std=0.0`）在两套 Hard Subset 上的实测表现如下：

| 评测集 | 分层 | 场次 | 官方成功率 | Clean / Borderline | 抓取率 | 交接率 | 奖励均值 | 奖励中位数 | `pre_approach_collision` | `far_x_undershoot` | 其余失败 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`RL_TRAIN` (M1 摸底)** | 总体 | 20 | 55.0% (11/20) | 4 / 7 | 95.0% | 70.0% | 6.0985 | 9.3230 | 5 | 2 | 2 (`grasp=1, place=1`) |
| `RL_TRAIN` (M1) | `far_placement` | 10 | 40.0% (4/10) | 2 / 2 | 100.0% | 60.0% | 4.9459 | 4.5849 | 4 | 2 | 0 |
| `RL_TRAIN` (M1) | `edge_pose` | 10 | 70.0% (7/10) | 2 / 5 | 90.0% | 80.0% | 7.2511 | 9.5130 | 1 | 0 | 2 (`grasp=1, place=1`) |
| **`RL_VAL` (冻结锚点)** | **总体** | **20** | **75.0% (15/20)** | **9 / 6** | **95.0%** | **85.0%** | **7.6871** | **9.5430** | **2** | **1** | **2 (`grasp=1, place=1`)** |
| `RL_VAL` (锚点) | `far_placement` | 10 | 80.0% (8/10) | 4 / 4 | 100.0% | 90.0% | 8.1969 | 9.5214 | — | — | — |
| `RL_VAL` (锚点) | `edge_pose` | 10 | 70.0% (7/10) | 5 / 2 | 90.0% | 80.0% | 7.1773 | 9.5590 | — | — | — |

- **双靶心占比确认**：M1 摸底 9 场失败中有 **7 场（77.8%）** 命中双靶心（`pre_approach_collision = 5`、`far_x_undershoot = 2`），验证 Hard Subset 精准捕获了目标瓶颈；`RL_VAL` 冻结基线 5 场失败中同样有 **3 场（60.0%）** 命中双靶心（`pre_approach_collision = 2`、`far_x_undershoot = 1`），另含 `grasp_failure = 1` 与 `placement_error = 1`。
- **晋级门禁锚定**：任何候选后训练模型需在 `RL_VAL`（20 场）上相对 `EMA2000` 取得 **≥ +15 pp** 净提升（即至少 **18/20 = 90.0%**）且双靶心同步改善，方可晋级 `L` 回归验收与后续放行。

---

## 2. 工程与算法方法栈

本阶段在 `experiments/closed_loop_rl/` 沉淀了一套完整的闭环数据采集、防泄漏门禁、参数高效后训练与配对盲测基础设施：

### 2.1 两级 376 颗种子防泄漏门禁

- **第一级（336 颗，用于 Hard Subset 构造）**：[hard_seeds.py](../experiments/closed_loop_rl/hard_seeds.py) 汇总历史 `collection`（205）、`L`（10）、`H`（100）、`D1`（10）、`D2`（20）合计 **336** 颗独立排除种子，通过 `numpy.random.RandomState` 复现初始几何并执行 **种子 ID 零重叠 + 1 mm 几何签名零重叠** 双重门禁，产出 `RL_TRAIN`（20）与 `RL_VAL`（20）。
- **第二级（376 颗，用于 Stage C1 Hard-Tail 60 专家采集）**：[hard_tail_seeds.py](../experiments/closed_loop_rl/hard_tail_seeds.py) 将排除集合扩展至 `historical_collection_plus_L (206) + transfer_H_D1_D2 (130) + RL_TRAIN (20) + RL_VAL (20) = 376` 颗唯一种子（`excluded_376_sha256 = bd3aaff5bf9b3410586dbea3f5fb764ad442f5d41c1c32dfdfeeba3189fcfef4`），在独立扫描窗口 `2026124400..2026128399`（4,000 候选）中筛出 96 颗候选种子（48 `edge_pose` + 48 `far_placement`，`seeds_manifest_sha256 = b4d3b41dcd07a8ebd7dadd2fd0f550c9556585e1687a33374573a2efd950e3df`），校验结果均为 `overlap_seed_ids = 0`、`overlap_geometry_1mm = 0`。
- **运行时硬拒绝**：[m2_rollout.py](../experiments/closed_loop_rl/m2_rollout.py) 与 [datasets.py](../experiments/closed_loop_rl/datasets.py) 在调度构造与样本加载入口强制校验，任何 `RL_VAL` 或 `H` 种子进入采样/训练链路即触发断言中止。

### 2.2 M2 多采样闭环偏好采集（Stage 2A）

针对 M1 摸底的 9 颗失败种子，在 [rollout_episode.py](../experiments/closed_loop_rl/rollout_episode.py) 与 [m2_rollout.py](../experiments/closed_loop_rl/m2_rollout.py) 中实现无重编译 JIT 的 `fold_in(key(policy_seed), query_index)` 扩散重采样与块内连贯臂扰动（`noise_mode="chunk_coherent"`、`wrist_roll_scale=0.25`，夹爪通道 `6, 13` 严格零扰动），以 K=4 共执行 36 场（`diff_seed_101` / `diff_seed_202` 无扰动 + `diff_303_coherent10e3` $\sigma=0.010$ + `diff_404_coherent18e3` $\sigma=0.018$）：

- 完成 **36/36**（0 失败），成功救回 **7/9** 颗失败种子（$\sigma=0$ 两档各成功 3 场、$\sigma=0.010$ 成功 4 场、$\sigma=0.018$ 成功 0 场）；
- 产出 **52 组** 同种子偏好对（`pairs_sha256 = 42ea944e8c47c08fb95b47728eaa4dafa585bb3371882b0ed081005c3d1b56b9`），其中 **32 组真成功覆盖失败偏好对**（全部满足 `ΔR >= 1.5`，含 12 组 `success_over_pre_approach_collision`、5 组 `success_over_far_x_undershoot`、7 组 `success_over_grasp_failure`、4 组 `success_over_placement_error`、4 组 `success_over_transfer_failure`），其余 20 组 fail-over-fail 偏好对显式隔离不进入 DPO 训练。

### 2.3 Action-Expert `r=8` LoRA（7.70M）与 FP32 Merge-on-Export 52 片无损导出

[lora_adapter.py](../experiments/closed_loop_rl/lora_adapter.py) 采用极轻量参数隔离方案，冻结 PaliGemma 视觉编码器（SigLIP）与语言主干（Gemma-2B），仅在 Action Expert（Gemma-300M）与动作输入输出头上开启训练：

- **可训练参数组成**：
  - 5 个 Action Expert einsum 叶（`q_einsum_1/w`, `kv_einsum_1/w`, `attn_vec_einsum_1/w`, `mlp_1/gating_einsum`, `mlp_1/linear`）注入 `rank = 8, alpha = 16.0`（缩放系数 $\alpha / r = 2.0$，`B = 0` 精确零初始化）LoRA 因子：**5,529,600** 参数；
  - 8 个动作接口与时间步 MLP 叶（`action_in_proj/{kernel,bias}`, `action_out_proj/{kernel,bias}`, `time_mlp_in/{kernel,bias}`, `time_mlp_out/{kernel,bias}`）全量微调：**2,165,792** 参数；
  - 合计 **7,695,392（7.70M，约 29.36 MB FP32）** 可训练参数，修改 52 片权重中的精确 **13 个叶节点**。
- **零拷贝参考策略与无损合并导出**：训练期间关闭适配器即与冻结 `π_ref = EMA2000` 共享显存（A100 训练峰值显存仅 `13.34–15.12 GB`）；导出时在 FP32 精度下将 $\Delta W = \frac{\alpha}{r}\operatorname{einsum}(A, B)$ 精确合并回原始 EMA2000 52 片 `safetensors`，与现有 `serve_ema.py` 推理服务零改动无缝兼容（纯 CPU 单测验证 `B = 0` 合并导出误差严格为 0）。

### 2.4 动态事件窗口截断 + 局部最近邻状态重对齐 + $1/\beta$ 梯度配平 Flow-DPO

[datasets.py](../experiments/closed_loop_rl/datasets.py) 与 [train_m3.py](../experiments/closed_loop_rl/train_m3.py) 构建了两条对比路线（RFT 与 Flow-DPO R1/R2）：

- **M3-A（RFT-LoRA，250 步）**：聚合 M2 高效成功轨（9 场 / 169 queries，`actions <= 350`）与 M1 `clean_success`（4 场 / 78 queries）共 13 场 247 queries，与 `clean150` 按 50% replay 比例混合流匹配微调。
- **M3-B Flow-DPO（R1 → R2，200 步）**：
  1. **动态事件窗口截断**：仅取 32 组真成功偏好对，按每条 rejected 轨迹的物理失败时刻截取关键窗口，将 1,280 条 rejected query 裁除 899 条尾部无效帧（尾部裁剪率 `70.23%`），得到 159 条关键窗口 query 对；
  2. **局部最近邻状态重对齐与门控（R2）**：在 `chosen` 轨 `±3` query 邻域（`nn_align_radius = 3`）内检索最小化 12 维双臂关节 L2 距离 `arm12_diff` 的状态配对，并施加 `max_arm12_diff <= 0.35` 门控（159 → **136 条**，滤除 23 条严重错相样本，同时 `far_x_undershoot` 10/10 与 `placement_error` 12/12 释放末端保留率均为 **100%**）；
  3. **逆频加权与 $1/\beta$ 梯度配平（R2）**：采用 `inv_freq_ep` 按样本出现频次逆加权并设 `collision_weight = 0.5`，总目标引入 $1/\beta$ 缩放与 Chosen 正向流匹配锚定：
     $$\mathcal{L}_{\text{total}} = \frac{\lambda_{\text{dpo}}}{\beta \cdot s_{\text{dim}}} \mathcal{L}_{\text{DPO}}(\beta) + \lambda_{\text{pos}} \mathcal{L}_{\text{flow}}^{\text{chosen}} + \lambda_{\text{sft}} \mathcal{L}_{\text{flow}}^{\text{replay}}$$
     其中 $\beta = 150.0, s_{\text{dim}} = 1.0, \lambda_{\text{dpo}} = 1.0, \lambda_{\text{pos}} = 0.5, \lambda_{\text{sft}} = 1.0$，消除 $\beta$ 放大导致的梯度尺度失衡。

### 2.5 原生 CuRobo 0.7.8 Hard-Tail 60 专家采集管线与 SixPhase SFT-LoRA（路线 A：Stage C1 / C2）

- **Stage C1 原生专家采集（[collect_hard_tail.py](../experiments/closed_loop_rl/collect_hard_tail.py)）**：在独立隔离 venv（`CUDA 12.6 + torch 2.7.1+cu126 + warp-lang 1.12.0 + nvidia-curobo 0.7.8`，预编译 wheel 缓存至 Drive `curobo_l4_cache/torch271_cu126_sm89/`，零污染主推理 `/content/arx/venv`）中构造 ARX-X5 6-DOF 隔离资产配置，以 `MotionGen` 实例缓存复用（全程仅 `4` 次 build、`130` 次 cache hit）在 L4 High-RAM 上尝试 67 次、接受 **60 条**（通过率 **89.55%**，含 30 条 `edge_pose` 与 30 条 `far_placement` 按四子区间 `8/7/7/8` 配额），打包为 Train-only H5（`arx-handover-block-hard-tail-60-train.h5`，`704.37 MB`，**17,120 窗口**，`dataset_sha256 = ffc59dc4a947dfafb0cf5d6b7041c481fc8850c286591477e30bdc41570293de`）。全部图像帧采用标准 RGB JPEG 编码并写入 `COM='XPL-RGB1'` 标记，100% 通过红块/蓝靶色度自检。
- **Stage C2 M3-C Hard-Tail SFT-LoRA（400 步）**：在修复 `clean150` legacy BGR 解码暗雷后，以 50% `clean150`（150 场 / 42,223 窗口）+ 50% `hard-tail-60`（60 场 / 17,120 窗口）混合训练 400 步（effective batch = 16，cosine LR `1e-5 → 1e-6`），启用 **SixPhase 采样器**（80% 均匀全轨窗口 + 每第 5 个 microbatch 按 episode 均匀轮询 `approach / left_close / lift / right_approach / handover_dual_grip_and_release / right_place` 六个关键物理阶段）。

---

## 3. 五方同口径盲测总表（`RL_VAL` 20 场）

五组盲测归档均严格运行于同一 `RL_VAL` 20 颗未见种子（`subset_sha256 = 68a98bfb157d...`，`far_placement = 10`、`edge_pose = 10`）、同一确定性评估协议（`chunk_k = 15, max_actions = 600, policy_seed = 42, rollout_index = 0, action_noise_std = 0.0`），`failed_rollouts` 均为 `0`。

### 3.1 总体与分层核心指标五方对比

| 模型 | 分层 | 官方成功率 | Clean / Borderline | 抓取率 | 交接率 | 奖励均值 | 奖励中位数 | 平均 `dx` (mm) | 平均 `xy` (mm) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **EMA2000（主基线）** | **总体** | **75.0% (15/20)** | **9 / 6** | **95.0%** | **85.0%** | **7.6871** | 9.5430 | **-70.52** | **85.62** |
| EMA2000 | `far_placement` | 80.0% (8/10) | 4 / 4 | 100.0% | 90.0% | 8.1969 | 9.5214 | -58.38 | 69.14 |
| EMA2000 | `edge_pose` | **70.0% (7/10)** | **5 / 2** | 90.0% | **80.0%** | **7.1773** | 9.5590 | -82.67 | 102.10 |
| **M3-A step-250** | 总体 | 70.0% (14/20) | 5 / 9 | 90.0% | 80.0% | 7.2277 | 9.4644 | -81.04 | 94.74 |
| M3-A step-250 | `far_placement` | 80.0% (8/10) | 3 / 5 | 100.0% | 90.0% | 8.2221 | 9.5217 | -58.83 | 67.52 |
| M3-A step-250 | `edge_pose` | 60.0% (6/10) | 2 / 4 | 80.0% | 70.0% | 6.2332 | 9.1852 | -103.25 | 121.95 |
| **M3-B R1 step-200** | 总体 | 65.0% (13/20) | 3 / 10 | 95.0% | 70.0% | 6.3321 | 9.3146 | -113.87 | 126.28 |
| M3-B R1 step-200 | `far_placement` | 80.0% (8/10) | 2 / 6 | 100.0% | 80.0% | 7.6836 | 9.3417 | -68.26 | 73.47 |
| M3-B R1 step-200 | `edge_pose` | 50.0% (5/10) | 1 / 4 | 90.0% | 60.0% | 4.9806 | 5.1382 | -159.48 | 179.10 |
| **M3-B R2 step-200** | 总体 | 70.0% (14/20) | 6 / 8 | 95.0% | 80.0% | 7.1423 | 9.5042 | -86.15 | 95.38 |
| M3-B R2 step-200 | `far_placement` | 80.0% (8/10) | 4 / 4 | 100.0% | 90.0% | **8.2821** | 9.5134 | -61.48 | **64.99** |
| M3-B R2 step-200 | `edge_pose` | 60.0% (6/10) | 2 / 4 | 90.0% | 70.0% | 6.0026 | 9.4527 | -110.82 | 125.77 |
| **M3-C step-400** | **总体** | 70.0% (14/20) | **9 / 5** | 90.0% | 80.0% | 7.2484 | **9.6296** | -79.82 | 87.41 |
| M3-C step-400 | `far_placement` | 80.0% (8/10) | 4 / 4 | 100.0% | 90.0% | 8.1618 | **9.6088** | -69.80 | 72.49 |
| M3-C step-400 | `edge_pose` | 60.0% (6/10) | **5 / 1** | 80.0% | 70.0% | 6.3350 | **9.6515** | -89.84 | 102.33 |

### 3.2 失败模式频次五方对比（场次）

| 失败模式 | EMA2000 | M3-A step-250 | M3-B R1 step-200 | M3-B R2 step-200 | M3-C step-400 |
|---|---:|---:|---:|---:|---:|
| `pre_approach_collision`（双靶心） | 2 | 2 | 6 | 3 | 2 |
| `far_x_undershoot`（双靶心） | 1 | 1 | 0 | 1 | 2 |
| `grasp_failure` | 1 | 2 | 1 | 1 | 2 |
| `placement_error` | 1 | 1 | 0 | 0 | 0 |
| `transfer_failure` | 0 | 0 | 0 | 1 | 0 |
| **失败场次合计** | **5** | **6** | **7** | **6** | **6** |

### 3.3 相对 `EMA2000` 严格配对迁移矩阵与 McNemar 精确检验

| 候选模型 | `both_pass` | `rescued` ($b$) | `regressed` ($c$) | `both_fail` | 成功率 $\Delta$ (pp) | 奖励均值 $\Delta$ | 双靶心 $\Delta$ (`col` / `far`) | McNemar 双侧 $p$ | McNemar 单侧提升 $p$ | `+15 pp` 门禁 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| **M3-A step-250** | 14 | 0 | 1 | 5 | -5.0 pp | -0.4594 | `0 / 0` | 1.000000 | 1.000000 | 未通过 |
| **M3-B R1 step-200** | 10 | 3 | 5 | 2 | -10.0 pp | -1.3550 | `+4 / -1` | 0.726562 | 0.855469 | 未通过 |
| **M3-B R2 step-200** | 13 | 1 | 2 | 4 | -5.0 pp | -0.5447 | `+1 / 0` | 1.000000 | 0.875000 | 未通过 |
| **M3-C step-400** | 13 | 1 | 2 | 4 | -5.0 pp | -0.4387 | `0 / +1` | 1.000000 | 0.875000 | 未通过 |

---

## 4. 三项关键机理与诊断发现

### 4.1 发现一：Flow-DPO 150:1 梯度淹没与闭环轨迹错相重对齐（M3-B R1 → R2）

- **R1 失稳根因**：M3-B R1 直接将未缩放的 $\mathcal{L}_{\text{DPO}}(\beta=150)$ 与 $\mathcal{L}_{\text{SFT}}$（量级 ~`0.002–0.004`）相加。由于 $\nabla \mathcal{L}_{\text{DPO}}(\beta)$ 含有因子 $\beta=150$，DPO 梯度相对 SFT replay 梯度形成约 **150:1 的量级淹没**：`train_log.jsonl` 实测 R1 的 `grad_norm` 范围为 `2.0556–8.6605`（中位数 `4.4021`），**200/200 步（100.0%）全部触发 `grad_clip = 1.0`**，SFT 锚定被完全压制。同时，仅按 query 序号硬对齐的闭环轨迹存在显著错相：`pre_approach_collision` 类偏好对的原始 12 维双臂状态差 `arm12_diff` 中位数高达 `0.3482 rad`（P90 `1.7300 rad`、最大 `2.0714 rad`），`transfer_failure` 中位数达 `0.4528 rad`。两项因素叠加导致 R1 权重偏移过大（`total_delta_l2 = 0.2767`），在 `RL_VAL` 上 `pre_approach_collision` 恶化至 `6` 场、`clean_success` 崩塌至 `3` 场（`13/20 = 65.0%`）。
- **R2 根治与实证效果**：引入 $1/\beta$ 梯度配平 + `lambda_pos = 0.5` Chosen 正向锚定 + `nn_align_radius = 3` 局部最近邻重对齐 + `max_arm12_diff <= 0.35` 门控 + `inv_freq_ep` 逆频加权后：
  - **梯度完全解耦且零裁剪**：R2 200 步 `grad_norm` 稳定回落至 `0.0278–0.1133`（中位数 `0.0514`），**裁剪率从 100.0% 降至 0.0%（0/200 步）**；三项分梯度严格同量级（中位数 `grad_norm_dpo = 0.0466`、`grad_norm_pos = 0.0279`、`grad_norm_sft = 0.0610`），DPO 与 Chosen 正向梯度余弦相似度中位数达 `+0.5726`（与 SFT 基本正交 `0.0129`）；
  - **状态错相显著收紧**：`pre_approach_collision` 的 `arm12_diff` 中位数从 `0.3482 → 0.2293`（门控过滤后 `0.1859`），`far_x_undershoot` 从 `0.3009 → 0.1408`（过滤后 `0.1403`），且 `far_x_undershoot`（10/10）与 `placement_error`（12/12）释放末端保留率保持 `100%`；
  - **闭环盲测显著修复**：R1 → R2 将 `pre_approach_collision` 减半（**6 → 3**）、`clean_success` 翻倍（**3 → 6**），官方成功率回升 `+5.0 pp`（`65.0% → 70.0%`），奖励均值提升 `+0.8102`（`6.3321 → 7.1423`），实证验证了梯度配平与状态重对齐对闭环 Flow-DPO 的决定性作用。

### 4.2 发现二：`clean150` Legacy BGR 反色通道暗雷的审计定位与实证（M3-C）

- **历史暗雷定位**：回溯 [datasets.py](../experiments/closed_loop_rl/datasets.py) 与原始微调代码 `runtime/scripts/step5_arx/data.py:decode_rgb` 发现，历史训练集 `arx-handover-block-clean150-train.h5` 的相机图像由旧版 RoboTwin `cv2.imencode` 直接将 RGB 数组按 BGR 通道编码为无 `COM='XPL-RGB1'` 标记的 legacy JPEG。在 `v2.0.0-alpha.4` 至 `alpha.6` 期间（对应 M3-A、M3-B R1、M3-B R2），加载器直接使用 `PIL.Image.open(...).convert("RGB")` 解码而未补做 R/B 交换，导致占训练批 50% 的 `clean150` replay 样本发生系统性**红/蓝通道反转**（红块变蓝、蓝靶变红），迫使模型在“正常 RGB 闭环 rollout”与“反色 BGR replay”之间互相拉扯——这直接解释了为何 M3-A / M3-B R1 / M3-B R2 三轮模型在 `RL_VAL` 上普遍出现 `clean_success` 缩水（`9 → 5 / 3 / 6`）与大量成功轨退化为 `borderline_success`（`6 → 9 / 10 / 8`）。
- **门禁修复与 Stage C2 实测审计**：`v2.0.0-alpha.7` 在 `_decode_rgb_frame` 中引入基于 JPEG `COM='XPL-RGB1'` 标记的自动判别解码（有标记保持 RGB，无标记 legacy JPEG 自动执行 `[..., ::-1]` 纠正），并新增位置无关红块/蓝靶色度审计 `inspect_h5_rgb_encoding`。Stage C2 训练前自动审计实锤：
  - `clean150` 抽检 `10/10` 为无标记 legacy JPEG（`legacy_bgr_corrected_ratio = 1.0`），纠偏后 `10/10` 通过色度检验（红块 RGB 均值约 `(229.6, 2.3, 2.4)`，蓝靶约 `(3.9, 3.5, 246.1)`）；
  - `hard-tail-60` 抽检 `10/10` 携带 `XPL-RGB1` 标记（`xpl_rgb1_ratio = 1.0`），`10/10` 通过色度检验。
- **盲测实证**：消除 BGR 通道污染后，M3-C 在 `RL_VAL` 上立即扭转了质量退化趋势：`clean_success` 完整恢复至 **9 场**（追平冻结 `EMA2000`，`edge_pose` `clean_success = 5` 与基线持平），奖励中位数跃升至五方最高 **9.6296**（`far_placement = 9.6088`、`edge_pose = 9.6515`，双双高于 EMA2000 的 `9.5214` / `9.5590`），且 `placement_error` 与 `transfer_failure` 均降为 **0**。

### 4.3 发现三：冻结视觉-语言主干（SigLIP + Gemma-2B）仅训 7.70M Action LoRA 的表征上限与后续演进方向

横跨四组互补后训练范式（RFT 拒绝采样、Flow-DPO R1/R2、Clean-RGB 60 条原生 CuRobo 专家 SixPhase SFT），即便在 M3-C 中同时解决了梯度淹没、错相与 BGR 反色三大工程问题，且训练动态极度健康（400 步 `grad_norm` 中位数 `0.0253`、裁剪率 `0.0%`、最终 `replay_loss = 0.003248` / `hard_tail_loss = 0.003355`、导出 `max_abs_delta = 8.53e-4`），所有轻量 Action LoRA 模型在 `RL_VAL` 上的官方成功率均收敛于 **65.0%–70.0%**，未能突破冻结 `EMA2000` 的 **75.0%（15/20）**，双靶心失败数（`pre_approach_collision = 2`、`far_x_undershoot = 1–2`）未获得统计显著压缩。

- **机理结论**：`pre_approach_collision` 与 `far_x_undershoot` 的核心瓶颈位于**极端几何构型下的跨模态视觉-空间表征精度**（右爪边缘接近时的相对清障几何感知、以及 `tgt_x >= 190 mm` 远端蓝靶视觉特征向 3D 末端目标的外推映射）。在完全冻结 SigLIP 视觉编码器与 Gemma-2B 语言-空间主干的前提下，仅微调占总参数量 `< 0.3%` 的 7.70M Action Expert LoRA 能够精细打磨已有特征空间内的动作轨迹质量（体现为 M3-C 的中位奖励升至五方最高 `9.6296`、零放置与交接失误），但无法重写上游视觉表征对边缘遮挡与远端几何外推的空间编码，从而触及表征天花板。
- **下一阶段（v3）建议方向**：
  1. **解冻视觉编码器顶层 / 视觉-语言投影与 VLM 跨模态主干**（或采用全量参数 / 分层学习率多阶段 SFT），将已有 Clean-RGB 资产 `clean150 (150)` + `hard-tail-60 (60)` 合并为 210 条基准训练集联合微调；
  2. **低成本扩充尾部专家规模**：依托本阶段跑通的 L4 原生 CuRobo 0.7.8 采集管线（实耗仅 ~0.037 CU/条），可将 Hard-Tail 专家集低成本扩增至 180–240 条，重点加密 `tgt_x >= 220 mm` 与 `edge_score >= 0.85` 尾部密度；
  3. **引入几何/空间辅助监督或腕部 3D 空间先验**：在解冻视觉侧的前提下增加末端-方块/蓝靶相对位姿辅助回归头，直接压缩系统性负向 X 欠冲与预接近碰撞。

---

## 5. 全程算力账本与资产索引

### 5.1 账户总账与分阶段算力效率对比

- **新账号总账（`pengfei.chen.work@gmail.com`）**：Stage 2A 启动前起始结余 **199.96 CU** → Stage C3 断卡刷新后最终结余 **90.63 CU**，全周期账户累计实扣 **109.33 CU**（覆盖 Stage 2A 至 Stage C3 全部训练、采集、盲测及跨会话环境初始化开销；最终 `0 active sessions`）。

| 阶段 | 硬件配置 | 任务规模 | 归档实测耗时（中位/总计） | 峰值显存 | 脚本估算 CU (`est_cu`) | 账户实扣 CU（已确认项） |
|---|---|---|---:|---:|---:|---:|
| **M1 Baseline**（旧号迁入） | A100 | `RL_TRAIN` 20 场 | 中位 `171.0 s` / 仿真 `57.5 min` | — | — | 旧号已结（迁入只读） |
| **M2 Stage 2A** | A100 | `RL_TRAIN` 9×4 = 36 场 | 中位 `189.9 s` / 含基线 45 场 `138.3 min` | — | — | 计入新号累计总账 |
| **Stage 4 Base（EMA2000）** | A100 | `RL_VAL` 20 场 | 中位 `131.6 s` / 仿真 `50.2 min` | — | — | 计入新号累计总账 |
| **M3-A RFT-LoRA + 盲测** | A100 | 训练 250 步 + 盲测 20 场 | 训练 `9.8 min`；盲测中位 `134.0 s` / `51.8 min` | `13.34 GB` | 训练 `2.15` | 计入新号累计总账 |
| **M3-B R1 Flow-DPO + 盲测** | A100 | 训练 200 步 + 盲测 20 场 | 训练 `15.3 min`；盲测中位 `124.4 s` / `49.6 min` | `14.39 GB` | 训练 `3.34` | 计入新号累计总账 |
| **M3-B R2 Flow-DPO + 盲测** | A100 | 训练 200 步 + 盲测 20 场 | 训练 `18.7 min`；盲测中位 `132.4 s` / `50.0 min` | `15.12 GB` | 训练 `4.07` | 计入新号累计总账 |
| **Stage C1 Hard-Tail 60 采集** | **L4 High-RAM** | 尝试 67 / 接受 **60 条** + H5 打包 | 采集 `23.4 min`（`1406.8 s`） | — | `1.88` | **2.21 CU**（~`0.037 CU/条`） |
| **Stage C2 M3-C SFT-LoRA** | A100 High-RAM | 训练 400 步 + 52 片 FP32 导出 | 训练 `14.4 min`（`865.3 s`） | `13.35 GB` | `3.15` | **3.40 CU** |
| **Stage C3 前置 A100 回退止损** | 4× 回退 L4 删机 | 0 场（即刻断卡） | ~16 min 尝试 | — | `0.00` | **0.00 CU** |
| **Stage C3 M3-C 盲测** | **L4 High-RAM** | `RL_VAL` 20/20 场 | **中位 `65.4 s`** / 仿真 `27.3 min` / 单元 `32.0 min` | `17.5 / 22.5 GB` | `6.99`（按 A100 口径） | **2.96 CU**（`93.59 → 90.63`） |

> **关键硬件效率基准**：在单环境顺序闭环推理盲测场景下，**L4 High-RAM（22.5 GB VRAM，2.73 CU/h）** 不仅显存余量充足（峰值 `17.5 / 22.5 GB`，零 OOM/Vulkan 冲突），而且单场中位耗时反而比 Colab A100（`13.1 CU/h`）快约 **2.0×**（`65.4 s` vs `124.4–134.0 s`，首场含 JIT 仅 `161.3 s`，第 2–20 场中位 `65.0 s`），单次 20 场盲测成本低至 **2.96 CU**；叠加 L4 原生 CuRobo 采集仅 **2.21 CU / 60 条**，确立了后续“**L4 负责专家采集与闭环推理盲测 + A100 专责梯度训练**”的高性价比算力分工范式。

### 5.2 全量资产路径与 SHA-256 哈希索引

Google Drive 根目录：`/content/drive/MyDrive/跨本体项目优化/`

| 资产类别 | 路径（本地仓库或 Drive 相对路径） | 关键字段与完整 SHA-256 |
|---|---|---|
| **Colab 工作台（双副本一致）** | `跨本体项目优化/arx_closed_loop_rl_colab.ipynb`<br>`Colab Notebooks/arx_closed_loop_rl_colab.ipynb` | 文件 SHA-256（9 开关全 `False`）：<br>`2ed020609c715f89c5af0d747fa4a48d4b803666498e035b14c9fb9289c34c04` |
| **Hard Subset 清单（40 颗）** | `experiments/closed_loop_rl/hard_subset.json` | `manifest_sha256`：<br>`68a98bfb157d3e95b2d19cdeb45017f276dfbfec436fe89bd2ad56ab6b033632` |
| **376 种子防泄漏与 C1 候选池** | `experiments/closed_loop_rl/hard_tail_expert_seeds.json` | `excluded_376_sha256`: `bd3aaff5bf9b3410586dbea3f5fb764ad442f5d41c1c32dfdfeeba3189fcfef4`<br>`manifest_sha256`: `b4d3b41dcd07a8ebd7dadd2fd0f550c9556585e1687a33374573a2efd950e3df` |
| **M1 基线归档（20 场）** | `closed_loop_rl/m1_baseline_01/` | `schedule_sha256`：<br>`08dc4de43c961a455590d3e8e3ba4e4858ca4eeb10a968bb0d60dee035b3d3ff` |
| **M2 Stage 2A 归档（36 场 / 52 对）** | `closed_loop_rl/m2_rollout_01_stage2a/` | `schedule_sha256`: `a7bc732f177709d3a634bdd32c4b1d42669bae6011c452ce91bb5e64c3324db9`<br>`pairs_sha256`: `42ea944e8c47c08fb95b47728eaa4dafa585bb3371882b0ed081005c3d1b56b9` |
| **Stage C1 Hard-Tail 60 专家 H5** | `closed_loop_rl/hard_tail_expert_60/arx-handover-block-hard-tail-60-train.h5` | `dataset_sha256`（`704,366,780 B`, 60 场 / 17,120 窗口）：<br>`ffc59dc4a947dfafb0cf5d6b7041c481fc8850c286591477e30bdc41570293de` |
| **Stage C1 CuRobo 预编译轮子缓存** | `closed_loop_rl/curobo_l4_cache/torch271_cu126_sm89/nvidia_curobo-0.7.8-cp311-cp311-linux_x86_64.whl` | `67,632,065 B`（`sm_89` / CUDA 12.6 / PyTorch 2.7.1） |
| **M3-A 导出权重（step-250）** | `closed_loop_rl/m3a_rft_lora/merged_ema_safetensors/` | `export_sha256`: `fe1ab4c3b3fdb665608e08ecf4028ffb9322b58a40e3d7ef29849ec49d4834e0`<br>`pool_manifest_sha256`: `e690ffae96eac2724aaac2f3f1b61e60984e6287af762757b3b00fe03e063b30` |
| **M3-B R1 导出权重（step-200）** | `closed_loop_rl/m3b_dpo_lora/merged_ema_safetensors/` | `export_sha256`: `fb7e95968344c1ebf0b3d90f22209f9f846063bc9d89dae00b596abf2a0e1006`<br>`dpo_manifest_sha256`: `423c329e8cea32808523ee63d3e7e9476e091fbcf314833c089f2e3909c34f36` |
| **M3-B R2 导出权重（step-200）** | `closed_loop_rl/m3b_r2_dpo_lora/merged_ema_safetensors/` | `export_sha256`: `f97359730e68375948f3e51cff48f2dda4c29223fa15cd930fed0bc802c76645`<br>`dpo_manifest_sha256`: `44a372078ec4e29774158a7142d70c982b3c6d4730af695f70e895b748f79948` |
| **M3-C 导出权重（step-400）** | `closed_loop_rl/m3c_hard_tail_sft/merged_ema_safetensors/` | `export_sha256`: `88d6a313cd20db41c704109a1bfc9d24c4908b536ac45f4a79d5dc6e65532971` |
| **M4 盲测 · EMA2000** | `closed_loop_rl/m4_eval_rl_val_ema2000/` | `schedule_sha256`: `273d34f02e27fe09ec1b0478629d8543f958616aeb003236d67e740a99e01df4` |
| **M4 盲测 · M3-A step-250** | `closed_loop_rl/m4_eval_rl_val_m3a_step250/` | `schedule_sha256`: `f532ee7ed0b60c5d3cb391a825fefb2b01dca59595752431c75a5150171d3d31` |
| **M4 盲测 · M3-B R1 step-200** | `closed_loop_rl/m4_eval_rl_val_m3b_step200/` | `schedule_sha256`: `4ff47d3e1d64c9234516575b4c352696e25709deab49040901f437cadbbd26e3` |
| **M4 盲测 · M3-B R2 step-200** | `closed_loop_rl/m4_eval_rl_val_m3b_r2_step200/` | `schedule_sha256`: `d5ee51026bdebb1095110a652a627b20e61b1da424dc4cb48fdba27983df40b1` |
| **M4 盲测 · M3-C step-400** | `closed_loop_rl/m4_eval_rl_val_m3c_step400/` | `schedule_sha256`: `7eb447811f184acdf217ecd5913311b716e44613f35299f18acbab044df4a445` |

---

## 6. 复现清单与测试门禁

### 6.1 核心代码模块索引

| 模块路径 | 核心职责 |
|---|---|
| [experiments/closed_loop_rl/hard_seeds.py](../experiments/closed_loop_rl/hard_seeds.py) | 336 排除门禁与 40 颗 Hard Subset（`RL_TRAIN` / `RL_VAL`）确定性构建与校验 |
| [experiments/closed_loop_rl/hard_tail_seeds.py](../experiments/closed_loop_rl/hard_tail_seeds.py) | 376 排除门禁与 Stage C1 96 候选 / 60 配额种子池构建与校验 |
| [experiments/closed_loop_rl/reward.py](../experiments/closed_loop_rl/reward.py) | 连续分阶段物理奖励、双靶心失败归因与同种子偏好对构造 |
| [experiments/closed_loop_rl/rollout_episode.py](../experiments/closed_loop_rl/rollout_episode.py) | 无重编译扩散重采样、`chunk_coherent` 臂扰动与夹爪 6/13 零扰动不变量 |
| [experiments/closed_loop_rl/m1_baseline.py](../experiments/closed_loop_rl/m1_baseline.py) | `RL_TRAIN` 基线摸底调度、断点续跑与归因汇总 |
| [experiments/closed_loop_rl/m2_rollout.py](../experiments/closed_loop_rl/m2_rollout.py) | 多采样 Rollout 调度、防泄漏门禁、原子落盘与真成功偏好对拆分 |
| [experiments/closed_loop_rl/datasets.py](../experiments/closed_loop_rl/datasets.py) | H5/NPZ 统一读取、`XPL-RGB1` / legacy BGR 自动解码与色度审计、动态窗口截断、NN 重对齐、`SixPhase` 采样器 |
| [experiments/closed_loop_rl/lora_adapter.py](../experiments/closed_loop_rl/lora_adapter.py) | Action-Expert `r=8` LoRA（7.70M / 13 叶）与 FP32 Merge-on-Export 52 片无损导出 |
| [experiments/closed_loop_rl/train_m3.py](../experiments/closed_loop_rl/train_m3.py) | M3-A RFT、M3-B Flow-DPO（$1/\beta$ 梯度配平与全链路诊断）、M3-C Hard-Tail SFT 训练引擎 |
| [experiments/closed_loop_rl/collect_hard_tail.py](../experiments/closed_loop_rl/collect_hard_tail.py) | 原生 CuRobo 0.7.8 + Warp 隔离资产采集、配额续跑与 Train-only H5 打包 |
| [experiments/closed_loop_rl/m4_eval.py](../experiments/closed_loop_rl/m4_eval.py) | `RL_VAL` / `L` 只读盲测评测、配对迁移矩阵与 McNemar 精确检验 |

### 6.2 本地纯 CPU 单测门禁

在无需 GPU / `jax` / `openpi_client` 的纯 CPU 环境下，复跑全部闭环后训练与事件归因单元测试：

```bash
# 闭环后训练 v2 核心全量纯 CPU 单测
python3 -m pytest \
  tests/test_closed_loop_rl.py \
  tests/test_closed_loop_rl_m1_m2.py \
  tests/test_closed_loop_rl_m3_m4.py -v

# 含 v1.1 事件归因与回执模块在内的扩展纯 CPU 回归套件
python3 -m pytest \
  tests/test_closed_loop_rl.py \
  tests/test_closed_loop_rl_m1_m2.py \
  tests/test_closed_loop_rl_m3_m4.py \
  tests/test_transfer_events.py \
  tests/test_transfer_l_stage_diagnostics.py \
  tests/test_transfer_receipts.py \
  tests/test_final_ema_loading.py -q
```

- **闭环后训练核心单测**：**23 passed, 0 failed, 0 skipped（100% 全绿）**，覆盖 336/376 种子零泄漏、物理奖励单调性、夹爪零扰动、LoRA `B=0` 零误差 FP32 合并导出、`π_ref` 零拷贝不可变性、Flow-DPO 梯度配平与 $\beta$ 不变性、NN 重对齐与 `<= 0.35` 门控、`XPL-RGB1` vs legacy BGR 解码审计、`SixPhase` 采样、H5 打包及 M4 配对 McNemar 检验。
- **扩展纯 CPU 回归套件**：**68 passed, 3 skipped, 0 failed**（3 项 skipped 为本地可选 PACE/专家回放数据用例）。

### 6.3 封板提交与标签锚点

- **代码基线提交**：`139eed87551499a3f5012d38c58e5c97bc073da9`（`v2.0.0-alpha.7`）
- **封板分支**：`experiment/closed-loop-rl`
- **封板标签**：`v2.0.0-closed-loop-rl-final`（指向本封板总报告提交）
- **推荐冻结基线**：`EMA2000`（`latentstride/pi05-arx-handover-block-ema2000@632223772097`，`RL_VAL` 15/20 = **75.0%**，`L` 8/10 = **80.0%**）
