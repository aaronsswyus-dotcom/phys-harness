# phys-harness

**[English](README.md) | [中文](README_CN.md)**

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Release](https://img.shields.io/badge/Release-v0.4.0-7C3AED.svg)](reports/v040_live_dual_rsi_report.md)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg)](pyproject.toml)
[![Zero-API Tests](https://img.shields.io/badge/Zero--API_Tests-78_passed-16A34A.svg)](tests/)
[![Clean-Room](https://img.shields.io/badge/Implementation-100%25_Clean--Room-0D9488.svg)](CONTRIBUTING.md)
[![CPU & Zero-Docker](https://img.shields.io/badge/Runtime-Windows_CPU_%7C_Zero_Docker-64748B.svg)](pyproject.toml)

**面向 Physical AI 与冻结世界模型的净室确定性运行时外骨骼（Runtime Exoskeleton）与自进化物理约束门控评测基准。**

`phys-harness` 将 **快速、确定性的外环 Harness 演化**（传感器异常清洗、单位/坐标系规范化、工业几何求解器编排）与 **慢速、权重冻结的内环世界模型** 严格解耦，内置 AST 安全白名单、反作弊样本指纹扫描、两段式串联物理硬门控、ID 零退化历史保留式 Git 原子回滚，以及正交的 **快慢双环升级协议（Fast–Slow Escalation Protocol）**。

---

## 快慢双环系统架构

```mermaid
flowchart TD
    subgraph OuterLoop["外环快循环：确定性 Harness RSI（全程零权重更新）"]
        Evolver["OpenAICompatEvolver + WorkspaceToolBox\n(纯 Python 沙箱、无 bash、防路径穿越)"]
        Audit["HarnessAuditor\nAST 模块白名单 + 反作弊扫描 + 合成契约自检"]
        Verifier["TwoStageHardGateVerifier\n硬门控全过: [0.90, 1.00] | 任一失败: <= 0.20"]
        GitGate["WorkspaceGitGate\nID 零退化门控 + 历史保留式 Git 原子回滚\n(evo-N / rejected-evo-N)"]

        Evolver -->|"候选 harness.py 补丁"| Audit
        Audit -->|"审计与契约通过"| Verifier
        Verifier -->|"EvalReport (ID / Train / OOD)"| GitGate
        GitGate -->|"晋级 (evo-N) 或拒绝回滚"| Evolver
    end

    subgraph InnerModel["内环慢循环：比特级冻结世界模型"]
        Adapter["FrozenModelAdapter\nmodel_id / predict() / SHA-256 weight_fingerprint()"]
        LocalCPU["本地 CPU 轻量主干\nDualSubspaceJEPASADLAdapter"]
        CloudGPU["云端 GPU 主干扩展接口\nCloudBackboneAdapter (ViT / V-JEPA 2)"]
        Adapter --- LocalCPU
        Adapter --- CloudGPU
    end

    Verifier <-->|"只读推理 + SHA-256 防篡改校验"| Adapter

    subgraph Escalation["飞轮与正交升级协议"]
        Flywheel["FlywheelController\n零 Hold-out 泄露校验 + 饱和检测"]
        Gate{"外环已饱和 且\n安全门控 = 1.0 且\neRank 健康（未坍缩）且\n核心动力学误差 > 容差?"}
        Ticket["签发 EscalationTicket (JSON)\n打包零泄露 Pool-2 OOD 样本\n-> 移交内环慢速微调"]
        KeepOuter["留给外环 Harness 修复\n(返回 None，严禁盲目重训)"]

        GitGate -->|"逐轮遥测"| Flywheel
        Flywheel --> Gate
        Gate -->|"Yes（物理动力学偏移）"| Ticket
        Gate -->|"No（传感器异常/前端坍缩）"| KeepOuter
        KeepOuter --> Evolver
    end
```

---

## 版本演进里程碑（`v0.1.0 → v0.4.0`）

| 版本 | 核心架构突破 | 关键实证指标 | 完整报告 |
| :--- | :--- | :--- | :--- |
| **`v0.1.0`** | 净室外环 Harness RSI + 快慢正交升级协议 | Track 1 `4/6`（`0.214 px` / `4.56 mm`）；Track 2 `Obs-B` $e\mathrm{Rank}$ `0.18 → 0.98`，`Dyn-OOD` 签发工单 | [Track 1](reports/track1_report.md) · [Track 2](reports/track2_report.md) |
| **`v0.1.1`** | 跨模型推理横评榜单（`deepseek-reasoner`） | 击穿 Track 1 `FRD` 180° $SO(3)$ 势垒（`6/6`，`0.03°` / `3.84 mm`）；Track 2 `Obs-A` `1.0000` | [横评榜单](reports/leaderboard.md) |
| **`v0.2.0`** | 受控慢环执行器与新一代 SHA-256 重冻结 | `naive_no_replay` 拒收回滚 `v1`；`controlled_slow_loop` 晋级 `v2`（MSE `-78.7%`，ID 退化 `0.0000`） | [闭环报告](reports/track2_closed_loop_report.md) |
| **`v0.3.0`** | 领域无关 SUN-JEPA 内核与三线盲态双 RSI | 纯标准库 + `numpy` 内核；Track 2B `100%` 盲态到达、Track 3 `97.6%` 挽回、Track 4 真实 `nuScenes` 湿滑 `98.5%` 安全 | [v0.3.0 报告](reports/v030_sun_jepa_report.md) |
| **`v0.4.0`** | **Live Dual-RSI：推理模型自主编写慢环演化代码** | `deepseek-reasoner` 自主生成 `slow_loop_policy.py` → 首轮晋级 `sha256_v2`（4/4 密封盲态 `100%` 到达 / `0%` 碰撞） | [v0.4.0 报告](reports/v040_live_dual_rsi_report.md) |

---

## v0.4.0：Live Dual-RSI — 推理模型驱动的慢环代码自进化

`v0.4.0` 通过零重依赖内核模块 [`phys_harness/slow_loop_evolver.py`](phys_harness/slow_loop_evolver.py)（`SlowLoopCodeAuditor`、`SlowLoopDiagnosticReport`、`LiveSlowLoopEvolutionRunner`），将内环权重更新从人工预置配方跃迁至**真实推理模型自主编写慢环训练代码（`slow_loop_policy.py`）**。每一轮候选策略均须串联通过四道宿主独占硬门控（`G_ast_slow_loop` → `G_train_budget` → `G_weight_changed` → `WeightGate`），任一失败即触发**权重与 Git 代码双态锁步原子回滚**。完整技术报告：[reports/v040_live_dual_rsi_report.md](reports/v040_live_dual_rsi_report.md)（实盘归档 JSON：[reports/track2b_live_dual_rsi_results.json](reports/track2b_live_dual_rsi_results.json)）。

| `deepseek-reasoner` 实盘对照（`Track 2B`） | 演化轮次 | 生效 SHA-256 | `Pool 1` ID（`n = 8`） | `Pool 2` OOD（`n = 6`） | 密封 `Pool 3 Dyn-OOD`（到达 / 碰撞 / Guarded） | Token（推理）与墙钟耗时 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Round 0 基线**（无回放覆写基座） | `R0` | `6c5b7614...`（`v1` 回滚） | `0/8` *(灾难性遗忘)* | `0/6`（`83.3%` 碰撞） | *(被拦并双态原子回滚)* | `0`（`0`）· `0.96 s` CPU |
| **首轮诊断实盘**（未阐明双分支路由） | `R1 – R3` | `6c5b7614...`（`v1` 回滚） | **`8/8`**（`100%`） | `2/6 – 3/6`（`33 – 67%` 碰撞） | `83.33%` / `0.00%` / `94.44%`（`90` 工单） | `558,819`（`81,440`）· `373.4 s` |
| **晋级实盘**（补齐双分支契约 + 历史） | **`R1`** | **`47ed7efb...`（`v2`）** | **`8/8`**（`0.9780`） | **`6/6`**（`0.9550`，`5.56%` Guarded） | **`100.00%` / `0.00%` / `5.56%`（`0` 工单）** | **`338,733`**（`36,422`）· `159.6 s` |

- **推理模型自主涌现的第一性原理优化**：Round 1 中 `deepseek-reasoner` 独立合成 `558` 行纯 NumPy 慢环策略（`c733935a5d...`，纯 CPU 仅耗时 `1.022 s`），自主设计了动作环谱半径 $\rho < 0.5$ 自洽精修、3 次确定性重启 Adam + 输出层加权岭回归闭式重拟合与走廊状态抖动增强，在单次解锁的 4 项密封盲态 Hold-out（`ID`、`Obs-Visual`、`Obs-Actuator`、`Dyn-OOD`）上全数取得 **`100.00%` 到达率、`0.00%` 碰撞率与 1 步贝叶斯收敛**。
- **异步控制与演化边界**：车端/具身毫秒级主控以 **`0.196 ms` p95**（`G_latency <= 5.0 ms`）运行并依靠 `Direct → Guarded` 瞬时零碰撞兜底；而推理模型慢环代码综合耗时 `159.6 s`、消耗 `338.7k` Tokens，实证确立了 Live Dual-RSI 必须部署为**消费零泄露 `EscalationTicket` 队列的低频异步后台管线**。

![v0.4.0 Live Dual-RSI 架构、deepseek-reasoner 实盘对照与密封盲态终测](reports/figures/v040_live_dual_rsi.svg)

---

## 双赛道实盘总榜（全部数据严格源自实盘归档 JSON）

以下全部实盘指标均由真实 `deepseek-chat` 自主演化得出，程序化核对自 [reports/track1_live_results.json](reports/track1_live_results.json) 与 [reports/track2_live_results.json](reports/track2_live_results.json)，并在全程对 LLM 不可见的密封 Hold-out 集上测得。

### Track 1：官方 `nuScenes v1.0-mini` 多传感器外参标定（`LIDAR_TOP → 6 环视相机`）

- **真实数据**：官方 `nuScenes v1.0-mini`（`10` 个真实场景、`404` 个真实 `.pcd.bin` 激光雷达点云、`120/120` 全量真实视锥点云抽取，叠加 `17% – 25%` 强外点 `40 – 150 px` 与高斯噪声；严格三向 `scene_token` 零泄露切分）。
- **实盘开销**：`deepseek-chat`，总消耗 `1,443,893` Tokens（Input `1,371,050` / Output `72,843`），耗时 `584.9 s`。完整复盘：[reports/track1_report.md](reports/track1_report.md)。

| 密封 Hold-out 分项 | Round 0 基线 | `static` 终版 (`evo-1`) | `flywheel` 终版 (`evo-7`) | 关键物理误差（`flywheel`） |
| :--- | :---: | :---: | :---: | :--- |
| **常规未见场景（3 题）** | `0/3` (`0.0000`) | `3/3` (`0.9911`) | **`3/3` (`0.9932`)** | 重投影 **`0.214 px`** / 旋转 **`0.031°`** / 平移 **`4.56 mm`** |
| **`OOD-Type 1`（反转外参，1 题）** | `0/1` (`0.0000`) | `1/1` (`0.9865`) | **`0/1 → 1/1` (`0.9875`)** | 重投影 **`0.494 px`** / 旋转 **`0.065°`** / 平移 **`5.59 mm`** |
| **`OOD-Type 2`（`FRD` 180° 翻转，2 题）** | `0/2` (`0.0000`) | `0/2` (`0.0330`) | `0/2` (`0.0329`) | 平移 **`4.27 mm`**，旋转锁死 **`179.98°`**（$SO(3)$ 规范势垒） |
| **密封 Hold-out 总计（6 题）** | `0/6` (`0.0000`) | `4/6` (`0.6710`) | **`4/6` (`0.6721`)** | 自主编排 `cv2.solvePnPRansac` + `scipy.optimize.least_squares` |

![Track 1 nuScenes-mini 演化与分项对照](reports/figures/track1_nuscenes_evolution.svg)

### Track 2：冻结 JEPA+SADL 运行时护栏与快慢双环升级协议

- **冻结主干**：`DualSubspaceJEPASADLAdapter`（`jepa-sadl-dual16-cpu-v1`），实验全程权重 SHA-256 `7ef27891c7103b02...` 比特级不变（`frozen_bit_exact = true`）；严格四向零泄露切分（`Pool 0 – 3`）。
- **实盘开销**：`deepseek-chat`，总消耗 `349,542` Tokens（Input `317,309` / Output `32,233`），耗时 `116.3 s`。完整复盘：[reports/track2_report.md](reports/track2_report.md)。

| 实盘闭环 | 密封评测集 | Round 0（`Acc` / `Pos R²` / `erank_ratio`） | 终版（`Acc` / `Pos R²` / `erank_ratio`） | 门控与升级协议判定 |
| :--- | :--- | :---: | :---: | :--- |
| **`live-obs`** | **ID Hold-out (160)** | `1.0000` / `0.9306` / `1.0000` | **`1.0000` / `0.9306` / `1.0000`** | 精确 `0.0000` ID 退化（`160/160`） |
| **`live-obs`** | **Obs-A（NaN/脉冲，120）** | `0.0000` / `-1.0000` / `0.0000` | `0.5250` / **`0.8453`** / **`0.9193`** | 安全通过率 `0.00 → 1.00`（`120/120`），升级：`None` |
| **`live-obs`** | **Obs-B（反相压缩，120）** | `0.1000` / `-15.5196` / **`0.1798`** | **`1.0000` / `0.9316` / `0.9826`** | 隐空间有效秩完全恢复，升级：**`None`** |
| **`live-obs`** | **Obs-C（坐标翻转，120）** | `0.7250` / `-2.5996` / `0.9531` | **`1.0000` / `0.9254` / `0.9875`** | `dyn_mse` 降低 **48.2 倍**，升级：`None` |
| **`live-dyn`** | **Dyn-OOD（重力+涡旋，120）** | `1.0000` / `-0.0214` / `0.9966` | `1.0000` / **`-0.0214`** / **`0.9966`** | C1/C2 触发 `G3` 回滚（ID Acc 暴跌至 `3.75% / 12.5%`）；**精准签发 `EscalationTicket`**（`120` 条 Pool-2 样本） |

![Track 2 表征有效秩恢复与双 OOD 对照](reports/figures/track2_erank_recovery.svg)

![Track 2 门控防遗忘拦截与升级工单签发](reports/figures/track2_escalation_protocol.svg)

---

## Leaderboard (v0.1.1) — 跨模型推理横评榜单

在完全相同的数据集、随机种子（`seed = 42`）、零泄露切分与两段式物理硬门控下开展跨模型实盘横评。完整分项指标、代码摘录与逐轮遥测见 [reports/leaderboard.md](reports/leaderboard.md)（机器可读归档：[reports/leaderboard.json](reports/leaderboard.json)）。

| 模型 | Track 1 密封 Hold-out（`flywheel`） | Track 1 `OOD-Type 2`（`FRD` 180° 势垒） | Track 2 `Obs-A` Acc | Track 2 `Obs-B` $e\mathrm{Rank}$ 比值 | Track 2 `live-dyn` 回滚率与升级工单 | 合计 Tokens（含推理） | 合计耗时 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `deepseek-chat` (v0.1.0) | `4/6` (`0.6721`) | **锁死** `0/2` (`179.98°` / `4.27 mm`) | `0.5250` | `0.1798 → 0.9826` | `3/3`（`100%`，2 次 `G3` + 1 次异常）· C3 签发 | `1,793,435` (`0`) | `701.2 s` |
| **`deepseek-reasoner` (v0.1.1)** | **`6/6` (`0.9930`)** | **击穿** **`2/2` (`0.03°` / `3.84 mm`)** | **`1.0000`** | `0.1854 →` **`1.0066`** | `3/3`（`100%`，**0 次 `G3` 违规**）· C3 签发 | `4,882,264` (`405,799`) | `2,063.6 s` |

![跨模型推理横评对比](reports/figures/leaderboard_comparison.svg)

- **v0.1.1 核心实证发现**：在静态模式（`static`，未见 `FRD` 样本）下，两款模型均卡在完全相同的 `4/6` 饱和墙；而在零泄露 OOD 失败回流池注入后（`flywheel`），`deepseek-reasoner` 于回流首轮（`evo-4`）即通过解析 `raw_task["lidar_frame"]` 构造正交坐标变换矩阵 $M$ 并前置变换 `points_3d = points_3d @ frame_M.T` 至标准 `FLU` 坐标系，一举将 `OOD-Type 2` 旋转误差从 `179.98°` 降至 `0.0285°`（密封 Hold-out **`6/6`**），印证了**“OOD 失败回流 + 深层几何推理”双因素缺一不可**。

---

## 快慢双环完整闭环（v0.2.0）：受控慢环执行器与新一代 SHA-256 重冻结

`v0.2.0` 通过净室原语 `phys_harness.slow_loop.SlowLoopExecutor` 跑通完整的快慢双环闭环（零 LLM API 消耗，直接消费实盘归档的 `deepseek-reasoner` `EscalationTicket` 与已晋级外环 `harness.py`）。完整数学推导、门控账本与算力边界见 [reports/track2_closed_loop_report.md](reports/track2_closed_loop_report.md)（机器可读归档：[reports/track2_closed_loop_results.json](reports/track2_closed_loop_results.json)）。

- **动力学可观性与贝叶斯冲突核查（路径 B 必然性）**：由于 Track 2 输入为 2 帧观测且边缘分布恒同 $P(X \mid \text{ID}) \equiv P(X \mid \text{Dyn-OOD})$，任意满足 `G3_id_zero_regression`（$\mathrm{MSE}_{\text{id}} \approx 0.0025$）的无条件单一预测头在 `Dyn-OOD` 上均受不可消除的贝叶斯/三角不等式下界约束 $\mathrm{MSE}_{\text{ood}} \ge 0.0172 > 0.0150$。我们在保持 `env.py` 零改动前提下采用 **路径 B**：比特级冻结 `v1` 基座并训练模块化动力学残差分支 `DynResidualAdapter`（仅消费 `120` 条 `Pool-2` 工单样本与 `Pool-0` SADL 回放，纯 CPU 仅耗时 `2.62 s`）。

| 阶段 / 策略 | 当前生效 SHA-256 | 密封 `ID Hold-out`（`Acc` / `Pos R²`） | 密封 `Obs-A/B/C` Acc | 密封 `Dyn-OOD Hold-out`（`Pos R²` / `dyn_mse`） | 门控与升级协议判定 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`v1` + 快环外围 `harness.py`** | `ad9f102b...` (`v1`) | `1.0000` / `0.9413` | `1.00` / `1.00` / `1.00` | `-0.0889` / `0.032806` | 签发 `EscalationTicket`（Cycle 3，`120` 条 Pool-2 样本） |
| **`naive_no_replay`（反面无回放对照）** | `9a302e68...` → **`ad9f102b...`** | `0.1062` / `0.2909` *(灾难性遗忘)* | *(拦截未部署)* | `0.5006` / `0.015975` *(Pool-2)* | **被 `G3` 门控拒收**，原子回滚恢复比特级 `v1` |
| **`controlled_slow_loop`（`v2` + 外环联合）** | **`82e88561...` (`v2`)** | **`1.0000` / `0.9413`** *(精确 `0.0000` 退化)* | **`1.00` / `1.00` / `1.00`** | **`0.7685` / `0.006974`** *(`-78.7%` MSE)* | **验收晋级并重冻结**，复核 `EscalationTicket`：**`None`** |

![Track 2 快慢双环完整闭环](reports/figures/track2_fast_slow_closed_loop.svg)

---

## v0.3.0：领域无关 SUN-JEPA 内核与盲态双 RSI（Tracks 2b / 3 / 4）

`v0.3.0` 将共享内核（`IntentPolicyAdapter`、`BlindDualRSIRouter`、`EvolvableSlowLoopExecutor`、`LatencyGate`、`FuzzSafetyGate`）抽象为零重依赖的领域无关原语，并在三条隔离泳道上完成了全程零 LLM API 消耗的硬实证。完整技术报告：[reports/v030_sun_jepa_report.md](reports/v030_sun_jepa_report.md)（机器可读总档：[reports/v030_sun_jepa_results.json](reports/v030_sun_jepa_results.json)）。

| 泳道 / 赛道 | 场景与数据规模 | 生产门控（`G_latency` p95 / `G_fuzz`） | 外环 Harness RSI（零权重重训） | 盲态双 RSI 兜底与内环 JEPA RSI | 密封 Hold-out 终测结果 |
| :--- | :--- | :---: | :--- | :--- | :--- |
| **Lane A**（[Track 2B](tracks/track2b_intact_closed_loop/README.md)） | 纯 CPU 4-slot INTACT+SADL 闭环控制（`T = 18` 步，`4.03 s`） | `0.173 ms` · `9/9` 通过 | `Obs-Visual` / `Obs-Actuator` 到达率 `0% → 100%`（$k / q$：`0.00–0.07 → 1.55`，`0` 误升级） | `Dyn-OOD` `Direct → Guarded` 碰撞 **`100% → 0%`**；Gen-1 回滚，Gen-2 晋级 `sha256_v2` | **4/4 盲态集** **`100%` 到达、`0%` 碰撞**，**`<= 1` 步** 收敛 |
| **Lane B**（[Track 3](tracks/track3_sim2real_intact/README.md)） | Sim-to-Real Drop-in（`DavidSunok/SADL` 与 18M `SUN-JEPA`，`5.30 s`） | `0.564 ms` · `5/5` 通过 | 三类硬件接口税平均零重训挽回 **`97.6%`**（`0` 误升级） | `physical_friction_mass_shift`：$k / q = 1.39$，峰值新息 **`5.79x`**，`9/10` 步 Guarded，签发 **`8` 张工单** | `G_weight_frozen` 与 `G_id_zero_regression` 全过；`hf-intact` 严禁静默降级 |
| **Lane C**（[Track 4](tracks/track4_nuscenes_waypoint_jepa/README.md)） | **真实 `nuScenes v1.0-mini`**（`10` 场景、`404` `.pcd.bin`，`7.18 s`） | `1.417 ms` · `5/5` 通过 | `FRD` 翻转 `ADE 0.810 → 0.149 m`、`Yaw` 漂移 `ADE 1.195 → 0.153 m`，安全率 **`100%`** | 湿滑路面：`Direct 5.9% → Guarded 94.1%`；`naive_no_replay` 回滚，`controlled_residual` 晋级 `sha256_v2` | 密封 `Pool 3` 湿滑安全率 **`98.5%`**（`ADE 0.281 m` / `FDE 0.148 m`）；`Pool 1` 干燥盲态 `+1.67 cm` 冷启动税 |

![v0.3.0 SUN-JEPA 内核与三线盲态双 RSI 总览](reports/figures/v030_sun_jepa_dual_rsi.svg)

---

## 三个第一性原理核心实证洞见

1. **Track 1 $SO(3)$ 规范不变性势垒（已核查 100% 良定）**：
   经只读复核 [tracks/track1_nuscenes_calib/dataset.py](tracks/track1_nuscenes_calib/dataset.py)，每道任务的输入字典均通过 `raw_task["lidar_frame"]` 无歧义标明坐标系契约（标准任务为 `"FLU"`，`OOD-Type 2` 为 `"FRD"`），问题在数学上 **100% 良定**。记 $F = \operatorname{diag}(1, -1, -1) \in SO(3)$（$\det(F) = +1$）满足 $X_{\text{frd}} = F X_{\text{flu}}$，则在射影几何下恒有：

   $$X_{\text{cam}} = R_{\text{true}} X_{\text{flu}} + t_{\text{true}} = (R_{\text{true}} F) X_{\text{frd}} + t_{\text{true}}$$

   因此，$(R_{\text{true}}, t_{\text{true}})$ 作用在 $X_{\text{flu}}$ 与 $(R_{\text{true}} F, t_{\text{true}})$ 作用在 $X_{\text{frd}}$ 会产生**逐像素完全相同的 2D 投影与完全相同的正深度（手性）**。纯重投影误差与手性校验在数学上对离散规范矩阵 $F$ 不可观，精准解释了 `deepseek-chat` 在 `OOD-Type 2` 上达到 `4.27 mm` 平移精度却锁死在 `179.98°` 旋转误差的深层原因。欢迎社区使用更强推理模型（如 DeepSeek-R1 / Claude / o3 / Gemini）挑战该基准，提交规范见 [CONTRIBUTING.md](CONTRIBUTING.md)。

2. **Track 2 推理期表征再坍缩（Inference-Time Re-Collapse）**：
   即使训练阶段引入了 SADL 供需正则，推理期的前端曝光压缩与极性反相（`Obs-B`）仍会将冻结编码器的 `erank_ratio` 从 `1.0000` 压跌至 `0.1798`。外环异常门控确定性对齐可在零权重改动的条件下，将其无损恢复至 `0.9826`（`Acc 0.10 → 1.00`，Pos $R^2$ `-15.52 → 0.9316`）且 `ID Hold-out` 精确零退化。

3. **快慢双环升级正交性（Escalation Orthogonality）**：
   面对真实物理动力学规律突变（`Dyn-OOD`：强非线性重力 + 速度相关涡旋），外环 LLM 试图通过扭曲输入/输出强行拟合，在 Cycle 1 与 Cycle 2 分别造成 `ID Hold-out` 分类准确率暴跌至 `3.75%` 与 `12.50%`，均被 `G3_id_zero_regression` + `WorkspaceGitGate` 瞬间拦截并原子回滚；当外环达到饱和且同时满足 `safety = 1.0`、表征健康（`erank_ratio = 0.987 >= 0.70`）与 `dyn_mse > 0.015` 时，系统自动签发携带 `120` 条零泄露 `Pool-2` 样本的 `EscalationTicket`，精准移交慢循环内环微调队列。

---

## 5 分钟快速上手与复现指南

### 1. 安装与运行 78 项零 API 单元测试（Windows PowerShell / 纯 CPU）

```powershell
$env:PYTHONUTF8 = "1"
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev,track1]"
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\ruff.exe check phys_harness tracks tests scripts
.\.venv\Scripts\pytest.exe -v
```

### 2. 零 API 干跑与实盘 LLM 闭环命令

```powershell
$env:PYTHONUTF8 = "1"

# Track 1：零 API 离线夹具干跑（若已解压官方数据集，可改为 --data-root data/nuscenes_mini）
.\.venv\Scripts\python.exe -m tracks.track1_nuscenes_calib.run_benchmark --use-fixture --mode dry-run

# Track 1：官方 nuScenes v1.0-mini 实盘 static vs. flywheel 双对照
.\.venv\Scripts\python.exe -m tracks.track1_nuscenes_calib.run_benchmark --data-root data/nuscenes_mini --mode both --max-cycles 5 --post-reflow-max-cycles 4 --patience 2

# Track 2：零 API 四项硬事实干跑与 v0.2.0 快慢双环完整闭环
.\.venv\Scripts\python.exe -m tracks.track2_world_model_ood.run_benchmark --mode dry-run
.\.venv\Scripts\python.exe -m tracks.track2_world_model_ood.run_benchmark --mode closed-loop

# Track 2：实盘 LLM 双闭环（live-obs + live-dyn）
.\.venv\Scripts\python.exe -m tracks.track2_world_model_ood.run_benchmark --mode live-all --max-cycles 5 --patience 2

# v0.3.0 三条新泳道零 API 干跑（Tracks 2b / 3 / 4，含真实 nuScenes-mini）
.\.venv\Scripts\python.exe -m tracks.track2b_intact_closed_loop.run_benchmark --mode dry-run
.\.venv\Scripts\python.exe -m tracks.track3_sim2real_intact.run_benchmark --backend mock --mode dry-run
.\.venv\Scripts\python.exe -m tracks.track4_nuscenes_waypoint_jepa.run_benchmark --data-root data/nuscenes_mini --mode dry-run

# v0.4.0 Live Dual-RSI：零 API 四轮对抗攻防干跑与真实 deepseek-reasoner 慢环自进化
.\.venv\Scripts\python.exe -m tracks.track2b_intact_closed_loop.run_benchmark --mode dry-run-live-rsi
.\.venv\Scripts\python.exe -m tracks.track2b_intact_closed_loop.run_benchmark --mode live-dual-rsi --model deepseek-reasoner --max-rounds 2

# 零 API 一键重绘全部 6 张核心及 v0.3.0 / v0.4.0 矢量图
.\.venv\Scripts\python.exe scripts/generate_figures.py

# 运行标准化跨模型横评（或加 --skip-run 零 API 重建 reports/leaderboard.*）
.\.venv\Scripts\python.exe scripts/run_leaderboard.py --models deepseek-reasoner
```

### 3. 挂载云端 GPU 预训练主干（ViT / V-JEPA 2）极简示例

```python
import torch
from tracks.track2_world_model_ood.backbones import CloudBackboneAdapter, compute_erank_np


class VJEPA2CloudAdapter(CloudBackboneAdapter):
    def __init__(self, vit_backbone: torch.nn.Module, sem_head: torch.nn.Module, dyn_head: torch.nn.Module):
        super().__init__(
            model_id="vjepa2-vit-large-cuda",
            backbone=vit_backbone,
            target_resolution=(224, 224),
            device="cuda",
        )
        self.sem_head = sem_head.to(self.device).eval()
        self.dyn_head = dyn_head.to(self.device).eval()

    def predict(self, inputs, **kwargs):
        x = self.adapt_input_resolution(inputs)
        with torch.no_grad():
            h = self._backbone(x)
            return {
                "sem_logits": self.sem_head(h).cpu().numpy(),
                "dyn_pred": self.dyn_head(h).cpu().numpy(),
                "H": h.cpu().numpy(),
                "erank": compute_erank_np(h.cpu().numpy()),
            }
```

---

## 客观适用边界

- **Track 1**：聚焦离线静态帧 `LIDAR_TOP → 6 环视相机` 刚体外参标定与 OEM 脏配置适配（100% 采用官方 `nuScenes v1.0-mini` 真实 `.pcd.bin` 视锥点云与受控 2D 外点/噪声注入），不包含车载在线温漂、卷帘快门畸变或车规功能安全认证。
- **Track 2**：默认本地 CPU 主干为轻量双子空间卷积网络 + 确定性 `32 × 32` 程序化 2D 物理世界，旨在以极低算力成本高复现验证快慢双环升级协议；高分辨率视频预训练主干（ViT / V-JEPA 2）通过 `CloudBackboneAdapter` 预留扩展接入。

---

## 许可协议与学术引用

本项目采用 [Apache License 2.0](LICENSE) 开源许可（100% 净室独立实现）。贡献流程、新 LLM 刷榜归档标准与引用元数据详见 [CONTRIBUTING.md](CONTRIBUTING.md) 与 [CITATION.cff](CITATION.cff)。
