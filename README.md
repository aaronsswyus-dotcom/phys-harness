# phys-harness

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

`phys-harness` 是一个 **100% 净室独立实现（Clean-Room, Apache 2.0）** 的物理约束确定性 Harness 演化 SDK。面向 Windows 纯 CPU、零 Docker 环境设计，支持以纯 Python 闭环实现：

1. **外环确定性 Harness 递归自演化（Outer-Loop Deterministic Harness RSI）**：在不修改底层世界模型权重的前提下，由受限工具箱驱动 LLM 仅改写外围确定性适配器/求解器编排代码，并经 AST 安全审计、反作弊指纹检测、两段式硬门控验证与零退化 Git 原子回滚严格把关。
2. **内环冻结世界模型（Inner-Loop Frozen World Model）**：通过统一的 `FrozenModelAdapter` 抽象接口与 SHA-256 权重防篡改指纹，兼容本地 CPU 轻量主干与云端 GPU 预训练主干。
3. **快慢双环升级协议（Fast-Slow Escalation Protocol）**：利用零泄露 OOD 回流飞轮与表征健康度检查，区分“外环可修的观测/契约/接口漂移”与“需要内环慢速重训的深层物理动力学缺失”，仅在满足严苛条件时签发结构化 `EscalationTicket`。

---

## 核心架构

```mermaid
flowchart TD
    subgraph FastLoop["外环快循环：确定性 Harness RSI (Outer Loop)"]
        Evolver["OpenAICompatEvolver\n+ WorkspaceToolBox (Pure Python)"]
        Audit["HarnessAuditor\nAST 白名单 + 反作弊扫描 + 合成契约自检"]
        Verifier["TwoStageHardGateVerifier\n两段式硬门控: 全过 [0.90, 1.00] / 失败 <= 0.20"]
        GitGate["WorkspaceGitGate\n零退化判定 + 历史保留式原子回滚\n(evo-N / rejected-evo-N)"]

        Evolver -->|"候选 harness.py 补丁"| Audit
        Audit -->|"审计与契约通过"| Verifier
        Verifier -->|"EvalReport (ID / Train / OOD)"| GitGate
        GitGate -->|"Accept (evo-N) 或 Reject+Rollback"| Evolver
    end

    subgraph InnerModel["内环冻结世界模型 (Inner Frozen Backbone)"]
        Adapter["FrozenModelAdapter\nmodel_id / predict() / weight_fingerprint()"]
        LocalCPU["本地 CPU 轻量模型\n(如冻结 JEPA + SADL)"]
        CloudGPU["云端 GPU 预训练主干\n(如 ViT / V-JEPA 适配器)"]
        Adapter --- LocalCPU
        Adapter --- CloudGPU
    end

    Verifier <-->|"只读推理 + SHA-256 指纹校验"| Adapter

    subgraph SlowProtocol["飞轮与快慢双环升级协议 (Flywheel & Escalation)"]
        Flywheel["FlywheelController\n零 Hold-out 泄露校验 + 静态饱和检测"]
        Decision{"饱和且安全门控全过\n且表征未坍缩 (eRank 健康)\n但 OOD 动力学误差仍超限?"}
        Ticket["签发 EscalationTicket (JSON)\n附清洗后的 OOD 样本 ID 与建议动作"]
        StayOuter["保持外环 Harness 修复\n不触发内环重训"]

        GitGate -->|"每轮评估报告"| Flywheel
        Flywheel --> Decision
        Decision -->|"Yes"| Ticket
        Decision -->|"No (安全未过或前端表征坍缩)"| StayOuter
        StayOuter --> Evolver
    end
```

---

## 模块概览 (`phys_harness/`)

| 模块 | 职责 |
| :--- | :--- |
| `phys_harness/protocol.py` | 核心数据契约（`GateCheckResult`、`EvalSampleResult`、`EvalReport`、`EscalationTicket`）及 `FrozenModelAdapter`（含 SHA-256 权重防篡改指纹）。 |
| `phys_harness/verifier.py` | `TwoStageHardGateVerifier`：串联硬门控全过时映射 `[0.90, 1.00]`，任一硬门控失败时严格封顶 `<= 0.20`，消除假高分。 |
| `phys_harness/audit.py` | `HarnessAuditor`：AST 危险导入/调用拦截、受保护样本 ID 反作弊扫描、无真实数据集依赖的合成契约自检。 |
| `phys_harness/gate_git.py` | `should_accept_candidate` 零退化门控与 `WorkspaceGitGate` 历史保留式 Git 原子回滚（保留 `rejected-evo-N` 审计标签并 100% 恢复 `pre-evo-N`）。 |
| `phys_harness/evolver.py` | `WorkspaceToolBox`（禁路径穿越、无 `bash`、精确唯一子串 patch）与 `OpenAICompatEvolver`（OpenAI 兼容 Tool Calling 与 Token 统计）。 |
| `phys_harness/flywheel.py` | `FlywheelController`：Hold-out 零泄露回流校验、饱和检测与快慢双环 `EscalationTicket` 签发器。 |

---

## 赛道演进路线图 (`tracks/`)

- **Track 1 (`tracks/track1_nuscenes_calib`)**：Phase 2 将接入 `nuScenes-mini` 真实多相机/LiDAR 外参标定任务，以确定性外环编排 PnP / 几何一致性 / 重投影残差硬门控与工业求解器。
- **Track 2 (`tracks/track2_world_model_ood`)**：Phase 3 将在本地 CPU 跑通冻结 JEPA+SADL 主干与真实 LLM 外环闭环，验证“观测/表征坍缩型 OOD（外环吸收）”与“物理动力学偏移 OOD（签发 `EscalationTicket`）”双路径，并通过 `FrozenModelAdapter` 预留云端 GPU 预训练主干（ViT / V-JEPA）接入接口。

---

## 快速验证（Windows PowerShell / 纯 CPU / 零 API）

```powershell
$env:PYTHONUTF8 = "1"
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\ruff.exe check phys_harness tests
.\.venv\Scripts\pytest.exe -v
```

---

## 许可协议

本项目采用 [Apache License 2.0](LICENSE) 开源许可，所有代码均为净室独立编写。
