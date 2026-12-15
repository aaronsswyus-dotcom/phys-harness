# Track 2: 冻结世界模型 OOD 外环演化与快慢双环升级协议

> **当前状态（Phase 1）**：仅保留目录骨架与架构契约说明，暂不加载权重或发起外部 API 调用。

## Phase 3 实施规划

Phase 3 将基于 `phys_harness` 核心 SDK 在本地 CPU 上跑通“冻结世界模型 + 真实 LLM 外环演化 + 快慢双环升级协议”完整闭环：

1. **双内环主干适配器（`FrozenModelAdapter`）**：
   - **本地 CPU 轻量主干**：接入冻结的 JEPA + SADL 权重，通过 `weight_fingerprint()` 执行 SHA-256 防篡改校验，确保外环演化全程零梯度更新、零权重修改。
   - **云端 GPU 预训练主干预留接口**：沿用同一 `FrozenModelAdapter` 抽象契约，支持无缝挂载远端 ViT / V-JEPA 预训练推理服务与权重清单哈希校验。
2. **观测 OOD vs. 动力学 OOD 双路径实验**：
   - **观测/前端表征坍缩型 OOD**：当安全门控未全过或隐空间 `erank_ratio < min_erank_ratio` 时，`FlywheelController.evaluate_escalation()` 明确返回 `None`，由外环 `OpenAICompatEvolver` 通过确定性前处理/校准 Harness 吸收修复。
   - **深层物理动力学偏移型 OOD**：当外环进入饱和、安全/契约门控 100% 通过且隐空间表征健康（未坍缩），但核心物理动力学预测误差仍高于容忍阈值时，自动签发结构化 `EscalationTicket`（附带零 Hold-out 泄露校验的清洗后 OOD 样本 ID 列表），触发慢循环内环重训。
3. **可选依赖**：
   - 依赖可选分组 `pip install -e ".[track2]"`（`torch`、`torchvision`）。
