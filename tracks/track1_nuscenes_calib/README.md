# Track 1: `nuScenes-mini` 多传感器外参标定与几何求解器编排

> **当前状态（Phase 1）**：仅保留目录骨架与架构契约说明，暂不下载任何数据集或写入业务求解代码。

## Phase 2 实施规划

Phase 2 将基于 `phys_harness` 核心 SDK 接入 `nuScenes-mini` 真实多相机 / LiDAR 传感器外参标定任务：

1. **输入与工业求解器编排**：
   - 依赖可选分组 `pip install -e ".[track1]"`（`scipy`、`opencv-python-headless`、`nuscenes-devkit`）。
   - 外环 `harness.py` 仅负责确定性前处理、特征/边缘对应过滤、RANSAC / PnP / 非线性最小二乘求解器编排与物理边界钳位。
2. **两段式物理硬门控（`TwoStageHardGateVerifier`）**：
   - 硬门控包括：旋转矩阵正交性（`SO(3)` 校验）、平移范围物理合法性、无 `NaN`/`Inf`、重投影像素误差与角度误差阈值。
   - 全过时得分映射至 `[0.90, 1.00]`，任意物理硬门控失败时严格封顶 `<= 0.20`。
3. **零退化与反作弊**：
   - 通过 `HarnessAuditor` 对 `nuScenes-mini` Hold-out `sample_token` 执行反作弊扫描与合成几何契约自检。
   - 通过 `WorkspaceGitGate` 保留每一轮晋级（`evo-N`）与失败回滚（`rejected-evo-N`）审计记录。
