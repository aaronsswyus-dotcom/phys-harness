# Track 2: 冻结世界模型 OOD 运行时护栏与快慢双环升级协议

本赛道基于 `phys_harness` 核心 SDK 与纯 CPU PyTorch 实现 **“外环确定性 Harness 演化 + 内环冻结双子空间 JEPA+SADL + 快慢双环升级协议（Escalation Protocol）”** 完整机理验证，100% 净室独立编写、零外部大数据集下载依赖。

---

## 核心设计原理

1. **四向零泄露切分（`env.py`）**：
   - `Pool 0 (train_backbone)`：仅用于训练并冻结内环 JEPA+SADL 主干；
   - `Pool 1 (id_holdout)`：永久密封同分布留出集，负责强制门控 `G3_id_zero_regression`；
   - `Pool 2 (ood_backflow)`：唯一向诊断回流暴露的 OOD 池；
   - `Pool 3 (ood_holdout)`：永久密封 OOD 评测集，与回流池严格零交集。
2. **两类本质正交的 OOD 故障机制**：
   - **观测/接口型 OOD（`Obs-OOD`，物理规律不变）**：
     - `Obs-A`：随机注入 `NaN`/`Inf` 与极端脉冲坏点；
     - `Obs-B`：曝光对比度压缩 + 极性反相（`1.0 - x`），诱发冻结编码器隐空间有效秩 `erank(H)` 显著坍缩；
     - `Obs-C`：传感器安装坐标系水平/垂直翻转（附带安装元数据）。
     - **处置路径**：由外环确定性 `harness.py`（`preprocess_batch` / `postprocess_outputs`）在不退化 `ID Hold-out` 的前提下吸收修复，`FlywheelController.evaluate_escalation()` 明确返回 `None`。
   - **物理动力学型 OOD（`Dyn-OOD`，视觉传感器 100% 干净）**：
     - 保持完全干净的 ID 视觉输入与健康 `erank(H)`，但在帧间状态演化中引入**强非线性重力 + 速度相关涡旋偏转（Coriolis/Swirl）**；
     - **处置路径**：外环安全通过（`safety_pass_rate == 1.0`）、隐空间表征未坍缩（`erank_ratio` 健康）、连续 `patience` 轮无增益进入饱和但动力学误差仍超限 → `FlywheelController` 自动签发结构化 `EscalationTicket`，触发慢循环内环模型更新。
3. **冻结内环主干与云端 GPU 预留接口（`backbones.py`）**：
   - **本地 CPU 主干**：`DualSubspaceJEPASADLAdapter(FrozenModelAdapter)` 输出解耦双子空间 `[H_sem(16D), H_dyn(16D)]`，带 SADL 供需对数比正则与传递容量 $k_{\text{tr}}$ 监控，训练后显式冻结并以 SHA-256 `weight_fingerprint()` 保证比特级不可篡改。
   - **云端 GPU 主干预留基类**：`CloudBackboneAdapter(FrozenModelAdapter)` 封装设备切换（`cuda`）、分辨率适配（如 `32x32 → 224x224`）、自动冻结与 SHA-256 权重/清单指纹校验，可零侵入接入外部冻结 ViT / V-JEPA 2 主干。

---

## 环境安装（Windows CPU 专用 PyTorch）

为避免默认拉取 2.5GB CUDA 巨型包，请使用 CPU 专用源安装 `torch`：

```powershell
$env:PYTHONUTF8 = "1"
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
```

---

## 运行命令（Windows PowerShell）

### 1. 零 API 完整机理 Dry-Run（验证 4 项硬事实）
```powershell
$env:PYTHONUTF8 = "1"
.\.venv\Scripts\python.exe -m tracks.track2_world_model_ood.run_benchmark --mode dry-run
```

### 2. 真实 LLM 实盘闭环（需配置 `PHYS_HARNESS_API_KEY`）
```powershell
$env:PYTHONUTF8 = "1"
# 仅跑观测型 OOD 外环演化
.\.venv\Scripts\python.exe -m tracks.track2_world_model_ood.run_benchmark --mode live-obs --max-cycles 5

# 仅跑动力学型 OOD 饱和与升级协议验证
.\.venv\Scripts\python.exe -m tracks.track2_world_model_ood.run_benchmark --mode live-dyn --max-cycles 4

# 全量双 OOD 闭环
.\.venv\Scripts\python.exe -m tracks.track2_world_model_ood.run_benchmark --mode live-all --max-cycles 6
```

全部运行工作区、JSON 摘要与签发的 `EscalationTicket` 归档至 `.run_workspace_track2/`（受 `.gitignore` 忽略）。
