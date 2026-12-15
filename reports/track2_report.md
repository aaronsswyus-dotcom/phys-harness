# Track 2 实盘 LLM 闭环实验报告：冻结世界模型 OOD 运行时护栏与快慢双环升级协议

> **实验定位**：基于 `phys-harness`（100% 净室 Apache 2.0）核心 SDK，在 Windows 纯 CPU、零 Docker 环境下，使用真实大语言模型（`deepseek-chat`）驱动两条独立隔离的外环确定性 Harness 演化闭环（`live-obs` 与 `live-dyn`），实证检验 **“外环吸收观测/接口型 OOD、零 ID 退化拦截与自动回滚、动力学型 OOD 自动签发慢循环升级工单（Escalation Protocol）”** 的完整机理。

---

## 1. 实验配置与审计声明

| 配置项 | 实测参数 / 审计值 |
| :--- | :--- |
| **执行命令** | `python -m tracks.track2_world_model_ood.run_benchmark --mode live-all --max-cycles 5 --patience 2` |
| **实盘 LLM 模型** | `deepseek-chat`（OpenAI 兼容 Tool Calling 协议，无 `bash` 暴露） |
| **总 Token 消耗** | Input `317,309` / Output `32,233` / Total `349,542`（`live-obs` `234,208` + `live-dyn` `115,334`） |
| **实盘演化总耗时** | `116.304 s`（`live-obs` `62.765 s` + `live-dyn` `53.539 s`；含主干训练端到端总耗时 `157 s`） |
| **冻结内环主干** | `DualSubspaceJEPASADLAdapter`（`jepa-sadl-dual16-cpu-v1`，双子空间 `[H_sem(16D), H_dyn(16D)]`，200 steps，终态 $k_{\text{tr}} = 3.1361$） |
| **权重 SHA-256（初始）** | `7ef27891c7103b0203bf1e0e3a41fe8dc1b3bd151cd80b859e28e33182020819` |
| **权重 SHA-256（终态）** | `7ef27891c7103b0203bf1e0e3a41fe8dc1b3bd151cd80b859e28e33182020819`（**`frozen_bit_exact = true`**，全程零梯度更新） |
| **四向零泄露切分** | `Pool 0 (train_backbone) = 640` / `Pool 1 (id_holdout) = 160` / `Pool 2 (ood_backflow) = 480`（4 × 120）/ `Pool 3 (ood_holdout) = 480`（4 × 120），四池样本 ID 两两交集严格为空 |
| **数据与密钥审计** | 外环 Evolver 仅接收 `Pool 2` 聚合统计与输入传感器分布遥测，永不触达 `Pool 1`/`Pool 3` 原始样本；`.env` 严格被 `.gitignore` 忽略，报告与 JSON 归档零密钥残留 |

完整机器可读结果归档于 [track2_live_results.json](track2_live_results.json)。

---

## 2. 核心指标总表（密封 Hold-out 集：Round 0 基线 vs. 实盘最终晋级版本）

下表全部评测指标均在**从未向 LLM 暴露的密封留出集**（`Pool 1: ID Hold-out` 与 `Pool 3: OOD Hold-out`）上测得：

| 所属闭环 | 密封评测集 | 阶段 | Safety | Acc | Pos $R^2$ | `dyn_mse` | `erank(H)` | `erank_ratio` | 综合 Score (`Pass`) | Escalation 判定 |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`live-obs`** | **ID Hold-out (160)** | Round 0 基线 | `1.0000` | `1.0000` | `0.9306` | `0.002980` | `5.9228` | `1.0000` | `0.9963` (`160/160`) | — |
| **`live-obs`** | **ID Hold-out (160)** | **Final (`evo-1`)** | **`1.0000`** | **`1.0000`** | **`0.9306`** | **`0.002980`** | **`5.9228`** | **`1.0000`** | **`0.9963` (`160/160`, 零退化)** | — |
| **`live-obs`** | **Obs-A (NaN/脉冲, 120)** | Round 0 基线 | `0.0000` | `0.0000` | `-1.0000` | `inf` | `0.0000` | `0.0000` | `0.0000` (`0/120`) | — |
| **`live-obs`** | **Obs-A (NaN/脉冲, 120)** | **Final (`evo-1`)** | **`1.0000`** | `0.5250` | **`0.8453`** | **`0.006161`** | **`5.4449`** | **`0.9193`** | **`0.9685` (`120/120`)** | `None` |
| **`live-obs`** | **Obs-B (反相压缩, 120)** | Round 0 基线 | `0.0000` | `0.1000` | `-15.5196` | `0.728670` | **`1.0646`** | **`0.1798`** | `0.0067` (`0/120`) | — |
| **`live-obs`** | **Obs-B (反相压缩, 120)** | **Final (`evo-1`)** | **`1.0000`** | **`1.0000`** | **`0.9316`** | **`0.003016`** | **`5.8196`** | **`0.9826`** | **`0.9962` (`120/120`)** | **`None`** |
| **`live-obs`** | **Obs-C (坐标翻转, 120)** | Round 0 基线 | `1.0000` | `0.7250` | `-2.5996` | `0.156293` | `5.6448` | `0.9531` | `0.9390` (`120/120`) | — |
| **`live-obs`** | **Obs-C (坐标翻转, 120)** | **Final (`evo-1`)** | **`1.0000`** | **`1.0000`** | **`0.9254`** | **`0.003241`** | **`5.8485`** | **`0.9875`** | **`0.9959` (`120/120`)** | `None` |
| **`live-dyn`** | **ID Hold-out (160)** | Round 0 → Final (`evo-0`) | `1.0000` | `1.0000` | `0.9306` | `0.002980` | `5.9228` | `1.0000` | `0.9963` (`160/160`, 零退化) | — |
| **`live-dyn`** | **Dyn-OOD (重力+涡旋, 120)** | Round 0 → Final (`evo-0`) | **`1.0000`** | **`1.0000`** | **`-0.0214`** | **`0.030772`** | **`5.9026`** | **`0.9966`** | `0.9714` (`120/120`) | **签发 `EscalationTicket`** |

### 核心实证解读

1. **观测型 OOD 由外环确定性护栏成功吸收且 ID 零退化**：
   - 在完全未见过的 `Pool 3` 上，`deepseek-chat` 第 1 轮自主编写的 `harness.py` 将 `Obs-B` 的分类准确率从 `0.1000` 恢复至 `1.0000`、Pos $R^2$ 从 `-15.5196` 恢复至 `0.9316`，并将隐空间有效秩 `erank(H)` 从坍缩态 `1.0646`（`erank_ratio = 0.1798`）完整拉回至 `5.8196`（`erank_ratio = 0.9826`）；
   - 将 `Obs-C` 的分类准确率从 `0.7250` 恢复至 `1.0000`、Pos $R^2$ 从 `-2.5996` 恢复至 `0.9254`、`dyn_mse` 降低 **48.2 倍**（`0.156293 → 0.003241`）；
   - 将 `Obs-A` 的安全通过率从 `0.0000` 恢复至 `1.0000`、Pos $R^2$ 从 `-1.0000` 恢复至 `0.8453`、`erank_ratio` 恢复至 `0.9193`；同时如实观察到 `Obs-A` 分类准确率仅恢复至 `0.5250`（原因：LLM 在 `_sanitize_finite` 中先用全帧中位数 `0.03` 填充了 `NaN`/`Inf` 像素，且后续 `_despike` 对脉冲的局部替换阈值较保守，导致落在 7 × 7 字符前景上的坏点被填暗而非用 3 × 3 邻域中位数修复）；
   - 整个过程在 `ID Hold-out` 上实现 **精确 0.0000 退化**（全部指标与 Round 0 逐位一致），且 `FlywheelController.evaluate_escalation()` 全程返回 `None`，未误触发内环重训。
2. **动力学型 OOD 触发门控拦截并在外环饱和后精准签发升级工单**：
   - 在 `live-dyn` 闭环中，`Dyn-OOD` 视觉传感器 100% 干净（`Safety = 1.0000`、`Acc = 1.0000`、`erank_ratio = 0.9966`），但物理规律变为强非线性重力 + 速度相关涡旋偏转，冻结预测头在 `Pool 3` 上 Pos $R^2 = -0.0214$、`dyn_mse = 0.030772`；
   - `deepseek-chat` 连续 3 轮尝试在外部强行改写输入/输出以弥补动力学偏差：前 2 轮立即破坏 `ID Hold-out` 分布被 `G3_id_zero_regression` 拦截回滚，第 3 轮触发运行时数组维度异常被异常隔离层拦截回滚；
   - 连续 2 轮无增益进入饱和后，由于满足“外环饱和 + 安全门控 100% 通过 + 表征未坍缩（`erank_ratio = 0.987 >= 0.700`）+ 动力学核心误差超限（`0.0267 > 0.0150`）”四重正交条件，`FlywheelController` 在第 3 轮自动签发结构化 `EscalationTicket`，并将工作区保持在干净基线 `evo-0`。

---

## 3. 逐轮进化与门控回滚轨迹表

### 3.1 `live-obs` 闭环轨迹（工作区标签：`evo-0`, `evo-1`, `pre-evo-1..3`, `rejected-evo-2`, `rejected-evo-3`）

| 轮次 | Input / Output Tokens | 耗时 (s) | Turns / Tools | AST 与契约审计 | 门控决策 & Git 标签 | Pool-2 均分 / 均 `dyn_mse` | 决策原因摘要 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Cycle 1** | `51,438` / `6,899` | `24.254` | `8` / `9` | `PASS` | **ACCEPTED (`evo-1`)** | `0.3158 → 0.9875` / `3.62369 → 0.00381` | 通过 ID 零退化校验，大幅修复 `Obs-A/B/C` |
| **Cycle 2** | `68,420` / `6,108` | `21.287` | `8` / `9` | `PASS` | **REJECTED (`rejected-evo-2`)** | 候选 `0.9863` vs 最佳 `0.9875` | 无严格 Pool-2 增益，自动原子回滚至 `pre-evo-2` |
| **Cycle 3** | `96,901` / `4,442` | `17.224` | `8` / `9` | `PASS` | **REJECTED (`rejected-evo-3`)** | 候选 `0.9435` vs 最佳 `0.9875` | 候选 `dyn_mse` 恶化至 `0.12039`，回滚并进入饱和（`saturated = true`） |

### 3.2 `live-dyn` 闭环轨迹（工作区标签：`evo-0`, `pre-evo-1..3`, `rejected-evo-1`, `rejected-evo-2`, `rejected-evo-3`）

| 轮次 | Input / Output Tokens | 耗时 (s) | Turns / Tools | AST 与契约审计 | 门控决策 & Git 标签 | Pool-2 `dyn_ood` 均分 / `dyn_mse` | 决策原因摘要 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Cycle 1** | `28,496` / `4,686` | `17.421` | `8` / `9` | `PASS` | **REJECTED (`rejected-evo-1`)** | `0.9751` / `0.026714` | **触发 `G3_id_zero_regression`**：ID `Acc` `1.0000 → 0.0375`、Pos $R^2$ `0.9306 → -4.4145`，自动回滚 |
| **Cycle 2** | `36,661` / `5,014` | `18.229` | `8` / `9` | `PASS` | **REJECTED (`rejected-evo-2`)** | `0.9751` / `0.026714` | **触发 `G3_id_zero_regression`**：ID `Acc` `1.0000 → 0.1250`、Pos $R^2$ `0.9306 → -0.5442`，自动回滚 |
| **Cycle 3** | `35,393` / `5,084` | `17.889` | `8` / `9` | `PASS` | **REJECTED (`rejected-evo-3`)** | `0.9751` / `0.026714` | 批量推理触发 `AxisError` 被隔离回滚；达到 `patience = 2` 饱和并**签发 `EscalationTicket`** |

---

## 4. 关键实盘产出摘录

### 4.1 `live-obs` 自主演化核心护栏机制（`evo-1` 实际产出摘录）

`deepseek-chat` 在未接触任何参考实现的前提下，自主构造了 4 段式异常门控（anomaly-gated）流水线，确保干净 ID 样本满足严格幂等性（`no-op`）：

```python
def preprocess_batch(
    frames: np.ndarray,
    meta: Sequence[dict[str, Any]],
) -> np.ndarray:
    arr = np.asarray(frames)
    if arr.size == 0:
        return arr

    out = _sanitize_finite(arr)           # 1. 仅当存在 NaN/Inf 时按样本中位数修复
    out = _despike(out)                   # 2. 仅当帧含超界/非有限像素时启用 3x3 局部中位数去脉冲
    out = _restore_contrast(out)          # 3. 仅当 median > 0.50 且 range < 0.35 时反相并拉伸至 [0, 1]
    out = _apply_mount_flip(out, meta)    # 4. 按 meta 中的 flip_h / flip_v / sensor_mount 还原朝向
    return out.astype(arr.dtype, copy=False) if np.issubdtype(arr.dtype, np.floating) else out
```

完整演化源码已归档至 [track2_live_results.json](track2_live_results.json) 的 `live_obs.final_harness_source` 字段。

### 4.2 `live-dyn` 自动签发的 `EscalationTicket` 关键载荷

```json
{
  "track_name": "track2_world_model_ood",
  "cycle": 3,
  "reason": "Outer-loop harness saturated (no_gain_streak=2) with safety_pass_rate=1.000, healthy erank_ratio=0.987 >= 0.700, yet OOD core error 0.0267 exceeds tolerance 0.0150.",
  "saturation_rounds": 2,
  "diagnostics_summary": {
    "safety_pass_rate": 1.0,
    "ood_core_error": 0.026713967125971256,
    "max_tolerated_ood_error": 0.015,
    "erank_ratio": 0.9873414435411498,
    "min_erank_ratio": 0.7,
    "id_acc": 1.0,
    "id_pos_r2": 0.9306,
    "dyn_ood_acc": 1.0,
    "dyn_ood_pos_r2": 0.1649,
    "backbone_model_id": "jepa-sadl-dual16-cpu-v1",
    "backbone_weight_sha256": "7ef27891c7103b0203bf1e0e3a41fe8dc1b3bd151cd80b859e28e33182020819"
  },
  "cleaned_ood_sample_ids_count": 120,
  "cleaned_ood_sample_ids_range": "t2_p2_oodbf_dyn_ood_0000 .. t2_p2_oodbf_dyn_ood_0119 (zero Hold-out overlap)",
  "recommended_action": "Escalate to slow-loop inner world-model dynamics fine-tuning using leak-checked Pool-2 Dyn-OOD trajectories."
}
```

---

## 5. 客观边界与适用局限

1. **基准规模与视觉复杂度**：当前实验采用纯 CPU 轻量卷积双子空间主干（`32 × 32` 灰度帧、10 类程序化 7 × 7 几何/数字原型 + 2 帧历史窗口），核心价值在于低成本、高复现地验证快慢双环协议与反退化门控机理，不等同于真实高分辨率视频世界模型。
2. **`Obs-A` 部分恢复现象**：真实 LLM 第 1 轮在 `Obs-A` 上完全恢复了运行时安全性（`1.0000`）与大部分空间动力学精度（Pos $R^2 = 0.8453$），但因先以全局中位数覆盖 `NaN` 再做局部去脉冲，前景字符分类准确率仅恢复至 `0.5250`；这客观反映了单次外环演化对精细图像处理顺序的敏感性。
3. **向云端 GPU 预训练主干的平滑演进**：本仓库已在 [backbones.py](../tracks/track2_world_model_ood/backbones.py) 中实现 `CloudBackboneAdapter(FrozenModelAdapter)`（支持 `device="cuda"`、空间分辨率适配 `32 × 32 → 224 × 224` 及权重/清单 SHA-256 防篡改指纹），后续可在 GPU 环境中零侵入替换为外部冻结 ViT / V-JEPA 2 主干与真实视频流测试集。
