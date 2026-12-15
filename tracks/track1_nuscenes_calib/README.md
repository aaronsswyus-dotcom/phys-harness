# Track 1: `nuScenes-mini` 多传感器外参标定与鲁棒求解器编排

本赛道基于 `phys_harness` 核心 SDK 构建面向真实多传感器外参标定（`LIDAR_TOP` → 6 颗环视相机）的确定性外环演化基准，100% 净室实现、Windows 纯 CPU 零 Docker 兼容。

---

## 核心组成

| 文件 | 职责 |
| :--- | :--- |
| `data_loader.py` | 纯 Python 解析官方 `nuScenes v1.0-mini/*.json`（scalar-first `[w, x, y, z]` 四元数、`T_lidar_to_cam = inv(T_cam_to_ego) @ T_lidar_to_ego`），并内置 100% Schema 一致的 `build_schema_fixture` 离线夹具。 |
| `dataset.py` | 生成 3D/2D 含噪观测（2D $\sigma \approx 0.8\text{–}1.2\text{ px}$、3D $\sigma \approx 0.005\text{ m}$、15%–25% 强外点）、OEM 脏配置故障套件，并执行严格 `scene_token` 级三向零泄露切分（Train / Hold-out / OOD Backflow Pool）。 |
| `verifier.py` | `NuScenesCalibVerifier`：继承 `TwoStageHardGateVerifier`，实施 5 道串联硬门控（Schema/有限值、$SO(3)$ 流形、真实内点鲁棒重投影 `< 2.5 px`、外参位姿 `< 1.0 deg & < 0.05 m`、时间戳 `< 1e-3 s`）。任一失败封顶 `<= 0.20`，全过映射 `[0.90, 1.00]`。 |
| `baseline_harness.py` | Round 0 朴素透传基线，用于暴露未做鲁棒求解与单位/坐标系规范化时的真实崩溃分数。 |
| `run_benchmark.py` | 串联 `WorkspaceGitGate`、`HarnessAuditor`、`OpenAICompatEvolver`、`FlywheelController` 与 `NuScenesCalibVerifier`，支持 `dry-run` / `static` / `flywheel` 三种模式。 |

---

## 放入官方 `nuScenes v1.0-mini` 数据

1. 安装依赖（不含 `nuscenes-devkit`，避免 Windows Python 3.12 冗余编译）：
   ```powershell
   $env:PYTHONUTF8 = "1"
   .\.venv\Scripts\python.exe -m pip install -e ".[dev,track1]"
   ```
2. 将官方 `nuScenes v1.0-mini` 解压至 `data/nuscenes_mini/`（已被 `.gitignore` 忽略），目录结构如下：
   ```text
   data/nuscenes_mini/
   ├── v1.0-mini/
   │   ├── sensor.json
   │   ├── calibrated_sensor.json
   │   ├── scene.json
   │   ├── sample.json
   │   └── sample_data.json
   └── samples/               # 可选：放入 LIDAR_TOP/*.pcd.bin 时自动抽取真实视锥点云
   ```
   > 仅放入 `v1.0-mini/*.json` 元数据时，加载器会基于真实相机内参与视锥自动采样物理一致的 3D 靶点。

---

## 运行命令（Windows PowerShell）

### 1. 零 API 离线夹具干跑（推荐先验收）
```powershell
$env:PYTHONUTF8 = "1"
.\.venv\Scripts\python.exe -m tracks.track1_nuscenes_calib.run_benchmark --use-fixture --mode dry-run
```

### 2. 使用真实 `nuScenes v1.0-mini` 干跑
```powershell
$env:PYTHONUTF8 = "1"
.\.venv\Scripts\python.exe -m tracks.track1_nuscenes_calib.run_benchmark --data-root data/nuscenes_mini --mode dry-run
```

### 3. 静态闭环与 OOD 飞轮闭环（需在 `.env` 或环境变量中配置 `PHYS_HARNESS_API_KEY`）
```powershell
$env:PYTHONUTF8 = "1"
# 静态闭环对照
.\.venv\Scripts\python.exe -m tracks.track1_nuscenes_calib.run_benchmark --data-root data/nuscenes_mini --mode static --max-cycles 6

# OOD 回流飞轮对照
.\.venv\Scripts\python.exe -m tracks.track1_nuscenes_calib.run_benchmark --data-root data/nuscenes_mini --mode flywheel --max-cycles 8
```

所有运行工作区与 JSON 摘要均归档至 `.run_workspace_track1/`（受 `.gitignore` 忽略，不污染源码树）。
