# SUGAR-SuperVisualMimic: End-to-End Depth-Perceptive Humanoid CarryBox

本项目基于 [`misaka142/fusion` (`v3-carrybox-unified`)](https://github.com/misaka142/fusion/tree/v3-carrybox-unified)（SuperMimic × SUGAR 融合工程）升级改造，借鉴 **SuperVisualMimic** 的端到端深度视觉模仿学习范式，面向 **Unitree G1** 人形机器人全身搬箱任务（CarryBox），将原本依赖“旁路几何位姿估计器 + 状态机”的架构升级为**单阶段统一 `Refiner + Depth-Tracker` + 183 维全身 15 球解析箱体 SDF 世界模型 + 零存储 `Depth Diffusion Generator` + 深入箱体中心抓姿数据集**的完整端到端深度感知系统。

> **仓库分支说明**
> - `v3-carrybox-unified`：原版 `misaka142/fusion` 基线代码（完整保留，可直接通过 GitHub Compare 查看本方案的全部代码改动）。
> - `main` / `feat/svm-e2e-depth`：本方案完整升级版（含 6-Phase 端到端深度代码、统一 500 Hz 扰动评测脚本、可执行方案与执行日志）。

---

## 1. 架构演进对比：原版 SUGAR 论文 → Fusion 基线 → 本方案

![Architecture Evolution Comparison](docs/assets/arch_evolution_comparison.jpg)

### 三代方案核心差异对比表

| 维度 | 1. 原版 SUGAR 论文 *(NeurIPS)* | 2. Fusion 基线 (`v3-carrybox-unified` / `v6.0`) | 3. SUGAR-SuperVisualMimic (本方案) |
| --- | --- | --- | --- |
| **核心论文/基座** | Human-Video Prior → 3-Stage RL (`RSL-RL PPO` / `BCPPO`) + `Diffusion Generator` | 用 SuperMimic `123-D SE(2)` 世界模型 + 32 步 BPTT 替换 Stage 1 & 2 | 融合 **SuperVisualMimic 端到端深度感知** + **183-D 15 球全身 SDF 世界模型** + **单阶段统一策略** |
| **训练阶段数** | 3 阶段串行（Refiner → Tracker → Generator） | 3 阶段串行（Refiner → Tracker + BC 蒸馏 → Generator） | **2 阶段（单阶段统一 `Refiner+Depth-Tracker` → 零存储 `Depth Generator`）** |
| **感知与箱体输入** | 依赖外部动捕 / GT **显式 6-DoF 物体位姿** | D435i 深度图 + Mid-360 LiDAR 仅送入**旁路几何拟合 `DepthBoxEstimator` + 3 状态机 (`VISION_TRACK / BLIND_FK / HOLD_STOP`)** 算位姿；**深度图从未进入策略网络** | **真实端到端深度感知**：`58×87` D435i 深度图（带 `2–3` 步延迟队列）**直接输入底层策略 CNN 与高层 Generator CNN**，彻底移除 `DepthBoxEstimator` 与 `BLIND_FK` 状态机 |
| **世界模型状态维度** | 无可微学习世界模型（纯无模型 PPO） | `123-D`（`108-D` 基础状态 + `15-D` 躯干/肘/腕物体局部坐标） | **`183-D`（`123-D` + `60-D` 15 球全身解析箱体 SDF：上肢/胸前 7 球 + 下肢双膝/双小腿/双前脚掌/双脚跟 8 球）** |
| **深度图渲染与训练开销** | N/A | 仅推理侧渲染/实机采图 | 单内核融合 GPU 解析 Ray-Box 渲染器 **`DynamicBoxDepthCamera`**（`B=2048` 含 `DepthNoise` 仅 **`4.09 ms`**，与 MuJoCo OpenGL 前景误差 `0.35 cm`） |
| **高层 Generator 视觉与存储** | `sugar_il` 10 Hz DDIM（状态+6D 位姿输入） | `54-D` 显式位姿输入（依赖固定尺寸箱体估计） | **零存储 `Depth Diffusion Generator`**：Zarr 仅存相机/箱体位姿，训练时 GPU 按需实时渲染带噪深度图（省数百 GB 磁盘，支持 `±15%` 尺寸 DR + 3 杂物箱） |
| **抓姿数据质量** | 人类视频重定向（易出现手部偏箱体边缘抓取） | 原版 `CarryBoxUnified` 偏边缘抓姿，在 500 Hz 自由物理箱体下易滑脱 | 基于 `sugar-g1-carrybox` 修正手掌深入参数（`grasp_x_off=-0.020, grasp_z_frac=-0.05, palm_offset_y=-0.0270`），500 Hz MuJoCo 自由箱体抬起率 **`100% (3/3)` vs 原版 `0%`** |
| **泛化与鲁棒性瓶颈** | 强依赖 Mocap/精确 6D 位姿，PPO 样本效率低 | 遇到 `0.88×` 缩小箱体 + 杂物箱在 `3.38 s` 触发 `vision_timeout` 硬停机；扰动下易出现斜抱卡死或下放前滑脱 | 原生覆盖 `±15%` 箱体尺寸随机化 + 最多 3 个杂物箱 + 深度空洞/滞后噪声，不依赖先验箱体尺寸与单箱假设 |

---

## 2. 本方案详细系统架构图

![SUGAR-SuperVisualMimic End-to-End Depth Architecture](docs/assets/arch_e2e_depth_detail.jpg)

### 6 大核心改动模块清单

1. **Phase 1 — 深入箱体中心抓姿数据集（`DeepGrasp`）**
   - 基于 `sugar-g1-carrybox` 批量生成 `310 train / 47 val / 31 test` 多样化接近/偏航/镜像搬箱轨迹，修正手部贴合偏浅问题，500 Hz 自由物理箱体抓举抬起率由 `0%` 提升至 **`100%`**。
2. **Phase 2 — 融合 GPU 解析深度相机与统一预处理（`depth_camera.py` / `depth_processor.py`）**
   - 实现 `DynamicBoxDepthCamera`（单内核解析 Ray-Box 相交 + 实机 D435i `DepthNoise` + `±15%` 箱体尺寸随机化 + 最多 3 个杂物箱 + `DepthPoseRing` `3–4` 步时延仿真），结合 `torch.compile(..., dynamic=True)` 达到 `4.09 ms @ B=2048`。
3. **Phase 3 — 183 维全身 15 球解析箱体 SDF 世界模型（含双腿双脚防踢/防顶探针）**
   - 在 `123-D SE(2)` 状态基础上扩展 **`60-D`（15 球 × `[clearance, faded_normal_h(3)]`）** 解析箱体 SDF 特征：**上肢/躯干 7 球**（双掌、双腕、双前臂中点、胸前）+ **下肢 8 球**（双膝盖髌骨、双小腿中段、双前脚掌/脚尖、双脚跟），零额外 FK 开销（`B=2048` 仅 `0.410 ms/step`，`torch.compile(fullgraph=True)` 零断图），消除深蹲膝顶箱与接近脚踢箱盲区。
4. **Phase 4 — 单阶段统一 `Refiner + Depth-Tracker`（`MultiEncoderDepthPolicy`）**
   - 将原版分离的 Refiner 与 Tracker 合二为一：特权老师分支 `AnchorEncoder (890-D → 32-D)` 与深度学生分支 `DepthGoalEncoder (4层CNN 58×87→128 + cmd_36 + 10帧纯本体 930-D → 32-D)` 共享唯一 `SharedDecoder` 与 183-D SDF 世界模型 32 步 BPTT，配合 `Latent BC` 与非对称特权 Critic，单次训练直接产出可部署的 50 Hz 深度策略。
5. **Phase 5 — 零存储 `Depth Diffusion Generator`（`sugar_il`）**
   - 高层 10 Hz DDIM 扩散规划器引入 4 层卷积 `depth_cnn (58×87→256)` 替换原 9-D 物体位姿 MLP，Zarr 数据集仅保存低维相机/箱体位姿，训练 batch 在 GPU 实时渲染带噪深度图，消除海量图像存储瓶颈。
6. **Phase 6 — 500 Hz MuJoCo 端到端评测与 Jetson Orin NX 部署（ONNX / TensorRT 8.5）**
   - 导出 `depth_tracker_58x87.onnx`、`depth_gen_obs_encoder.onnx` 与 `generator_denoiser_step.onnx`（NumPy DDIM 对齐误差 `2.86e-6`）；真机部署脚本支持 `--perception_mode e2e_depth`，彻底移除 `DepthBoxEstimator` 依赖。

---

## 3. 原版 `fusion v6.0` 接近中箱体扰动基线评测（修改前对照）

使用统一 500 Hz MuJoCo 扰动评测与录屏工具 `scripts/sim2real/eval_box_disturbance_video.py`，在 G1 走向箱子（距箱 `0.56–0.74 m`）时对箱体施加瞬时位移与偏航扰动（结构化数据见 [docs/baseline_v6_disturbance_results.json](docs/baseline_v6_disturbance_results.json)）：

| 场景 | 接近过程中的扰动条件 | 原版 `fusion v6.0` 结果 | 抬起 / 最高高度 | 终点 XY 误差 | 暴露的关键问题 |
| --- | --- | :---: | :---: | :---: | --- |
| `D0_nominal` | 无扰动基准 (`1.00×`, 无杂物) | **PASS** | 是 / `0.71 m` | `9.7 cm` | 近距下蹲手部遮挡时 `DepthBoxEstimator` 瞬间跳变至 `11.2 cm` |
| `D1_lateral_shift` | `+18 cm Y, +15°` 侧向推箱 | **PASS** | 是 / `0.70 m` | `2.5 cm` | 干净场景+标准尺寸下 2.5 Hz 重规划可恢复 |
| `D2_push_back_yaw` | `+16 cm X, -6 cm Y, +25°` 推远+偏航 | **FAIL** | 是 / `0.72 m` | **`67.8 cm`** | 浅边缘斜抱起箱，胸前遮挡致估计误差飙至 `15.6 cm`，**托箱僵持超时未放下** |
| `D3_double_nudge` | 连续两次轻推（`+16 cm Y` → `+10 cm X, -15 cm Y, -20°`） | **PASS** *(滑脱)* | 是 / `0.70 m` | `16.9 cm` | 虽勉强达阈值，但**下放前箱子从浅抓姿滑脱并侧翻倒地** (`box_z=0.17 m`) |
| `D4_oob_size_clutter` | `0.88×` 缩小箱 + 2 个杂物箱 + `+14 cm Y` 扰动 | **FAIL** | **否 / `0.12 m`** | **`72.3 cm`** | 固定尺寸几何拟合失锁，**`3.38 s` 触发 `vision_timeout` 硬停机** |

---

## 4. 项目文档与快速入口

- **完整修改总方案（架构升级、各模块原理与 38 文件逐项改动清单）**：[docs/architecture_and_modification_design.md](docs/architecture_and_modification_design.md)
- **可执行实施方案（6-Phase 逐步命令、超参与验收标准）**：[docs/implementation_plan.md](docs/implementation_plan.md)
- **项目执行日志（已完成清单 / 实时进度 / 待办）**：[docs/execution_log.md](docs/execution_log.md)
- **原版扰动评测 JSON 指标**：[docs/baseline_v6_disturbance_results.json](docs/baseline_v6_disturbance_results.json)

### 常用命令速查

```bash
# 1. 运行全套单元测试（深度相机 + 统一深度策略 + 零存储 Generator + Phase 6 ONNX/MuJoCo + 30 项回归测试）
OMP_NUM_THREADS=4 pytest tests/test_depth_camera.py tests/test_unified_depth_policy.py \
  tests/test_depth_generator.py tests/test_phase6_e2e_depth.py tests/test_supermimic_fusion.py

# 2. 启动端到端深度全流程训练（Step A 统一策略 -> Step B 零存储 Rollout -> Step C Depth Generator -> Step D 评测导出）
OUT_ROOT=outputs/CarryBox_svm_e2e_depth_183d bash scripts/server/train_svm_e2e_depth.sh all <GPU_ID>

# 3. 运行 5 场景接近中箱体扰动对比评测并录制 960x540 MP4（支持 legacy_pose 与 e2e_depth 同场对比）
python scripts/sim2real/eval_box_disturbance_video.py --mode e2e_depth \
  --tracker_ckpt <path/to/depth_tracker_latest.pt> \
  --generator_ckpt <path/to/depth_generator.ckpt> \
  --out_dir outputs/e2e_depth_disturbance_eval
```

---

## 5. 环境依赖版本与新服务器独立复现指南

以下为本项目在 Linux GPU 服务器（NVIDIA Driver `570.86.10` / CUDA `12.8`）上实际验证通过的完整依赖版本清单，便于在全新服务器独立搭建环境：

### 5.1 核心版本锁定表（实测环境）

| 类别 | 包名与实测版本 | 说明 / 关键约束 |
| --- | --- | --- |
| **Python / CUDA** | `Python 3.11.18`、`NVIDIA Driver >= 570` (`cu128`) | Isaac Sim 5.1.0 要求 Python 3.11 |
| **深度学习框架** | `torch==2.7.0+cu128`、`torchvision==0.22.0+cu128` | 支持 `torch.compile(..., dynamic=True)` 与 `bfloat16` |
| **仿真器（训练）** | `isaacsim==5.1.0.0`、`isaaclab==0.47.2`（`isaaclab_assets==0.2.3`, `isaaclab_rl==0.4.4`, `isaaclab_tasks==0.11.6`, `isaaclab_mimic==1.0.15`）、`warp-lang==1.20.0` | IsaacLab 2.x 源码安装 |
| **仿真器（500Hz 评测）** | `mujoco==4.1.0`、`trimesh==4.5.1` | 无头评测需设 `MUJOCO_GL=egl` |
| **科学计算 & 数据** | `numpy==1.26.0`、`scipy==1.15.3`、`zarr==2.18.7`、`numcodecs==0.15.2`、`h5py==3.16.0` | **务必保持 `numpy < 2.0` 与 `zarr 2.x`**（兼容 Isaac Sim 5.1 与 Zarr v2） |
| **扩散规划器 (`sugar_il`)** | `diffusers==0.43.0`、`hydra-core==1.3.8`、`omegaconf==2.3.1`、`einops==0.8.2`、`dill==0.4.1` | 高层 10 Hz Depth Diffusion Generator |
| **视觉 / 录屏 / 导出** | `opencv-python-headless==4.11.0.86`、`imageio==2.37.0`、`imageio-ffmpeg==0.8.2`、`onnx==1.22.0`、`onnxscript==0.7.2` | 本地 ONNX 校验可另装 `onnxruntime`；板端 Orin NX 用 TensorRT 8.5 |
| **RL / 日志 / 测试** | `gymnasium==1.2.0`、`rsl-rl-lib==3.0.1`、`tensorboard==2.20.0`、`PyYAML==6.0.2`、`tqdm==4.70.1`、`pytest==9.1.1` | 回归测试与训练监控 |

### 5.2 新服务器一键建环境步骤

```bash
# 1. 创建独立 Python 3.11 Conda 环境
conda create -n sugar_svm python=3.11 -y
conda activate sugar_svm

# 2. 安装 PyTorch 2.7.0 (CUDA 12.8)
pip install torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cu128

# 3. 安装 Isaac Sim 5.1.0 与 IsaacLab (v2 / 0.47.x)
pip install "isaacsim[all,extscache]==5.1.0" --extra-index-url https://pypi.nvidia.com
# 按 IsaacLab 官方指南克隆并执行 `./isaaclab.sh --install`

# 4. 安装本仓库所需核心依赖（注意锁定 numpy<2 与 zarr<3）
pip install "numpy==1.26.0" "scipy==1.15.3" "zarr==2.18.7" "numcodecs==0.15.2" \
  "diffusers==0.43.0" "hydra-core==1.3.8" "omegaconf==2.3.1" "einops==0.8.2" \
  "dill==0.4.1" "h5py==3.16.0" "mujoco>=3.2" "trimesh==4.5.1" \
  "opencv-python-headless==4.11.0.86" "imageio==2.37.0" "imageio-ffmpeg==0.8.2" \
  "onnx==1.22.0" "onnxscript==0.7.2" "onnxruntime" "tensorboard==2.20.0" \
  "PyYAML==6.0.2" "tqdm==4.70.1" "pytest==9.1.1"

# 5. 挂载本仓库源码（推荐使用 PYTHONPATH，或 pip install -e）
git clone https://github.com/fighting-all-life/SUGAR-supervisualmimic.git
cd SUGAR-supervisualmimic
export PYTHONPATH="$PWD/source/sugar_rl:$PWD/source/sugar_il:$PWD:${PYTHONPATH:-}"
export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8
export MUJOCO_GL=egl
```

