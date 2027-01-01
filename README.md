# SUGAR-SuperVisualMimic: 端到端板端深度感知人形机器人搬箱系统（Unitree G1）

本项目基于 [`misaka142/fusion` (`v3-carrybox-unified`)](https://github.com/misaka142/fusion/tree/v3-carrybox-unified) 深度演进，面向 **Unitree G1（29-DoF + 橡胶手）** 全身搬箱（CarryBox）任务，彻底去除外部动捕（MoCap）与旁路几何位姿估计器，构建了一套 **零外部位姿估计、纯板端 D435i 深度 + Mid-360 Fast-LIO2 闭环** 的两层全身控制与规划系统：

- **底层 50 Hz（World-Model Depth Tracker）**：`195-D` 18 球全身解析箱体 SDF 世界模型 + 32 步可微 BPTT + 3 帧时序深度 `(3, 58, 87)` + 16 步本体历史负载自适应 + V2.3 安全转体走廊 + 5 项机器人本体 Sim2Real DR + Plan-2 可选非对称后仰/下肢姿态根治开关。
- **高层 2.5 Hz（PASSAGE × HLO-AMP × V3.1 Plan-2 RL Flow Generator）**：4 步 Rectified Flow Matching 先验 + **冻结底层 Tracker 的 ReinFlow PPO 闭环后训练** + HLO-AMP 5 阶段掉箱回退状态机 + 36-D 经验包络裁剪 + `2.2 m` 截断外推观测 + 推箱/推人/箱内晃动抗扰 + **Plan-2 两阶段难度课程（40% 稳态 → 60% 拉满扰动）+ 上躯干后仰护栏（`>8°`）+ 收紧探索噪声（`sigma_max=0.12`）** + 异步延迟感知 RTC 与接触 Schmitt 滞回。
- **评测与部署**：500 Hz MuJoCo `S1–S12` 全场景压力评测 + 一键 ONNX / TensorRT 8.5 导出（含 `v3_interface.json` 与 `bundle_manifest.json`）+ Unitree G1 板端 4 级渐进安全部署脚本。

---

## 1. 仓库分支总览与版本演进

| 分支名称 | 版本代号 | 核心定位与新增能力 |
| :--- | :--- | :--- |
| `v3-carrybox-unified` | 基线 | 原版 `misaka142/fusion`（`123-D` 世界模型 + 旁路 `DepthBoxEstimator`） |
| `main` / `feat/svm-e2e-depth` | **V1.0** | 单阶段统一 `Refiner + Depth-Tracker` + `183-D` 15 球 SDF + 零存储 Depth Diffusion |
| `feat/svm-e2e-depth-v2` | **V2.0 / V2.1** | M1–M4（贴腹低肘微后仰数据、步态-箱体共振抑制、在线镜像等变、VLA-RTC） |
| `feat/svm-e2e-195D` | **V2.2** | `195-D` 18 球全包络（+骨盆/+双大腿）、3 帧深度、D435i `y=+1.753cm` 视差镜像、`anc` 二段退火、`[0.4,3.0]kg` 宽负载 `aux_load_head`、5 项硬件 DR、双腿 3×3 胶囊屏障、PASSAGE 4 步 Flow 原型 |
| `feat/svm_v23_195d_safeturn` | **V2.3** | 三层安全转体防交叉步（`CarryBoxUnified_V23_SafeTurn` 数据集 + 骨盆系横向无交叉走廊 `y_L-y_R` + 转弯加权 + 相对内八惩罚） |
| `feat/svm_v30_hlo_passage` | **V3.0** | `PASSAGE × HLO-AMP` 闭环 RL：5 阶段掉箱回退 FSM（防刷奖单次里程碑 + 3 次掉箱终止）、36-D 经验包络裁剪、`obs_goal_clip_m=2.2m`、定向 HL RSI、推箱/推人课程 |
| `feat/svm_v31_sim2real` | **V3.1** | 实机异步加固：随机异步延迟 `gen_async_delay_max=2`、Contact Schmitt 滞回、Flow RTC 接缝平滑、`internal_slosh` 内部晃动、抬/放高度参数、`S9–S12` 压力评测套件、`bundle_manifest.json`、C=3 Tracker / C=1 Generator 通道解耦 |
| **`feat/svm_v31_plan2`（当前推荐旗舰）** | **V3.1 Plan-2** | 在 V3.1 基础上新增：① **C2 两阶段难度课程**（前 40% 轻量 `0.15×` 稳住高抬箱+精准停步放箱，后 60% 线性拉满 `1.0×` 抗扰与掉箱自恢复）；② **C2 上躯干后仰护栏**（偏航不变，前倾/`-8°` 内零惩罚，超 `-8°` 二次惩罚）；③ **收紧 ReinFlow 探索噪声**（`sigma_max=0.12, init_sigma=0.06` 防止 OOD 漂移）；④ **底层 Step A 可选姿态根治开关**（`posture_huber_delta=0.20` + 非对称 `2.5×` 后仰加重 + 轻度 `hip_pitch/knee` 保真，默认 100% 向后兼容） |

---

## 2. 系统总体架构

### 2.1 分层闭环架构图（V3.1 Plan-2 完整形态）

```mermaid
flowchart TB
    subgraph SENSORS["板端传感器 / 500 Hz 物理仿真"]
        D435["Intel RealSense D435i<br/>58x87 深度图 (0.28~3.00m)<br/>FrameBuffer 50ms 定龄"]
        LIO["Livox Mid-360 + Fast-LIO2<br/>世界系目标位姿 -> 躯干局部系<br/>(obs_goal_clip_m = 2.2m)"]
        IMU["G1 本体状态 (50 Hz)<br/>29-DoF q/qd + 骨盆 IMU + 上步动作"]
    end

    subgraph HL["高层规划器 2.5 Hz (Step C1 Flow + Step C2 ReinFlow PPO)"]
        GEN["4-Step Rectified Flow Generator<br/>输入: 1帧深度 + 目标(截断2.2m) + 本体 + 滞后指令<br/>输出: 10 Hz 动作块 (8 x 36-D)"]
        RTC["异步延迟感知 RTC (inpaint) + Contact Schmitt 滞回<br/>+ 36-D 经验包络裁剪 [c_min, c_max]<br/>-> 50 Hz 连续平滑插值 (20步/块)"]
        GEN --> RTC
    end

    subgraph RL_ONLY["仅训练期 (Step C2 PASSAGE x HLO-AMP x Plan-2，部署零开销)"]
        CRITIC["149-D 非对称特权 Critic<br/>(含 5-D Phase One-Hot + GT箱位/质量/CoM/掌力)"]
        FSM["HLO-AMP 5阶段掉箱回退 FSM<br/>0:走近 -> 1:抓抬 -> 2:搬运 -> 3:放置 -> 4:静立<br/>(Phase 2 -> 0 掉箱自恢复)"]
        CURR["Plan-2 两阶段难度课程 (40% 0.15x -> 60% 1.0x)<br/>推箱 + 推人 + 箱内晃动 + 躯干后仰护栏(>8deg)<br/>sigma in [0.02, 0.12], init=0.06"]
        FSM --> CRITIC
        CURR --> CRITIC
    end

    subgraph LL["底层全身控制 50 Hz (Step A 冻结世界模型深度 Tracker)"]
        RING["3帧时序深度环形缓冲 (3, 58, 87), stride=4 (0.08s)<br/>+ 16步纯本体历史 (1488-D)"]
        TRK["MultiEncoderDepthPolicy<br/>DepthCNN(3ch) + ProprioHist + cmd_36 -> 32-D z -> 29-DoF q_target"]
        RING --> TRK
    end

    subgraph WM_ONLY["仅底层训练期 (Step A 32步可微 BPTT)"]
        WM["195-D 18球全包络 SDF 世界模型<br/>(123-D SE(2) + 72-D: 上肢胸前7球 + 骨盆大腿3球 + 膝腿脚8球)<br/>+ 38-D 特权上下文 xi + aux_load_head + D435i视差镜像 + 安全转体走廊"]
    end

    subgraph ACT["执行与安全层"]
        SAFE["SafetyGuard (限位/倾角/骨盆高度/纯阻尼急停)"]
        G1["Unitree G1 29-DoF LowCmd (250 Hz 板端 / 500 Hz MuJoCo)"]
        SAFE --> G1
    end

    D435 --> GEN
    LIO --> GEN
    IMU --> GEN
    D435 --> RING
    IMU --> RING
    RTC -- "36-D 参考指令 (50 Hz)" --> TRK
    TRK -- "29-DoF 关节目标 (50 Hz)" --> SAFE
    WM -. "Step A 联合训练后冻结" .-> TRK
    CRITIC -. "Step C2 闭环微调 Generator" .-> GEN
```

### 2.2 架构演进历史对照图

![Architecture Evolution Comparison](docs/assets/arch_evolution_comparison.jpg)

![SUGAR-SuperVisualMimic End-to-End Depth Architecture](docs/assets/arch_e2e_depth_detail.jpg)

### 2.3 关键接口与频率规格速查

| 层级 | 频率 | 核心输入 | 核心输出 | 训练脚本 |
| :--- | :---: | :--- | :--- | :--- |
| **物理仿真 / 板端下发** | `500 Hz` / `250 Hz` | 29-DoF `q_cmd, kp, kd` | LowState (`q, qd, quat, gyro`) | — |
| **底层 Depth Tracker (Step A)** | `50 Hz` | `depth (3, 58, 87)` + `cmd_36` + `proprio_hist (16×93=1488-D)` | `29-DoF` 残差动作（BFS 序） | `scripts/supermimic/train.py` |
| **高层 Flow Generator (Step C1/C2)** | `2.5 Hz` 重规划（块内 `10 Hz` 插值至 `50 Hz`） | `depth (1, 58, 87)` + `target (9-D, 截断2.2m)` + `last_action (36-D)` + `proprio (32-D)` | `(8, 36)` 动作块（`29 q + 6 vel + 1 contact`） | `scripts/sugar_il/train.py`（C1）<br>`scripts/sugar_il/train_generator_rl.py`（C2） |
| **箱体规格 (`box_spec.json`)** | — | `CarryBoxUnified_V23_SafeTurn` | 尺寸 `[0.34, 0.30, 0.28] m`，标称 `0.75 kg`（训练 DR `0.4–5.0 kg`, `±25%` 尺寸） | `data/CarryBoxUnified_V23_SafeTurn/box_spec.json` |

---

## 3. 核心目录与代码地图

```text
SUGAR-supervisualmimic/
├── scripts/
│   ├── server/
│   │   ├── train_svm_e2e_depth_v3.sh        # 【主力】V3.1 Plan-2 全链路总控脚本 (Step A -> B -> C1 -> C2 -> D)
│   │   ├── train_generator_rl_v3.sh         # 【主力】Step B / C1 / C2 (RL) / D1 (Eval) / D2 (Export) 分步脚本
│   │   ├── train_svm_e2e_depth_v23.sh       # V2.3 安全转体基线脚本 (Step A -> B -> 监督 Diffusion -> D)
│   │   └── train_svm_e2e_depth_v22.sh       # V2.2 195-D 基线脚本
│   ├── supermimic/
│   │   ├── train.py                         # Step A: 195-D 3帧深度 Tracker + 世界模型训练入口
│   │   └── play.py                          # Step B: 并行 IsaacLab 深度 Rollout 采轨入口
│   ├── sugar_rl/
│   │   └── process_tracker_rollout.py       # Step B: HER 回标 + 零存储 Zarr 打包（默认非递归，支持 --allow_recursive）
│   ├── sugar_il/
│   │   ├── train.py                         # Step C1: 4-Step Rectified Flow / Diffusion 监督先验训练
│   │   └── train_generator_rl.py            # Step C2: PASSAGE x HLO-AMP x Plan-2 ReinFlow PPO 闭环 RL 训练
│   ├── sim2real/
│   │   ├── eval_depth_e2e_mujoco.py         # Step D1: 500 Hz MuJoCo S1–S12 全场景闭环评测
│   │   ├── export_onboard_models.py         # Step D2: ONNX 导出 + v3_interface.json + bundle_manifest.json
│   │   ├── deploy_g1_onboard.py             # Unitree G1 实机板端部署主控（含 4 级安全渐进 + Dry-Run）
│   │   ├── policy_runtime.py                # 50 Hz 统一运行时（异步规划器 / RTC / Schmitt 滞回 / 通道解耦）
│   │   └── generator_numpy_runtime.py       # 零 PyTorch 依赖的 NumPy/ONNX/TRT 4-Step Flow + RTC 推理器
│   └── diagnostics/
│       └── audit_dataset_geometry.py        # 数据集限位/足滑/手箱代理/转弯走廊只读几何审计
├── source/
│   ├── sugar_rl/sugar_rl/supermimic/
│   │   ├── hoi_task.py                      # 195-D 18球 SDF、D435i 视差镜像、安全转体走廊、Plan-2 可选姿态惩罚
│   │   ├── trainer.py                       # 32步 BPTT + anc_ratio 二段退火 + aux_load_head + SOAP/AdamW
│   │   ├── depth_camera.py                  # GPU 融合解析 Ray-Box 深度渲染 + 3帧环形缓冲
│   │   └── networks.py                      # MultiEncoderDepthPolicy / StandaloneDepthTrackerPolicy
│   └── sugar_il/sugar_il/
│       ├── policy/generator.py              # 4-Step Rectified Flow Matching + C1/C2 平滑 + 异步 RTC
│       └── rl/
│           ├── frozen_tracker_env.py        # 冻结 Tracker 闭环环境、HLO-AMP 5阶段 FSM、两阶段课程、后仰护栏
│           └── reinflow_ppo.py              # ReinFlowActorCritic、149-D 特权 Critic、Clipped PPO
├── sim2real/configs/
│   └── g1edu_u2_v6_onboard.yaml             # Unitree G1 实机板端单一事实配置（含箱体尺寸/安全阈值/相机外参）
└── tests/
    ├── test_v31_sim2real_hardening.py       # V3.1 + Plan-2 核心单测（含真实 PT vs NumPy RTC 对齐）
    ├── test_v30_hlo_amp_passage.py          # V3.0 HLO-AMP 5阶段 FSM / 防刷奖 / 包络裁剪单测
    ├── test_v23_safeturn_corridor.py        # V2.3 横向无交叉走廊与内八惩罚单测
    ├── test_passage_flow_reinflow.py        # 4-Step Flow & ReinFlow PPO 概率一致性单测
    └── test_v22_p0_p1_architecture.py       # 195-D 18球 SDF / 3帧深度 / 视差镜像 / 硬件 DR 单测
```

---

## 4. 环境搭建与前置准备

### 4.1 实测依赖版本锁定表（Linux + NVIDIA Driver ≥ 570 / CUDA 12.8）

| 类别 | 包名与实测版本 | 关键约束 |
| :--- | :--- | :--- |
| **Python / CUDA** | `Python 3.11.18`、`CUDA 12.8` | Isaac Sim 5.1.0 要求 Python 3.11 |
| **深度学习框架** | `torch==2.7.0+cu128`、`torchvision==0.22.0+cu128` | 支持 `torch.compile(..., dynamic=True)` |
| **训练仿真器** | `isaacsim==5.1.0.0`、`isaaclab==0.47.2`、`warp-lang==1.20.0` | IsaacLab 2.x 源码安装 |
| **500 Hz 评测仿真器** | `mujoco>=3.2`（实测 `4.1.0`）、`trimesh==4.5.1` | 无头渲染需设 `MUJOCO_GL=egl` |
| **科学计算 & 数据** | `numpy==1.26.0`、`scipy==1.15.3`、`zarr==2.18.7`、`numcodecs==0.15.2`、`h5py==3.16.0` | **必须保持 `numpy<2.0` 且 `zarr<3.0`** |
| **高层规划 (`sugar_il`)** | `diffusers==0.43.0`、`hydra-core==1.3.8`、`omegaconf==2.3.1`、`einops==0.8.2`、`dill==0.4.1` | 4-Step Flow & DDIM |
| **视觉 / 导出 / 测试** | `opencv-python-headless==4.11.0.86`、`imageio-ffmpeg==0.8.2`、`onnx==1.22.0`、`onnxruntime`、`pytest==9.1.1` | 板端 Jetson Orin NX 使用 TensorRT 8.5 |

### 4.2 一键初始化环境与仓库

```bash
# 1. 克隆并切换到最新旗舰分支
git clone -b feat/svm_v31_plan2 https://github.com/fighting-all-life/SUGAR-supervisualmimic.git
cd SUGAR-supervisualmimic

# 2. 创建并激活 Python 3.11 环境（若已有 yxm_fusion 环境可跳过安装）
conda create -n sugar_svm python=3.11 -y
conda activate sugar_svm

pip install torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cu128
pip install "isaacsim[all,extscache]==5.1.0" --extra-index-url https://pypi.nvidia.com
# （再按 IsaacLab 官方说明执行 ./isaaclab.sh --install）

pip install "numpy==1.26.0" "scipy==1.15.3" "zarr==2.18.7" "numcodecs==0.15.2" \
  "diffusers==0.43.0" "hydra-core==1.3.8" "omegaconf==2.3.1" "einops==0.8.2" \
  "dill==0.4.1" "h5py==3.16.0" "mujoco>=3.2" "trimesh==4.5.1" \
  "opencv-python-headless==4.11.0.86" "imageio==2.37.0" "imageio-ffmpeg==0.8.2" \
  "onnx==1.22.0" "onnxscript==0.7.2" "onnxruntime" "tensorboard==2.20.0" \
  "PyYAML==6.0.2" "tqdm==4.70.1" "pytest==9.1.1"

# 3. 每次开新终端前设置路径变量（将 <GPU_ID> 替换为实际空闲卡号，如 0）
export CUDA_VISIBLE_DEVICES=0
export FUSION_DIR="$PWD"
export PYTHONPATH="$PWD:$PWD/source/sugar_rl:$PWD/source/sugar_il:${PYTHONPATH:-}"
export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8
export MUJOCO_GL=egl
```

### 4.3 数据集放置要求

将重定向好的 V2.3 安全转体搬箱数据集放入 `data/` 目录（`box_spec.json` 须为 `[0.34, 0.30, 0.28] m`）：
- 训练集：`data/CarryBoxUnified_V23_SafeTurn/`（320 条镜像平衡轨迹 + `box_spec.json` + `obj_aligned.usda`）
- 测试集：`data/CarryBoxUnified_V23_SafeTurn_test/`

---

## 5. 完整运行命令手册（直接复制即用）

> **说明**：所有 `scripts/server/*.sh` 脚本均支持通过环境变量覆盖 `PYTHON_BIN`（如 `PYTHON_BIN=$(which python)`）、`OUT_ROOT`、`TRACKER_CKPT`、`GEN_C1_DIR` 等参数。若在个人新服务器上运行，建议命令前加上 `PYTHON_BIN=$(which python)`。

### 5.1 【场景 A】一条命令跑通 V3.1 Plan-2 完整旗舰全链路（推荐）

自动依次执行：**Step A（3001 轮 195-D 底层）→ Step B（512 环境 Rollout + HER Zarr）→ Step C1（301 epoch 4-Step Flow 先验）→ Step C2（250 轮方案 2 闭环 ReinFlow PPO）→ Step D1（500 Hz MuJoCo S1–S12 评测）→ Step D2（ONNX 导出）**。

```bash
# 推荐在 tmux 会话中启动（将 GPU_ID=3 替换为你的空闲卡号）
tmux new-session -d -s svm_v31_flagship "
  cd $(pwd) && \
  PYTHON_BIN=$(which python) \
  OUT_ROOT=outputs/CarryBox_svm_v31_full_195d \
  NUM_ENVS=4096 \
  MAX_ITERS=3001 \
  C2_NUM_ENVS=256 \
  C2_ITERS=250 \
  SIGMA_MAX=0.12 \
  INIT_SIGMA=0.06 \
  CURRIC_WARMUP_FRAC=0.40 \
  CURRIC_MIN_SCALE=0.15 \
  W_TORSO_BACKLEAN_PEN=1.5 \
  TORSO_BACKLEAN_LIMIT_DEG=8.0 \
  GEN_ASYNC_DELAY=1 \
  GEN_ASYNC_DELAY_MAX=2 \
  CONTACT_HYSTERESIS=1 \
  INTERNAL_SLOSH_PROB=0.20 \
  ENABLE_V3_STRESS_SUITE=1 \
  bash scripts/server/train_svm_e2e_depth_v3.sh all 3 \
  2>&1 | tee train_v31_flagship.log
"

# 查看实时日志
tmux attach -t svm_v31_flagship
# 或非交互式查看最后 20 行
tail -n 20 train_v31_flagship.log
```

---

### 5.2 【场景 B】分阶段独立运行（最常用）

#### B1. 仅训练底层 Step A（50 Hz 195-D 深度世界模型 Tracker）

```bash
# 标准 V3.1 底层训练（3001 轮，支持断点自动续训 --auto_resume）
PYTHON_BIN=$(which python) \
OUT_ROOT=outputs/CarryBox_svm_v31_full_195d \
bash scripts/server/train_svm_e2e_depth_v3.sh stage1 3
```

#### B2. 底层 Step A 启用“方案 2 姿态根治开关”（微调 / 重训推荐）

若发现空手走路偏跪膝或起身回弹后仰偏大，可开启 **收紧 Pseudo-Huber 拐点（`0.20 rad`）+ 非对称 `2.5×` 后仰惩罚（超 `ref - 4°`）+ 轻度 `hip_pitch/knee` 保真（`0.35`）**：

```bash
# 方式 1：从头按方案 2 姿态约束训练 3001 轮
PYTHON_BIN=$(which python) \
OUT_ROOT=outputs/CarryBox_svm_v31_posture_195d \
POSTURE_HUBER_DELTA=0.20 \
ASYM_BACKLEAN_SCALE=2.5 \
ASYM_BACKLEAN_MARGIN_DEG=4.0 \
LOWER_POSTURE_WEIGHT=0.35 \
bash scripts/server/train_svm_e2e_depth_v3.sh stage1 3

# 方式 2：拿已训好的 3001 轮底层权重热启动微调 500 轮（仅需 ~3 小时）
# （先将已有 model_3000.pt 复制到新 log_dir，再传 --max_iterations 3501 --auto_resume）
mkdir -p outputs/CarryBox_svm_v31_posture_ft/unified_depth
cp outputs/CarryBox_svm_v31_full_195d/unified_depth/model_3000.pt \
   outputs/CarryBox_svm_v31_posture_ft/unified_depth/model_3000.pt
PYTHON_BIN=$(which python) \
OUT_ROOT=outputs/CarryBox_svm_v31_posture_ft \
MAX_ITERS=3501 \
POSTURE_HUBER_DELTA=0.20 \
ASYM_BACKLEAN_SCALE=2.5 \
ASYM_BACKLEAN_MARGIN_DEG=4.0 \
LOWER_POSTURE_WEIGHT=0.35 \
bash scripts/server/train_svm_e2e_depth_v3.sh stage1 3
```

#### B3. 仅运行 Step B（Rollout 采轨 + HER 零存储 Zarr 打包）

```bash
PYTHON_BIN=$(which python) \
OUT_ROOT=outputs/CarryBox_svm_v31_full_195d \
TRACKER_CKPT=outputs/CarryBox_svm_v31_full_195d/unified_depth/depth_tracker_latest.pt \
bash scripts/server/train_generator_rl_v3.sh rollout 0
```

#### B4. 仅运行 Step C1（4-Step Rectified Flow 监督先验训练，~1.5 小时）

```bash
PYTHON_BIN=$(which python) \
OUT_ROOT=outputs/CarryBox_svm_v31_full_195d \
C1_EPOCHS=301 \
bash scripts/server/train_generator_rl_v3.sh c1 0
```

#### B5. 复用已有 Tracker + Step C1 先验，直接快速跑 Step C2（方案 2 RL）→ 评测 → 导出

（例如拿现成的 V2.2 `model_3000` 底层 + 已有 4-Step Flow C1，约 4–5 小时出全套结果）

```bash
export PYTHON_BIN=$(which python)
export OUT_ROOT=outputs/CarryBox_svm_v31_c2_plan2_fast
export TRACKER_CKPT=outputs/CarryBox_svm_e2e_depth_v22_195d/unified_depth/model_3000_depth_tracker.pt
export GEN_C1_DIR=outputs/CarryBox_svm_v30_hlo_passage_195d/depth_flow_generator_c1
export C2_NUM_ENVS=256
export C2_ITERS=250
export SIGMA_MAX=0.12
export INIT_SIGMA=0.06
export CURRIC_WARMUP_FRAC=0.40
export CURRIC_MIN_SCALE=0.15
export W_TORSO_BACKLEAN_PEN=1.5
export TORSO_BACKLEAN_LIMIT_DEG=8.0
export GEN_ASYNC_DELAY=1
export GEN_ASYNC_DELAY_MAX=2
export CONTACT_HYSTERESIS=1
export INTERNAL_SLOSH_PROB=0.20
export ENABLE_V3_STRESS_SUITE=1

bash scripts/server/train_generator_rl_v3.sh c2 0
bash scripts/server/train_generator_rl_v3.sh eval 0
bash scripts/server/train_generator_rl_v3.sh export 0
```

---

### 5.3 【场景 C】运行 V2.3 安全转体基线（纯监督 Diffusion 对照版）

```bash
PYTHON_BIN=$(which python) \
OUT_ROOT=outputs/CarryBox_svm_e2e_depth_v23_195d_safeturn \
ROBOT_SIM2REAL_DR=1 \
bash scripts/server/train_svm_e2e_depth_v23.sh all 2
```

---

### 5.4 【场景 D】500 Hz MuJoCo 全场景闭环评测（S1–S12）与 ONNX 导出

#### D1. 独立运行 500 Hz MuJoCo 端到端评测（开启 S1–S12 完整压力测试套件）

```bash
MUJOCO_GL=egl python -u scripts/sim2real/eval_depth_e2e_mujoco.py \
  --tracker_ckpt outputs/CarryBox_svm_v31_full_195d/unified_depth/depth_tracker_latest.pt \
  --generator_ckpt outputs/CarryBox_svm_v31_full_195d/depth_flow_generator_c2_hlo_v3/checkpoints/latest.ckpt \
  --motion_folder data/CarryBoxUnified_V23_SafeTurn_test \
  --action_delay_steps 1 \
  --gen_async_delay_steps 1 \
  --rtc_delay_50hz 1 \
  --cam_target_age_s 0.05 \
  --rtc_mode inpaint \
  --rtc_overlap_steps 4 \
  --rtc_guidance_weight 1.0 \
  --enable_v3_stress_suite \
  --out_json outputs/CarryBox_svm_v31_full_195d/eval_s1_s12.json
```

**S1–S12 评测矩阵说明**：
- `S1_near_straight` ~ `S8_action_delay2`：标准搬运、侧偏/大偏航、缩小/放大箱、2 个杂物箱、行动延迟 2 步等 8 项基础与 OOD 场景；
- `S9_drop_recovery`：搬运中途强脉冲致掉箱后，验证自主回退重抓并完成放置；
- `S10_far_goal_extrap`：超 `2.2 m` 远距目标外推验证（测试 `obs_goal_clip_m`）；
- `S11_heavy_payload`：重载箱体（含惯量同步缩放）稳定性验证；
- `S12_box_size_variation`：跨箱体尺寸几何泛化验证。

#### D2. 导出板端 ONNX / TensorRT 部署包

导出产物包含：`depth_tracker_58x87.onnx`、`depth_gen_obs_encoder.onnx`、`generator_denoiser_step.onnx`、`generator_norm_cfg.npz`、`tracker_meta.json`、`v3_interface.json`（含 `obs_goal_clip_m` 与 `cmd_env_min/max`）、`bundle_manifest.json` 及 Jetson Orin NX 一键转 TRT 脚本。

```bash
python -u scripts/sim2real/export_onboard_models.py \
  --tracker_ckpt outputs/CarryBox_svm_v31_full_195d/unified_depth/depth_tracker_latest.pt \
  --generator_ckpt outputs/CarryBox_svm_v31_full_195d/depth_flow_generator_c2_hlo_v3/checkpoints/latest.ckpt \
  --out_dir outputs/CarryBox_svm_v31_full_195d/export_e2e_depth_v31 \
  --opset 17
```

---

### 5.5 【场景 E】Unitree G1 实机板端部署（Jetson Orin NX）

板端部署强制遵循 **“离线 Dry-Run → 地面外参自检 → 4 级安全渐进上机”** 流程（所有参数以 `sim2real/configs/g1edu_u2_v6_onboard.yaml` 为唯一事实源）：

```bash
# 1. 无真机离线 Dry-Run 链路自检（验证 ONNX/TRT 加载、3ch Tracker / 1ch Generator 解耦、RTC 与安全护栏）
python -u scripts/sim2real/deploy_g1_onboard.py \
  --config sim2real/configs/g1edu_u2_v6_onboard.yaml \
  --export_dir outputs/CarryBox_svm_v31_full_195d/export_e2e_depth_v31 \
  --perception_mode e2e_depth \
  --level 4_autonomous \
  --enable_flow_rtc --rtc_mode inpaint --rtc_delay_50hz 1 --rtc_overlap_steps 4 \
  --enable_contact_hysteresis \
  --max_steps 100 \
  --dry_run

# 2. 实机免工具 D435i 地面 RANSAC 外参核验（在 Unitree 原厂站立控制下只读运行，不下发力矩）
python -u scripts/sim2real/deploy_g1_onboard.py \
  --config sim2real/configs/g1edu_u2_v6_onboard.yaml \
  --net_if eth0 \
  --check_ground_calib

# 3. 实机渐进测试 Level 2（纯站立，验证底层 Tracker 50 Hz 闭环，务必吊挂安全绳）
python -u scripts/sim2real/deploy_g1_onboard.py \
  --config sim2real/configs/g1edu_u2_v6_onboard.yaml \
  --export_dir outputs/CarryBox_svm_v31_full_195d/export_e2e_depth_v31 \
  --perception_mode e2e_depth \
  --level 2_stand_blind \
  --net_if eth0 \
  --release_motion_switcher \
  --max_steps 500

# 4. 实机完整自主端到端搬箱 Level 4（需先启动 Mid-360 Fast-LIO2 UDP 桥接）
python -u scripts/sim2real/deploy_g1_onboard.py \
  --config sim2real/configs/g1edu_u2_v6_onboard.yaml \
  --export_dir outputs/CarryBox_svm_v31_full_195d/export_e2e_depth_v31 \
  --perception_mode e2e_depth \
  --level 4_autonomous \
  --enable_flow_rtc --rtc_mode inpaint --rtc_delay_50hz 1 --rtc_overlap_steps 4 \
  --enable_contact_hysteresis \
  --target_pos_w 1.25 0.0 0.14 --target_yaw_deg 0.0 \
  --net_if eth0 \
  --release_motion_switcher \
  --max_steps 1500 \
  --log_out sim2real/logs/g1_carrybox_run1.npz
```

---

### 5.6 【场景 F】全量回归测试（33 项 `pytest`）与数据集几何审计

```bash
# 1. 运行全套 33 项核心回归单元测试（CPU 约 20 秒，无需 GPU）
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 python -m pytest -q \
  tests/test_v31_sim2real_hardening.py \
  tests/test_v30_hlo_amp_passage.py \
  tests/test_v23_safeturn_corridor.py \
  tests/test_passage_flow_reinflow.py \
  tests/test_v22_p0_p1_architecture.py

# 2. 只读扫描数据集几何与关节限位审计
python -u scripts/diagnostics/audit_dataset_geometry.py \
  --motion_folder data/CarryBoxUnified_V23_SafeTurn \
  --out_json /tmp/audit_v23_geom.json
```

---

## 6. 关键环境变量速查与日志判读

### 6.1 常用环境变量速查表

| 环境变量 | 生效脚本 | 默认值（V3.1 Plan-2） | 作用 |
| :--- | :--- | :---: | :--- |
| `OUT_ROOT` | `train_svm_e2e_depth_v3.sh` / `train_generator_rl_v3.sh` | `outputs/CarryBox_svm_v30_full_195d` | 全部权重、Zarr、评测与导出的根目录 |
| `NUM_ENVS` / `MAX_ITERS` | `train_svm_e2e_depth_v3.sh` | `4096` / `3001` | Step A 并行环境数与总迭代轮数（显存不足可降至 `3072`） |
| `POSTURE_HUBER_DELTA` | `train_svm_e2e_depth_v3.sh` | `0.45`（微调推荐 `0.20`） | 底层 Pseudo-Huber 拐点（rad），收紧至 `0.20` 增强 `10°–20°` 拉回力 `~4×` |
| `ASYM_BACKLEAN_SCALE` | `train_svm_e2e_depth_v3.sh` | `1.0`（微调推荐 `2.5`） | 底层非对称后仰加重倍率（仅对 `torso_pitch < ref - 4°` 生效） |
| `LOWER_POSTURE_WEIGHT` | `train_svm_e2e_depth_v3.sh` | `0.0`（微调推荐 `0.35`） | 底层轻度 `hip_pitch / knee` 保真权重（消除空手多跪膝） |
| `C2_NUM_ENVS` / `C2_ITERS` | `train_generator_rl_v3.sh` | `256` / `250` | Step C2 并行环境数（约占 12–16 GB 显存）与 PPO 轮数 |
| `SIGMA_MAX` / `INIT_SIGMA` | `train_generator_rl_v3.sh` | `0.12` / `0.06` | ReinFlow 探索噪声上限与初值（防探索发飘） |
| `CURRIC_WARMUP_FRAC` / `CURRIC_MIN_SCALE` | `train_generator_rl_v3.sh` | `0.40` / `0.15` | C2 两阶段难度课程：前 40% 维持 `0.15×` 轻扰动，后 60% 拉满至 `1.0×` |
| `W_TORSO_BACKLEAN_PEN` / `TORSO_BACKLEAN_LIMIT_DEG` | `train_generator_rl_v3.sh` | `1.5` / `8.0` | C2 上躯干超 `-8°` 后仰惩罚权重与死区 |
| `GEN_ASYNC_DELAY` / `GEN_ASYNC_DELAY_MAX` | `train_generator_rl_v3.sh` | `1` / `2` | 评测异步延迟与 C2 训练随机异步延迟上限（50 Hz 步） |
| `CONTACT_HYSTERESIS` / `INTERNAL_SLOSH_PROB` | `train_generator_rl_v3.sh` | `1` / `0.20` | 接触意图 Schmitt 滞回与搬运期箱内晃动扰动概率 |

### 6.2 训练日志健康指标判读

- **Step A 底层日志**：
  - `wm_pos < 3.0 mm`、`wm_obj < 3.0 mm` 表示世界模型动力学拟合收敛；
  - `iter 2000 → 3000` 期间 `anc` 会从 `0.50 → 0.15 → 0.05` 两段退火，正常现象是 `depth_succ` 在此阶段稳步追近 `t0_succ`。
- **Step C2 高层 RL 日志**：
  ```text
  [PASSAGE RL] iter 6/250 | rew=+0.857 | lift=0.37 | succ=0.000 | recov=0.000 | drop=0.005 | fall=0.025 | gdist=1.14m | ood=0.078 | leg=0.112 | bl=6.3deg | curr=0.15 | sig=0.060 | kl=0.0061 | prior=0.0098
  ```
  - `curr`：前 40% 轮固定 `0.15`，之后平滑增至 `1.00`；
  - `sig`：健康范围 `0.04–0.11`（严格受限于 `0.12`）；
  - `bl`：全块平均最大躯干后仰角，健康范围 `< 8.0°`；
  - `kl < 0.03`、`prior < 0.05`、`ood < 0.10` 表示策略紧贴底层可行流形未漂移。

---

## 7. 深入设计文档与历史基线

- **V2.2 18 球 `195-D` + P0/P1 + 三大 BPTT 控制护栏核验报告**：[docs/v22_p0_p1_195d_upgrade_plan.md](docs/v22_p0_p1_195d_upgrade_plan.md)
- **V2.0/V2.1 稳态贴腹搬运与 RTC 连续规划方案**：[docs/v2_stabilization_and_rtc_plan.md](docs/v2_stabilization_and_rtc_plan.md)
- **M1 零穿模与贴腹低肘重定向补丁包**：[third_party/sugar_g1_carrybox_v2/README.md](third_party/sugar_g1_carrybox_v2/README.md)
- **完整修改总方案与实施计划**：[docs/architecture_and_modification_design.md](docs/architecture_and_modification_design.md) / [docs/implementation_plan.md](docs/implementation_plan.md)
- **原版 `fusion v6.0` 扰动基线评测数据**：[docs/baseline_v6_disturbance_results.json](docs/baseline_v6_disturbance_results.json)
