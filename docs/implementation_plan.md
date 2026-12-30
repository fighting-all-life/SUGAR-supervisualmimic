# G1 端到端深度感知搬箱可执行实施方案（v2.1 实装版）

> **仓库与架构**：`misaka142/fusion (v3-carrybox-unified)` × `SuperVisualMimic` × `lhy964183-spec/sugar-g1-carrybox`
> **服务器隔离路径**：`airsea@222.210.35.205` → `/home/airsea/users/zhangxingming/sugar-supervisualmimic`（分支 `feat/svm-e2e-depth`）
> **核心目标**：
> 1. 修正 `sugar-g1-carrybox` 抓握偏边缘问题，批量生成高稳健深中心抓握搬箱数据集；
> 2. 借鉴 `SuperVisualMimic`，将原版 `fusion` 的 **3 模型 / 5 阶段 / 外置几何位姿估计** 架构升级为 **2 模型 / 3 阶段 / 端到端全深度感知**架构（`Refiner + Depth-Tracker` 合二为一单阶段混训 + 零存图 `Depth Diffusion Generator`）；
> 3. 彻底移除 `DepthBoxEstimator`（几何箱体检测）与 `BoxPoseFusionFSM`（近胸盲区掌心 FK 状态机），让 D435i `58×87` 深度图直接驱动双层策略，并在 500 Hz MuJoCo 中通过含箱体动态扰动、尺寸泛化、背景干扰与传感器延迟的闭环对比验收。

---

## 一、 架构对比与端到端数据流

### 修改前（原版 `fusion v6.0`：3 模型 / 5 阶段 + 旁路位姿估计）
```mermaid
flowchart LR
    D435["D435i 深度图 (424x240)"] --> EST["DepthBoxEstimator\n(RANSAC地面+顶面矩形/L形拟合)"]
    EST --> FSM["BoxPoseFusionFSM\n(视觉跟踪 <-> 近胸盲区掌心FK锁定)"]
    LIO["Mid-360 FAST-LIO2"] -->|"仅投目标位姿"| GEN0["Generator (54-D MLP)\n吃 obj_pos_b / obj_ori_b"]
    FSM -->|"obj_pos_b(3)+obj_ori_6d(6)"| GEN0
    FSM -->|"obj_pos_b(3)+obj_ori_6d(6)"| TRK0["Tracker (510-D, 5帧历史)\nStage1 Refiner -> Rollout -> Stage3 Tracker"]
    GEN0 -->|"36-D指令"| TRK0 --> ACT0["29-D 关节动作"]
```

### 修改后（本项目 `feat/svm-e2e-depth`：2 模型 / 3 阶段 + 端到端全深度感知）
```mermaid
flowchart TB
    D1["Phase 1: 数据修正\nsugar-g1-carrybox (grasp_x=-0.02, z=-0.05, palm_y=-0.027)\n-> import_carrybox_unified -> CarryBoxUnified_DeepGrasp (310/47/31)"] --> P12

    subgraph WM1["Phase 2-3: 183-D 全身 15 球 SDF 世界模型 + 零渲染器融合解析深度相机"]
        WM_N["JointWorldModel (183-D + 38-D xi)\n15接触球可微6-DoF箱体SDF (+60D: 上肢7球+下肢双膝/小腿/前脚掌/脚跟8球)\n+ 显式动作延迟通道 (+1D)"]
        RAY["DynamicBoxDepthCamera (零存图 / dynamic=True 单核编译)\n6-DoF OBB + 3随机干扰箱 + 10肢体胶囊自遮挡\n+ D435i DepthNoise + ±15%箱体尺寸DR + DepthPoseRing(lag 2~3, ZOH 2)"]
        WM_N -->|"每想象步 (robot, box)"| RAY
    end

    subgraph P12["Phase 4: Refiner + Depth-Tracker 合二为一 (单阶段混训)"]
        A_ENC["AnchorEncoder (前450 iter 100%, 之后50%)\n890-D特权观测 -> z_anchor(32)"]
        D_ENC["DepthGoalEncoder (450 iter后50%)\n4层CNN(58x87->128) + cmd(36) + 10帧纯本体(930) -> z_depth(32)"]
        S_DEC["唯一共享 SharedDecoder\n[z(32) || 10帧纯本体历史(930)] -> 29-D 动作"]
        A_ENC --> S_DEC
        D_ENC --> S_DEC
        A_ENC -.->|"Latent BC: ||z_depth - sg(z_anchor)||^2 (历史detach)"| D_ENC
    end

    subgraph P3["Phase 5: 零存储 Depth Diffusion Generator (2.5 Hz)"]
        G_N["Depth Generator\n4层CNN(58x87->256) + last_cmd(36) + proprio(32) + 目标点(9)\nTransformer + 16步DDIM -> 36-D 指令"]
    end

    WM_N <-->|"32步可微 WM-BPTT"| P12
    RAY -->|"58x87 深度图 (no_grad)"| D_ENC
    RAY -->|"GPU 在线现算 (Zarr 仅多存17维几何float)"| G_N
    S_DEC -->|"自动导出 26MB 独立 depth_tracker_latest.pt\n单次 Rollout + HER 重标定"| P3
    G_N -->|"36-D 参考指令"| D_ENC

    DEP["Phase 6: 500 Hz MuJoCo & 真机部署 (零位姿估计器 / 零FSM)\nDepthProcessor(424x240->58x87 中位数重采样) + FrameBuffer(now-0.05s)\n+ Mid-360 FAST-LIO2 (仅投影世界目标点) + SafetyGuard"] --> D_ENC
    DEP --> G_N
```

---

## 二、 服务器隔离与运行规范（`airsea@222.210.35.205`）

- **严格只读保护**：绝不修改 `/home/airsea/YXM/`、不修改 `~/.bashrc`、不在共享 `yxm_fusion` 中执行 `pip install -e`、不强占同组活跃 GPU。
- **独立目录布局**：
  ```text
  /home/airsea/users/zhangxingming/sugar-supervisualmimic/
  ├── env.sh                                # 注入本地 PYTHONPATH + OMP_NUM_THREADS=8 + CUDA_VISIBLE_DEVICES
  ├── sugar-g1-carrybox/                    # 已修改深抓参数的数据生成仓库
  └── fusion/                               # 分支 feat/svm-e2e-depth
      ├── descriptions -> /home/airsea/YXM/fusion/descriptions
      ├── data/
      │   ├── raw_v5_deep/                  # v5 8-regime + 双侧镜像原始轨迹
      │   ├── CarryBoxUnified_DeepGrasp/    # 310 train
      │   ├── CarryBoxUnified_DeepGrasp_val/# 47 val
      │   └── CarryBoxUnified_DeepGrasp_test/# 31 test
      ├── scripts/server/train_svm_e2e_depth.sh  # 一键全流程脚本 (stage1/rollout/generator/eval/export/all)
      └── outputs/
          ├── CarryBox_svm_e2e_depth_183d/  # 新版 15 球 183-D 正式训练/采样/评测/导出输出
          └── baseline_disturbance_eval/    # 原版 fusion v6.0 箱体扰动对比评测与视频
  ```
- **EPYC 192 核关键规范**：运行任何 CPU/PyTorch/ONNX 脚本前必须限制 `OMP_NUM_THREADS=4..8` 与 `MKL_NUM_THREADS=4..8`（已写入 `env.sh`），避免 OpenMP 跨核自旋造成 10× 降速。
- **无需 `trainreg`**：直接在 `tmux` 会话中启动长任务；选卡前通过 `nvidia-smi` 选择剩余显存最充裕的卡（当前正式训练在 **GPU 7**，48 GB RTX 4090）。

---

## 三、 六阶段可执行步骤与精确命令

### Phase 1：深中心抓握数据集生成与物理审计

1. **核心参数修改**：
   - `sugar-g1-carrybox/source/sugar_rl/sugar_rl/carrybox/retarget.py`：`foot_standoff_x / carry_standoff_x = half_x + 0.190`、`grasp_x_off = -0.020`（深入箱心 5 cm）、`grasp_z_frac = -0.05`（略低于质心防前倾）。
   - `sugar-g1-carrybox/source/sugar_rl/sugar_rl/carrybox/whole_body.py`：`palm_offset_y = -0.0270`（对齐 G1 URDF 橡胶手掌面）。
   - `fusion/scripts/sugar_rl/import_carrybox_unified.py`：新增 `--src_palm_offset_y -0.0270`，配合 `squeeze_m=0.005`、`palm_toe_in_deg=4.0`。
2. **生成与导入命令**：
   ```bash
   source /home/airsea/users/zhangxingming/sugar-supervisualmimic/env.sh 0
   cd /home/airsea/users/zhangxingming/sugar-supervisualmimic/sugar-g1-carrybox
   python -u scripts/sugar_rl/build_unified_carrybox.py \
     --version v5 --split-dirs --num-train 160 --num-val 24 --num-test 16 \
     --mirror-splits all --seed 2026 --workers 8 \
     --output-dir /home/airsea/users/zhangxingming/sugar-supervisualmimic/fusion/data/raw_v5_deep

   cd /home/airsea/users/zhangxingming/sugar-supervisualmimic/fusion
   for sp in train val test; do
     dst="data/CarryBoxUnified_DeepGrasp$([ "$sp" = "train" ] && echo "" || echo "_$sp")"
     cp -f data/raw_v5_deep/box_spec.json "data/raw_v5_deep/${sp}/box_spec.json"
     python -u scripts/sugar_rl/import_carrybox_unified.py \
       --src "data/raw_v5_deep/${sp}" --dst "${dst}" \
       --src_palm_offset_y -0.0270 --squeeze_m 0.005 --palm_toe_in_deg 4.0
   done
   ```
   > **注**：`left_rubber_hand.STL` 内弯拇指网格在静态网格穿模审计中固有 ~35 mm 读数（原版基线数据亦为 `34.97 mm`），真实物理有效性以 500 Hz MuJoCo 自由箱开环物理抬升测试为准（本数据集达到 **100% 抬升** vs 原版 **0%**）。

---

### Phase 2：零渲染器融合解析深度相机与板端预处理

- **核心模块**：
  - `source/sugar_rl/sugar_rl/supermimic/depth_camera.py`：`DynamicBoxDepthCamera`（相机局部系预变换 + 零 `bmm` 单核融合 `_fused_raycast_scene` + `DepthNoise` + `torch.compile(..., dynamic=True)` 消除动态 batch 重编译）、`DepthPoseRing`（延迟 `2..3` 步 + `zoh_period=2` + `render_now=False` 延迟重置渲染）。
  - `scripts/sim2real/depth_processor.py`：`DepthProcessor`（`424×240→58×87` 中位数重采样，抗实机飞点）+ `FrameBuffer.nearest(now - 0.05)`。
- **验证命令**：
  ```bash
  MUJOCO_GL=egl python -u tests/test_depth_camera.py
  ```

---

### Phase 3–4：世界模型升级与 `Refiner + Depth-Tracker` 单阶段合训

- **核心模块**：
  - `source/sugar_rl/sugar_rl/supermimic/hoi_task.py`：15 球全身解析 6-DoF 箱体 SDF（`WM_BOX_SDF_NUM_SPHERES=15`, `WM_BOX_SDF_DIM=60` → **`183-D`**；上肢/胸前 7 球 + 下肢双膝/双小腿/双前脚掌/双脚跟 8 球，零额外 FK）、可配置 `history_len=10`、`build_pure_proprio_history`（term-major `10×93=930-D`）、`XI_DELAY_DIM=38`。
  - `source/sugar_rl/sugar_rl/supermimic/networks.py`：`DepthGoalEncoder`（4 层 Conv2d `1→16→32→64→64` + LayerNorm/SiLU 投影 `128-D` + MLP）、`MultiEncoderDepthPolicy`、`StandaloneDepthTrackerPolicy`（部署 3 输入 `(depth_58x87, cmd_36, proprio_930) → action_29`）。
  - `source/sugar_rl/sugar_rl/supermimic/trainer.py` & `scripts/supermimic/train.py`：`stage="unified_depth"`、`anchor_warmup_iters=450` 后切 50/50 混训 + detached-history Latent BC、每次保存自动导出 `*_depth_tracker.pt` 与 `depth_tracker_latest.pt`。
- **单测与回归命令**：
  ```bash
  python -u tests/test_unified_depth_policy.py
  python -u tests/test_supermimic_fusion.py
  ```
- **正式训练命令（Step A，已封装进 `scripts/server/train_svm_e2e_depth.sh`）**：
  ```bash
  OUT_ROOT=outputs/CarryBox_svm_e2e_depth_183d bash scripts/server/train_svm_e2e_depth.sh stage1 7
  ```
  等价核心参数：`--task Sugar-G129dof-CarryBox-Refiner --stage unified_depth --policy_arch multi_enc_depth --motion_folder data/CarryBoxUnified_DeepGrasp --num_envs 2048 --wm_batch_size 1024 --policy_batch_size 1024 --history_len 10 --use_box_sdf --use_delay_xi --max_iterations 3001 --wm_warmup_iters 32 --anchor_warmup_iters 450 --anchor_mix_frac 0.50 --latent_bc_weight 0.25 --action_delay_prob 0.50 --action_delay2_prob 0.25 --delay_warmup_iters 600 --depth_lag_min 2 --depth_lag_max 3 --depth_zoh_period 2 --depth_bg_boxes 3 --depth_box_size_rand 0.15 --stand_still_weight 0.8 --stand_still_ratio 0.18 --flat_feet_weight 12.0 --palm_slip_weight 0.35 --cmd_noise_scale 2.0 --save_interval 500 --compile --auto_resume --headless`。

---

### Phase 5：单次 Rollout + 零存储 `Depth Diffusion Generator`

- **核心模块**：
  - `scripts/supermimic/play.py`：兼容 `StandaloneDepthTrackerPolicy` 与 `MultiEncoderDepthPolicy`，在线跑 `DynamicBoxDepthCamera + DepthPoseRing` 采集高质量轨迹。
  - `scripts/sugar_rl/process_tracker_rollout.py`：在 Zarr 额外写入 17 维世界几何浮点（`root_pos_w/root_quat_w/obj_pos_w/obj_quat_w/box_size`），零图片存储。
  - `source/sugar_il/sugar_il/{dataset/generator_dataset.py, model/encoder/generator_state_encoder.py, policy/generator.py, wrapper/sugar_il_wrapper.py}`：`use_depth=True` 时跳过 `obj_pos_b/obj_ori_b`，在 GPU 懒加载非 Module 深度相机实时合成 `58×87` 深度图送入 4 层 CNN（不污染 `state_dict`），`LinearNormalizer` 自动透传 `depth_img`。
- **单测与训练命令（Step B & Step C）**：
  ```bash
  python -u tests/test_depth_generator.py
  bash scripts/server/train_svm_e2e_depth.sh rollout 7
  bash scripts/server/train_svm_e2e_depth.sh generator 7
  ```

---

### Phase 6：500 Hz MuJoCo 端到端闭环评测、扰动对比与机载导出

- **核心模块**：
  - `scripts/sim2real/eval_depth_e2e_mujoco.py`：500 Hz MuJoCo 端到端深度评测器（**零 `DepthBoxEstimator`、零 `BoxPoseFusionFSM`**），支持 `S1~S4 / S6_delay / S7_oob_small(0.88x) / S7_oob_large(1.12x) / S8_clutter`。
  - `scripts/sim2real/eval_box_disturbance_video.py`：**修改前后统一动态扰动对比评测与 MP4 录屏工具**（同时支持 `legacy_pose` 原版 `v6.0` 与 `e2e_depth` 新版），在 G1 走向箱子过程中对箱体施加可控位置/偏航/侧向推力扰动，录制含第三视角 + 顶部视角 + D435i 实时深度伪彩画中画 + HUD 指标叠加的对比视频！
  - `scripts/sim2real/export_onboard_models.py` & `scripts/sim2sim/export_policy_onnx.py` & `scripts/sim2real/generator_numpy_runtime.py`：自动识别并导出 `depth_tracker_58x87.onnx` + `depth_gen_obs_encoder.onnx` + `generator_denoiser_step.onnx` + `generator_norm_cfg.npz` + `build_trt85_engines.sh`，强制校验 `NumpyDDIMGeneratorRuntime` 数值误差 `< 2e-5`。
  - `scripts/sim2real/deploy_g1_onboard.py`：新增 `--perception_mode e2e_depth --depth_target_age_sec 0.05`，保留 `SafetyGuard` 与 `Mid360WorldMapper`（仅投目标点），跳过外置箱体位姿解算与盲区 FSM。
- **单测与一键全流程命令（Step D）**：
  ```bash
  MUJOCO_GL=egl python -u tests/test_phase6_e2e_depth.py
  bash scripts/server/train_svm_e2e_depth.sh eval 7
  bash scripts/server/train_svm_e2e_depth.sh export 7
  # 或一键串联 Step A -> B -> C -> D（15 球 183-D 全新目录）：
  OUT_ROOT=outputs/CarryBox_svm_e2e_depth_183d bash scripts/server/train_svm_e2e_depth.sh all 7
  ```

---

### V2.0 / V2.1 稳态贴腹搬运与 RTC 连续规划执行命令（`feat/svm-e2e-depth-v2` 183-D 最新）

1. **V2.0/V2.1 专项单元测试（M2 奖励/梯度 + M3 真实镜像配对/在线等变 + M4 RTC `inpaint/vjp`/C1/C2 损失）**：
   ```bash
   CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 python -u tests/test_v2_stabilization_and_rtc.py
   ```
2. **V2.1 183-D 全流程一键训练（`CarryBoxUnified_V21_AbdomenCarry` 贴腹低肘微后仰数据集 + M2/M3 183-D Unified Depth + M4 C1/C2 Depth Generator + RTC 500 Hz 评测）**：
   ```bash
   tmux new-session -d -s svm_v21_183d \
     "cd /home/airsea/users/zhangxingming/sugar-supervisualmimic/fusion && \
      PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
      PYTHON_BIN=/home/airsea/users/zhangxingming/sugar-supervisualmimic/bin/zxm_svm_v21_183d \
      OUT_ROOT=outputs/CarryBox_svm_e2e_depth_v21_183d \
      MOTION_DIR=data/CarryBoxUnified_V21_AbdomenCarry \
      TEST_MOTION_DIR=data/CarryBoxUnified_V21_AbdomenCarry_test \
      NUM_ENVS=4096 RTC_MODE=inpaint \
      bash scripts/server/train_svm_e2e_depth_v2.sh all 4 \
      2>&1 | tee -a /home/airsea/users/zhangxingming/sugar-supervisualmimic/train_v21_183d_gpu4.log"
   ```
   详细原理、超参说明与验收门禁见 [docs/v2_stabilization_and_rtc_plan.md](v2_stabilization_and_rtc_plan.md)；若需 18 球 `195-D` 全包络 + P0/P1 架构升级版，请切换至分支 `feat/svm-e2e-195D`。

### V2.2 18 球全包络 `195-D` + P0/P1 + 三大 BPTT 控制护栏执行命令（`feat/svm-e2e-195D` 旗舰版）

1. **V2.2 专项架构、姿态保真、双腿屏障、纯腿部噪声、导出与旧权重兼容性测试（10/10 PASS，纯 CPU 零干扰）**：
   ```bash
   CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 python -u tests/test_v22_p0_p1_architecture.py
   CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 python -u tests/test_v2_stabilization_and_rtc.py
   CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 python -u tests/test_unified_depth_policy.py
   ```
2. **V2.2 `195-D` + 全量本体 Sim2Real DR Step A 训练（18 球全包络 SDF + 3 帧深度 + 二段退火 + D435i 视差镜像 + `[0.4, 3.0] kg / ±4 cm CoM` + 5 项本体硬件 DR + 三大 BPTT 控制护栏）**：
   ```bash
   tmux new-session -d -s svm_v22_195d_sim2real \
     "cd /home/airsea/users/zhangxingming/sugar-supervisualmimic/fusion && \
      PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
      PYTHON_BIN=/home/airsea/users/zhangxingming/sugar-supervisualmimic/bin/zxm_svm_v22_sim2real \
      OUT_ROOT=outputs/CarryBox_svm_e2e_depth_v22_195d_sim2real \
      ROBOT_SIM2REAL_DR=1 \
      NUM_ENVS=3072 WM_BATCH_SIZE=2048 POLICY_BATCH_SIZE=1536 RTC_MODE=inpaint GEN_ASYNC_DELAY=3 \
      bash scripts/server/train_svm_e2e_depth_v22.sh all 2 \
      2>&1 | tee -a /home/airsea/users/zhangxingming/sugar-supervisualmimic/train_v22_195d_sim2real_gpu2.log"
   ```
3. **PASSAGE 范式高层 Generator 训练（Step B Rollout → Step C1 4 步 Flow Matching 监督预训练 → Step C2 冻结 Tracker ReinFlow PPO 闭环后训练 → Step D1/D2 500 Hz 评测与 ONNX 导出）**：
   ```bash
   # 先运行 PASSAGE 6/6 单元测试
   CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 python -u tests/test_passage_flow_reinflow.py

   # 一键全流程（从已训好的 depth_tracker_latest.pt 出发，支持 stage: rollout | c1 | c2 | eval | export | all | full）
   tmux new-session -d -s svm_passage_rl \
     "cd /home/airsea/users/zhangxingming/sugar-supervisualmimic/fusion && \
      OUT_ROOT=outputs/CarryBox_svm_e2e_depth_v22_195d_sim2real \
      TRACKER_CKPT=outputs/CarryBox_svm_e2e_depth_v22_195d_sim2real/unified_depth/depth_tracker_latest.pt \
      C1_EPOCHS=601 C2_NUM_ENVS=256 C2_ITERS=300 BOX_DISTURB_PROB=0.45 ROBOT_SIM2REAL_DR=1 \
      bash scripts/server/train_generator_rl_passage.sh full <GPU_ID> \
      2>&1 | tee -a /home/airsea/users/zhangxingming/sugar-supervisualmimic/train_passage_rl.log"
   ```
   > 48 GB 单卡独占时 Step A 可用 `NUM_ENVS=4096, POLICY_BATCH_SIZE=2048`；与他任务共卡时推荐 `NUM_ENVS=3072, POLICY_BATCH_SIZE=1536`（峰值显存 `~26.5 GB`）；PASSAGE Step C2 用 `C2_NUM_ENVS=192..256`（峰值显存 `~11–16 GB`）。详细设计见 [docs/v22_p0_p1_195d_upgrade_plan.md](v22_p0_p1_195d_upgrade_plan.md)。

---

## 四、 修改前后对比评测协议（含接近阶段箱体动态扰动）

为了公平量化“原版 `fusion v6.0`（旁路位姿估计 + FSM）”与“升级版 `feat/svm-e2e-depth`（端到端 `58×87` 深度感知）”在动态真实场景下的差距，统一采用以下 500 Hz MuJoCo 扰动评测集并录制同步视频：

| 场景 ID | 初始箱体位姿 | 目标放置位姿 | G1 接近过程箱体扰动设置 | 考察重点 |
| :--- | :--- | :--- | :--- | :--- |
| **`D0_nominal`** | `(0.70, 0.00, 0.14)` | `(1.45, 0.00, 0.14)` | 无扰动（基准对照） | 正常搬运起升、落点精度与稳态站立 |
| **`D1_lateral_shift`** | `(0.85, 0.00, 0.14)` | `(1.55, 0.00, 0.14)` | 当 G1 接近至距箱 `~0.45 m` 时，施加侧向脉冲推力使箱体沿 `+Y` 滑动 `~15–20 cm` 并伴轻微旋转 | 接近期箱体突发横移的重规划与抓握重对准 |
| **`D2_push_back_yaw`** | `(0.80, 0.00, 0.14)` | `(1.55, 0.15, 0.14)` | 当 G1 接近至距箱 `~0.48 m` 时，沿 `+X` 推远 `~15 cm` 并施加约 `+25°` 偏航扰动 | 箱体后退 + 偏航旋转时的视觉追随与抓取稳健性 |
| **`D3_double_nudge`** | `(0.90, -0.10, 0.14)` | `(1.60, 0.15, 0.14)` | 接近过程中分 2 次连续轻推（先 `+Y` 后 `-Y` + 偏航） | 连续动态扰动下的追踪迟滞、检测失效与抗摔性 |
| **`D4_oob_size_clutter`** | `(0.75, 0.00, 0.14)` | `(1.50, 0.00, 0.14)` | 箱体尺寸缩放 `0.88×` + 场地旁放 2 个干扰箱 + 接近期侧向轻推 | 检验 `DepthBoxEstimator` 固定尺寸/单箱假设失效 vs 端到端深度泛化 |
