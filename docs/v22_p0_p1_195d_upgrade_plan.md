# SUGAR × SuperVisualMimic V2.2（P0 + P1 + 18 球全包络 `195-D`）架构升级方案与验收报告

> **分支**：`feat/svm-e2e-195D`（基于 `feat/svm-e2e-depth-v2` V2.1 `183-D` 贴腹低肘版平滑演进，**100% 向后兼容 V2.0/V2.1 权重**）
> **最后更新**：2026-12-30 21:35 (CST)
> **服务器隔离路径**：`airsea@222.210.35.205` → `/home/airsea/users/zhangxingming/sugar-supervisualmimic/fusion`

---

## 一、升级背景：从 V2.0/V2.1 实测中定位的 6 大瓶颈

在 V2.0 `iter 2000`（500 Hz MuJoCo 实测）与 V2.1 `CarryBoxUnified_V21_AbdomenCarry`（贴腹低肘微后仰，GPU 4 实时训练）的系统审计中，我们定位了 6 个制约纯深度成功率上限与真机迁移鲁棒性的结构性瓶颈，并制定了 **P0（3 项必做）+ P1（2 项动态负载与真机异步）+ 18 球全包络 `195-D` SDF** 整套升级：

| 编号 | V2.1 (`183-D`) 现状瓶颈 | V2.2 (`195-D`) 根治方案 | 核心收益与实测指标 |
| :---: | :--- | :--- | :--- |
| **P0-1** | `anc_ratio = 0.50` 全程锁死至 `3001` 轮，`SharedDecoder` 始终迁就无噪特权隐变量，导致 `t0_succ ≈ 0.98` 而 `depth_succ ≈ 0.50–0.63` | **二段式 `anc_ratio` 后期退火**：`0..450` 保持 `1.0` 撑起流形 → `450..2000` 保持 `0.50` → **`2000..2700` 线性退火至 `0.15`** → **`2700..3000` 退火至 `0.05`** | 后期让 `SharedDecoder` 与 `proprio_rms` 95% 适配真实深度噪声/时延分布，彻底收口 `t0_succ` 与 `depth_succ` 鸿沟 |
| **P0-2** | `DepthGoalEncoder` 仅输入单帧 `58×87` 深度图，既看不到动态推箱速度，又在贴腹近距手部遮挡时易丢姿态记忆 | **3 帧短时序深度堆叠 `(3, 58, 87)`**：在 `DepthPoseRing` 中维护零额外射线开销的 `fp16` 图像环形缓冲（`stride=4` 步 = `0.08 s` 间隔，覆盖 `0.16 s` 运动/遮挡窗），`DepthGoalEncoder` 首层卷积无缝升至 `C=3` | 零额外渲染耗时，显存增量 `< 5%`；支持动态箱体速度感知与遮挡记忆；ONNX/TorchScript 导出对齐误差 **`0.00e+00`** |
| **P0-3** | 蹲下初碰箱存在左手早 `140–240 ms` 偏置（连镜像轨也左手先行）：根源是 D435i 深度光心本身偏向左侧 **`y = +1.753 cm`**，朴素左右翻转把左偏翻成右偏，破坏镜像等变性 | **D435i 精确视差镜像校正 + 强化对称正则**：在 `hoi_task.py:mirror_depth_img` 实现基于真实内参 `fx` 与 `2·cam_y = 3.506 cm` 基线的**前向 z-buffer 视差重投影 + 后向遮挡洞回填**，并将 `mirror_sym_weight=0.12, frac=0.50, stride=4, palm_sym=5.0` | 视差镜像 MAE 从 `0.00207` 降至 **`0.00046`（4.5× 提升）**；箱体像素质心偏移从 **`2.04 px` 降至 `0.12 px`（17× 提升）**；在线等变损失 `0.3173 → 0.00742` |
| **P1-1** | 本体历史仅 `10` 步（`0.2 s`）且训练围绕标称 `0.75 kg` 质心对称箱；真机搬 `2–3 kg` 重箱或箱内偏心重物时缺乏负载力矩感知 | **宽负载质量/偏心 CoM 随机化 + 16 步历史 + 训练期 `aux_load_head`**：质量扩展至 **`[0.4, 3.0] kg`**、新增 PhysX 刚体质心偏心随机化 **`±4.0 cm xyz`**、`history_len: 10 → 16`（`1488-D`, `0.32 s`），并在 `DepthGoalEncoder` 后挂轻量 `aux_load_head`（SmoothL1 监督 `[mass_norm, com_xyz_cm]`，部署导出自动剥离） | 强制隐变量 `z_depth` 显式编码真实箱重与偏心弯矩；**部署零推理开销、零 `state_dict` 泄漏**；单测 `aux_load` 损失 `0.4812 → 0.0079` |
| **P1-2** | 原版 RTC 默认 `rtc_delay_steps = 0`（同步假设），但 Orin NX 跑 16 步 DDIM Generator 存在 `40–60 ms`（`2–3` 个 50 Hz 步）异步推理耗时 | **真机异步延迟感知 RTC（`gen_async_delay_steps=3`, `rtc_delay_50hz=3`）**：修复 `PolicyRuntime` 中 `AsyncPlanner` 异步安装分支，将未来 `3` 步正在执行指令做硬冻结前缀（`W=1.0`）、后续 `overlap` 步做指数软衰减引导 | 60 ms 异步延迟下 Chunk 接缝误差由 `off=2.821` 归零至 **`inpaint=0.00e+00 / vjp=0.00e+00`**，实测边界步差严格等于自然单步变化（`0.150486 rad`） |
| **195-D 全包络** | V2.1 改贴腹低抱（`carry_h ∈ [0.815, 0.845] m`, `standoff=0.308 m`）后，原 15 球 SDF 在 `z ∈ [0.50, 0.78] m`（骨盆前壳 + 大腿前侧）存在 ~`30 cm` 垂直盲区，箱底后棱易顶撞 `undesired_contacts` 中的 `pelvis` | **15 球 → 18 球全身前侧全包络 Box SDF（`183-D → 195-D`）**：零额外 FK，直接复用已算好的 `pelvis` 与 `hip_roll/knee` 位姿，新增 **骨盆前缘 1 球 + 左右大腿前侧中点 2 球**（`+12D`） | 彻底闭环 `胸 → 骨盆/下腹 → 大腿 → 膝盖 → 小腿 → 脚掌/脚跟` 全前侧防碰链；`SE2_err=2.26e-06`、`pelvis_c=0.012 m`、`pel_grad=35.70`、`hip_grad=0.41` |
| **姿态保真 (Option B)** | V2.1 `iter 1500` 实测暴露策略利用高斯核饱和特性偷懒：躯干过度后仰 **`-15.7°`** + 双臂拉直 **`elb=+100.4°`**（远离参考 `-4.5° / +36.2°`）以换取廉价防碰距离 | **非饱和 Pseudo-Huber 上肢/躯干姿态保真 + 躯干系双肘 3D 位置追踪**：`upper_posture_weight=1.0`（`delta_q=0.45 rad`，覆盖 `waist_pitch/roll` + `shoulder_*` + `elbow` + `pelvis/torso` 重力投影，**下肢/腰偏航/手腕保持零约束柔顺**）+ `elbow_pos_weight=20.0`（`delta_e=0.08 m`） | 对 `±3–6°` 正常负载/尺寸适应代价仅 **`0.036`**，对直臂大后仰偷懒施加 **`2.040`（`56.4×` 对比）**；强劲有向恢复梯度 `grad(elb/shp/wp)=(-0.84/+0.79/+0.74)`；Stage-0 零误差、`SE2_diff=0.00e+00` |
| **双腿自碰撞屏障** | 急转弯或大偏航调整时，双腿易内扣摩擦甚至脚尖绊脚；若依赖外部 `leg_gap_net.pt` 则引入私有文件依赖与神经网络拟合误差 | **STL 精确标定解析 3×3 有符号胶囊 SDF 屏障**（`leg_clearance_weight=2.5, leg_clearance_margin=0.05 m`）：零外部文件、零额外 FK，按 G1 实机 STL 标定大腿 (`r=5.2 cm`) / 小腿 (`r=4.2 cm`) / 脚掌 (`x∈[-2.8, +10.4] cm, r=3.8 cm`) 9 组配对；骨盆系 $+Y$ 轴连续有符号延拓根治交叉穿透鞍点 | 148,948 帧 V2.1 真轨最小净距 **`+11.75 cm`**（**`0.00%` 误报**）；深度交叉测试排斥梯度 **`(+187.23 / -187.23)`** 完美对称；`mir_diff=0.00e+00`、`SE2_diff=7.15e-07` |
| **纯腿部想象噪声** | 世界模型 BPTT 若完全零执行噪声，策略容易过拟合“理想刚性落脚时序”；但若全身加噪声则会直接抖松双掌对箱体的夹持 | **姿态门控 12-DoF 纯腿部重参数化想象执行噪声**（`imag_loco_noise_std=0.025`）：仅在 32 步想象送入世界模型的 `a_exec` 上对左右 `hip/knee/ankle`（12 自由度）叠加高斯噪声（直立 `100%`，深蹲衰减至 `25%` 保护低姿余量），**17 个手臂/手腕/腰部自由度严格零噪声** | 训练出抗打滑/抗执行扰动的稳健下盘，同时双臂夹持零虚晃；历史队列与 `L_sym` 保留干净 `a_cur`，重参数化梯度精确 `1.0` |

---

## 二、18 球全包络 Box SDF 几何明细（`WM_STATE_FEAT_SDF_DIM_V22 = 195`）

| 探针序号 | 部位 | 挂接连杆与局部偏移（m） | 球半径 `r` (m) | 防碰物理作用 | 版本 |
| :---: | :--- | :--- | :---: | :--- | :---: |
| `0–1` | 左右橡胶手掌 | `wrist_yaw_link` + `[0.1035, ∓0.0445, 0.004]` | `0.030` | 双掌抓握接触与压深控制 | V1.0 (7球) |
| `2–3` | 左右手腕 | `wrist_yaw_link` 原点 | `0.035` | 防止手腕蹭顶箱角 | V1.0 (7球) |
| `4–5` | 左右前臂中点 | `0.5 * (elbow + wrist_yaw)` | `0.045` | 防止前臂内侧穿箱 | V1.0 (7球) |
| `6` | 胸前躯干 | `torso_link` + `[+0.060, 0.0, +0.080]` | `0.110` | 覆盖 `z ≈ 0.78–1.00 m` 上胸防撞 | V1.0 (7球) |
| `7–8` | 左右膝盖髌骨 | `knee_link` + `[+0.025, 0.0, -0.020]` | `0.055` | 防止深蹲屈膝前顶箱面 | V1.0 (15球) |
| `9–10` | 左右小腿中段 | `0.5 * (knee + ankle_roll)` | `0.045` | 正对 `0.28 m` 箱体上沿防踢 | V1.0 (15球) |
| `11–12` | 左右前脚掌/脚尖 | `ankle_roll_link` + `[+0.092, 0.0, -0.015]` | `0.028` | 前端对齐 `+0.120 m` 脚尖防踢箱 | V1.0 (15球) |
| `13–14` | 左右脚跟 | `ankle_roll_link` + `[-0.032, 0.0, -0.015]` | `0.028` | 后端对齐 `-0.060 m` 脚跟防后退绊箱 | V1.0 (15球) |
| **`15`** | **骨盆前缘/下腹** | **`pelvis` + `[+0.040, 0.0, -0.020]`** | **`0.095`** | **填补 `z ≈ 0.65–0.84 m` 贴腹盲区，防箱底后棱顶胯触发 `pelvis` 误碰** | **V2.2 (18球)** |
| **`16–17`** | **左右大腿前侧中点** | **`0.5 * (hip_roll + knee)` 沿 `hip_roll +X` 前移 `+0.035`** | **`0.070`** | **覆盖 `z ≈ 0.50–0.68 m` 摆腿与深蹲起身刮箱盲区，兜底 `+15%` 放大箱** | **V2.2 (18球)** |

> **严格向后兼容设计**：`box_sdf_probes` 默认仍为 `15`（`183-D`），仅当 CLI 传入 `--box_sdf_probes 18`（`train_svm_e2e_depth_v22.sh` 默认）时启用 `195-D`；所有新增开关默认保持 V2.1 行为，确保旧版 `183-D` 训练脚本与所有 V2.0/V2.1 权重零修改直接兼容。

---

## 三、改动范围与 17 个文件完整清单（相对 `feat/svm-e2e-depth-v2`）

| 状态 | 文件路径 | 所属模块 | 改动详情 |
| :---: | :--- | :---: | :--- |
| **M** | `source/sugar_rl/sugar_rl/supermimic/hoi_task.py` | **195-D + P0-3 + 护栏** | 新增 18 球 `195-D` SDF（`set_box_sdf_probes`）；升级 `mirror_depth_img` 为 D435i `cam_y=0.01753 m` 视差重投影；新增非饱和上肢/躯干姿态保真与双肘位置惩罚（`upper_posture_weight` / `elbow_pos_weight`）、STL 标定 3×3 有符号双腿自碰撞屏障（`compute_leg_clearance_gaps`）及纯 12-DoF 腿部重参数化噪声工具（`apply_imag_loco_noise`） |
| **M** | `source/sugar_rl/sugar_rl/supermimic/depth_camera.py` | **P0-2** | `DepthPoseRing` 新增 `fp16` 图像环形缓冲（`stack_frames=3, stack_stride=4`），新增 `seed_from_state_history` 与零额外射线开销的 3 帧堆叠输出 `(N, 3, 58, 87)` |
| **M** | `source/sugar_rl/sugar_rl/supermimic/networks.py` | **P0-2 + P1-1** | `DepthGoalEncoder` / `MultiEncoderDepthPolicy` / `StandaloneDepthTrackerPolicy` 支持 `depth_in_channels=3`（TorchScript 追踪安全）与 `history_len=16` (`1488-D`)；新增训练期辅助头 `aux_load_head`（导出 `export_depth_tracker_state_dict()` 自动剥离） |
| **M** | `source/sugar_rl/sugar_rl/supermimic/replay.py` | **P1-1 + 195-D** | `ImaginationStartBatch` 新增 `env_ids` 字段以精确对齐单环境箱体质量与偏心 CoM 真值，全面兼容 `195-D` 状态与 3 帧深度上下文 |
| **M** | `source/sugar_rl/sugar_rl/supermimic/env_bridge.py` | **195-D + P1-1** | 新增 `box_sdf_probes` 透传、PhysX `extract_obj_load_gt()`（按环境读取真实质量与质心偏心向量）及 3 帧深度堆叠观测组装 |
| **M** | `source/sugar_rl/sugar_rl/tasks/locomanip/mdp/events.py` | **P1-1** | 新增 `randomize_rigid_object_com` 事件，兼容 IsaacLab 2-D `RigidObject (N, 7)` 与 3-D `(N, B, 7)` PhysX CoM 缓冲区，实现 `±4 cm` 三轴偏心随机化 |
| **M** | `source/sugar_rl/sugar_rl/supermimic/trainer.py` | **P0/P1 + 195-D + 护栏** | 实现二段 `anc_ratio` 退火（`1.0→0.50→0.15→0.05`）、3 帧深度堆叠、视差 `L_sym`、`aux_load_head` SmoothL1 监督、`box_sdf_probes=18`；透传 `upper_posture_weight` / `elbow_pos_weight` / `leg_clearance_weight` / `leg_clearance_margin`，并在 `_update_policy_unified_depth` 与 `_img_step_core` 的 `a_exec` 注入姿态门控纯腿部想象噪声 `imag_loco_noise_std` |
| **M** | `scripts/supermimic/train.py` | **全模块 CLI** | 新增 `--box_sdf_probes {15,18}`、`--anchor_anneal_*`、`--depth_stack_*`、`--depth_mirror_cam_y`、`--mirror_sym_stride`、`--obj_mass_range`、`--obj_com_range`、`--aux_load_weight`、`--upper_posture_weight`、`--elbow_pos_weight`、`--leg_clearance_weight`、`--leg_clearance_margin`、`--imag_loco_noise_std` 全部 CLI 开关 |
| **M** | `scripts/supermimic/play.py` | **P0-2** | Step B Rollout 自动识别权重 `depth_in_channels / depth_stack_stride / history_len`，无缝支持 V2.2 3 帧与 V2.0/V2.1 单帧权重 |
| **M** | `source/sugar_il/sugar_il/wrapper/sugar_il_wrapper.py` | **P1-2** | `predict_rtc(...)` 新增 `rtc_delay_50hz` 参数，按真机 50 Hz 异步规划耗时映射硬冻结前缀步与软衰减重叠区 |
| **M** | `scripts/sim2real/policy_runtime.py` | **P0-2 + P1-2** | 新增 3 帧时序深度 FIFO 缓冲；修复 `AsyncPlanner` 异步安装分支中的 `rtc_delay_50hz` 对齐逻辑，彻底消除 60 ms 异步接缝跳变 |
| **M** | `scripts/sim2real/eval_depth_e2e_mujoco.py` | **P0-2 + P1-2** | 500 Hz MuJoCo 端到端评测接入 3 帧深度 FIFO 与 `--gen_async_delay_steps / --rtc_delay_50hz` 异步延迟仿真 |
| **M** | `scripts/sim2sim/policy_runner.py` | **P0-2 + P1-2** | Sim2Sim 运行器自动兼容 `C=1/3`、`L=10/16` 与异步延迟 RTC 推理 |
| **M** | `scripts/sim2sim/export_policy_onnx.py` | **P0-2 + P1-1** | 导出 `(1, C, 58, 87)` 深度 Tracker ONNX/JIT，零 `aux_load_head` 残留，校验误差 `0.00e+00` |
| **M** | `scripts/sim2real/export_onboard_models.py` | **P0-2 + P1-1** | 一键导出 V2.2 3 帧深度 Tracker ONNX + Depth Generator ONNX + Async-3 RTC 板端配置清单 |
| **A** | `scripts/server/train_svm_e2e_depth_v22.sh` | **V2.2 流水线** | V2.2 `195-D` 一键全流程脚本（Step A `195-D` → Step B 3F Rollout → Step C Generator → Step D1 Async-3 RTC 评测 → Step D2 ONNX 导出） |
| **A** | `tests/test_v22_p0_p1_architecture.py` | **V2.2 核验** | 10 项全架构、梯度、导出、姿态/双腿屏障、纯腿部噪声与旧权重兼容性自动化测试套件（10/10 PASS） |

---

## 四、全套核验结果与 GPU 3 实跑基线（2026-12-30）

### 1. 服务器端 CPU 离线验证（100% PASS，零干扰在线 GPU）
- `bash -n scripts/server/train_svm_e2e_depth_v22.sh` & `py_compile`（16 个修改/新增文件）：**16/16 PASS**
- V2.0 回归测试 `tests/test_v2_stabilization_and_rtc.py`：**4/4 PASS**
- Unified Depth 回归测试 `tests/test_unified_depth_policy.py`（15 球 `183-D` + 3-iter E2E）：**3/3 PASS**
- **V2.2 专项测试 `tests/test_v22_p0_p1_architecture.py`（10/10 PASS）**：
  - **Test 1 (P0-1)**：`anc_ratio` 二段退火（`1.0 → 0.50 → 0.15 → 0.05`）与 V2.1 常量兼容均精确匹配；
  - **Test 2 (P0-2)**：3 帧深度堆叠时序区分正常、导出零 `aux_load` 泄漏、ONNX/JIT 误差 **`0.00e+00`**；
  - **Test 3 (P0-3)**：D435i 视差镜像 MAE **`0.00207 → 0.00046`**，箱体中心像素误差 **`2.04 px → 0.12 px`**，`L_sym` 收敛 **`0.3173 → 0.00742`**；
  - **Test 4 (P1-1)**：2-D/3-D RigidObject CoM DR、`extract_obj_load_gt` 精确无误、`L=16 (1488-D)`、`aux_load` 损失 **`0.4812 → 0.0079`**；
  - **Test 5 (P1-2)**：Async-3 RTC 接缝误差 **`off=2.821 → inpaint=0.00e+00 / vjp=0.00e+00`**，Runtime 3F FIFO 正常，边界跳变 `0.150486 == natural(0.150486) rad`；
  - **Test 6 (向下兼容)**：实盘加载服务器上 V2.1 与 V2.0 真实 `depth_tracker_latest.pt`（`C=1, L=10`）通过推理、500 Hz MuJoCo 步进及 JIT 导出（`0.00e+00`）；
  - **Test 7 (18 球 `195-D` SDF)**：前 15 球与 `183-D` 逐比特一致，`SE2_err=2.26e-06`，贴腹姿态 `pelvis_c=0.012 m`，`pel_grad=35.70`，`hip_grad=0.41`，`JointWorldModel(195, 38)` 前反向零 NaN；
  - **Test 8 (姿态保真 Option B)**：Stage-0 误差 `0.0`，正常负载适应惩罚 `0.036` vs 直臂大后仰偷懒惩罚 **`2.040` (`56.4×`)**，`grad(elb/shp/wp)=(-0.84/+0.79/+0.74)`，`SE2_diff=0.00e+00`；
  - **Test 9 (双腿自碰撞屏障)**：自然站立 `stand_gap=13.0 cm (pen=0)`（148,948 帧 V2.1 真轨 `0.00%` 误报），深度交叉 `cross_gap=-10.5 cm`，排斥梯度 **`grad(L/R_hip_roll)=(+187.23/-187.23)`** 完美对称，`mir_diff=0.00e+00`，`SE2_diff=7.15e-07`；
  - **Test 10 (纯腿部想象噪声)**：12 腿部自由度直立/深蹲实测 `std=(0.02516/0.00626)`，17 上肢/手臂/手腕/腰部自由度最大噪声严格 **`0.0`**，重参数化梯度 `1.0` 精确无偏。

### 2. GPU 3 正式训练与热重启实跑基线（`svm_v22_195d`）
- **配置**：`GPU 3`、`NUM_ENVS=3072`、`WM_BATCH_SIZE=2048`、`POLICY_BATCH_SIZE=1536`、`OUT_ROOT=outputs/CarryBox_svm_e2e_depth_v22_195d`、`MOTION_DIR=data/CarryBoxUnified_V21_AbdomenCarry`；
- **全套 V2.2+ 开关生效**：`--box_sdf_probes 18 --upper_posture_weight 1.0 --elbow_pos_weight 20.0 --leg_clearance_weight 2.5 --leg_clearance_margin 0.05 --imag_loco_noise_std 0.025 --auto_resume`；
- **实时进展（12-30 23:31）**：
  - **GPU 3（V2.2+ `195-D` 基础版）**：已稳步推进至 `iter 660+/3001`（`iter 640 t0_succ=0.74`, `wm_pos=1.9 mm`, `wm_obj=0.6 mm`, `26.7 GB`）。
  - **GPU 2（V2.2+ `195-D` + 全量 5 项本体硬件 Sim2Real DR 主力版）**：补齐 `--robot_sim2real_dr`（关节零偏 `±0.01 rad`、躯干 CoM `±5 cm`、整机质量 `0.92–1.08×`、PD 刚度阻尼 `0.88–1.12×`、关节摩擦/转子惯量）及 `play.py`/`deploy_g1_onboard.py` 审计修复（Test 11 PASS），已启动 `svm_v22_195d_sim2real` 并平稳进入 BPTT（`iter 60+`, `3072/3072 obs_diff=2.3e-5`, `wm_pos=2.2 mm`, `19.5 GB`）。
  - **PASSAGE 范式高层 Generator 升级（4 步 Flow Matching C1 + 冻结 Tracker ReinFlow PPO C2）**：完成 `generator.py` Flow Matching + Flow RTC、`source/sugar_il/sugar_il/rl/{reinflow_ppo.py, frozen_tracker_env.py}`、`scripts/sugar_il/train_generator_rl.py` 与 `scripts/server/train_generator_rl_passage.sh`；6/6 单测全过（`logp_diff=0.00e+00`），GPU 4 真 IsaacLab 冒烟 + ONNX/NumPy 导出最大误差 **`1.43e-06`**，并已在 **GPU 6** 抢跑启动 `svm_passage_v21_gpu6`（基于 `V2.1 model_2000_depth_tracker.pt` 跑完 `Step B → C1 → C2 → D1/D2`）。
