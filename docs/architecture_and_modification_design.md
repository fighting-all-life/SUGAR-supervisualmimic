# SUGAR-SuperVisualMimic 完整修改总方案：架构升级、逐模块原理与改动清单

> **文档定位**
> - 本文档（`docs/architecture_and_modification_design.md`）聚焦 **“改了什么、为什么这么改、新版整体架构与各模块内部设计”**。
> - 逐步执行命令、超参配置与验收门禁见 [可执行实施方案 (`docs/implementation_plan.md`)](implementation_plan.md)。
> - 实时完成进度、评测数据与待办清单见 [项目执行日志 (`docs/execution_log.md`)](execution_log.md)。

---

## 1. 背景与原版架构痛点诊断

### 1.1 三代方案演进全景

![Architecture Evolution Comparison](assets/arch_evolution_comparison.jpg)

| 对比维度 | 1. 原版 SUGAR 论文 *(NeurIPS)* | 2. `misaka142/fusion` (`v3-carrybox-unified` / `v6.0`) | 3. SUGAR-SuperVisualMimic（本方案） |
| --- | --- | --- | --- |
| **底层训练引擎** | 无模型 RL（Stage 1 `RSL-RL PPO` Refiner → Stage 2 `RSL-RL BCPPO` Tracker） | 引入 SuperMimic **123-D SE(2) 世界模型 + 32 步 BPTT**，仍保持 Stage 1 Refiner → Stage 2 Tracker 两阶段蒸馏 | **借鉴 SuperVisualMimic**：将 Refiner 与 Depth-Tracker **合二为一（单阶段）**，世界模型升级为 **183-D 15 球全身解析箱体 SDF** |
| **真机传感器如何接入** | 依赖外部动捕（Mocap）或外部 RGB-D 6D 姿态追踪器提供显式箱体位姿 | 机载 RealSense D435i 深度图 + Mid-360 LiDAR Fast-LIO2 → **旁路几何拟合 `DepthBoxEstimator` + 3 状态机（`VISION_TRACK / BLIND_FK / HOLD_STOP`）** 计算 6-DoF 箱体位姿；**深度图从未真正输入神经网络** | **真端到端深度感知**：`58×87` D435i 深度图（带 `2–3` 步时延缓冲）**直接进入底层 50 Hz 策略 CNN 与高层 10 Hz Generator CNN**；彻底移除 `DepthBoxEstimator` 与 `BLIND_FK` 状态机 |
| **高层规划器 (`sugar_il`)** | 10 Hz DDIM 扩散策略，输入本体状态 + 显式 6D 物体位姿 | 10 Hz DDIM 扩散策略（`54-D` 显式位姿条件） | **零存储 `Depth Diffusion Generator`**：用 4 层卷积 `depth_cnn (58×87→256)` 替换原 9-D 位姿 MLP；Zarr 仅存低维位姿，训练时 GPU 按需实时渲染带噪深度图 |
| **抓姿参考数据** | 人类视频重定向（易出现手掌贴箱偏浅） | 原版 `CarryBoxUnified` 在 500 Hz 自由物理箱体下抓举易滑脱（抬起率 `0%`） | 基于 `sugar-g1-carrybox` 修正深入抓姿（`grasp_x_off=-0.020, palm_offset_y=-0.0270`），500 Hz 自由箱体抬起率 **`100%`** |
| **场景/尺寸泛化能力** | 固定标准尺寸箱体，无杂物鲁棒性 | 硬编码固定尺寸 + 单箱拟合假设；遇到 `0.88×` 缩尺箱 + 杂物箱在 **`3.38 s` 触发 `vision_timeout` 硬停机** | 训练期内置 **`±15%` 箱体尺寸随机化 + 最多 3 个杂物箱 + D435i 深度噪声/空洞/滞后** |

### 1.2 原版 `fusion v6.0` 在接近中箱体扰动实测暴露的 3 大核心问题

我们在 500 Hz MuJoCo 闭环中对原版 `fusion v6.0` 进行了 5 场景移动中推箱扰动评测（详见 `docs/baseline_v6_disturbance_results.json`，总体仅 `3/5 PASS`），直接印证了本次改造的必要性：

1. **固定尺寸几何拟合在尺寸变化与杂物下直接崩溃（`D4_oob_size_clutter` FAIL）**：箱体缩放至 `0.88×` 并加入 2 个相邻杂物箱、轻微推箱 `+14 cm Y` 后，`DepthBoxEstimator` 无法匹配固定尺寸模板，在 **`3.38 s` 触发 `vision_timeout` 硬停机**，机器人尚未下蹲即终止。
2. **胸前近距手部遮挡导致显式位姿跳变与抱箱卡死（`D2_push_back_yaw` FAIL）**：推远 `+16 cm X` 并偏航 `+25°` 后，机器人斜抱起箱时双手遮挡视野，`DepthBoxEstimator` 误差瞬间跳升至 **`14.9–15.6 cm`**，机器人原地托箱僵持直至超时（`end_err = 67.8 cm`, `end_obj_z = 0.65 m`）。
3. **浅边缘抓姿在动态扰动下易滑脱翻倒（`D3_double_nudge` 虽数值勉强 PASS 但下放前翻箱）**：视频 `01:08` 清晰可见箱体在下放前从偏浅手爪滑脱并侧翻倒地（`end_obj_z = 0.17 m`）。

---

## 2. 借鉴 SuperVisualMimic 的 4 项核心思想

1. **不存海量深度图，训练期 GPU 解析实时渲染**：SuperVisualMimic 利用盒体场景的解析几何，在 GPU 上极速渲染深度图并实时叠加相机噪声，避免渲染管线或磁盘 I/O 成为瓶颈。我们将此思想推广到**可移动 6-DoF 搬运箱体 + 动态杂物箱**，写出单内核融合 `DynamicBoxDepthCamera`（`B=2048` 仅 `4.09 ms`）。
2. **特权世界模型 + 单阶段端到端深度策略**：世界模型与 Critic 仅在训练期使用特权状态与解析 SDF，Actor 通过共享主干（`SharedTrunk`）同步学习参考运动跟踪与深度图闭环跟踪，从而**取消原版“先训 Refiner、再 Rollout、再 BC 蒸馏 Tracker”的冗余两阶段**。
3. **历史深度延迟建模（`Delay ξ`）**：在策略输入中显式注入 `3–4` 步（`60–80 ms`）深度帧滞后与对应的延迟上下文特征 `ξ (38-D)`，对齐真实 RealSense D435i 的传输与处理时延。
4. **几何感知世界模型（Box-SDF）**：在 32 步想象展开（BPTT）中引入箱体解析有向距离场（SDF），让世界模型和策略梯度能够精确感知双腕/双肘/躯干与箱体表面的接触边界。

---

## 3. 新版整体架构与六大核心模块详解

![SUGAR-SuperVisualMimic End-to-End Depth Architecture](assets/arch_e2e_depth_detail.jpg)

新版系统在逻辑上分为 **“训练期特权世界模型引擎（图中紫色虚线框）”** 与 **“部署期端到端深度双层控制栈（图中青/绿实线框）”** 两大部分，由 6 个协同模块组成：

### 模块 1：深入箱体中心抓姿数据集（Phase 1）
- **解决的问题**：原版 `CarryBoxUnified` 轨迹手掌偏箱体前/上边缘，物理仿真或真机受扰时极易打滑脱手。
- **修改内容**：
  - 使用 `sugar-g1-carrybox` 的 `build_unified_carrybox.py` 重新批量生成 8-regime 多样化接近/偏航/镜像搬箱轨迹，核心抓姿参数修正为：
    - `grasp_x_off = -0.020 m`（手掌沿箱体前后轴向中心更深入 `2 cm`）
    - `grasp_z_frac = -0.05`（抓握高度略下沉靠近质心）
    - `palm_offset_y = -0.0270 m`（双掌内收夹紧箱体两侧）
  - 扩展 `scripts/sugar_rl/import_carrybox_unified.py`，支持自定义目录与批量导入，形成 `CarryBoxUnified_DeepGrasp{,_val,_test}`（`310 / 47 / 31` 条轨迹）。
- **验证效果**：500 Hz MuJoCo 自由物理箱体抓举抬起率由原版 `0.0%` 提升至 **`100.0% (3/3)`**。

### 模块 2：融合 GPU 解析深度相机与统一前处理（Phase 2）
- **新增文件**：
  - `source/sugar_rl/sugar_rl/supermimic/depth_camera.py`
  - `scripts/sim2real/depth_processor.py`
- **核心设计**：
  - **`DynamicBoxDepthCamera`**：在纯 PyTorch CUDA 单内核中实现 RealSense D435i（`58×87`、HFOV/VFOV 及头戴外参对齐真机）对 **地面 + 目标 6-DoF 动态箱体 + 最多 3 个随机杂物箱** 的解析 Ray-Box 相交渲染。
  - **真机级域随机化（`DepthNoise`）**：注入高斯测距噪声、边缘空洞/遮挡丢点、随机像素 dropout、裁剪范围 `[0.28, 3.0] m` 归一化，以及 **`±15%` 箱体尺寸随机化**。
  - **时延仿真（`DepthPoseRing`）**：维护环形队列模拟真实 D435i `3–4` 步（`60–80 ms`）延迟；在环境 `reset_envs` 中采用惰性渲染（`render_now=False`）+ `torch.compile(..., dynamic=True)`，消除动态批大小重编译瓶颈，实测 `B=2048` 仅 **`4.09 ms`**，与 MuJoCo OpenGL 前景误差仅 **`0.35 cm`**。
  - **实机/Sim2Sim 统一前处理器（`DepthProcessor` + `FrameBuffer`）**：保证 MuJoCo 评测与实机 D435i 深度图经过完全一致的裁剪、缩放（`58×87`）与 `[0, 1]` 归一化。

### 模块 3：183 维全身 15 球解析箱体 SDF 世界模型（Phase 3）
- **修改文件**：`hoi_task.py`、`__init__.py`、`networks.py`、`replay.py`、`trainer.py`
- **核心设计**：
  - 原版 `JointWorldModel` 输入为 `123-D`（`108-D` 机器人+物体 SE(2) 状态 + `15-D` 躯干/双肘/双腕物体局部坐标），对下肢膝盖、小腿和脚尖缺乏箱体表面距离与法向感知，导致接近踢箱、深蹲膝顶箱、放箱后退绊箱成为高频失败模式。
  - 本方案新增 **`60-D` 全身 15 球解析箱体 SDF 特征**（每球输出 `[clearance / reach (1), faded_outward_normal_h (3)]`，严格满足 SE(2) 不变性，零额外 FK 开销），将世界模型状态扩展为 **`183-D`**（`WM_BOX_SDF_NUM_SPHERES = 15`, `WM_BOX_SDF_DIM = 60`, `WM_STATE_FEAT_SDF_DIM = 183`）：
    - **上肢与躯干 7 球**：双橡胶手掌 (`r=0.030 m`)、双腕 (`r=0.035 m`)、双前臂中点 (`r=0.045 m`)、胸前 (`r=0.110 m`)；
    - **下肢双腿与双脚 8 球**（直接复用已算好的 `knee_link [2, 5]` 与 `ankle_roll_link [3, 6]` FK）：
      - **双膝盖髌骨前侧**（`knee_link` 偏移 `[+0.025, 0, -0.020]`, `r=0.055 m`）— 覆盖深蹲前顶箱面；
      - **双小腿中段**（`0.5 × (knee + ankle)`, `r=0.045 m`）— 站立高度 `z ≈ 0.22 m`，正对 `0.28 m` 箱体上沿；
      - **双前脚掌/脚尖**（`ankle_roll_link` 偏移 `[+0.092, 0, -0.015]`, `r=0.028 m`）— 前端对齐 `+0.120 m` 脚尖，防踢箱；
      - **双脚跟**（`ankle_roll_link` 偏移 `[-0.032, 0, -0.015]`, `r=0.028 m`）— 后端对齐 `-0.060 m` 脚跟，防侧移/后退绊箱。
  - **实测性能与梯度验证**：`torch.compile(fullgraph=True)` 零断图对齐误差 `2.98e-08`，`B=2048` 耗时仅 **`0.410 ms/step`**；SE(2) 误差 `7.30e-07`；下肢 12 个关节（髋/膝/踝）均可获得强劲且无 NaN 的反向避障梯度（`leg_grad = 155.35`）。
  - `HOIReplayBuffer`（`replay.py`）同步支持 183-D 状态、箱体尺寸、杂物箱位姿与延迟相机帧索引存储，保持 `SE(2)` 平移旋转不变性与 `delta_rms` 归一化兼容。

### 模块 4：单阶段统一 `Refiner + Depth-Tracker`（Phase 4）
- **修改文件**：`networks.py`、`env_bridge.py`、`trainer.py`、`scripts/supermimic/train.py`
- **为什么能把 Refiner 和 Tracker 合二为一**：
  - 原版先用特权 890-D 观测训练 Refiner，再生成 Rollout、再训练 510-D 观测的 Tracker 并用冻结 Refiner 做 BC 蒸馏。
  - 本方案引入 **`MultiEncoderDepthPolicy`**，采用 **双编码器 + 唯一共享运动解码器 + 非对称 Critic**：
    - **老师分支 `AnchorEncoder`**：输入 `890-D` 特权观测 → 输出 `32-D` 意图隐变量 `z_anchor`；
    - **学生分支 `DepthGoalEncoder`**：输入延迟 `58×87` 深度图（4 层 Conv2d `1→16→32→64→64` + 投影 `128-D`）+ 上层指令 `cmd_36 (36-D)` + `10` 帧纯本体历史 `proprio_hist (930-D)` → 输出 `32-D` 意图隐变量 `z_depth`；
    - **共享解码器 `SharedDecoder`**：输入 `[z (32-D) || proprio_hist (930-D)]` → 输出 `29-D` 关节目标动作；
    - 训练期在同一 183-D Box-SDF 世界模型 32 步 BPTT 中联合优化（前 450 iter `100%` 老师热身，之后 `50/50` 混训 + detached-history `Latent BC` `||z_depth - sg(z_anchor)||²`），非对称 Critic 读取特权状态提供低方差价值估计；
    - 部署期直接丢弃 `AnchorEncoder` 与世界模型，自动导出独立 `StandaloneDepthTrackerPolicy`（`depth_tracker_latest.pt`，仅保留 `DepthGoalEncoder + SharedDecoder`）。

### 模块 5：零存储 `Depth Diffusion Generator`（Phase 5）
- **修改文件**：
  - `source/sugar_il/sugar_il/model/encoder/generator_state_encoder.py`
  - `source/sugar_il/sugar_il/policy/generator.py`
  - `source/sugar_il/sugar_il/dataset/generator_dataset.py`
  - `source/sugar_il/sugar_il/wrapper/sugar_il_wrapper.py`
  - `source/sugar_il/sugar_il/config/task/CarryBox.yaml`
  - `source/sugar_il/sugar_il/config/train_generator_workspace.yaml`
  - `scripts/supermimic/play.py`、`scripts/sugar_rl/process_tracker_rollout.py`
- **核心设计**：
  - **痛点**：若把百万帧 `58×87` 深度图直接存入 Zarr，单数据集需数十至数百 GB 且无法在训练期动态变换尺寸/杂物随机化。
  - **零存储方案**：`play.py` 采集 Rollout 时与 `process_tracker_rollout.py` 打包 Zarr 时**仅保存 17 维低维几何浮点（相机/箱体位姿与尺寸）**；`GeneratorDataset` 与 `Generator` 在训练 batch 送入 GPU 后调用 `DynamicBoxDepthCamera` **在线实时渲染带噪深度图**（`< 1 ms/batch`），并送入 4 层卷积 `depth_cnn (58×87→256)`（替换原 9-D `obj_state_net` MLP）与本体/目标 XY 拼接后条件化 10 Hz DDIM 扩散去噪器，输出未来 `36-D` 参考动作序列。

### 模块 6：500 Hz MuJoCo 闭环评测与 Jetson Orin NX 部署栈（Phase 6）
- **新增/修改文件**：
  - `scripts/sim2real/eval_depth_e2e_mujoco.py`（端到端深度 500 Hz MuJoCo 评测，含 OOB 尺寸与杂物箱测试）
  - `scripts/sim2real/eval_box_disturbance_video.py`（统一 5 场景接近中箱体扰动评测与 960×540 MP4 录屏，同时支持 `--mode legacy_pose` 与 `--mode e2e_depth` 严格同场对比）
  - `scripts/sim2real/export_onboard_models.py` / `scripts/sim2sim/export_policy_onnx.py`（导出 `depth_tracker_58x87.onnx`、`depth_gen_obs_encoder.onnx`、`generator_denoiser_step.onnx`）
  - `scripts/sim2real/generator_numpy_runtime.py`、`scripts/sim2real/policy_runtime.py`、`scripts/sim2sim/policy_runner.py`（支持端到端深度 ONNX/TRT 推理，NumPy DDIM 对齐误差 `2.86e-6`）
  - `scripts/sim2real/deploy_g1_onboard.py`（新增 `--perception_mode e2e_depth`，实机直接读取 D435i `58×87` 深度图 + Mid-360 Fast-LIO2 里程计，绕过 `DepthBoxEstimator` 与 `BLIND_FK` 状态机）

---

## 4. 全仓库 38 个文件逐项改动总清单

> 以 `v3-carrybox-unified` (`69a6eba`) 为基线，本方案共 **新增 14 个文件（`A`）**、**修改 24 个文件（`M`）**，所有原版位姿路径均保持向后兼容。

### 4.1 算法核心层（`source/sugar_rl` & `source/sugar_il`）

| 状态 | 文件路径 | 所属模块 | 改动摘要 |
| :---: | --- | --- | --- |
| **A** | `source/sugar_rl/sugar_rl/supermimic/depth_camera.py` | Phase 2 | 单内核融合 GPU 解析 Ray-Box 深度渲染器 `DynamicBoxDepthCamera`、`DepthNoise`、`±15%` 尺寸 DR、3 杂物箱、`DepthPoseRing` 时延队列 |
| **M** | `source/sugar_rl/sugar_rl/supermimic/__init__.py` | Phase 2–4 | 导出 `DynamicBoxDepthCamera`、`DepthPoseRing`、`MultiEncoderDepthPolicy`、`WM_BOX_SDF_NUM_SPHERES` 等新模块/常量 |
| **M** | `source/sugar_rl/sugar_rl/supermimic/hoi_task.py` | Phase 3 | 实现 15 球全身解析箱体 SDF（`60-D`：上肢/胸前 7 球 + 下肢双膝/双小腿/双前脚掌/双脚跟 8 球），将世界模型状态从 `123-D` 升级为 `183-D` |
| **M** | `source/sugar_rl/sugar_rl/supermimic/networks.py` | Phase 3–4 | 适配 `183-D` 世界模型输入；新增 `DepthGoalEncoder(58×87→128)`、`MultiEncoderDepthPolicy` 与 `StandaloneDepthTrackerPolicy` |
| **M** | `source/sugar_rl/sugar_rl/supermimic/replay.py` | Phase 3–4 | `HOIReplayBuffer` 支持存储箱体尺寸、杂物箱位姿与深度延迟上下文 |
| **M** | `source/sugar_rl/sugar_rl/supermimic/env_bridge.py` | Phase 4 | 在 IsaacLab 环境桥接层接入 `DynamicBoxDepthCamera`、`DepthPoseRing` 与延迟深度观测组装 |
| **M** | `source/sugar_rl/sugar_rl/supermimic/trainer.py` | Phase 4 | 新增单阶段联合训练路径（32 步 BPTT + 非对称 Critic + 惰性重置渲染 + 自动导出 `depth_tracker_latest.pt`），使用 `WM_STATE_FEAT_SDF_DIM` 消除硬编码 |
| **M** | `source/sugar_il/sugar_il/model/encoder/generator_state_encoder.py` | Phase 5 | 新增 4 层卷积 `depth_cnn (58×87→256)` 替换原 9-D 物体位姿 MLP |
| **M** | `source/sugar_il/sugar_il/dataset/generator_dataset.py` | Phase 5 | 实现零存储 Zarr 读取与训练期 GPU 在线深度渲染 |
| **M** | `source/sugar_il/sugar_il/policy/generator.py` | Phase 5 | 支持深度条件输入并在 `set_normalizer()` 中自动对齐设备 |
| **M** | `source/sugar_il/sugar_il/wrapper/sugar_il_wrapper.py` | Phase 5 | 推理封装自动识别深度 Generator 配置，支持实时传入 `58×87` 深度图输出 `36-D` 50 Hz 轨迹 |
| **M** | `source/sugar_il/sugar_il/config/task/CarryBox.yaml` | Phase 5 | 新增 `use_depth`、深度分辨率与零存储字段配置 |
| **M** | `source/sugar_il/sugar_il/config/train_generator_workspace.yaml` | Phase 5 | 适配深度 Generator 训练工作空间配置 |

### 4.2 训练、数据、评测与实机部署脚本（`scripts/`）

| 状态 | 文件路径 | 所属模块 | 改动摘要 |
| :---: | --- | --- | --- |
| **M** | `scripts/sugar_rl/import_carrybox_unified.py` | Phase 1 | 支持导入 `DeepGrasp` 深入抓姿轨迹目录 |
| **M** | `scripts/supermimic/train.py` | Phase 4 | 新增 `--unified_depth`、`--use_box_sdf`、`--depth_size_dr`、`--num_clutter_boxes`、`--compile` 等 CLI 参数 |
| **M** | `scripts/supermimic/play.py` | Phase 5 | 支持统一深度策略 Rollout 并记录零存储 Zarr 所需的相机与箱体位姿 |
| **M** | `scripts/sugar_rl/process_tracker_rollout.py` | Phase 5 | 打包零存储 Zarr 数据集（保留箱体/相机位姿与尺寸字段） |
| **A** | `scripts/server/train_svm_e2e_depth.sh` | Phase 4–6 | 服务器一键串联全流程脚本（Step A 统一训练 → Step B 深度 Rollout → Step C Depth Generator → Step D 评测与 ONNX 导出） |
| **A** | `scripts/sim2real/depth_processor.py` | Phase 2/6 | 实机与 MuJoCo 统一 `58×87` 深度图前处理器 `DepthProcessor` 与历史队列 `FrameBuffer` |
| **A** | `scripts/sim2real/eval_depth_e2e_mujoco.py` | Phase 6 | 500 Hz MuJoCo 端到端深度闭环评测器（含 OOB 尺寸与杂物箱测试） |
| **A** | `scripts/sim2real/eval_box_disturbance_video.py` | Phase 6 | 统一 5 场景接近中箱体扰动评测与 960×540 MP4 录屏器（含 D435i 画中画与红条扰动告警） |
| **M** | `scripts/sim2real/export_onboard_models.py` | Phase 6 | 一键导出 `depth_tracker_58x87.onnx`、`depth_gen_obs_encoder.onnx`、`generator_denoiser_step.onnx` |
| **M** | `scripts/sim2sim/export_policy_onnx.py` | Phase 6 | 兼容导出端到端深度 Tracker ONNX 图 |
| **M** | `scripts/sim2real/generator_numpy_runtime.py` | Phase 6 | 零 PyTorch 依赖的 NumPy+ONNX 深度 DDIM 推理运行时 |
| **M** | `scripts/sim2real/policy_runtime.py` | Phase 6 | 支持深度输入张量的机载 ONNX/TRT 策略运行时 |
| **M** | `scripts/sim2sim/policy_runner.py` | Phase 6 | Sim2Sim 策略运行器兼容深度观测接口 |
| **M** | `scripts/sim2real/deploy_g1_onboard.py` | Phase 6 | 新增 `--perception_mode e2e_depth`，实机端到端直连 D435i 深度图，彻底绕过 `DepthBoxEstimator` 与 `BLIND_FK` |

### 4.3 测试套件与项目文档（`tests/` & `docs/`）

| 状态 | 文件路径 | 所属模块 | 改动摘要 |
| :---: | --- | --- | --- |
| **A** | `tests/test_depth_camera.py` | Phase 2 | 验证单内核 Ray-Box 渲染速度、噪声、尺寸 DR、杂物箱与 MuJoCo 深度一致性（`0.35 cm`） |
| **A** | `tests/test_unified_depth_policy.py` | Phase 3–4 | 验证 `183-D` 15 球全身 Box-SDF（SE(2) 不变性、膝/脚触箱负余量、下肢关节梯度）、`MultiEncoderDepthPolicy` 与 32 步 BPTT 梯度流 |
| **A** | `tests/test_depth_generator.py` | Phase 5 | 验证零存储 `Depth Diffusion Generator` 训练梯度与 `36-D` 50 Hz 轨迹输出 |
| **A** | `tests/test_phase6_e2e_depth.py` | Phase 6 | 验证 ONNX 导出、NumPy DDIM 对齐（`2.86e-6`）及 500 Hz MuJoCo OOB+杂物零故障运行 |
| **M** | `tests/test_supermimic_fusion.py` | 回归测试 | 30 项原版融合核心回归测试 **30/30 全部通过**，确保原版位姿链路零破坏 |
| **M** | `README.md` | 文档 | 首页展示两张架构图、三代对比表、原版扰动评测与快速入口 |
| **A** | `docs/architecture_and_modification_design.md` | 文档 | 本文档（完整修改总方案与架构设计说明） |
| **A** | `docs/implementation_plan.md` | 文档 | 6-Phase 逐步可执行实施方案（v2.0） |
| **A** | `docs/execution_log.md` | 文档 | 项目执行日志（已完成清单、实时进度、待办） |
| **A** | `docs/baseline_v6_disturbance_results.json` | 文档 | 原版 `fusion v6.0` 5 场景接近中箱体扰动评测数据 |
| **A** | `docs/assets/arch_evolution_comparison.jpg` | 文档 | 三代架构演进对比高清图 |
| **A** | `docs/assets/arch_e2e_depth_detail.jpg` | 文档 | 新版端到端深度感知详细架构高清图 |

---

## 5. 向后兼容与验证状态总结

- **原版零破坏**：所有深度感知、Box-SDF、零存储 Generator 与实机 `e2e_depth` 模式均由显式开关控制，原版 `tests/test_supermimic_fusion.py` **30/30 通过**；原版 `v3-carrybox-unified` 分支亦完整保留在仓库中。
- **全链路单测与实机冒烟通过**：Phase 1–6 全部 4 个新增测试套件 + 30 项回归测试 + 15 球 183-D SDF 物理坐标/`torch.compile(fullgraph=True)` 零断图核验（`0.410 ms @ B=2048`、`SE2_err=7.30e-7`、`leg_grad=155.35`）均已通过。

---

## 6. V2.0 稳态搬运与 VLA-RTC 连续规划增量设计（`feat/svm-e2e-depth-v2`）

基于 V1.0 183-D 深度策略的 500 Hz MuJoCo 严格定量诊断（详见 [docs/v2_stabilization_and_rtc_plan.md](v2_stabilization_and_rtc_plan.md)），V2.0 在不破坏任何 V1.0 接口的前提下新增以下 4 大模块与 18 个增量修改/新增文件：

| 状态 | 文件路径 | 所属模块 | V2.0 核心改动说明 |
| :---: | :--- | :---: | :--- |
| **A** | `third_party/sugar_g1_carrybox_v2/{whole_body.py,retarget.py,build_unified_carrybox.py}` | M1 数据层 | 真实 STL 掌面 `palm_offset_y=-0.0445 m`、外展肘零空间、`u**2.2` 先抬后收、`1.56 Hz` 搬运错峰、世界系稳箱 `center_xy`、抬脚 `6.8/6.5 cm`、100% 镜像平衡与锚点高度重映射 `[0.83, 0.90] m` |
| **M** | `scripts/sugar_rl/import_carrybox_unified.py` | M1 数据导入 | 对齐 `palm_offset_y=-0.0445 m`、`squeeze_m=0.001`、`palm_toe_in_deg=0.0`、`w_pos=3.5`，70 条 / 84,240 帧 MuJoCo 全检 **0 非手掌穿模** |
| **M** | `source/sugar_rl/sugar_rl/supermimic/hoi_task.py` | M2 + M3 | 新增软截断稳箱奖励（`load_acc / load_vz / load_tilt`）、双掌同步等高 `palm_sym_weight`、4010 腕护栏 `wrist_sat_weight`、17-DoF `_upper_joint_mask` 及精确 XZ 镜像算子（`build_g1_mirror_maps` / `mirror_depth_img` / `mirror_action` / `mirror_cmd_36` / `mirror_pure_proprio_history`） |
| **M** | `source/sugar_rl/sugar_rl/supermimic/trainer.py` | M2 + M3 | `_update_policy_unified_depth` 新增 17-DoF 接触期 `upper_smooth_mult` 差异平滑、32 步跨步箱体急动度 `load_jerk_weight` 与在线镜像等变损失 `mirror_sym_weight`（约 `1.5%` 计算开销） |
| **M** | `scripts/supermimic/train.py` | M2 + M3 | 暴露全部 9 个 V2.0 CLI 超参并透传至 `SuperMimicTrainCfg` |
| **M** | `source/sugar_rl/sugar_rl/tasks/.../carry_box_refiner_env_cfg.py` | M2 环境 | 温和化 `push_object` 至 `±0.25 m/s, ±0.5 rad/s` |
| **M** | `source/sugar_il/sugar_il/policy/generator.py` & `train_generator_workspace.yaml` | M4 RTC | 新增 SNR 加权 C1/C2 块内速度/加速度平滑损失（`[:35]`）、Black et al. 2025 Eq. 5 `build_rtc_mask` 及 `conditional_sample_rtc`（`inpaint` 与 `vjp` 双模式） |
| **M** | `source/sugar_il/sugar_il/wrapper/sugar_il_wrapper.py` | M4 RTC | 新增 `predict_rtc(...)` 实现 50 Hz 残余尾部对齐 → 10 Hz 归一化 RTC 去噪 → 50 Hz 插值输出 |
| **M** | `scripts/sim2sim/policy_runner.py`、`scripts/sim2real/policy_runtime.py`、`scripts/sim2real/eval_depth_e2e_mujoco.py` | M4 部署/评测 | 全链路透传上一 Chunk 尾部及 `--rtc_mode off\|inpaint\|vjp` 评测开关 |
| **M** | `scripts/sugar_rl/process_tracker_rollout.py` | Step B 修复 | 新增直接扫描 `args.data_dir` 的兜底，修复 Step B → Step C Zarr 打包路径 |
| **A** | `scripts/server/train_svm_e2e_depth_v2.sh` & `tests/test_v2_stabilization_and_rtc.py` | 流水线 & 单测 | V2.0/V2.1 一键全流程训练脚本（已修复 Step C 路径为 `scripts/sugar_il/train.py`）与 4 项 V2.0 专项单测/梯度核验（4/4 PASS） |
| **A** | `docs/v2_stabilization_and_rtc_plan.md` & `docs/assets/stage2_183d_telemetry_audit.png` | 文档 | V2.0/V2.1 完整设计方案、V2.1 贴腹低肘微后仰复盘与 V1.0 Stage-2 500 Hz 6 联定量审计图 |

### 6.1 V2.1-rev3 贴腹低肘微后仰增量修正（`feat/svm-e2e-depth-v2` 最新 6 文件更新）
针对 V2.0 第 2000 轮实测中“肘部外翻、箱体偏高偏远、躯干前倾 `+3.0°`、大尺寸箱子下肢余量紧、以及 Step C 脚本路径漏目录”的问题，V2.1 在 `feat/svm-e2e-depth-v2` 完成 6 个文件增量修正（保持 `183-D` 15 球架构不变）：
- **`third_party/sugar_g1_carrybox_v2/{whole_body.py, retarget.py, build_unified_carrybox.py}` & `scripts/sugar_rl/import_carrybox_unified.py`**：
  - 贴腹低肘与精确掌面：`carry_h ∈ [0.815, 0.845] m`、`carry_standoff_x = 0.308 m`、`palm_offset_y = -0.0455 m`、大臂贴肋垂直下垂低肘（`sh_r ≈ ±13.5°`）；
  - `-4.6°` 躯干微后仰抵消前倾力矩（骨盆 `-0.025 rad` + 腰部 `-0.055 rad`，总质心 `comX` 由 `+5.29 cm` 收至 `+4.28 cm`）；
  - `+15%` 放大箱防碰与自然步态协调：肩宽下蹲（`31 cm`, `foot_standoff_x = 0.405 m`, `squat_hip_back_x = 0.122 m`）→ 自然肩宽步行（`26 cm`, `carry_fps = 34` 约 `1.47 Hz`, `u**2.8` 延迟内收）；
  - 70 条 / 86,980 帧 MuJoCo 全检 **0 碰腿、0 碰胸腹**，双掌同步 `100%`，`|wrist_pitch| ≤ 1.65°`，`1.15×` 放大箱搬运期零碰腿。
- **`scripts/server/train_svm_e2e_depth_v2.sh` & `scripts/server/train_svm_e2e_depth.sh`**：修正 Step C 启动命令 `source/sugar_il/train.py` → `scripts/sugar_il/train.py`。

> 注：进一步针对感知鸿沟（`anc_ratio` 退火）、3 帧时序深度堆叠、D435i 视差镜像、宽负载 `[0.4, 3.0] kg` + `±4 cm` 偏心 CoM 自适应、真机异步 60 ms RTC、以及 **18 球全包络 `195-D` 世界模型（+骨盆前缘球 +左右大腿前侧球）** 的 V2.2 架构大升级，已独立维护在当前分支 **`feat/svm-e2e-195D`**。

---

## 7. V2.2 P0+P1 架构增强、18 球 `195-D` 与三大 BPTT 控制护栏（`feat/svm-e2e-195D`）

详细数学原理、18 球几何明细、10/10 离线核验与 GPU 3 实跑指标见专项文档 [docs/v22_p0_p1_195d_upgrade_plan.md](v22_p0_p1_195d_upgrade_plan.md)。相对 V2.1 (`183-D`)，本分支共 **修改 15 个核心文件（`M`）+ 新增 2 个文件（`A`）**，并保持 100% 向后兼容所有 V2.0/V2.1 `183-D`（`C=1, L=10`）权重：

| 状态 | 文件路径 | 所属模块 | V2.2 (`195-D`) 改动摘要 |
| :---: | :--- | :---: | :--- |
| **M** | `source/sugar_rl/sugar_rl/supermimic/hoi_task.py` | 195-D + P0-3 + 护栏 | 新增 18 球全包络 SDF（`WM_STATE_FEAT_SDF_DIM_V22=195`：+骨盆前缘球 `r=0.095 m` +左右大腿前侧中点 2 球 `r=0.070 m`）；升级 `mirror_depth_img` 为 D435i `cam_y=+1.753 cm` 视差重投影；新增非饱和上肢/躯干姿态保真与双肘位置惩罚（`upper_posture_weight=1.0`, `elbow_pos_weight=20.0`）、STL 标定解析 3×3 有符号双腿自碰撞屏障（`compute_leg_clearance_gaps`, `leg_clearance_weight=2.5`, `margin=5 cm`）及纯 12-DoF 腿部重参数化想象噪声工具（`apply_imag_loco_noise`） |
| **M** | `source/sugar_rl/sugar_rl/supermimic/depth_camera.py` | P0-2 | `DepthPoseRing` 新增零额外射线开销 `fp16` 图像环形缓冲（`stack_frames=3, stack_stride=4`）与 `seed_from_state_history` |
| **M** | `source/sugar_rl/sugar_rl/supermimic/networks.py` | P0-2 + P1-1 | `DepthGoalEncoder` / `MultiEncoderDepthPolicy` / `StandaloneDepthTrackerPolicy` 支持 3 帧深度（TorchScript 追踪安全）与 `history_len=16 (1488-D)`；新增训练期辅助预测头 `aux_load_head`（导出自动剥离，部署零开销） |
| **M** | `source/sugar_rl/sugar_rl/supermimic/replay.py` | P1-1 + 195-D | `ImaginationStartBatch` 新增 `env_ids` 对齐单环境质量与偏心 CoM 真值，全面兼容 195-D 与 3 帧深度 |
| **M** | `source/sugar_rl/sugar_rl/supermimic/env_bridge.py` | 195-D + P1-1 | 透传 `box_sdf_probes`（`15/18`），新增 PhysX `extract_obj_load_gt()` 与 3 帧深度堆叠路由 |
| **M** | `source/sugar_rl/sugar_rl/tasks/locomanip/mdp/events.py` | P1-1 | 新增 `randomize_rigid_object_com`（兼容 2-D/3-D PhysX CoM 缓冲区，`±4.0 cm xyz` 偏心随机化） |
| **M** | `source/sugar_rl/sugar_rl/supermimic/trainer.py` | P0+P1+195-D+护栏 | 实现二段 `anc_ratio` 退火（`1.0→0.50→0.15→0.05`）、3 帧堆叠、视差 `L_sym`、`aux_load_head` SmoothL1 监督、`box_sdf_probes=18`；接入姿态保真、双腿自碰撞屏障并在 `_update_policy_unified_depth` / `_img_step_core` 的 `a_exec` 注入纯腿部想象噪声（`imag_loco_noise_std=0.025`） |
| **M** | `scripts/supermimic/train.py` & `scripts/supermimic/play.py` | 训练 & Rollout | 暴露全部 V2.2 CLI 开关（含 `--upper_posture_weight`、`--elbow_pos_weight`、`--leg_clearance_weight/margin`、`--imag_loco_noise_std` 等）；`play.py` 自动适配 1/3 帧与 10/16 步历史 |
| **M** | `source/sugar_il/sugar_il/wrapper/sugar_il_wrapper.py` & `scripts/sim2real/policy_runtime.py` | P1-2 Async RTC | `predict_rtc(rtc_delay_50hz=...)` 异步延迟硬冻结 + 修复 `AsyncPlanner` 异步安装分支 + 3 帧深度 FIFO |
| **M** | `scripts/sim2real/eval_depth_e2e_mujoco.py` & `scripts/sim2sim/policy_runner.py` | 评测 & Sim2Sim | 支持 3 帧 FIFO 与 `--gen_async_delay_steps 3 --rtc_delay_50hz 3`，100% 兼容 V2.0/V2.1 旧权重 |
| **M** | `scripts/sim2sim/export_policy_onnx.py` & `scripts/sim2real/export_onboard_models.py` | 导出 | 导出 `(1, 3, 58, 87)` ONNX/TorchScript（`0.00e+00` 对齐误差，零 `aux_load_head` 泄漏） |
| **A** | `scripts/server/train_svm_e2e_depth_v22.sh` & `tests/test_v22_p0_p1_architecture.py` | 流水线 & 核验 | V2.2 `195-D` 一键全流程训练脚本（新增 `ROBOT_SIM2REAL_DR=1` 开关）与 11/11 项全架构/姿态/双腿屏障/腿部噪声/Sim2Real DR/3 通道部署/兼容性自动化测试套件 |

---

## 8. 机器人本体 Sim2Real DR 补齐 + PASSAGE 范式高层 Generator RL 后训练（`feat/svm-e2e-195D` 最新追加）

参考 **PASSAGE** (*Scaling Scene-Aligned Motion Learning for Perceptive Humanoid Traversal in Cluttered Environments*, `arXiv:2609.18732`) 与 **ReinFlow** (`NeurIPS 2025`, `arXiv:2505.22094`)，将高层 Generator 从纯监督 16 步 DDIM 升级为 **“Step C1（4 步 Flow Matching 监督预训练）+ Step C2（冻结 50 Hz 深度 Tracker 的 2.5 Hz ReinFlow PPO 闭环后训练）”**，并补齐底层 5 项机器人本体硬件 DR 与全链工程漏点：

| 状态 | 文件路径 | 所属模块 | 改动摘要 |
| :---: | :--- | :---: | :--- |
| **M** | `scripts/supermimic/train.py` & `scripts/server/train_svm_e2e_depth_v22.sh` | 本体 Sim2Real DR | 新增 `--robot_sim2real_dr` / `ROBOT_SIM2REAL_DR=1`，挂载 5 项本体硬件 DR（`add_joint_default_pos ±0.01rad`、`base_com torso ±5cm`、`robot_mass 0.92–1.08×`、`robot_pd_gains 0.88–1.12×`、`robot_joint_friction_armature`），自动回填 `xi[:,5:34]` 与 `xi[:,34:37]` |
| **M** | `scripts/supermimic/play.py` | Step B 修复 | 引入 `just_reset_delay` 掩码，修复 `use_act_delay=True` 时 `done_env.any()` 误双倍调用 `_infer_action` 导致 `hist_states` 与 `depth_ring` 步长减半的隐藏 Bug |
| **M** | `source/sugar_il/sugar_il/policy/generator.py` & `transformer_for_action_diffusion.py` & `train_generator_workspace.yaml` & `sugar_il_wrapper.py` | Step C1 Flow Matching | 新增 `gen_mode="flow_matching"`（4 步 Rectified Flow + $t^2$ 加权 C1/C2 平滑 + 原生 Flow RTC `inpaint/vjp`），推理提速 `4×` 至 `~12 ms`，100% 兼容旧版 16 步 DDIM |
| **A** | `source/sugar_il/sugar_il/rl/reinflow_ppo.py` | Step C2 ReinFlow PPO | 实现训练期专用探索噪声头 `ReinFlowNoiseNet`（导出自动剥离零部署开销）、`144-D` 非对称特权 Critic、精确 4 步高斯马尔可夫链 Clipped PPO（锁定 `obs_encoder` Dropout 为 `eval`，`logp_diff=0.00e+00`）及冻结 C1 速度场先验锚定 |
| **A** | `source/sugar_il/sugar_il/rl/frozen_tracker_env.py` & `scripts/sugar_il/train_generator_rl.py` | Step C2 冻结 Tracker 环境 | 在 IsaacLab 中冻结 50 Hz 深度 Tracker（自动兼容 V2.1 `C=1/L=10` 与 V2.2 `C=3/L=16`），以 2.5 Hz 闭环执行搬箱任务奖励 + **45% 行进中推箱/偏航主动扰动课程** + 宽负载/本体 DR |
| **M** | `scripts/sim2real/{export_onboard_models.py, generator_numpy_runtime.py, deploy_g1_onboard.py}` | 导出 & 板端 | 全链支持 3 通道深度 `(1, 3, 58, 87)` 及 4 步 float32 Flow Matching ONNX/TRT8.5/纯 NumPy 推理（校验误差 `1.43e-06`） |
| **A** | `scripts/server/train_generator_rl_passage.sh` & `tests/test_passage_flow_reinflow.py` | 流水线 & 单测 | 独立 PASSAGE 启动脚本（`rollout\|c1\|c2\|eval\|export\|all\|full`）与 6/6 项 PASSAGE 专项单元测试 |
