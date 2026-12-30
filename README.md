# SUGAR-SuperVisualMimic: End-to-End Depth-Perceptive Humanoid CarryBox

本项目基于 [`misaka142/fusion` (`v3-carrybox-unified`)](https://github.com/misaka142/fusion/tree/v3-carrybox-unified)（SuperMimic × SUGAR 融合工程）升级改造，借鉴 **SuperVisualMimic** 的端到端深度视觉模仿学习范式，面向 **Unitree G1** 人形机器人全身搬箱任务（CarryBox），将原本依赖“旁路几何位姿估计器 + 状态机”的架构升级为**单阶段统一 `Refiner + Depth-Tracker` + 195 维全身 18 球全包络解析箱体 SDF 世界模型 + 3 帧时序深度 + 宽负载自适应 + 异步延迟感知 RTC 零存储 `Depth Diffusion Generator`** 的完整端到端深度感知系统。

> **仓库分支说明**
> - `v3-carrybox-unified`：原版 `misaka142/fusion` 基线代码（完整保留，可直接通过 GitHub Compare 查看本方案的全部代码改动）。
> - `main` / `feat/svm-e2e-depth`：V1.0 端到端深度感知升级版（单阶段统一 `Refiner + Depth-Tracker` + 183-D 15 球全身 SDF + 零存储 `Depth Diffusion Generator`）。
> - `feat/svm-e2e-depth-v2`：V2.1 `183-D` 稳态贴腹版（M1–M4 抗共振/在线镜像等变/VLA-RTC + V2.1-rev3 贴腹低肘微后仰数据集 + Step C 脚本修复）。
> - **`feat/svm-e2e-195D`（当前分支，V2.2 旗舰推荐）**：在 V2.1 基础上升级 **18 球全包络 `195-D` 世界模型（+骨盆前缘 +左右大腿前侧探针）+ P0/P1 五大架构增强 + 三大 BPTT 稳健控制护栏 + 5 项机器人本体硬件 Sim2Real DR + PASSAGE 范式 4 步 Flow Matching & 冻结 Tracker ReinFlow PPO 闭环规划器**（`anc_ratio` 二段后期退火、3 帧时序深度堆叠 `(3, 58, 87)`、D435i `y=+1.753 cm` 视差镜像纠偏、`[0.4, 3.0] kg` + `±4 cm` CoM 宽负载 `aux_load_head` 自适应、5 项本体硬件 DR `--robot_sim2real_dr`、真机异步延迟感知 RTC、非饱和上肢/躯干姿态保真、解析 3×3 有符号双腿自碰撞屏障、仅 12-DoF 腿部重参数化想象噪声、**PASSAGE 4 步 Rectified Flow Matching + 冻结 50 Hz 深度 Tracker 的 2.5 Hz ReinFlow PPO 闭环推箱重规划后训练**），**100% 向后兼容 V2.0/V2.1 与旧版 16 步 DDIM 权重**。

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

## 4. V2.0 / V2.1 稳态贴腹搬运与 RTC 连续规划升级（`feat/svm-e2e-depth-v2`, `183-D`）

在 V1.0 183-D 深度策略完成 500 Hz MuJoCo 严格定量审计（详见 [docs/v2_stabilization_and_rtc_plan.md](docs/v2_stabilization_and_rtc_plan.md)）后，本分支完成 **V2.0（M1–M4）** 与 **V2.1-rev3 贴腹低肘微后仰生物力学重构** 两轮闭环迭代：

| 模块 | 解决的根因问题 | 核心实现与实测验证 |
| :--- | :--- | :--- |
| **M1 零穿模与 V2.1 贴腹低肘微后仰数据** | V1 腕肘穿模 `-17 mm`、抬脚仅 `4.2 cm`；V2.0 肘部外翻、箱体偏高远、躯干前倾 `+3.0°` | 精调 `palm_offset_y=-0.0455 m`、贴腹低肘 `carry_h ∈ [0.815, 0.845] m` / `carry_standoff_x=0.308 m` / `sh_r ≈ ±13.5°`、躯干微后仰 `-4.6°`（总质心 `comX=+4.28 cm`）、肩宽下蹲 `31 cm` + 自然肩宽步行 `26 cm` + `carry_fps=34`（`1.47 Hz`）；**70 条 / 86,980 帧 MuJoCo 全检 0 碰腿 / 0 碰胸腹、`+15%` 放大箱搬运零碰腿、`100%` 双掌同步实贴、`|wrist_pitch| ≤ 1.65°`**，M1 源码见 [third_party/sugar_g1_carrybox_v2/](third_party/sugar_g1_carrybox_v2/README.md) |
| **M2 步态-箱体共振四层抑制** | 搬运期躯干/肘/腕主频锁定 `3.03 Hz` 共振晃动 | `hoi_task.py` / `trainer.py` 新增平滑软截断世界系箱体加速度（`0.06`）、跨步急动度（`0.05`）、垂直振速（`0.40`）、局部 roll/pitch 晃动（`0.15`）、躯干晃动阻尼（`0.25`）及接触期 **17-DoF 上肢 `2.5×` 差异平滑**；V2.0 `iter 2000` 实测 `6/6` 全通关，夹持力 `17.5–18.7 N ± 1.8 N`（左右不对称 `1.2%–1.4%`） |
| **M3 在线镜像等变 & 双掌同步** | `shared_decoder` 自发对称破缺致单腿拖步与右手抢碰 `378 ms` | 新增箱体系双掌同步等高奖励（`palm_sym_weight=4.0`）、4010 手腕软饱和护栏（`wrist_sat_weight=0.05`）与深度策略 **在线 XZ 镜像等变损失**（`mirror_sym_weight=0.08`，真实 V2 镜像配对误差 `0.00030`，在线损失 `0.3475 → 0.0070`） |
| **M4 VLA 风格 RTC 连续规划 & 流水线修复** | 高层扩散 Generator 周期重规划的 Chunk 边界顿挫与多模态分叉；Step C 路径笔误 | `generator.py` 新增 SNR 加权块内 C1/C2 速度/加速度平滑损失（`0.15 / 0.05`）与 **Black et al. 2025 指数软掩码 RTC 引导去噪**（`inpaint`/`vjp` 双模式，单测边界跳变 `3.097 → 0.000`）；修复 `train_svm_e2e_depth{,_v2}.sh` Step C 启动路径为 `scripts/sugar_il/train.py` |

### 4.2 V2.2 P0+P1 架构增强、18 球全包络 `195-D` 与三大 BPTT 控制护栏（`feat/svm-e2e-195D` 当前分支）

详见完整技术方案与 10/10 核验报告 [docs/v22_p0_p1_195d_upgrade_plan.md](docs/v22_p0_p1_195d_upgrade_plan.md)：

| V2.2 模块 | 核心升级点 | 离线专项核验结果（`tests/test_v22_p0_p1_architecture.py` 10/10 PASS） |
| :--- | :--- | :--- |
| **18 球全包络 `195-D` SDF** | 复用已有 FK，在 15 球（`183-D`）基础上新增 **骨盆前缘 1 球 (`r=0.095 m`) + 左右大腿前侧中点 2 球 (`r=0.070 m`)**，填平 `z ∈ [0.50, 0.78] m` 贴腹低抱防碰盲区（默认仍保留 `15` 球向后兼容） | `SE2_err=2.26e-06`、贴腹姿态 `pelvis_c=0.012 m`、`pel_grad=35.70`、`hip_grad=0.41`、`JointWorldModel(195, 38)` 步进无 NaN |
| **P0-1 `anc_ratio` 二段后期退火** | `0..450: 1.0 → 450..2000: 0.50 → 2000..2700: 0.15 → 2700..3000: 0.05`，消除特权/深度成功率鸿沟 | 精确调度验证通过，且默认 `start=0` 保持 V2.1 常量 `0.50` 兼容 |
| **P0-2 3 帧短时序深度堆叠 `(3, 58, 87)`** | `DepthPoseRing` `fp16` 图像环形缓冲（`stride=4` 步 = `0.08 s`，零额外射线渲染），`DepthGoalEncoder` 首层卷积升至 3 通道，感知动态箱速与近距遮挡 | 3 帧区分正常、无 `aux_load` 泄漏、ONNX/TorchScript 导出误差 **`0.00e+00`** |
| **P0-3 D435i 视差镜像纠偏** | `mirror_depth_img` 按真实 D435i 光心左偏 `y=+1.753 cm` 做前向 z-buffer 视差重投影 + 遮挡洞回填，`mirror_sym=0.12, frac=0.50, stride=4, palm_sym=5.0` | 视差 MAE **`0.00207 → 0.00046` (4.5×)**；箱体中心误差 **`2.04 px → 0.12 px` (17×)**；`L_sym 0.3173 → 0.00742` |
| **P1-1 宽负载 & 偏心 CoM 自适应** | 质量 DR 扩至 **`[0.4, 3.0] kg`** + 新增 PhysX 偏心 CoM DR **`±4.0 cm`** + `history_len: 10→16` (`1488-D`) + 训练期辅助预测头 `aux_load_head`（导出自动剥离零开销） | 2D/3D RigidObject CoM DR 与 `extract_obj_load_gt` 精确匹配，`aux_load` 收敛 `0.4812 → 0.0079` |
| **P1-2 真机 60 ms 异步延迟感知 RTC** | `predict_rtc(rtc_delay_50hz=3)` + 修复 `PolicyRuntime` 异步安装分支，硬冻结正在执行的 3 步前缀 + 软掩码过渡 | 异步 3 步接缝误差 **`off=2.821 → inpaint/vjp=0.00e+00`**，实测边界步差严格等于自然单步增量 |
| **姿态保真护栏（Option B）** | 非饱和 Pseudo-Huber 上肢/腰部关节与躯干倾角惩罚（`upper_posture_weight=1.0`）+ 躯干系双肘 3D 位置追踪（`elbow_pos_weight=20.0`），堵死“大后仰+直臂”偷懒局部解（腿/腕/腰偏航保持零约束柔顺） | Stage-0 误差 `0.0`；正常适应代价 `0.036` vs 直臂大后仰惩罚 **`2.040` (`56.4×`)**；恢复梯度 `(-0.84/+0.79/+0.74)`；`SE2_diff=0.00e+00` |
| **双腿自碰撞屏障（解析 3×3 有符号 SDF）** | 零外部 `.pt` 依赖、零额外 FK，按 G1 实机 STL 标定大腿 (`5.2 cm`)/小腿 (`4.2 cm`)/脚掌 (`3.8 cm`) 3×3 胶囊间隙（`leg_clearance_weight=2.5, margin=5 cm`），骨盆系 $+Y$ 连续有符号延拓彻底消除交叉穿透鞍点 | 148,948 帧 V2.1 真轨 **`0.00%` 误报**（最小净距 `+11.75 cm`）；深度交叉排斥梯度 **`(+187.23 / -187.23)`**；`mir_diff=0.00e+00`、`SE2_diff=7.15e-07` |
| **纯腿部重参数化想象噪声** | BPTT 展开期间仅对 **12 个腿部自由度**（`hip/knee/ankle`）的 `a_exec` 注入姿态门控高斯执行噪声（`imag_loco_noise_std=0.025`，深蹲衰减至 `25%`），**17 个手臂/手腕/腰部自由度严格零噪声**以稳住夹持 | 腿部直立/深蹲实测 `std=(0.02516/0.00626)`，17 上肢自由度最大噪声 **`0.0`**，重参数化梯度精确 `1.0` |
| **5 项本体硬件 Sim2Real DR + 全链审计修复** | `train.py --robot_sim2real_dr` 补齐关节零偏（`±0.01 rad` → `xi[:,5:34]`）、躯干 CoM（`x±2.5cm, yz±5cm` → `xi[:,34:37]`）、整机质量（`0.92–1.08×`）、PD 刚度阻尼（`0.88–1.12×`）与关节摩擦/转子惯量；同步修复 `play.py` 延迟双步推进 Bug 及 `deploy_g1_onboard.py`/`generator_numpy_runtime.py` 3 通道深度硬编码 | `Test 11` PASS；GPU 2 真 IsaacLab 3,072 envs `890-D obs` 最大误差 **`2.3e-5`**、`rew_p95=0.0112`、`max\|jpos_off\|=0.0100 rad`、`max\|torso_com\|=5.06 cm` |
| **PASSAGE 4 步 Flow Matching + 冻结 Tracker ReinFlow PPO** | 参考 PASSAGE (`arXiv:2609.18732`) 与 ReinFlow (`arXiv:2505.22094`)：Step C1 升级为 **4 步 Rectified Flow Matching**（推理提速 `4×` 至 `~12 ms`，原生支持 Flow RTC `inpaint/vjp`）；Step C2 **冻结 50 Hz 深度 Tracker**，在 IsaacLab 并行仿真中叠加 **45% 行进中推箱/偏航扰动**，用训练期专用噪声头 `ReinFlowNoiseNet` + `144-D` 非对称特权 Critic + C1 先验锚定执行 Clipped PPO 闭环后训练（部署零额外参数） | `tests/test_passage_flow_reinflow.py` **6/6 PASS**（`logp_diff=0.00e+00`，Flow RTC 接缝 `0.00e+00`）；GPU 4 真 IsaacLab 闭环 PPO 冒烟 + Step D2 ONNX/NumPy 导出最大误差 **`1.43e-06`** |

---

## 5. 项目文档与快速入口

- **V2.2 18 球 `195-D` + P0/P1 + 三大 BPTT 控制护栏方案与 10/10 核验报告（最新）**：[docs/v22_p0_p1_195d_upgrade_plan.md](docs/v22_p0_p1_195d_upgrade_plan.md)
- **V2.0/V2.1 稳态贴腹搬运与 RTC 连续规划方案（含 500 Hz 审计图表与 QA 数据）**：[docs/v2_stabilization_and_rtc_plan.md](docs/v2_stabilization_and_rtc_plan.md)
- **M1 零穿模与贴腹低肘重定向补丁包（`sugar-g1-carrybox` V2.1-rev3）**：[third_party/sugar_g1_carrybox_v2/README.md](third_party/sugar_g1_carrybox_v2/README.md)
- **完整修改总方案（V1.0 + V2.0/V2.1 + V2.2 架构与文件逐项改动清单）**：[docs/architecture_and_modification_design.md](docs/architecture_and_modification_design.md)
- **可执行实施方案（V1.0 / V2.1 / V2.2 逐步命令、超参与验收标准）**：[docs/implementation_plan.md](docs/implementation_plan.md)
- **项目执行日志（已完成清单 / GPU 3 & GPU 4 实时进度 / 待办）**：[docs/execution_log.md](docs/execution_log.md)
- **原版扰动评测 JSON 指标**：[docs/baseline_v6_disturbance_results.json](docs/baseline_v6_disturbance_results.json)

### 常用命令速查

```bash
# 1. 运行全量专项核验（V2.2 11/11 + PASSAGE Flow/ReinFlow PPO 6/6 + V2.0 4/4 + Unified 3/3）
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 python -u tests/test_v22_p0_p1_architecture.py
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 python -u tests/test_passage_flow_reinflow.py
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 python -u tests/test_v2_stabilization_and_rtc.py
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 python -u tests/test_unified_depth_policy.py

# 2. 启动 V2.2 195-D + 全量本体 Sim2Real DR Step A 底层深度 Tracker 训练
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
OUT_ROOT=outputs/CarryBox_svm_e2e_depth_v22_195d_sim2real \
ROBOT_SIM2REAL_DR=1 \
NUM_ENVS=3072 WM_BATCH_SIZE=2048 POLICY_BATCH_SIZE=1536 RTC_MODE=inpaint GEN_ASYNC_DELAY=3 \
bash scripts/server/train_svm_e2e_depth_v22.sh all <GPU_ID>

# 3. 启动 PASSAGE 范式高层 Generator 全流程（Step B Rollout -> Step C1 4步Flow监督 -> Step C2 冻结Tracker ReinFlow PPO -> Step D 500Hz评测 & ONNX导出）
OUT_ROOT=outputs/CarryBox_svm_e2e_depth_v22_195d_sim2real \
TRACKER_CKPT=outputs/CarryBox_svm_e2e_depth_v22_195d_sim2real/unified_depth/depth_tracker_latest.pt \
C2_NUM_ENVS=256 C2_ITERS=300 BOX_DISTURB_PROB=0.45 ROBOT_SIM2REAL_DR=1 \
bash scripts/server/train_generator_rl_passage.sh full <GPU_ID>
# 注：若已完成 Step B Zarr，可改用 stage=`all`（仅跑 C1->C2->D1->D2），或单跑 `rollout` / `c1` / `c2` / `eval` / `export`

# 4. 单独运行 500 Hz MuJoCo 端到端 3 帧深度 + Flow/DDIM Async RTC 评测（支持 --rtc_mode off | inpaint | vjp）
MUJOCO_GL=egl python -u scripts/sim2real/eval_depth_e2e_mujoco.py \
  --tracker_ckpt outputs/CarryBox_svm_e2e_depth_v22_195d_sim2real/unified_depth/depth_tracker_latest.pt \
  --generator_ckpt outputs/CarryBox_svm_e2e_depth_v22_195d_sim2real/depth_flow_generator_c2_rl/checkpoints/latest.ckpt \
  --motion_folder data/CarryBoxUnified_V21_AbdomenCarry_test \
  --gen_async_delay_steps 1 --rtc_delay_50hz 1 \
  --rtc_mode inpaint --rtc_overlap_steps 4 --rtc_guidance_weight 1.0
```

---

## 6. 环境依赖版本与新服务器独立复现指南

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

