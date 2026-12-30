# 执行日志与任务追踪（G1 端到端深度感知搬箱）

> **最后更新**：2026-12-30 23:31 (CST)
> **服务器工作区**：`airsea@222.210.35.205` → `/home/airsea/users/zhangxingming/sugar-supervisualmimic/fusion`
> **Git 仓库与分支**：`fighting-all-life/SUGAR-supervisualmimic`（`feat/svm-e2e-195D` V2.2 195-D + Sim2Real DR + PASSAGE Flow/ReinFlow PPO 最新旗舰 / `feat/svm-e2e-depth-v2` V2.1 183-D 贴腹低肘版 / `main` & `feat/svm-e2e-depth` V1.0 / `v3-carrybox-unified` 原版基线）
> **当前状态**：① 完成 `195-D` 全链路工程审计（修复 `play.py` 延迟双步推进 Bug、`deploy_g1_onboard.py` / `generator_numpy_runtime.py` 3 通道硬编码 Bug，并在 `train.py` 新增 `--robot_sim2real_dr` 补齐 5 项本体硬件 DR），已在 **GPU 2 启动全量 Sim2Real DR 主力版 `svm_v22_195d_sim2real`**（`3072 envs`，已平稳跨过 `iter 32` 进入 BPTT，`wm_pos=2.2mm`, `wm_obj=0.1mm`）；② **GPU 3 `svm_v22_195d`** 无干扰推进至 `iter 660+/3001`（`iter 640 t0_succ=0.74`）；③ **GPU 4 旧版 `V2.1 183-D`** 已在自动存完 `model_2000_depth_tracker.pt`（`t0_succ=1.00, depth_succ=0.80`）后安全停机；④ 完成 **PASSAGE 范式 4 步 Flow Matching（C1）+ 冻结 Tracker ReinFlow PPO（C2）** 实现与全量单测（6/6 PASS）+ GPU 4 真 IsaacLab 冒烟 + ONNX/NumPy 对齐（`1.43e-6`），并已在 **GPU 6 启动 `svm_passage_v21_gpu6`**（基于 `V2.1 model_2000_depth_tracker.pt` 抢跑完整 `Step B → C1 → C2 → D1/D2` 闭环推箱实效验证）。

---

## 一、 完成清单（Completed Checklist）

- [x] **服务器隔离环境搭建**
  - 独立目录 `/home/airsea/users/zhangxingming/sugar-supervisualmimic`，只读软链 `descriptions`，独立 `env.sh` 复用 `yxm_fusion` 并前置隔离 `PYTHONPATH` + `OMP_NUM_THREADS=8`。
- [x] **Phase 1：深中心抓握数据集生成与物理审计**
  - 修改 `sugar-g1-carrybox`：`grasp_x_off=-0.020`、`grasp_z_frac=-0.05`、`foot/carry_standoff_x=half_x+0.190`、`palm_offset_y=-0.0270`。
  - 生成并导入 v5 8-regime + 双侧镜像数据集：`CarryBoxUnified_DeepGrasp`（`310 train` / `47 val` / `31 test`）。
  - 500 Hz MuJoCo 自由箱物理审计对比原版 `CarryBoxUnified`：**开环抬箱率 `100.0%`（3/3，最高 `0.73 m`） vs 原版 `0.0%`**；`pinch_ratio = 0.83` vs `0.00`；掌心深度深入 `5 cm`（`X=-1.91 cm`）。
- [x] **Phase 2：零渲染器融合解析深度相机 & 板端预处理**
  - 实现 `depth_camera.py`（相机局部系预变换 + 单核融合 6-DoF OBB + 3 干扰箱 + 10 肢体胶囊 + D435i `DepthNoise` + `DepthPoseRing`）与 `depth_processor.py`（`424×240→58×87` 中位数重采样 + `FrameBuffer`）。
  - `tests/test_depth_camera.py` 全通过：对比 MuJoCo OpenGL `d435_depth` **全局中位误差 `0.56 cm`、目标箱前景中位误差 `0.35 cm`**；RTX 4090 `B=2048` 含噪声渲染耗时 **`4.09 ms`**（优化前 `21.73 ms`，加速 `5.3×`）。
- [x] **Phase 3–4：183-D 全身 15 球 SDF 世界模型 + 单阶段统一 `Refiner + Depth-Tracker`**
  - 升级 `hoi_task.py`（从初版 7 球 `151-D` 进一步扩展为 **15 球全身解析箱体 SDF `+60D` → `183-D`**：上肢/胸前 7 球 + 下肢双膝/双小腿/双前脚掌/双脚跟 8 球，零额外 FK；`XI_DELAY_DIM=38`、`history_len=10`）、`replay.py`、`env_bridge.py`、`networks.py`（`DepthGoalEncoder`、`MultiEncoderDepthPolicy`、`StandaloneDepthTrackerPolicy`）、`trainer.py`（消除 `151` 硬编码，统一引用 `WM_STATE_FEAT_SDF_DIM`）、`train.py`。
  - 15 球物理坐标与编译核验通过：`torch.compile(fullgraph=True)` 误差 `2.98e-08`，`B=2048` 耗时仅 `0.410 ms/step`；`SE(2)` 误差 `7.30e-07`；膝/脚触箱负余量与下肢 12 关节反向梯度（`leg_grad=155.35`）正常。
  - `tests/test_unified_depth_policy.py` 全通过；**旧版 30/30 全量回归测试** `tests/test_supermimic_fusion.py` 全通过；真实 **IsaacLab 5-iter 无头冒烟测试**通过（奖励/终止 `0` 偏差、观测对齐误差 `4e-6`、自动导出 `26 MB` 独立 `depth_tracker_latest.pt`）。
- [x] **Phase 5：深度 Rollout + 零存储 `Depth Diffusion Generator`**
  - 升级 `play.py`、`process_tracker_rollout.py`（Zarr 仅追加 17 维几何浮点）、`generator_dataset.py`、`generator_state_encoder.py`（4 层 CNN）、`generator.py`（GPU 懒加载实时出深度图、零 `state_dict` 污染）、`sugar_il_wrapper.py`、Hydra 配置。
  - `tests/test_depth_generator.py` 全通过（`loss=1.0122`、CNN 梯度 `47.39`、`predict=(2, 36, 36)`）。
- [x] **Phase 6：500 Hz MuJoCo 端到端深度评测 + ONNX/TRT8.5 导出 + 板端控制器**
  - 实现 `eval_depth_e2e_mujoco.py`（`S1~S8` 零位姿估计器/零 FSM）、扩展 `export_policy_onnx.py` / `export_onboard_models.py` / `generator_numpy_runtime.py` / `policy_runtime.py` / `deploy_g1_onboard.py --perception_mode e2e_depth`。
  - `tests/test_phase6_e2e_depth.py` 全通过：ONNX + TorchScript 导出通过、`NumpyDDIMGeneratorRuntime` 误差 **`2.86e-6`**、Onboard `e2e_depth` 预热通过、500 Hz MuJoCo（`0.88x` 箱体 + 2 干扰箱）闭环跑通。
- [x] **服务器一键流水线启动与性能热修（提交 `b498626`）**
  - 创建 `scripts/server/train_svm_e2e_depth.sh` 并在 **GPU 7** `tmux` 会话 `svm_e2e_depth` 启动 Step A→D 全流程；修复动态 batch 重复编译（`dynamic=True` + 延迟 reset 渲染 + `--compile`）。
  - **实测提速验证（iter 1–5）**：`t(w)` 由 `19.0 s` 骤降至 **`1.5 s`**（**12.7× 提速**），稳态吞吐达 **`3,140–3,572 FPS`**，5 步内 `wm_pos` 降至 `3.0 mm`、`wm_obj` 降至 `0.4 mm`，GPU 7 剩余显存 `24.6 GB`。
- [x] **原版 `fusion v6.0` 接近期箱体扰动基线评测与 MP4 录制（用于修改前后对比）**
  - 编写统一扰动对比评测器 `scripts/sim2real/eval_box_disturbance_video.py`（同时支持 `--mode legacy_pose` 与 `--mode e2e_depth`，内置第三视角 + 实时 D435i 深度画中画 + HUD 告警条）。
  - 评测只读基线权重 `/home/airsea/YXM/fusion/outputs/releases/v6.0-carrybox-sim2real/ckpts/{tracker.pt, generator_54d_v4.ckpt}`：**总通过率 `3/5`**；已生成单场景 MP4 × 5 + 合集视频 [baseline_v6_disturbance_comparison.mp4](file:///C:/Users/Lenovo/.gemini/antigravity/brain/e9b29506-b3cb-42d4-aaa1-3dbd6dad9ab6/baseline_v6_disturbance_comparison.mp4)（`6.3 MB`）与结构化指标 [baseline_v6_disturbance_results.json](file:///C:/Users/Lenovo/.gemini/antigravity/brain/e9b29506-b3cb-42d4-aaa1-3dbd6dad9ab6/baseline_v6_disturbance_results.json)。

---

## 二、 原版 `fusion v6.0` 接近期箱体扰动基线实测结果

| 场景 ID | 扰动设定（G1 走向箱子期间触发） | 结果 | 抬起箱体 | 最终落点误差 | 视觉中位误差 | 故障/现象分析 |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **`D0_nominal`** | 无扰动（基准对照） | **PASS** | 是 (`0.71m`) | `9.7 cm` | `2.18 cm` | 正常完成搬运并稳态锁存 (`pel_z=0.75m`) |
| **`D1_lateral_shift`** | 距箱 `0.64m` 时侧推 `+18cm Y, +15°` | **PASS** | 是 (`0.70m`) | `2.5 cm` | `1.72 cm` | 2.5 Hz Generator 重规划成功追上并精准放下 |
| **`D2_push_back_yaw`** | 距箱 `0.62m` 时后推 `+16cm X, -6cm Y, +25°` | **FAIL** | 是 (`0.72m`) | **`67.8 cm`** | `3.08 cm` | 追上并抱起箱子，但大偏航扰动导致末端**始终抱箱悬空 (`z=0.65m`) 未能放置** |
| **`D3_double_nudge`** | 连续双推：`+16cm Y/+15°` → `+10cm X/-15cm Y/-20°` | **PASS** | 是 (`0.70m`) | `16.9 cm` | `3.28 cm` | 两次推箱后仍完成搬运，但估计误差与落点误差显著放大 |
| **`D4_oob_size_clutter`** | `0.88×` 异尺寸箱 + 2 干扰箱 + 侧推 `+14cm Y` | **FAIL** | **否 (`0.12m`)** | **`72.3 cm`** | `2.17 cm` | **仅 `3.4 s` 即触发 `vision_timeout` 中止**——暴露了 `DepthBoxEstimator` 写死尺寸/单箱假设在动态+干扰场景的致命失效 |

---

- [x] **V1.0 151-D & 183-D Step A/B 完成与 Stage-2 500 Hz MuJoCo 严格定量审计**
  - 完成 183-D 与 151-D 深度策略训练及 Step B Rollout（分别采出 `1,651` / `1,995` 条成功轨迹）；对测试轨执行 500 Hz 全维度遥测与 FFT 频谱审计（见 `docs/assets/stage2_183d_telemetry_audit.png`），精确定位 `palm_offset_y=-0.0270` 穿模冲突、`3.03 Hz` 步态-手臂-箱体耦合共振、数据集镜像漏配 + 缺乏等变正则导致的对称破缺与 4010 手腕饱和 4 大根因。
- [x] **V2.0 Phase 1（M1）：零穿模、高抬脚、步频解谐、100% 镜像平衡数据集批量生成与验收**
  - 标定 `whole_body.py` / `import_carrybox_unified.py` 至真实 STL 接触面 `palm_offset_y=-0.0445 m`；修复 `retarget.py`（抬脚 `6.8/6.5 cm`、`carry_fps=32` `1.56 Hz` 解谐、`center_xy` 世界系稳箱、`u**2.2` 先抬后收）；修复 `build_unified_carrybox.py` 100% 镜像配对与全部 16 个边界锚点高度重映射 `[0.83, 0.90] m`。
  - 32 核批量生成 `CarryBoxUnified_V2_HumanSmooth`（**320 条** = 160/160）与 `_test`（**30 条** = 15/15）；70 条 / 84,240 帧 500 Hz MuJoCo 自动化全检达成 **0 非手掌穿模（70/70）**、双掌温和触箱 `-3.7~-3.8 mm`（100% 同步）、箱体 `Z` 抖动 `0.56 mm`、`|wrist_pitch| ≤ 9.18°`、全集镜像均值不对称 `0.00128°`；录制并逐帧核验 3 段展示与近景特写视频。
- [x] **V2.0 Phase 2（M2 + M3 + M4）：`fusion/` 全栈升级、Step B 路径修复与单元测试验收**
  - 落地 M2（平滑软截断箱体加速度/急动度/垂直振速/倾角阻尼 + 躯干晃动阻尼 + 接触期 17-DoF 上肢 `2.5×` 差异平滑 + 温和 `push_object`）、M3（双掌同步等高奖励 + 4010 软饱和护栏 + 深度策略在线 XZ 镜像等变损失）、M4（Generator SNR 加权 C1/C2 块内平滑损失 + VLA-RTC `inpaint`/`vjp` 软掩码引导去噪全链路接入）及 `process_tracker_rollout.py` 路径修复。
  - 创建 `scripts/server/train_svm_e2e_depth_v2.sh`、`bin/zxm_svm_v2_183d` 与 `tests/test_v2_stabilization_and_rtc.py`；4/4 项单测与梯度核验 100% PASS（真实镜像配对误差 `0.00030`，在线等变 `0.3475 → 0.0070`，RTC 边界跳变 `3.097 → 0.000`）。
- [x] **V2.0 Step A (`3001` 轮) 实测评估与 V2.1-rev3 贴腹低肘微后仰修正（183-D）**
  - V2.0 `iter 2000` 500 Hz MuJoCo 实测达成测试集 **`6/6` 全通关**（零摔倒、零掉箱、贴地 `0.140 m`），双掌夹持力收敛至 **`17.5–18.7 N ± 1.8 N`**（左右不对称仅 **`1.2%–1.4%`**），躯干角速度 RMS `0.39–0.45 rad/s`。
  - 针对肘部偏外翻、箱体偏高远、大尺寸箱腿部净空紧与 Step C 路径缺陷，完成 V2.1-rev3 全身协调重构（`carry_h ∈ [0.815, 0.845] m`、`carry_standoff_x=0.308 m`、`palm_offset_y=-0.0455 m`、贴肋低肘 `sh_r ≈ ±13.5°`、躯干微后仰 `-4.6°` 使总 `comX` 回到 `+4.28 cm`、肩宽下蹲 `31 cm` + 自然肩宽步行 `26 cm` + `foot_standoff_x=0.405 m`、`carry_fps=34`、`u**2.8` 延迟内收），生成 `CarryBoxUnified_V21_AbdomenCarry`（`320 train + 30 test`）。
  - 70 条 / 86,980 帧 MuJoCo 全周期 QA：**0 碰腿、0 碰胸腹**，`1.15×` 放大箱搬运期零碰腿（`+1.8 ~ +17.2 mm`），双掌同步实贴 `100%`（`-2.64/-2.65 mm`），4010 手腕 `|wrist_pitch| ≤ 1.65°`（再降 `5.5×`）。
  - 修复 `scripts/server/train_svm_e2e_depth{,_v2}.sh` Step C 启动命令 `source/sugar_il/train.py` → `scripts/sugar_il/train.py`，并在 **GPU 4**（`svm_v21_183d`）启动 V2.1 `183-D` 全流程训练。
- [x] **V2.2 架构大升级（P0 + P1 + 18 球全包络 `195-D` 世界模型，分支 `feat/svm-e2e-195D`）**
  - 修改前在服务器完整保留 17 个旧版 `.bak_v21` 备份，全程零干扰 GPU 4 在线 V2.1 训练。
  - 落地 6 大升级（15 个修改文件 + `train_svm_e2e_depth_v22.sh` + `test_v22_p0_p1_architecture.py`）：
    1. **18 球全包络 `195-D` Box SDF**：复用已有 FK 新增骨盆前缘 1 球 (`r=0.095 m`) + 左右大腿前侧中点 2 球 (`r=0.070 m`)，闭环全前侧防碰链，默认保持 15 球向后兼容；
    2. **P0-1 `anc_ratio` 二段后期退火**：`1.0 → 0.50 → 0.15 (2000..2700) → 0.05 (2700..3000)`；
    3. **P0-2 3 帧短时序深度堆叠 `(3, 58, 87)`**：`DepthPoseRing` `fp16` 环形缓冲（`stride=4`, 零额外射线渲染），ONNX/JIT 对齐 `0.00e+00`；
    4. **P0-3 D435i `y=+1.753 cm` 视差镜像纠偏**：前向 z-buffer 视差重投影 + 遮挡回填（MAE `0.00207→0.00046`，箱心误差 `2.04px→0.12px`），强化 `mirror_sym=0.12, frac=0.50, stride=4, palm_sym=5.0`；
    5. **P1-1 宽负载 & 偏心 CoM 自适应**：`[0.4, 3.0] kg` + `±4.0 cm` PhysX CoM DR + `history_len=16 (1488-D)` + 训练期 `aux_load_head`（部署自动剥离零开销）；
    6. **P1-2 真机 60 ms 异步延迟感知 RTC**：`predict_rtc(rtc_delay_50hz=3)` + 修复 `PolicyRuntime` `AsyncPlanner` 分支（异步接缝误差 `2.821→0.00e+00`）。
  - 服务器端 CPU 离线全检 100% PASS：`bash -n`、`py_compile 16/16`、`test_v2_stabilization_and_rtc.py (4/4)`、`test_unified_depth_policy.py (3/3)`、`test_v22_p0_p1_architecture.py (7/7)`（含 V2.1/V2.0 实盘旧权重加载 + 500 Hz MuJoCo 步进 + 18 球 `195-D` SE(2)/梯度校验）。
  - 选定剩余显存最充裕的 **GPU 3** 启动 `tmux` 会话 `svm_v22_195d`（`zxm_svm_v22_195d`, `NUM_ENVS=3072`），通过全部环境特权对齐（`max_diff=0.000020`）与冷缓存 `torch.compile`。
- [x] **V2.2+ 三大 BPTT 控制护栏追加（姿态保真 Option B + 解析 3×3 有符号双腿自碰撞屏障 + 纯腿部重参数化想象噪声）**
  - **姿态保真（Option B）**：基于 V2.1 `iter 1500` 500 Hz 实测发现的“大后仰 `-15.7°` + 拉直手臂 `elb=+100.4°`”偷懒局部解，在 `hoi_task.py` 新增非饱和 Pseudo-Huber 上肢/躯干姿态保真（`upper_posture_weight=1.0`, `delta_q=0.45`）与躯干系双肘 3D 位置追踪（`elbow_pos_weight=20.0`, `delta_e=0.08`），下肢/腰偏航/手腕保持零约束柔顺；Test 8 验证 Stage-0 误差 `0.0`，正常负载适应代价 `0.036` vs 偷懒惩罚 `2.040`（`56.4×`），恢复梯度 `(-0.84/+0.79/+0.74)`。
  - **双腿自碰撞屏障（STL 标定解析 3×3 有符号胶囊 SDF）**：无需外部 `leg_gap_net.pt` 且零额外 FK，按 G1 实机 STL 网格标定大腿 (`r=5.2 cm`)/小腿 (`r=4.2 cm`)/脚掌 (`x∈[-2.8,+10.4] cm, r=3.8 cm`) 9 组配对（`leg_clearance_weight=2.5, margin=5 cm`）；采用骨盆局部系 $+Y$ 连续有符号延拓根治“越中线交叉穿透鞍点”；148,948 帧 V2.1 数据集全扫 `0.00%` 误报（最小净距 `+11.75 cm`）；Test 9 深度交叉排斥梯度 `(+187.23 / -187.23)` 完美对称，`mir_diff=0.00e+00`。
  - **纯腿部重参数化想象执行噪声**：在 `hoi_task.py:apply_imag_loco_noise` 与 `trainer.py` 的 `a_exec` 接入 `imag_loco_noise_std=0.025`，仅对 12 个腿部自由度（`hip/knee/ankle`）施加姿态门控噪声（直立 `100%` / 深蹲 `25%`），17 个手臂/手腕/腰部自由度严格零噪声以稳住夹持；Test 10 验证通过。
  - 全量测试 `py_compile 16/16` + V2.0 `4/4` + Unified `3/3` + V2.2 **`10/10` PASS**；已从 `model_500.pt` 无缝热重启 GPU 3（`POLICY_BATCH_SIZE=1536`），`iter 660/3001` 稳步推进中。
- [x] **195-D 全链路工程审计修复 + 5 项机器人本体硬件 Sim2Real DR + GPU 2 主力版启动**
  - 修复 4 项工程漏点：① `train.py` 新增 `--robot_sim2real_dr`（挂载 `add_joint_default_pos ±0.01 rad`、`base_com torso ±5cm`、`robot_mass 0.92–1.08×`、`robot_pd_gains 0.88–1.12×`、`robot_joint_friction_armature`，并自动注入 `xi[:,5:34]` 与 `xi[:,34:37]`）；② 修复 `play.py` 在 `use_act_delay=True` 时 `done_env.any()` 导致 `_infer_action` 双倍推进 `hist_states/depth_ring` 的隐藏 Bug；③ 修复 `deploy_g1_onboard.py` 与 `generator_numpy_runtime.py` 中 3 通道深度 `(1, 3, 58, 87)` 硬编码；④ `test_v22_p0_p1_architecture.py` 新增 Test 11（**11/11 PASS**）。
  - GPU 2 真 IsaacLab 2 轮冒烟通过（`890-D obs` 误差 `3e-6`、`rew_p95=0.0093`），并正式在 **GPU 2** 启动 `svm_v22_195d_sim2real`（`zxm_svm_v22_sim2real`, `NUM_ENVS=3072`, `ROBOT_SIM2REAL_DR=1`），实测 `3072/3072 envs obs_diff=2.3e-5`、`max|jpos_off|=0.0100 rad`、`max|torso_com|=5.06 cm`、`obj_mass=[0.53, 4.00]×`，已平稳跨过 `iter 32` 进入 BPTT（进程显存 `19.5 GB`，GPU 2 余量 `15.7 GB`）。
- [x] **PASSAGE 范式 4 步 Flow Matching（C1）+ 冻结 Tracker ReinFlow PPO（C2）实现与 GPU 6 抢跑启动**
  - 升级 `generator.py`、`transformer_for_action_diffusion.py`、`sugar_il_wrapper.py`、`export_onboard_models.py`、`generator_numpy_runtime.py`、`deploy_g1_onboard.py` 支持 **4 步 Rectified Flow Matching + Flow RTC (`inpaint`/`vjp`) + float32 ONNX/NumPy 推理**（保留旧 16 步 DDIM 100% 兼容）。
  - 新增 `source/sugar_il/sugar_il/rl/{reinflow_ppo.py, frozen_tracker_env.py}`、`scripts/sugar_il/train_generator_rl.py`、`scripts/server/train_generator_rl_passage.sh` 与 `tests/test_passage_flow_reinflow.py`（**6/6 PASS**：`logp_diff=0.00e+00`、Flow RTC 接缝 `0.00e+00`、零部署开销导出）。
  - 在 GPU 4（安全停掉已存 `model_2000_depth_tracker.pt` 的 V2.1 后）通过真 IsaacLab 冻结 Tracker ReinFlow PPO 2 轮冒烟（`kl=0.0002–0.0004`，50% 主动推箱扰动 + 全量本体 DR）及 Step D2 ONNX/NumPy 导出对齐（**`1.43e-06`**）。
  - 在 **GPU 6** 正式启动 `svm_passage_v21_gpu6`（`zxm_svm_passage_v21`，使用 `V2.1 model_2000_depth_tracker.pt` 全自动串行跑 `Step B Rollout → Step C1 4-Step Flow (401 ep) → Step C2 冻结 Tracker ReinFlow PPO (200 iter, 192 envs, 45% 推箱扰动) → Step D1/D2`）。

---

## 三、 三卡实时训练对照与待办清单（2026-12-30 23:31）

| 指标 | **GPU 2（主力终极版）**<br>V2.2+ `195-D` + 全量本体 DR | **GPU 3（基础对照组）**<br>V2.2+ `195-D`（无本体 DR） | **GPU 6（PASSAGE RL 抢跑验证）**<br>V2.1 `m2000` + 4步Flow + ReinFlow PPO |
| :--- | :--- | :--- | :--- |
| **`tmux` 会话 / 进程名** | `svm_v22_195d_sim2real` / `zxm_svm_v22_sim2real` | `svm_v22_195d` / `zxm_svm_v22_195d` | `svm_passage_v21_gpu6` / `zxm_svm_passage_v21` |
| **当前阶段与进度** | Step A **`iter 60+ / 3001`** (`wm_pos=2.2mm`, `t0_succ=0.07`) | Step A **`iter 660+ / 3001`** (`t0_succ=0.74`, `wm_pos=1.9mm`) | Step B Rollout → C1 Flow (401 ep) → C2 PPO (200 iter) → D1/D2 |
| **进程显存 / 配置** | `19.5 GB` (`3072 envs, PB=1536, ROBOT_SIM2REAL_DR=1`) | `26.7 GB` (`3072 envs, PB=1536`) | `Rollout 512 / C2 192 envs`（GPU 6 空闲 `29.2 GB` 充裕） |
| **预计完成** | Step A 后天凌晨 `~04:30`（随后接 PASSAGE C1+C2） | Step A 明晚 `~23:30`（明早 `~10:30` 出 `model_1500`） | **明早 `~04:00`** 完成全流程（约 `4–4.5` 小时） |

- [ ] **验收 GPU 6 PASSAGE RL 闭环推箱效果（预计明早 `~04:00` 产出）**：使用 `eval_box_disturbance_video.py` 对比纯监督 C1 Flow vs 冻结 Tracker ReinFlow PPO C2 在 `D0–D4` 接近期动态推箱/偏航扰动下的重规划成功率并录屏对比。
- [ ] **待 GPU 2 / GPU 3 完成 Step A 195-D Tracker 后启动正式版 PASSAGE C1+C2**：使用 `train_generator_rl_passage.sh full` 产出最终 `195-D + 全量 Sim2Real DR + 4 步 Flow ReinFlow PPO` 上机部署模型。
- [ ] **Jetson Orin NX 板端 ONNX / TensorRT 8.5 打包交付**：导出 3 帧 `depth_tracker_58x87.onnx` + 4 步 Flow `depth_gen_obs_encoder.onnx` / `generator_denoiser_step.onnx`（~12 ms 推理，1 步异步 RTC），部署至 G1 实机测试。

---

## 四、 关键调试与工程优化记录

| 时间 | 问题现象 | 根因定位 | 修复方案与收益 |
| :--- | :--- | :--- | :--- |
| 12-24 14:30 | `DynamicBoxDepthCamera` 初始耗时 `21.73 ms` (`B=2048`) | 逐箱 `torch.bmm` 写回全局显存阻断 Inductor 跨图元融合 | 改为相机系预变换 + 单核融合 `_fused_raycast_scene` + 注册噪声缓冲 → **`4.09 ms` (`5.3×` 提速)** |
| 12-24 15:15 | `audit_reference_dataset.py` 静态穿模审计报 `hand_pen=36.26 mm` | `left_rubber_hand.STL` 内弯拇指网格固有特征（旧版基线亦为 `34.97 mm`） | 改以 500 Hz MuJoCo 自由箱物理试抓验证：新数据 **100% 抬箱** vs 旧版 **0%** |
| 12-24 16:37 | `test_depth_generator.py` 报 CPU/CUDA 设备不匹配 | `Generator.set_normalizer()` 加载 CPU 统计量未自动同步模型设备 | 在 `Generator.set_normalizer()` 内自动 `.to(next(self.parameters()).device)` |
| 12-24 16:55 | EPYC 192 核上 CPU 单测与 ONNX 导出耗时异常拉长 | 未限制 OpenMP 线程数导致 PyTorch 96+ 核线程自旋争抢 | `env.sh` 与脚本默认设置 `OMP_NUM_THREADS=4..8`、`MKL_NUM_THREADS=4..8`（30 项回归测试降至 ~4 分钟） |
| 12-24 17:06 | 正式训练 iter 1–2 `t(c)=28~31s`、`t(w)=16~19s` | ① `DepthPoseRing.reset_envs` 按动态 `init_ids.numel()` 触发 `torch.compile` 反复重编译；② 脚本漏加 `--compile` | 深度核改为 `torch.compile(..., dynamic=True)` + `render_now=False` 延迟重置渲染 + 启用 `--compile`（提交 `b498626`） |
| 12-24 19:00 | 原 7 球箱体 SDF 仅覆盖上肢/胸前，存在下肢踢箱/膝顶箱盲区，且 `trainer.py:534` 硬编码 `151` | 下肢双膝/双小腿/双脚缺少解析箱体 SDF clearance 与法向梯度 | 复用已有 FK 扩展为 15 球全身 SDF（`+60D → 183-D`，`0.410 ms @ B=2048`），`trainer.py` 改引 `WM_STATE_FEAT_SDF_DIM`，30+3 项全测通过 |
| 12-27 15:46 | V1.0 183-D 500 Hz 审计暴露腕/肘 `-17 mm` 穿模、`3.03 Hz` 共振、拖腿及 `378 ms` 右手抢碰，且 `_v5_boundary_anchors` 遗留 `0.64 m` 高度 | `palm_offset_y=-0.0270` 偏浅 `18 mm`、搬运步频与箱-臂共振、`mirror_min_asym=0.26` 漏配镜像、缺少稳箱/对称约束 | 落地 V2.0 M1–M4：70 条 / 84,240 帧 MuJoCo 全检 **0 非手掌穿模**、100% 镜像平衡（`0.00128°`）、平滑软截断抗共振与在线等变、VLA-RTC `inpaint`/`vjp`（边界跳变 `3.097 → 0.000`），4/4 单测全通过 |
| 12-29 21:55 | V2.0 搬运肘部外翻且箱体偏高远、躯干前倾 `+3.0°`、`+15%` 大箱腿部余量偏紧；Step C 启动报 `source/sugar_il/train.py` 不存在 | 重定向零空间 `sh_r=±25°` 过外展、未设躯干微后仰与下蹲大退距；脚本 Step C 路径少一层目录 | 升级 **V2.1-rev3** 贴腹低肘微后仰数据（86,980 帧 **0 碰腿/0 碰胸腹**、`+15%` 大箱搬运零碰腿、`|wrist_pitch| ≤ 1.65°`、总 `comX=+4.28 cm`）并修复 `scripts/sugar_il/train.py` 路径；GPU 4 跑至 `iter 1630/3001` (`t0_succ=0.98`, `depth_succ=0.43–0.78`) |
| 12-30 15:40 | `networks.py` 在 TorchScript 导出时触发 `TracerWarning`；V2.2 `195-D` 在 `z ∈ [0.50, 0.78] m` 仍缺骨盆/大腿 SDF 探针；GPU 3 首次冷编译耗时 `404.9 s` | ① `depth_img.shape[1]==1` 在 trace 期间动态分支；② 15 球未覆盖骨盆前壳与大腿前侧；③ 195-D + 3072 envs 首次 Inductor/Triton 自动调优 | ① 加 `not torch.jit.is_tracing()` 保护实现 `0.00e+00` 零警告 JIT/ONNX 导出；② 扩展为 **18 球 `195-D` 全包络 SDF**；③ `iter 1+` 进入稳态 `FPS≈7000 / 2100`，BPTT 显存稳控 `22.0 GB` |
| 12-30 21:20 | V2.1 `iter 1500` 出现大后仰 `-15.7°` + 拉直手臂 `elb=+100.4°` 偷懒解；无符号 3D 双腿距离在深度交叉时出现反向逃逸鞍点（`g_lhr=-42.79`） | ① 原高斯跟踪核在大偏离处梯度趋零；② 腿部越过骨盆中线 `dy < 0` 后，增大无符号 3D 距离反而把双腿推向更深交叉 | ① 新增非饱和 Pseudo-Huber 上肢/躯干姿态保真 + 双肘位置追踪（`56.4×` 惩罚对比）；② 双腿屏障改用骨盆系 $+Y$ 连续有符号延拓（`g_lhr=+187.23, g_rhr=-187.23` 完美对称，V2.1 真轨 `0.00%` 误报）+ 纯 12-DoF 腿部重参数化想象噪声；10/10 全测通过并从 `model_500.pt` 热重启 GPU 3（`iter 520`, `2143 FPS`, `26.6 GB`） |
| 12-30 23:18 | ① `unified_depth` 缺 5 项机器人本体硬件 DR；② `play.py` 延迟分支双倍推进历史/深度队列；③ `deploy_g1_onboard.py` / ORT 硬编码 1 通道深度；④ `ReinFlow` 训练期 `obs_encoder` 内 `Dropout(0.1)` 引发 PPO `logp` 偏移 `0.0075` | ① Refiner 基类未挂 Tracker 5 项本体事件；② `done_env.any()` 内误重调 `_infer_action`；③ 未读取 `meta["depth_in_channels"]`；④ PPO `act()` 与 `evaluate_chain()` 间 Dropout 掩码不同步 | ① 新增 `--robot_sim2real_dr`（GPU 2 实测 `obs_diff=2.3e-5`）；② `play.py` 改 `just_reset_delay` 单步重置；③ 全链适配 `1/3` 通道；④ `ReinFlowActorCritic` 强制锁定 `Dropout` 为 `eval`（`logp_diff=0.00e+00`），GPU 4 真 IsaacLab 冒烟 + ONNX/NumPy 导出误差 **`1.43e-06`** |
