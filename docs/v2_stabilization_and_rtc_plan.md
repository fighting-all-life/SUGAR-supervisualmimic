# SUGAR × SuperVisualMimic V2.0 稳态搬运与 RTC 连续规划升级方案

> **分支**：`feat/svm-e2e-depth-v2`（基于 V1.0 `feat/svm-e2e-depth` 183-D 全身 15 球 SDF 端到端深度感知框架全面升级）
> **诊断依据**：基于 V1.0 Stage-2 500 Hz MuJoCo 严格定量审计结果，对实测暴露的 **6 大核心缺陷**进行**数据层（M1）→ 步态-手臂共振抑制层（M2）→ 在线镜像对称与双掌同步层（M3）→ VLA-RTC 连续轨迹规划层（M4）**四位一体的系统性治本重构。

![Stage-2 500 Hz Telemetry Audit](assets/stage2_183d_telemetry_audit.png)

---

## 一、V1.0 Stage-2 500 Hz 定量诊断回溯：问题根源总览

| 编号 | 实测异常现象（500 Hz MuJoCo） | V1.0 183-D 实测指标 | 根本原因定位 | V2.0 对应治本模块 |
| :---: | --- | --- | --- | --- |
| **D1** | 小臂/肘/腕持续抖动 + 27 N 死捏 + 9.4% 非手部误碰 | 肘 `qdd=29.8 rad/s²`（Ref 6.5×）；夹持力 `27.1 N`（箱重 3.7×）；肘/腕/膝碰箱 `9.4%` | `whole_body.py` 与 `import_carrybox_unified.py` 硬编码 `palm_offset_y=-0.0270`（比真实 `rubber_hand.STL` 内缘 `-0.0449 m` 浅 `18 mm`），将手掌埋入箱内 `-42.3 mm`、腕/肘埋入 `-16~-17 mm`，与 `undesired_contacts (-1.0)` 死锁拉锯 | **M1（零穿模人类抱箱重定向数据）** |
| **D2** | 抬升/搬运期上身剧烈晃动，与双足步频共振 | 躯干 `|ω_RP|=43.8°/s`（特权教师亦 `43.4°/s`）；肘/腕/躯干主频全部锁定 **`3.03 Hz`** | 搬运步频与手臂-箱子固有频率耦合；`torso_sway_weight=0.0`；世界系箱体加速度/急动度无显式惩罚 | **M2（步态-手臂-箱体四层频率错峰与主动隔振）** |
| **D3** | 走路拖腿跛行（右步幅 > 左步幅）+ 右手早碰箱 `378 ms` + 垂直提力 `F_z` 2.2~4.5× 不均 | Carry 步幅 `L 21.3 / R 29.5 cm`；擦地 `56–58%`；`Δt=-378 ms`；`F_z L/R=0.76/3.43 N` | 参考抬脚仅 `4.2 cm`；V1 数据集因 `mirror_min_asym=0.26` 漏配 10 条镜像（`160:150`）；训练缺少左右镜像对称等变正则；4010 腕电机 `action_scale=4.27°` 在 `-48°` 蹲抓中饱和 | **M1（抬脚 6.8 cm + 100% 镜像）+ M3（在线镜像等变 + 双掌同步 + 4010 护栏）** |
| **D4** | 放箱偏差大 + 上层 Generator 潜在 Chunk 边界顿挫与多模态分叉 | Replay 放箱误差 `21.7 cm`（71% 为开环骨盆漂移）；原有仅支持事后 4 步线性 `crossfade` | 需由高层深度 Generator 闭环纠偏；事后线性插值无法消除扩散多模态分叉造成的边界突变 | **M4（借鉴 VLA RTC 的软掩码引导扩散规划 + C1/C2 块内平滑损失）** |

---

## 二、V2.0 四大核心升级模块详细设计与落地清单

### M1：物理零穿模、高抬脚净空、100% 镜像平衡 V2.0 重定向数据（`third_party/sugar_g1_carrybox_v2/` + `scripts/sugar_rl/import_carrybox_unified.py`）

1. **真实 STL 掌面几何标定（治本 D1）**：
   - 将 `whole_body.py` 与 `import_carrybox_unified.py` 统一校准至 **`palm_offset_y = -0.0445 m`**（配合 `clamp_preload_m = 0.002 m`、`squeeze_m = 0.001 m`、`palm_toe_in_deg = 0.0°`）；
   - 位置残差加权 `w_pos = 3.5`（12.25× 能量）消除先验拉偏，在 7-DoF 肘部旋转零空间施加自然外展先验（`shoulder_roll ±25°`、`wrist_roll 0°`、`wrist_pitch 0°`），抬箱/放箱改用 `u**2.2` 非线性“先抬后收 / 先伸后蹲”。
2. **高抬脚净空 + 搬运错峰 + 世界系主动稳箱（治本 D2/D3）**：
   - 抬脚净空：接近 `step_height: 0.050 → 0.068 m`，搬运 `step_height: 0.042 → 0.065 m`；
   - 搬运步频解谐：`carry_fps: 26 → 32`（步频 `1.92 Hz → 1.56 Hz`，远离 `3.03 Hz` 共振峰），`step_len = 0.19 m`、`sway_amp: 0.018 → 0.014 m`、`bob_amp: 0.004 → 0.002 m`；
   - `_plan_bipedal_walk` 导出平滑中心线 `center_xy`，搬运段世界系箱体直接锁定 `(cx, cy, carry_height_m)`（`bob_dz = 0.0`），双臂 IK 自然生成反相隔振补偿。
3. **100% 严格左右镜像平衡 + 边界锚点重映射**：
   - 修复 `build_unified_carrybox.py` 中 `_can_mirror`（`mirror_min_asym = 0.0` 强制每条轨迹 100% 成对输出 `_mirror`，包括直行轨迹翻转首发脚 L↔R）；
   - 将全部 16 个 `_v5_boundary_anchors` 遗留低矮高度 `0.64 m` 线性重映射至人类胸腹高度 `[0.83, 0.90] m`。

### M2：步态-手臂-箱体耦合震荡抑制（`hoi_task.py` + `trainer.py` + `carry_box_refiner_env_cfg.py`）

- 全部新增奖励置于 `imagination_shaping=True`（保证 Stage-0 IsaacLab 奖励核验 0 误差），并采用平滑软截断 `cap * tanh(x / cap)` 防止接触尖峰梯度爆炸或硬截零：
  - `torso_sway_weight = 0.25`（躯干局部 roll/pitch 角速度阻尼）；
  - `load_acc_weight = 0.06`（接触期世界系箱体线加速度惩罚 `cap=100`）；
  - `load_jerk_weight = 0.05`（32 步 BPTT 跨步箱体加速度差分 `a_obj[t] - a_obj[t-1]` 惩罚 `cap=100`）；
  - `load_vz_weight = 0.40`（接触期箱体垂直振动速度偏差 `(v_obj,z - v_ref,z)²` 惩罚 `cap=25`）；
  - `load_tilt_weight = 0.15`（接触期箱体局部 roll/pitch 晃动角速度阻尼 `cap=25`，不束缚 yaw 转向）；
  - **上下肢差异平滑**（`residual_rate_weight = 0.12`、`residual_jerk_weight = 0.12`、`upper_smooth_mult = 2.5`）：接触期仅对 17-DoF 上肢+腰部施加 `2.5×` 速率/jerk 阻尼，下肢 12-DoF 保持 `1.0×` 敏捷平衡；
  - 训练态 `push_object` 从 `±0.5 m/s, ±1.0 rad/s` 温和化至 `±0.25 m/s, ±0.5 rad/s`，`cmd_noise_scale = 1.2`，`action_delay_prob / delay2_prob = 0.40 / 0.10`。

### M3：在线左右镜像等变 + 双掌同步对称 + 4010 手腕保护（`hoi_task.py` + `trainer.py`）

- **双掌触箱同步与等高对称奖励**（`palm_sym_weight = 4.0`）：在触箱前 14 cm 窗口及全程接触期惩罚箱体系下的左右掌对称偏差 `(sym_y² + 2·sym_z² + sym_x²)`，根治 `Δt = -378 ms` 单手抢碰与 `F_z` 左右偏载；
- **4010 手腕软饱和护栏**（`wrist_sat_weight = 0.05`）：对 4 个 `wrist_pitch/yaw` 动作超出 `±6.0` 施加温和二次惩罚，避免撞击 `±10` WM 限幅与 `5 N·m` 饱和颤振；
- **在线 BPTT 左右镜像等变损失**（`mirror_sym_weight = 0.08`, `mirror_sym_frac = 0.25`）：实现精确 XZ 平面镜像算子 `build_g1_mirror_maps`、`mirror_depth_img`、`mirror_action`、`mirror_cmd_36`、`mirror_pure_proprio_history`，每隔 `H/4` 步对 25% 深度样本施加：
  $$\mathcal{L}_{\text{sym}} = \lambda_{\text{sym}} \cdot \frac{1}{2}\left\|\pi_\theta\big(\mathcal{M}(o)\big) - \mathcal{M}_a\big(\pi_\theta(o)\big)\right\|_2^2$$
  仅增加约 `1.5%` 前向计算，推理零开销。

### M4：借鉴 VLA Real-Time Chunking (RTC) 的平滑连续 Diffusion Generator（`source/sugar_il/` + `policy_runner.py` + `policy_runtime.py` + `eval_depth_e2e_mujoco.py`）

```text
                ┌─ 延迟锁定区 (i < d, W=1.0) ─┐  ┌─ RTC 软衰减过渡区 (d ≤ i < d+s, W: 1→0) ─┐  ┌─ 自由响应区 (i ≥ d+s, W=0.0) ─┐
旧 Chunk 尾部:   [ a_prev[k] ... a_prev[k+d-1] ]  [ a_prev[k+d] ... a_prev[k+d+s-1] ]           (完全释放，对推箱扰动零迟滞响应)
                        │                                         │
                        ▼ (在每一步 DDIM 去噪内部执行软掩码前缀引导)
新 Chunk x_t ──► Transformer Diffusion 去噪 k=K..1:
                 1) 预测干净动作块 x̂_0(x_t, t, cond_depth)
                 2) 构造 RTC 软掩码 W_i (Black et al. 2025 Eq. 5):
                    - i < d:          W_i = 1.0
                    - d ≤ i < d+s:    W_i = c_i * (exp(c_i)-1)/(e-1),  c_i = (d+s-i)/s
                    - i ≥ d+s:        W_i = 0.0
                    - contact[35]:    仅 i < d 锁定为 1.0，i ≥ d 恒为 0.0（保持抓放开关干脆利落）
                 3) 支持双模式引导:
                    - rtc_mode="inpaint": 零反传流形软投影 x̂_0 ← x̂_0 + γ·W⊙(A_prev - x̂_0) (<0.2 ms, Orin 10 Hz 实时就绪)
                    - rtc_mode="vjp"    : 完整 RTC PiGDM 雅可比梯度引导 g = VJP(x̂_0, x_t, W⊙(A_prev - x̂_0))
```

- **训练期块内 C1/C2 平滑损失**（`policy.vel_loss_weight = 0.15`, `policy.acc_loss_weight = 0.05`）：按 SNR 权重 $\bar{\alpha}_t$ 约束预测 $\hat{x}_0$ 在前 35 维连续通道上的一阶速度与二阶加速度与真值一致（不动 `contact[35]`）。

---

## 三、已验收实测结果（Phase 1 & Phase 2）

### 1. Phase 1：V2.0 数据集 500 Hz MuJoCo 全帧自动化质检（70 条 / 84,240 帧）

| 质检指标 | V1.0 / v4 修改前 | V2.0 测试集（30/30 全检） | V2.0 训练集（40 条含全 16 边界锚点） |
| :--- | :---: | :---: | :---: |
| **镜像平衡（Orig / Mirror / 未配对）** | 160 / 150 / 10 未配对 | **15 / 15 / 0 未配对** | **160 / 160 / 0 未配对** |
| **全集左右关节均值不对称度** | 显著偏移 | **0.00129°** | **0.00128°** |
| **非手掌穿模帧数（腕/肘/肩/膝/髋）** | 腕 `-17.3 mm` / 肘 `-16.0 mm` | **0 帧（30/30 全通过）** | **0 帧（40/40 全通过）** |
| **左右橡胶掌接触深度（中位数）** | `-36 ~ -42.3 mm` | **L `-3.84 mm` / R `-3.85 mm`** | **L `-3.71 mm` / R `-3.69 mm`** |
| **双掌同步触箱比例** | — | **100.0%** | **100.0%** |
| **接近 / 搬运抬脚净空（中位数）** | `5.0 cm` / `4.2 cm` | **`6.82 cm` / `6.51 cm`** | **`6.80 cm` / `6.50 cm`** |
| **搬运段箱体 Z 轴最大峰峰值抖动** | 随骨盆起伏 | **`0.56 mm`** | **`0.56 mm`** |
| **接触段 `\|wrist_pitch\|` 最大角度** | `48°`（饱和 4010） | **`9.06°`**（完全线性区） | **`9.18°`**（完全线性区） |

### 2. Phase 2：单元测试与梯度核验（`tests/test_v2_stabilization_and_rtc.py`，4/4 PASS）

- **Test 1（M2/M3 奖励等价性与梯度流）**：Stage-0 奖励差 `< 1e-7`；`17-DoF` 上肢掩码与 `4-DoF` 4010 掩码精确匹配；晃动箱体/腕部饱和/手掌不对称惩罚方向正确、梯度全部有限非零。
- **Test 2（M3 真实 V2.0 镜像配对与等变收敛）**：真实 `CarryBoxUnified_V2_HumanSmooth_test` 原轨/镜像轨误差 `q = 0.00030 rad`、`cmd_36 = 0.00030`；`MultiEncoderDepthPolicy` 在线等变损失 15 步由 `0.3475 → 0.00700`。
- **Test 3（M4 RTC 引导去噪与 C1/C2 损失）**：同噪声种子下 Chunk 边界跳变由 `off = 3.097` 骤降至 **`inpaint = 0.000 / vjp = 0.000`**；`GeneratorWrapper.predict_rtc` 输出 `(1, 36, 36)` 无 NaN。
- **Test 4（PolicyRuntime RTC 钩子 & TrainCfg）**：初始启动不误触发 RTC，第 20 步周期重规划精确注入上一 chunk 尾部（`[(False, 0), (True, 20)]`）。

---

## 四、V2.0 实测复盘与 V2.1-rev3 贴腹低肘微后仰修正（`feat/svm-e2e-depth-v2` 最新）

### 1. V2.0 第 2000 轮 500 Hz MuJoCo 实测复盘
- **物理稳态实现质变**：测试集 **`6/6` 全通关**（零摔倒、零掉箱、全部稳定贴地 `0.140 m`）；搬运期左右手接触力收敛至 **`17.5–18.7 N ± 1.8 N`**，左右力不对称度压到 **`1.2%–1.4%`**（彻底消除 V1.0 的剧烈振荡）；搬运期躯干角速度 RMS 仅 `0.39–0.45 rad/s`。
- **新暴露的姿态与工程待改点**：
  1. 搬运姿态肘部偏外翻（`sh_r ≈ ±25°`）且箱体偏高偏远（`carry_h ∈ [0.83, 0.90] m`, `carry_standoff_x = 0.330 m`），同时躯干前倾 `+3.0°` 增大负载前倾力矩；
  2. `train_svm_e2e_depth_v2.sh` / `train_svm_e2e_depth.sh` Step C 启动命令误写 `source/sugar_il/train.py`（正确路径为 `scripts/sugar_il/train.py`），导致 V2.0 跑完 Step A (`model_3000.pt`) 与 Step B 后在 Step C 前退出；
  3. 日志显示 `t0_succ ≈ 0.98` vs `depth_succ ≈ 0.63` 存在感知鸿沟，且初碰箱存在左手早 `140–240 ms` 偏置（这两项与宽负载自适应、18 球 `195-D` 骨盆/大腿防碰链一并纳入 **`feat/svm-e2e-195D` V2.2 架构升级**）。

### 2. V2.1-rev3 生物力学贴腹抱箱修正与 86,980 帧 MuJoCo 质检
- **核心改动文件**：`third_party/sugar_g1_carrybox_v2/{whole_body.py, retarget.py, build_unified_carrybox.py}`、`scripts/sugar_rl/import_carrybox_unified.py`、`scripts/server/train_svm_e2e_depth{,_v2}.sh`。
- **关键参数对比**：
  - 贴腹低肘：`carry_h: [0.83, 0.90] → [0.815, 0.845] m`，`carry_standoff_x: 0.330 → 0.308 m`，`sh_r` 实解约 `±13.5°` 贴肋低肘、`palm_offset_y: -0.0445 → -0.0455 m`；
  - 躯干微后仰抵消负载力矩：`carry_pelvis_pitch = -0.025 rad` + `carry_waist_pitch = -0.055 rad`（合计 **`-4.6°`**），整机含箱质心 `comX` 由 `+5.29 cm` 回收到 **`+4.28 cm`**（精准落于足底支撑中心）；
  - 下蹲与行进协调及 `+15%` 放大箱防碰：肩宽左右分脚下蹲（`squat_half_width = 0.155 m` 即 `31 cm`，`foot_standoff_x = 0.405 m`，`squat_hip_back_x = 0.122 m`）→ 自然肩宽步行搬运（`mid_half_width = 0.130 m` 即 `26 cm`，`carry_fps = 34` 约 `1.47 Hz`、`u**2.8` 延迟内收）；
  - 修复 Step C 启动路径为 `scripts/sugar_il/train.py`。
- **70 条 / 86,980 帧 MuJoCo 全周期 QA（`CarryBoxUnified_V21_AbdomenCarry` 320 训 + 30 测）**：
  - **0 未配对镜像**（全局左右均值不对称 `0.0027°`）；
  - **下肢碰箱 `0 / 86,980` 帧**、**胸腹碰箱 `0 / 86,980` 帧**；标准 `1.00×` 下肢净空 `+16.5 ~ +49.8 mm`，**`1.15×`（`+15%`）放大箱搬运期零碰腿（`+1.8 ~ +17.2 mm`）**；
  - **双掌同步实贴 `100.0%`**（`L -2.64 / R -2.65 mm`）、4010 手腕最大 `|wrist_pitch| = 1.65°`（较 V2.0 再降 `5.5×`）、抬脚 `6.80 / 6.51 cm`、搬运箱体 Z 起伏 `≤ 0.52 mm`。
- **GPU 4 V2.1 (`183-D`) 实时训练验证（`iter 1630 / 3001`）**：`wm_pos=1.4 mm`, `wm_obj=1.4 mm`, `t0_succ=0.98`, `depth_succ=0.43–0.78`。
