# `fusion` 项目真机就绪度审计与上机前收口实施方案

> **审计日期**：2026-12-13  
> **适用策略基线**：已冻结的 `v6.0-carrybox-sim2real`（[RELEASE_v6.0_carrybox_sim2real.md](./RELEASE_v6.0_carrybox_sim2real.md)）  
> **目标硬件平台**：Unitree G1 Edu 进阶版（`G1_edu_u2`，29-DoF + 宇树官方被动橡胶假手 `170 g/只`）+ 机载 PC2（NVIDIA Jetson Orin NX 16 GB：`Ubuntu 20.04.6` · `JetPack 5.1.1` · `Python 3.8.10` · `CUDA 11.4` · `TensorRT 8.5.2`）  
> **关联前置文档**：[G1_ONBOARD_VISION_LIDAR_PLAN.md](./G1_ONBOARD_VISION_LIDAR_PLAN.md) · [SIM2REAL_HARDWARE_GUIDE.md](./SIM2REAL_HARDWARE_GUIDE.md)  
> **2026-12-14 更新**　下文 12 月 13 日的验收记录对应旧版控制代码。当前版本只做了离线验证，尚未验证真机接管、执行器响应和板端实时性。下述接管流程暂缓执行。

## 本轮修改后的复测要求

- 在仓库根目录运行 `python tests/test_onboard_faults.py` 检查故障处理，再运行 `python tests/test_sim2real_onboard.py` 检查模型导出及运行时集成。后者的 CPU 功能测试临时允许 15 步规划延迟，不能作为板端实时性验收依据。
- 运行 `python scripts/sim2real/eval_stage0_onboard_mujoco.py`。默认增加 0.40 kg 首测场景，正常搬运场景须跑完 125 步软启动和 1,875 步自主控制，实际搬起纸箱并确认放置后再观察至少 250 步。任何一项失败均返回非零退出码。中止恢复单独计分。此仿真使用模拟的规划延迟，不能代替部署主循环的实时测试。
- 纸箱侧放时，只有松手后观测的顶面长宽和离地高度均匹配，才修正放箱判据使用的中心高度。计分检查落点、高度及站立稳定性，未验收箱体保持正立。若任务要求箱体正立，需另做姿态验收。
- 先在 Orin 上断开执行器通路完成下文 200 步 `--dry_run`。检查日志 `fault_reason` 为空且实际执行了规划，`planner_worker_ms` 记录提交至推理完成用时，`planner_delivery_ms` 包含主循环取回结果的等待时间。硬件规划上限保持 4 步（80 ms）。`damping_writes` 只记录本地写入成功次数，不能证明电机已收到命令。
- 确认实际 FAST-LIO 输出原点和外参。下文 ROS 2 示例假设里程计给出 IMU 位姿、URDF 使用雷达原点且两坐标轴平行。若上游已给出雷达位姿，请使用 `--odom_frame lidar`，避免重复平移。

---

## 2026-12-13 历史审计结论

从第一性原理出发，回答 **“`fusion` 项目是否已经完备、只等真机测试？”**：

1. **策略模型与仿真底座已完备（零重训）**：针对 **`CarryBox`（搬运 `0.34 × 0.30 × 0.28 m`、`0.40 ~ 0.75 kg` 自然纸箱）** 任务，全五阶段训练权重三件套已固化归档并通过本地 500 Hz MuJoCo 闭环验证，训练期已内建动作延迟、相机延迟/ZOH、近胸盲区双掌 FK、减速器摩擦随机化及手腕/脚踝力矩保护，**无需重新训练神经网络**。
2. **机载部署软件栈尚未完备（存在 6 项阻断缺陷）**：`scripts/sim2real/` 目前仍处于“刚完成原型编写、仅通过局部仿真与离线 `--dry_run`”的状态，尚未在 Jetson Orin NX 板端环境及 `unitree_sdk2py` 实机链路运行过。源码审计发现 **6 个阻断级缺陷/链路断层**（含板端 Python 3.8 启动即崩、`.onnx` 实际未导出、`LowCmd.mode_machine` 漏填、`Ctrl+C` 退出不发阻尼包、`2.5 s` 软启动期间策略后台跑飞、`FAST-LIO2` 标定写死与裁剪话题缺失、50 Hz 主环同步串行跑点云聚类）。
3. **多任务覆盖边界**：广义 `fusion`（SuperMimic × SUGAR）包含 6 个人-物交互任务；当前达到冻结水准的仅为 **`CarryBox`**，其余 5 个任务（`PushBox`、`KickBox`、`PickBottle`、`StandBottle`、`SitChair`）仅有环境定义与场景文件，尚未训练与冻结权重。

### 各子系统当前就绪度总览

| 评估维度 | 当前状态 | 事实依据 | 是否阻断上机 |
| :--- | :---: | :--- | :---: |
| **1. `CarryBox` 五阶段策略权重** | ✅ **已完备** | `v6.0` 三件套本地完整就位，SHA256 指纹 100% 校验通过 | 否 |
| **2. 500 Hz MuJoCo 物理与感知原型** | ✅ **已验证** | 真同源 `PolicyRuntime + SafetyGuard` `7/7` 场景全通过（含 `S4` 锁存 `8.8 cm`、`S5` 盲区 `2.8 cm`、`S6` `3.5 cm`） | 否 |
| **3. 板端 Python 3.8 兼容性** | ✅ **已修复（B1）** | AST 扫描 `11/11` 文件零违规，本地 `Python 3.8.20` 实测 `9/9` 机载模块 `import` 与运行通过 | 否 |
| **4. ONNX / TensorRT 8.5 模型导出** | 🟡 **ONNX 已就位（待上板 TRT）** | 3 个 `opset=17` `.onnx` 已导出通过 `onnx.checker`（`RmsNorm` 已分解）并拉回本地 `sim2real/exports/v6.0_onboard/`，待上 Orin NX 编译 `.engine` | **待板端编译（B2）** |
| **5. `unitree_sdk2` 报文与急停阻尼** | ✅ **已修复（B3）** | 已回填 `LowState.mode_machine`、增设 `250 Hz` 发送线程（`50 ms` 断流看门狗）及 `0.5 s`（125 帧）`kp=0` 退出阻尼保持 | 否 |
| **6. 软启动与 `PolicyRuntime` 时序** | ✅ **已修复（B4）** | 落地模式 `2.5 s` `STARTUP_RAMP` 保持 `50 Hz Tracker` 站立动平衡且 `Generator` 严格冻结；YAML 单一真源 + C4 同步就位 | 否 |
| **7. Mid-360 / `FAST-LIO2` 坐标链** | ✅ **已修复（B5）** | `PREFLIGHT_WAIT` 等待首包 UDP + 实测 IMU 重力标定；`0.5 s` LIO 掉线看门狗；YAML 直连 `/livox/lidar`（`blind: 0.65`） | 否 |
| **8. 50 Hz 控制环硬实时隔离** | ✅ **已修复（B6）** | `DepthBoxEstimator.detect()` 移入后台相机线程 + SciPy `connected_components` C 级聚类，主环读取仅 `0.003 ms` | 否 |

---

## 一、 已完备资产盘点（无需重训的坚实底座）

### 1.1 已冻结权重校验基线（`outputs/releases/v6.0-carrybox-sim2real/ckpts/`）

以下三个模型文件已在本地核验字节大小与 SHA256 完全一致（详见 [RELEASE_MANIFEST.json](../outputs/releases/v6.0-carrybox-sim2real/RELEASE_MANIFEST.json)）：

| 组件 | 权重文件 | 维度 / 轮次 | 字节大小 | SHA256 指纹（前 16 位） | 核心验证指标 |
| :--- | :--- | :---: | :---: | :--- | :--- |
| **Stage 1 Refiner** | `refiner.pt` | 890-D / 800 轮 | `168,977,627` | `e9ebc6d2b2cdfd08...` | MuJoCo `3/3` 通过，中位误差 `7.8 mm` |
| **Stage 3 Tracker** | `tracker.pt` | 510-D / 1500 轮 | `162,543,819` | `f0c09dd7eb7dc8d6...` | MuJoCo `7/7` 通过，平均误差 `3.57 cm` |
| **Stage 5 Generator** | `generator_54d_v4.ckpt` | 54-D / 81 轮 | `66,455,319` | `8eca8f1f08147ac9...` | `val_loss=0.0021`，零参考轨迹闭环通过 |

### 1.2 现有 Stage 0 虚拟深度闭环边界记录

在 [stage0_v6_onboard_depth_gate.json](../sim2real/logs/stage0_v6_onboard_depth_gate.json) 中，虚拟 D435i 纯深度几何检测 + 盲区 FK 状态机嵌入 `MuJoCoSim2SimRunner` 完成了 `S1~S4`、`S6 (1.0 kg)` 及弯腰中止恢复 `S_abort` 共 6 项测试，但有两个定量细节需在后续收口与实机测试中重点关注：
- **`BLIND_FK_LOCK` 期间位置偏差较大**：各场景 `median_blind_fk_err_cm` 均在 **`10.0 ~ 11.17 cm`**（对比 `VISION_TRACK` 期间为 `3.7 ~ 5.9 cm`），与下述 **缺陷 B4-5** 中的掌心到箱心默认偏置不一致直接相关；
- **大横移场景未进稳态锁存**：`S4_onboard_offset_cross_1.2m` 最终落点误差 `20.3 cm`，虽未摔倒（`end_pelvis_z = 0.750 m`），但 `latched: false`（750 步内未触发稳态放箱锁存）。

---

## 二、 源码审计发现的 6 大阻断缺陷与第一性原理分析

### B1. 板端 Python 3.8 启动即崩溃（语法级阻断）
- **源码位置**：[scripts/sim2real/policy_runtime.py](../scripts/sim2real/policy_runtime.py) 第 `106-108` 行：
  ```python
  TrackerInferFn = Callable[[np.ndarray], np.ndarray]
  GeneratorInferFn = Callable[[dict[str, np.ndarray], int | None], np.ndarray]
  ```
- **第一性原理根因**：`from __future__ import annotations` 仅将**函数签名与变量类型注解**转为延迟字符串，**绝不延迟普通赋值语句右侧的表达式求值**。在 G1 PC2 的 `Python 3.8.10` 中，内置类型下标 `dict[str, np.ndarray]`（PEP 585，Python 3.9+）与联合类型运算符 `int | None`（PEP 604，Python 3.10+）在模块导入时立即求值，100% 抛出 `TypeError: 'type' object is not subscriptable`，导致主控程序无法启动。

### B2. `.onnx` 模型从未实际导出，TensorRT 8.5 链路未闭环
- **源码位置**：[scripts/sim2real/export_onboard_models.py](../scripts/sim2real/export_onboard_models.py) 第 `95-100`、`200-225` 行；[scripts/sim2sim/export_policy_onnx.py](../scripts/sim2sim/export_policy_onnx.py) 第 `141-156`、`198` 行。
- **第一性原理根因**：
  1. 本地 `DRL_env` 环境未安装 `onnx` 与 `onnxruntime` 包；导出脚本检测到 `_has_onnx() == False` 时静默降级为仅保存 TorchScript `.jit.pt`，不生成 `.onnx` 文件，且当前 [sim2real/exports/](../sim2real/exports/) 目录为空。
  2. 板端部署脚本 [deploy_g1_onboard.py](../scripts/sim2real/deploy_g1_onboard.py) 第 `271-303` 行与 `build_trt85_engines.sh` 硬依赖 `tracker_510d.onnx`、`generator_obs_encoder.onnx` 和 `generator_denoiser_step.onnx`（不加载 `.jit.pt`）。
  3. 扩散模型 `TransformerForActionDiffusion` 的 ONNX `opset=17` 图导出及 Orin NX `trtexec --fp16` 编译迄今为 **0 次实测验证**。

### B3. 宇树 G1 `rt/lowcmd` 漏填 `mode_machine` 且 `Ctrl+C` 退出无阻尼保护（硬件安全级阻断）
- **源码位置**：[scripts/sim2real/deploy_g1_onboard.py](../scripts/sim2real/deploy_g1_onboard.py) 第 `184-206`、`224-242`、`589-605` 行。
- **第一性原理根因**：
  1. **电机拒收指令**：`unitree_hg_msg_dds__LowCmd_()` 默认初始化 `mode_machine = 0`，代码中仅设置了 `mode_pr = 0`（PR 串联控制模式），从未在 `_on_state` 中读取 `msg.mode_machine`（29-DoF G1 实机通常为 `5`）并写入 `cmd.mode_machine`。宇树底层主控校验 `mode_machine` 不一致时会静默丢弃整包 `LowCmd`。
  2. **`Ctrl+C` 假阻尼急停**：第 `597-598` 行捕获 `KeyboardInterrupt` 后仅打印 `"Operator Ctrl+C -> triggering safe damping exit."`，随即进入 `finally` 关闭套接字并写盘退出——**全程未下发哪怕一帧 `kp = 0` 的纯阻尼 `LowCmd`**！电机将维持最后一帧满刚度位置目标或等待底层通信超时自由掉电。同理，第 `589-591` 行触发 `DAMPING_FAULT` 时也只发了单帧阻尼便立刻 `break` 退出进程，无法保证丢包情形下底层可靠切入阻尼态。

### B4. 机载 `PolicyRuntime` 未经物理验证，且与 `2.5 s` 软启动存在严重时序跑飞 Bug
- **源码位置**：
  - [scripts/sim2sim/policy_runner.py](../scripts/sim2sim/policy_runner.py) 第 `55-68` 行；
  - [scripts/sim2real/deploy_g1_onboard.py](../scripts/sim2real/deploy_g1_onboard.py) 第 `368`、`438-457`、`538-581` 行；
  - [scripts/sim2real/policy_runtime.py](../scripts/sim2real/policy_runtime.py) 第 `12`、`251-356`、`539-599` 行；
  - [scripts/sim2real/kinematics_np.py](../scripts/sim2real/kinematics_np.py) 第 `390` 行 vs [source/sugar_rl/sugar_rl/supermimic/hoi_task.py](../source/sugar_rl/sugar_rl/supermimic/hoi_task.py) 第 `297` 行。
- **第一性原理根因**：
  1. **仿真与真机双轨分叉**：`MuJoCoSim2SimRunner` 并未复用 `PolicyRuntime`，导致机载状态机从未在真实多体接触物理下做过闭环检验。
  2. **`STARTUP_RAMP` 期间策略空转跑飞**：`deploy_g1_onboard.py` 在循环启动前未读取真实相机，便用硬编码假箱位 `[0.60, 0.0, -0.65]` 调用 `runtime.reset()` 生成第 0 块 36 帧轨迹；随后在 `SafetyGuard` 前 `2.5 s`（`125` 个控制步，`STARTUP_RAMP` 余弦插值拉回默认站姿）期间，底层实际下发的是软启动插值角，但 `runtime.step()` 与 `advance_after_step()` 却已在后台推进了 125 步（且因 `safe_cmd.mode != "ACTIVE"` 屏蔽了 `gen_pool` 新规划）。当 `2.5 s` 结束切入 `ACTIVE` 的瞬间：
     - `cmd_idx` 已饱和停留在假箱位规划块的**第 `35` 帧末端动作**，彻底跳过了 `start_blend_steps=10` 起步缓冲，造成切入瞬间关节目标阶跃跳变；
     - 5 帧历史动作缓冲 `hist_actions` 中全是软启动期间未被电机执行过的无效网络输出。
  3. **C4 目标四元数同步缺失**：`pose_fusion_fsm.py` 对箱体四元数执行了 C4 连续化旋转，但 `deploy_g1_onboard.py` 与 `policy_runtime.py` 均未对 `target_quat_w` 同步施加相同的初始 C4 偏置（违背方案文档第 2.2 节铁律）。
  4. **配置文件悬空**：`deploy_g1_onboard.py` 完全未读取 [sim2real/configs/g1edu_u2_v6_onboard.yaml](../sim2real/configs/g1edu_u2_v6_onboard.yaml)，所有参数硬编码在脚本内，易产生配置漂移。
  5. **盲区掌心 FK 箱心偏置不一致**：`hoi_task.py` L297 训练 `Tracker` 时 `_box_center_from_palm_mid = [0.112, 0.0, 0.020]`，而 `kinematics_np.py` L390 默认值改成了 `[0.1054, 0.0, 0.0962]`（Z 向相差 `7.62 cm`，单元测试 `test_1` 靠手动传参覆盖才通过），必须与训练分布及实机卷尺标定统一核实。

### B5. Mid-360 / `FAST-LIO2` 真实感知链路存在两处硬断层
- **源码位置**：[scripts/sim2real/deploy_g1_onboard.py](../scripts/sim2real/deploy_g1_onboard.py) 第 `434-436`、`470-480` 行；[scripts/sim2real/fastlio_udp_bridge.py](../scripts/sim2real/fastlio_udp_bridge.py) 第 `73-80`、`122-178` 行。
- **第一性原理根因**：
  1. **开机世界系标定写死**：`deploy_g1_onboard.py` L434 直接写死 `lio_mapper.calibrate_startup_world(np.array([0.0, 0.0, 9.81]), kin_st)` 并假设首帧雷达位姿为 `np.eye(4)`。既未用 `pelvis IMU + 腰 FK` 实测重力旋入首帧 `mid_raw` 系，也未等待首包 `FAST-LIO2` UDP 位姿对齐初始位姿原点 $T_{W_{\text{lio}} \leftarrow \text{mid\_raw}}(t_0)$。若 `FAST-LIO2` 先于控制脚本启动且非单位阵，首包到达时目标点将瞬间跳变；若 `FAST-LIO2` 崩溃或未启动，因**无任何 LIO 心跳超时看门狗**，`T_W_torso` 永久冻死在原点，机器人行走后目标相对坐标不会更新。
  2. **点云裁剪节点缺失**：`fastlio_udp_bridge.py` 生成的 `FAST-LIO2` YAML 默认配置 `lid_topic: "/livox/lidar_cropped"`，但桥接脚本只订阅转发了 `/Odometry`，并未实现订阅 `/livox/lidar` 裁剪双臂/箱体后发布 `/livox/lidar_cropped` 的逻辑，直接启动会导致 `FAST-LIO2` 无点云输入。

### B6. 50 Hz 硬实时主循环内同步串行跑 Python 3D 点云聚类
- **源码位置**：[scripts/sim2real/deploy_g1_onboard.py](../scripts/sim2real/deploy_g1_onboard.py) 第 `488-494` 行；[scripts/sim2real/depth_box_perception.py](../scripts/sim2real/depth_box_perception.py) 第 `439-466` 行。
- **第一性原理根因**：`RealSenseDepthThread` 仅读取深度帧，而最耗时的反投影、臂球包络过滤、最多 1400 点纯 Python `while` 循环版 `cKDTree.query_ball_point` 3D 聚类与 45 角度网格拟合全部在 **50 Hz（`20 ms` 周期）控制主线程内同步执行**。在 Orin NX ARM 核心与 Python GIL 争用下极易引发周期抖动超期；而前期延迟边界压测已证明端到端延迟一旦突破 `20 ~ 30 ms`，策略会出现踝/腕自激振荡。

---

## 三、 遵循 KISS 原则的工程修复方案（Step 1：本地代码收口）

本着 **“简单可维护、不搞过度设计”** 的原则，不引入复杂进程间通信框架或重型中间件，直接在现有纯 Python 模块内完成最小闭环修正。

### 3.1 修复后的机载线程职责与生命周期架构

```mermaid
flowchart TB
    subgraph PERC_ASYNC["后台非阻塞I/O与感知线程 (绝不卡50Hz主环)"]
        CAM_TH["线程 1: RealSenseBoxPerceptionThread (30Hz)<br/>采集 424x240 原生深度 + 读取最新 kin 快照<br/>后台执行 DepthBoxEstimator.detect() → 原子更新最新 BoxDetectionResult"]
        GEN_TH["线程 2: AsyncGeneratorWorker (2.5Hz / 每20步)<br/>仅在 ACTIVE 态触发: TRT 8.5 FP16 + NumPy 16步 DDIM<br/>产出 36x36 规划块 + Δk 相位对齐切入"]
        LIO_UDP["独立进程: FAST-LIO2 + fastlio_udp_bridge (10Hz)<br/>默认直连 /livox/lidar (blind=0.65m) → UDP 广播带时间戳位姿"]
    end

    subgraph CTRL_CORE["实时控制核心 (纯 unitree_sdk2py, 零 ROS)"]
        FSM_LIFE["生命周期状态机<br/>1. PREFLIGHT_WAIT (等 LowState.mode_machine + 首帧相机 + 首包 LIO 标定)<br/>2. STARTUP_RAMP (2.5s 余弦软启动至 default_q, PolicyRuntime 保持冻结)<br/>3. ACTIVE (软启动完成瞬间用真实箱位+目标 C4 调 runtime.reset(), 跑 50Hz 闭环)<br/>4. DAMPING_HOLD (故障或 Ctrl+C: 持续发送 0.5s 纯阻尼 kp=0 后安全退出)"]
        DDS_TX["线程 3: 250Hz/500Hz LowCmd 高频发送线程<br/>回填 mode_machine + CRC 校验 + 看门狗超时自动接管纯阻尼"]
    end

    CAM_TH -->|"最新检测结果 + 捕获时刻 R_g_torso"| FSM_LIFE
    LIO_UDP -->|"localhost UDP + 心跳时间戳"| FSM_LIFE
    FSM_LIFE <--> GEN_TH
    FSM_LIFE -->|"原子更新 (q_cmd, kp, kd)"| DDS_TX
```

### 3.2 六项具体代码修改规格

1. **Fix 1 — 彻底清除 Python 3.8 运行时语法不兼容（对应 B1）**
   - 修改 [scripts/sim2real/policy_runtime.py](../scripts/sim2real/policy_runtime.py) L105-L109：从 `typing` 导入 `Dict, Optional`，将运行时类型别名改为 `GeneratorInferFn = Callable[[Dict[str, np.ndarray], Optional[int]], np.ndarray]`。
   - 用 AST 扫描脚本作为自动化单元测试项加入 [tests/test_sim2real_onboard.py](../tests/test_sim2real_onboard.py)，确保 `scripts/sim2real/*.py` 零 Python 3.9+ 运行时下标或 `|` 运算符。

2. **Fix 2 — 补全 `LowCmd.mode_machine`、高频发送线程与真阻尼安全退出（对应 B3）**
   - 在 [scripts/sim2real/deploy_g1_onboard.py](../scripts/sim2real/deploy_g1_onboard.py) 的 `UnitreeG1LowLevelBridge._on_state` 中记录 `self._mode_machine = int(msg.mode_machine)`，并在 `send_command` 中显式赋值 `cmd.mode_machine = self._mode_machine`、`cmd.mode_pr = 0`。
   - 在 `UnitreeG1LowLevelBridge` 内增设一个轻量 `250 Hz`（`4 ms`）后台发送线程，持续下发最新目标 `(q_sdk, kp_sdk, kd_sdk)`；若主控线程超过 `50 ms` 未刷新指令，发送线程自动降级为纯阻尼（`q = q_measured, kp = 0, kd = 1.25 * kd_nominal`）。
   - 增设 `enter_damping_and_hold(duration_sec=0.5)` 方法：无论是 `SafetyGuard` 触发 `DAMPING_FAULT` 还是操作员按下 `Ctrl+C`（`KeyboardInterrupt`），`finally` 块**强制连续下发 `0.5 s`（125 帧）`kp = 0` 纯阻尼报文**后再关闭通道退出。

3. **Fix 3 — 修复软启动与 `PolicyRuntime` 激活时序、YAML 加载、C4 同步及掌心偏置（对应 B4）**
   - **配置单一真源**：`deploy_g1_onboard.py` 新增 `--config` 参数（默认加载 [sim2real/configs/g1edu_u2_v6_onboard.yaml](../sim2real/configs/g1edu_u2_v6_onboard.yaml)），命令行显式传参仅作覆盖。
   - **严格分阶段激活**：
     - 在 `STARTUP_RAMP`（前 `2.5 s`）期间，**不调用 `runtime.step()` 与 `runtime.advance_after_step()`**，仅运行 `SafetyGuard` 余弦软启动插值，同时让后台相机线程与 LIO 预热收敛；
     - 在 `STARTUP_RAMP` 结束、即将切入 `ACTIVE` 的那一帧，读取当时已稳定的真实关节角 `q_sdk`、真实 D435i 箱体检测结果 `last_det`（在 Level 4 自主模式下，若软启动结束时相机仍未检测到有效箱体，则拒绝切入自主行走并保持 `Tracker` 原地安全站立告警！）以及已标定的 `T_W_torso`，**在此刻正式执行 `fusion_fsm.reset(...)` 与 `runtime.reset(...)`**，保证第 0 帧从 `start_blend_steps=10` 平滑起步，且 `hist_actions` 干净清零。
   - **C4 航向偏置同步**：在 `runtime.reset()` 首帧确定箱体相对初始航向的 C4 规范化四元数乘子 `q_c4_init` 后，将世界目标四元数 `target_quat_w` 同步右乘同一 `q_c4_init`。
   - **掌心 FK 箱心偏置核对**：在 Stage 0 对比 `box_center_from_palm_mid = [0.112, 0.0, 0.020]`（与 `hoi_task.py` 训练分布严格一致）vs `[0.1054, 0.0, 0.0962]` 的闭环落点与锁存率，统一默认值并写入 YAML 可配置项，供 Phase 4 实机卷尺复核。

4. **Fix 4 — 闭合 `FAST-LIO2` 实测重力开机标定、心跳看门狗与雷达话题配置（对应 B5）**
   - **开机实测标定**：在 Level 4 启动前（`PREFLIGHT_WAIT`），等待接收首包 `lio_sock` UDP 位姿 `T_wlio_mid_init`（超时 `3.0 s` 明确报错提示先启动 `FAST-LIO2`，绝不静默假装在原点）；用当时静站的 `pelvis IMU + 腰 FK + T_torso_mid_raw` 计算真实重力在 `W_lio` 系下的向量 `g_in_wlio = T_wlio_mid_init[:3,:3] @ T_mid_raw_torso[:3,:3] @ R_p_torso.T @ (proj_grav * 9.81)`，连同 `T_wlio_mid_init` 一并传入 `lio_mapper.calibrate_startup_world(g_in_wlio, kin_st, T_wlio_mid_init)`。
   - **LIO 心跳看门狗**：在 Level 4 运行期间记录最近一次收到 LIO UDP 包的时间戳；若连续 `> 0.5 s` 未收到新里程计包，立即触发 `runtime.trigger_safe_stand()` 平稳停步站定并打印告警。
   - **雷达话题遵循 KISS 原则**：修改 [fastlio_udp_bridge.py](../scripts/sim2real/fastlio_udp_bridge.py) `emit_g1_fastlio_config_yaml`，首测默认直接使用 `lid_topic: "/livox/lidar"` 并将球形近场盲区设为 `blind: 0.65`（在不写复杂 C++ `CustomMsg` 点云重打包节点的前提下，直接过滤掉距头顶雷达 `< 0.65 m` 的躯干、双肩与近胸怀抱箱体点云；在 Phase 4 实机手持箱行走测试中直接验收里程计是否受影响，仅在实测确有漂移时再加 C++ 裁剪滤波）。

5. **Fix 5 — 将纯深度几何检测移入相机后台线程 + 向量化加速（对应 B6）**
   - 将 `DepthBoxEstimator.detect(...)` 从 50 Hz 主循环移入 `RealSenseDepthThread` 内部：主线程每帧仅向共享变量原子写入最新 `OnboardKinematicsState` 快照（`< 0.01 ms`），相机线程每拿到一帧 30 Hz 深度图即在后台计算 `BoxDetectionResult` 并更新带序号的结果缓存；50 Hz 主线程只做无阻塞读取（`< 0.02 ms`）。
   - 同时将 [depth_box_perception.py](../scripts/sim2real/depth_box_perception.py) `_pick_best_cluster_3d` 中的 Python 逐点 `query_ball_point` 循环替换为 `scipy.sparse.csgraph.connected_components(tree.sparse_distance_matrix(tree, max_distance=0.055))` C 级连通域求解，将 Orin NX 单帧聚类耗时压至 `< 3 ms`。

6. **Fix 6 — 真同源 Stage 0 MuJoCo 闭环回归门禁（已跑通 `7/7`，并额外揪出 3 项物理闭环真相）**
   - 在 [scripts/sim2real/eval_stage0_onboard_mujoco.py](../scripts/sim2real/eval_stage0_onboard_mujoco.py) 中新增真同源评测器 `OnboardHomologousMuJoCoHarness`：直接实例化机载 `PolicyRuntime` + `SafetyGuard`（开启完整 `2.5 s` `STARTUP_RAMP`）+ `BoxPoseFusionFSM` + `Mid360WorldMapper`（模拟平移/倾斜/旋转非零初始 `W_lio` 与 10 Hz 二进制 UDP 打包解包），在 500 Hz MuJoCo 中 `7/7` 全场景 100% 通过（`S1~S4`、`S5` 近胸遮挡盲区、`S6 1.0kg` 与 `S_abort`）。
   - **真同源物理闭环额外发现并根治的 3 项关键定标结论**：
     1. **落地软启动倒立摆失稳纠偏**：G1 双踝被动刚度 $2 \times 28.5 = 57\text{ N}\cdot\text{m/rad}$ 仅为整机倒立摆重力倾覆刚度 $M g h_{\text{com}} \approx 234\text{ N}\cdot\text{m/rad}$ 的 `24.4%`；落地模式若脱离 `Tracker` 跑 `2.5 s` 纯开环插值，实测 `1.36 s` 必前扑摔倒。现已将 `STARTUP_RAMP` 升级为：**悬空模式（`1_hanging`）跑开环余弦软启动；落地模式（`2_stand ~ 4_autonomous`）经 `0.30 s` 无冲击淡入后全程保持 50 Hz `Tracker` 对称站立动平衡，同时严格冻结高层 `Generator` 至 `2.5 s` 结束瞬间经 `activate_autonomous_from_stand` 从第 0 帧平滑起步**。
     2. **`SafetyGuard.max_joint_step_rad` 抗扰恢复相位滞后纠偏**：原拍脑袋设定的 `0.22 rad/step` 在 `S_abort` 深弯腰紧急中止起身时削波了 `Tracker` 抗扰虚拟目标角（实测正常恢复峰值为 `0.782 rad/step`），引入非线性相位滞后导致摔倒；现已在 `safety_guard.py` 与 YAML 中实测标定为 **`0.95 rad/step`**，`S_abort` 起身恢复至 `0.735 m`（倾角 `6.9°`）一次通过。
     3. **双掌 FK 箱心偏置与 C4 消歧实测确认**：抱箱腾空期（282 帧）物理实测证明，`v6.0`（`0.34×0.30×0.28 m` V-cradle 托抱）下 `[0.1054, 0.0, 0.0962]` 的真实中位误差仅为 **`1.36 cm`**，显著优于旧箱参数 `[0.112, 0.0, 0.020]` 的 **`8.42 cm`**，已在 `kinematics_np.py` 与 `g1edu_u2_v6_onboard.yaml` 统一锁定；同时 `synchronize_target_quat_c4` 将目标四元数与规范化后的初始箱体世界朝向对齐至同一 C4 分支，消除了 `cv2.minAreaRect` $180^\circ$ 主轴翻转导致目标反向旋转的隐患。

---

## 四、 模型导出与 Jetson Orin NX 板端基准验证（Step 2：上板不开电机）

> **环境保护原则**：不破坏本地 Windows `DRL_env` 与服务器 `yxm_fusion` 既有核心包版本。推荐直接在组内 Linux GPU 服务器（或确认补装 `onnx` 的独立导出环境）导出 ONNX 包，再拷贝至 G1 机载 Orin NX 编译 TensorRT 引擎。

### 4.1 导出完整 ONNX 部署资产包

#### 环境 A：组内 Linux GPU 服务器 SSH 终端（Bash，纯 CPU 导出，无需占用训练 GPU，不触发 `trainreg` 训练计费）

```bash
source /home/airsea/YXM/env.sh 0
cd /home/airsea/YXM/fusion

# 先只读检查环境中是否已安装 onnx（若未安装，严格带 constraints.txt 补装 onnx，防止升级 torch/numpy/protobuf）
python -c "import onnx; print('onnx version:', onnx.__version__)" || \
  uv pip install --python "$(which python)" -c /home/airsea/YXM/constraints.txt "onnx>=1.14,<1.17"

# 导出 v6.0 冻结权重三件套对应的机载推理包并执行 NumPy DDIM 逐段数值对齐校验
CUDA_VISIBLE_DEVICES="" python scripts/sim2real/export_onboard_models.py \
  --tracker_ckpt outputs/releases/v6.0-carrybox-sim2real/ckpts/tracker.pt \
  --generator_ckpt outputs/releases/v6.0-carrybox-sim2real/ckpts/generator_54d_v4.ckpt \
  --out_dir sim2real/exports/v6.0_onboard \
  --opset 17
```
- **作用**：将 `tracker.pt` 导出为 `tracker_510d.onnx` + `tracker_meta.json`（绑定唯一 `kp/kd/default_joint_pos/action_scale`），将 `generator_54d_v4.ckpt`（优先提取 EMA 权重）导出为 `generator_obs_encoder.onnx` + `generator_denoiser_step.onnx` + `generator_norm_cfg.npz` + `build_trt85_engines.sh`，并在同噪声下校验纯 NumPy DDIM 与原 PyTorch 输出误差。
- **关键参数含义**：
  - `CUDA_VISIBLE_DEVICES=""`：强制使用 CPU 完成图追踪导出，不抢占服务器 GPU 显存；
  - `--opset 17`：适配板端 JetPack 5.1.1 自带的 TensorRT 8.5.2 与 ONNXRuntime。
- **预期结果**：打印 JSON 报告且 `"generator_onnx_exported": true`、`"generator_numpy_parity_max_err" < 2e-5`；`sim2real/exports/v6.0_onboard/` 下生成上述全部 `.onnx`、`.json`、`.npz` 与 `.sh` 文件（**必须确认 3 个 `.onnx` 文件真实存在**）。

#### 环境 B：Windows 本地 PowerShell（将导出的 `v6.0_onboard` 同步回本地并传至 G1 机载 PC2）

```powershell
# 1. 从组内服务器拉回导出的机载包至本地归档（替换 <SERVER_USER>@<SERVER_HOST>）
New-Item -ItemType Directory -Force -Path "D:\robot\rework\fusion\sim2real\exports\v6.0_onboard" | Out-Null
scp -r <SERVER_USER>@<SERVER_HOST>:/home/airsea/YXM/fusion/sim2real/exports/v6.0_onboard/* `
  "D:\robot\rework\fusion\sim2real\exports\v6.0_onboard\"

# 2. 通过网线/局域网将最新代码（不含大体积 outputs/data）与 v6.0_onboard 导出包上传至 G1 PC2 (Orin NX, 默认 192.168.123.164)
scp -r "D:\robot\rework\fusion\sim2real\exports\v6.0_onboard" unitree@192.168.123.164:~/fusion/sim2real/exports/
```
- **作用**：完成导出产物本地备份并部署到 G1 机载算力板 PC2。
- **预期结果**：G1 Orin NX 的 `~/fusion/sim2real/exports/v6.0_onboard/` 目录中包含完整的 3 个 `.onnx` 文件、`tracker_meta.json`、`generator_norm_cfg.npz` 和 `build_trt85_engines.sh`。

---

### 4.2 G1 机载 Orin NX 编译 TensorRT 8.5 引擎与板端实测门禁

#### 环境 C：G1 机载 Jetson Orin NX SSH 终端（Bash，此时机器人保持宇树原厂状态或断电机，不下发 `LowCmd`）

```bash
# 1. 开启 Orin NX MAXN 满功耗模式与风扇策略（首次测试必做，防止动态降频导致推理延迟抖动）
sudo nvpmodel -m 0
sudo jetson_clocks

# 2. 编译 Generator 的两个 FP16 TensorRT 8.5.2 引擎
cd ~/fusion
bash sim2real/exports/v6.0_onboard/build_trt85_engines.sh

# 3. 运行纯板端 --dry_run 冒烟与耗时基准（不触碰 unitree_sdk2 硬件通道，验证 Python 3.8 + ONNXRuntime + TRT 8.5 全链路）
python3 scripts/sim2real/deploy_g1_onboard.py \
  --level 4_autonomous \
  --export_dir sim2real/exports/v6.0_onboard \
  --max_steps 200 \
  --log_out sim2real/logs/orin_dry_run_bench.npz \
  --dry_run
```
- **作用**：锁定 Orin NX 最高时钟频率，调用板端原生 `/usr/src/tensorrt/bin/trtexec` 编译 FP16 `.engine`，并在板端 `Python 3.8.10` 下跑通无 PyTorch 依赖的 `ONNXRuntime (CPU Tracker)` + `TensorRT 8.5 (GPU Generator)` + `NumpyDDIMGeneratorRuntime` 200 步闭环。
- **板端硬性性能门禁（必须实测达标才允许进入 Step 3）**：
  - `Tracker (510-D, CPU ONNXRuntime FP32, 2 线程)`：单步推理 P99 **`< 3.5 ms`**（均值目标 `< 2.0 ms`）；
  - `Generator (54-D, GPU TRT 8.5 FP16, 16 步 DDIM)`：单次异步规划 **`< 80 ms`**（对应 `Δk <= 4` 步，远小于 16 帧缓冲余量），且与 FP32 参考输出对比轨迹最大偏差 `< 5e-3`；
  - `DepthBoxEstimator.detect (424×240, 后台线程)`：单帧耗时 **`< 12 ms`**（稳定跑满 30 Hz）；
  - 50 Hz 主循环单步总耗时 P99 **`< 5.0 ms`**（留足 `> 15 ms` 周期裕度）。

---

## 五、 实物硬件复核与分阶段上机测试规程（Step 3：严禁跳级）

### 5.1 硬件物理状态前置红线检查
1. **末端假手核对（一票否决项）**：
   - 首测必须安装 **宇树官方被动橡胶手（`rubber_hand`，单手标称 `170 g`，实称应在 `145 ~ 195 g` 内）**；双掌心内侧建议加贴 `1 ~ 2 mm` 薄硅胶/EVA 防滑垫。
   - ⚠️ **严禁**在未重新增重微调 `Tracker` 的情况下直接挂着 **BrainCo Revo 2 灵巧手（裸手 `383 g/只`，为仿真质量的 `2.25×`）** 运行当前 `v6.0` 权重！
2. **标准测试箱体**：制作尺寸严格为 **`0.34 × 0.30 × 0.28 m`**（误差 `≤ 1 cm`）的封口纸箱，准备两档固定在箱底中心的配重：**`0.40 kg`（空箱首测）** 与 **`0.75 kg`（标称质量）**。
3. **保护设施**：全程挂载龙门吊架（Gantry，吊绳调至双膝微屈可兜底、正常弯腰不拉扯的长度），专人手持宇树物理急停遥控器随时准备切阻尼/断电。

---

### 5.2 Phase 4 — 零 RL 风险：宇树原厂运控下验收全机载感知与标定

保持宇树原厂运控激活（**不加 `--release_motion_switcher`，完全不下发底层电机指令**），由操作员用宇树遥控器控制机器人静站与慢走，彻底解耦感知与控制风险：

#### 环境 C：G1 机载 Jetson Orin NX SSH 终端（Bash）

```bash
cd ~/fusion

# Step 4.1：采集 1 帧原始 Mid-360 点云保存为 raw_mid360.npy 后，核验雷达是否物理倒装（Roll = 180°）
python3 scripts/sim2real/fastlio_udp_bridge.py --check_inversion_npy sim2real/logs/raw_mid360.npy

# Step 4.2：生成 FAST-LIO2 配置文件（核实倒装标志后），在独立终端以隔离 DDS 域启动 FAST-LIO2 与 UDP 桥
python3 scripts/sim2real/fastlio_udp_bridge.py --ros_version ros2 --emit_fastlio_yaml sim2real/configs/mid360_g1_onboard.yaml
export ROS_DOMAIN_ID=42
export ROS_LOCALHOST_ONLY=1
# （在另一独立 tmux 窗口启动 livox_ros_driver2 与 fast_lio mapping，读取上述 mid360_g1_onboard.yaml）
python3 scripts/sim2real/fastlio_udp_bridge.py --ros_version ros2 --odom_frame imu --odom_topic /Odometry --udp_port 28510

# Step 4.3：机器人前方 2m 清空地面，执行 D435i 零工具地面 RANSAC vs 腿/腰 FK 外参自检
python3 scripts/sim2real/deploy_g1_onboard.py --check_ground_calib
```
- **作用与通过判据**：
  - **Step 4.1**：若输出 `"is_inverted": true` 且 `"dominant_ground_z_m"` 在 `+1.15 ~ +1.30 m`，实证物理倒装 `Roll = 180°`（若为 `false`，立即将 `g1edu_u2_v6_onboard.yaml` 中 `physical_upside_down_roll_pi` 改为 `false`）；
  - **Step 4.2**：**若使用 ROS 2 Foxy，必须确保 `ROS_DOMAIN_ID=42`**（严禁使用默认的 Domain 0 干扰宇树内部 `rt/lowstate` DDS）；遥控机器人走一圈回到原点，核验 `FAST-LIO2` 水平闭环漂移 `< 3 cm`，且双手抱箱走动时里程计无跳变；
  - **Step 4.3**：检查输出 JSON 中 `tilt_error_deg < 1.0°` 且 `|height_error_m| < 0.015 m`；若超出，直接把输出的 `suggested_delta_roll_rad / suggested_delta_pitch_rad` 换算为角度填入 `g1edu_u2_v6_onboard.yaml` 的 `calib_delta_rpy_deg` 后复测归零；
  - **箱体静态与近胸盲区卷尺核验**：将 `0.34×0.30×0.28 m` 纸箱置于躯干正前方 `0.55 m`、`0.85 m`、`1.15 m` 处，核对纯深度检测 `obj_pos_b` 与卷尺真值偏差 **`< 2.0 cm`**、偏航角偏差 **`< 3.0°`**；人工将箱子贴于双掌抱箱位，核对 `palm_box_pos_b` 与卷尺真值偏差 **`< 2.5 cm`**。

---

### 5.3 Phase 5 — 吊架分级底层控制验收（Level 1 → Level 3，不开 Generator）

> **铁律**：每一级未 100% 通过前，绝不进入下一级！首次释放宇树原厂运控时必须先将机器人吊离地面！

#### 环境 C：G1 机载 Jetson Orin NX SSH 终端（Bash）

```bash
cd ~/fusion

# Level 1（双脚悬空离地！0.2x 低刚度）：核验 29 关节索引置换、默认站姿方向与 Ctrl+C 退出记录
python3 scripts/sim2real/deploy_g1_onboard.py \
  --config sim2real/configs/g1edu_u2_v6_onboard.yaml \
  --level 1_hanging \
  --release_motion_switcher \
  --max_steps 1000 \
  --log_out sim2real/logs/level1_hanging.npz

# Level 2（吊绳松弛保护落地，无箱体，纯 Tracker 对称站立 30 秒）：验收静站零抖动与脚底平贴
python3 scripts/sim2real/deploy_g1_onboard.py \
  --config sim2real/configs/g1edu_u2_v6_onboard.yaml \
  --level 2_stand \
  --release_motion_switcher \
  --max_steps 1500 \
  --log_out sim2real/logs/level2_stand.npz

# Level 3（落地纯 Tracker 站立 + 开启 D435i 实时测箱日志，仍不开 Generator）：验收站立态下真实视觉读数稳定性
python3 scripts/sim2real/deploy_g1_onboard.py \
  --config sim2real/configs/g1edu_u2_v6_onboard.yaml \
  --level 3_stand_vision \
  --release_motion_switcher \
  --max_steps 1500 \
  --log_out sim2real/logs/level3_stand_vision.npz
```
- **各级通过判据**：
  - **Level 1（悬空）**　先在离线测试中注入倾角越界、异常 IMU 和发包失败。禁止用人工倾倒机器人或手推关节的方式验证保护。检查软启动、关节方向及退出记录，实际阻尼响应须由独立测量确认。
  - **Level 2（落地静站）**：落地站稳满 `30 s` 无踮脚、无脚踝或 4010 手腕高频嗡鸣自激振荡，电机无异常温升。
  - **Level 3（站立看箱）**：人工在前方 `0.5 ~ 1.2 m` 摆放并移动真实纸箱，机器人保持平稳站立，检查落盘 `.npz` 中 `obj_pos_b` 连续平滑无飞点、50 Hz 控制步周期 `dt` 稳定在 `20.0 ± 1.5 ms` 内。

---

### 5.4 Phase 6 — 吊架完整自主闭环搬箱（Level 4）

确认 `FAST-LIO2` + `fastlio_udp_bridge.py` 已在隔离域正常运行并持续发出 10 Hz UDP 位姿后，摆放纸箱于正前方 `0.55 ~ 0.80 m`（长边 `0.34 m` 沿前进方向），先测 **`0.40 kg` 空箱**，连续 3 次稳定后再测 **`0.75 kg` 标称箱**：

#### 环境 C：G1 机载 Jetson Orin NX SSH 终端（Bash）

```bash
cd ~/fusion

# Level 4（完整闭环自主搬箱：先 0.40kg 直行目标 [1.25, 0.0, 0.14]，通过后再测斜向 [1.30, 0.25, 0.14] 与 0.75kg）
python3 scripts/sim2real/deploy_g1_onboard.py \
  --config sim2real/configs/g1edu_u2_v6_onboard.yaml \
  --level 4_autonomous \
  --release_motion_switcher \
  --target_pos_w 1.25 0.0 0.14 \
  --target_yaw_deg 0.0 \
  --max_steps 1500 \
  --log_out sim2real/logs/level4_carry_trial01.npz
```
- **作用**：机器人先经 `2.5 s` 软启动站稳，确认锁定前方纸箱与 `FAST-LIO2` 初始世界系后自动激活 `2.5 Hz Generator + 50 Hz Tracker`，自主走近、V-cradle 托举起箱（近胸 `< 0.36 m` 自动切入 `BLIND_FK_LOCK`）、搬运至前方 `1.25 m` 目标点弯腰平放（松手瞬间切入 `RELEASE_HOLD`）、直立起身触发稳态锁存回对称站姿。
- **事后日志拉回本地复盘（Windows 本地 PowerShell）**：
  ```powershell
  scp unitree@192.168.123.164:~/fusion/sim2real/logs/level4_carry_trial01.npz `
    "D:\robot\rework\fusion\sim2real\logs\"
  ```
  每次试验后检查 `t`（周期抖动）、`q_sdk vs q_cmd`（跟踪误差）、`obj_pos_b`、`fsm_state`（`VISION_TRACK -> BLIND_FK_LOCK -> RELEASE_HOLD` 状态跳变无毛刺）与 `safety_mode`。

---

## 六、 上真机前最终放行门禁清单（Go / No-Go Checklist）

只有在以下每一项均打钩（`[x]`）后，方可连接 G1 实机释放 `MotionSwitcher` 下发电机控制指令：

- [x] **[Step 1 - B1]** `scripts/sim2real/*.py` 已通过 AST 静态扫描（`11/11` 文件零违规）并在 `Python 3.8.20` 环境下实测 `import` 与运行零 `TypeError`；
- [x] **[Step 1 - B3]** `UnitreeG1LowLevelBridge` 已回填 `LowState.mode_machine`、具备独立 `250 Hz` 高频发送看门狗线程（`> 50 ms` 自动切阻尼），且 `Ctrl+C` 与故障触发均强制连续发送 `0.5 s`（125 帧）纯阻尼（`kp = 0`）指令（`--check_ground_calib` 只读模式零发包）；
- [x] **[Step 1 - B4]** `STARTUP_RAMP` 软启动期间高层 `Generator` 严格保持冻结（落地模式由 50 Hz `Tracker` 维持对称站立动平衡），软启动结束瞬间才基于真实相机箱位、实测 LIO 世界系与同步 C4 目标四元数激活自主规划；`deploy_g1_onboard.py` 已改为从 `g1edu_u2_v6_onboard.yaml` 读取配置；
- [x] **[Step 1 - B5]** `FAST-LIO2` 开机重力与初始位姿对齐已改为在释放 `MotionSwitcher` 前等待真实首包 UDP（`3.0 s` 超时拦截）+ 实测 IMU 重力计算，已加入 `0.5 s` LIO 掉线安全站立看门狗，且 YAML `lid_topic` 已对齐 `/livox/lidar`（`blind: 0.65`）；
- [x] **[Step 1 - B6]** `DepthBoxEstimator.detect()` 已移至相机后台线程异步执行 + SciPy `connected_components` C 级向量化加速，50 Hz 主控环读取耗时仅 `0.003 ms`；
- [x] **[Step 1 - 同源门禁]** 500 Hz MuJoCo Stage 0 已直接驱动机载 `PolicyRuntime` + `SafetyGuard`（含 `2.5 s` 软启动）100% 通过 `S1~S6` 与 `S_abort`（`7/7` 全通过）；
- [ ] **[Step 2 - B2]** *(已完成前半段：`sim2real/exports/v6.0_onboard/` 下 3 个 `opset=17` `.onnx` 文件已导出通过 `onnx.checker` 及 `1.01e-6` DDIM 对齐并拉回本地)* 待在 G1 Orin NX 上编译 TensorRT 8.5 FP16 `.engine`，且实测 50 Hz 主循环单步总耗时 P99 `< 5.0 ms`；
- [ ] **[Step 3 - 硬件与分步]** 实物确认安装宇树官方 `170 g` 橡胶假手（非 `383 g` Revo 2 灵巧手），纸箱尺寸为 `0.34×0.30×0.28 m`（`0.40 ~ 0.75 kg`），龙门吊架与专人物理急停就位，且已通过 Phase 4 原厂遥控感知标定与 Phase 5 悬空/静站验收。
