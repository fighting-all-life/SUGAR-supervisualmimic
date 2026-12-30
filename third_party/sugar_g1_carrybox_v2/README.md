# `sugar-g1-carrybox` V2.0 / V2.1 (M1) Zero-Penetration & Biomechanical Abdomen-Carry Retargeting Overlay

本目录完整保存了 V2.0 → **V2.1-rev3** **M1 模块**对 [`lhy964183-spec/sugar-g1-carrybox`](https://github.com/lhy964183-spec/sugar-g1-carrybox) 的 3 个核心改动文件，用于从零复现 **贴腹低肘微后仰、零碰腿/零碰胸腹、`+15%` 放大箱腿部全净空、1.47 Hz 搬运错峰、世界系主动稳箱隔离、100% 镜像平衡**的 V2.1 搬箱数据集 `CarryBoxUnified_V21_AbdomenCarry`（320 train+val / 30 test）。

## 包含文件（已升级至 V2.1-rev3）
- `source/sugar_rl/sugar_rl/carrybox/whole_body.py`
  - 将 `palm_offset_y` 按实测 `left_rubber_hand.STL` 几何精调至 **`-0.0455 m`**（较 V2.0 `-0.0445 m` 再退 `1 mm` 消除贴腹起落瞬间腕部轻擦）；
  - 位置残差权重 `w_pos = 3.5`，引入 V2.1 **贴腹低肘生物力学零空间先验**（`shoulder_pitch = 0.14`, `shoulder_roll = ±0.33` 实解约 `±13.5°` 贴肋低肘无鸡翅外翻、`shoulder_yaw = ∓0.18`、`elbow = 0.34` 约 `110°` 自然前下倾、`wrist_roll/pitch/yaw = 0°` 保护 5 N·m 4010 电机）。
- `source/sugar_rl/sugar_rl/carrybox/retarget.py`
  - **V2.1-rev3 全身协调与 `+15%` 放大箱安全裕度**：
    - 下蹲抓取：自然肩宽左右分脚（`squat_half_width = 0.155 m` 即 `31.0 cm`、`squat_toe_out = 0.08 rad`）、屈髋后坐（`squat_hip_back_x = 0.122 m`, `squat_pelvis_z = 0.462 m`）配合 `foot_standoff_x = half_x + 0.235 = 0.405 m`，确保标准箱及 **`+15%` 放大箱**下膝/小腿/脚尖全程零碰撞；
    - 抱起与搬运行走：回到自然近肩宽交替迈步（`mid_half_width = 0.130 m` 即 `26.0 cm`、`mid_toe_out = 0.02`、`carry_stand_z = 0.768 m`），取消宽岔步态；
    - 贴腹减力臂 + 微后仰抵消前倾力矩：`carry_standoff_x = half_x + 0.138 = 0.308 m`、`carry_pelvis_pitch = -0.025 rad`、`carry_waist_pitch = -0.055 rad`（合计 `-4.6°` 微后仰，整机含箱总质心 `comX = +4.28 cm` 精准落于足底支撑区中心）；
    - `u**2.8` 延迟内收曲线（确保先抬高越过下蹲膝盖/大腿再贴腹）；搬运步频进一步解谐至 `carry_fps = 34`（`~1.47 Hz`）、`step_len = 0.185 m`、`sway_amp = 0.013 m`、`bob_amp = 0.002 m`；接近/搬运抬脚 `0.068 / 0.065 m`；世界系稳箱 `Z` 起伏 `≤ 0.52 mm`。
- `scripts/sugar_rl/build_unified_carrybox.py`
  - 默认 `mirror_min_asym = 0.0` 并修复 `_can_mirror`，保证 **100% 严格左右镜像配对（0 未配对）**；
  - 将 `carry_h` 及全部 16 个 `_v5_boundary_anchors` 统一重映射至贴腹自然抱箱高度 **`[0.815, 0.845] m`**（兼顾贴腹低抱与 `+15%` 放大箱行进摆腿净空）。

## 一键复现 V2.1 数据集命令
```bash
# 1. 克隆原仓库并覆盖本目录中的 3 个 V2.1-rev3 文件
git clone https://github.com/lhy964183-spec/sugar-g1-carrybox.git ../sugar-g1-carrybox
cp -r third_party/sugar_g1_carrybox_v2/{source,scripts} ../sugar-g1-carrybox/

# 2. 合成 100% 镜像平衡原始轨迹（140×2 train + 20×2 val + 15×2 test）
cd ../sugar-g1-carrybox
PYTHONPATH="$PWD/source/sugar_rl" python -u scripts/sugar_rl/build_unified_carrybox.py \
  --version v5 --split-dirs --num-train 140 --num-val 20 --num-test 15 \
  --mirror-splits all --mirror-min-asym 0.0 --seed 2026 --workers 32 \
  --output-dir ../tmp_v21_raw_build

# 3. 使用本仓库 V2.1 import_carrybox_unified.py 转换为 fusion BFS 35-body 格式
cd ../SUGAR-supervisualmimic
python -u scripts/sugar_rl/import_carrybox_unified.py \
  --src_dir ../tmp_v21_raw_build/train --dst_dir data/CarryBoxUnified_V21_AbdomenCarry \
  --src_palm_offset_y -0.0455 --squeeze_m 0.001 --palm_toe_in_deg 0.0 --workers 16
python -u scripts/sugar_rl/import_carrybox_unified.py \
  --src_dir ../tmp_v21_raw_build/test --dst_dir data/CarryBoxUnified_V21_AbdomenCarry_test \
  --src_palm_offset_y -0.0455 --squeeze_m 0.001 --palm_toe_in_deg 0.0 --workers 16
```
