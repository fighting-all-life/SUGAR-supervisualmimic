# `sugar-g1-carrybox` V2.0 (M1) Zero-Penetration & Resonance-Detuned Retargeting Overlay

本目录完整保存了 V2.0 **M1 模块**对 [`lhy964183-spec/sugar-g1-carrybox`](https://github.com/lhy964183-spec/sugar-g1-carrybox) 的 3 个核心改动文件，用于从零复现 **零腕/肘/肩穿模、高抬脚净空、1.56 Hz 搬运错峰、世界系主动稳箱隔离、100% 镜像平衡**的 V2.0 搬箱数据集 `CarryBoxUnified_V2_HumanSmooth`（320 train+val / 30 test）。

## 包含文件
- `source/sugar_rl/sugar_rl/carrybox/whole_body.py`
  - 将 `palm_offset_y` 按实测 `left_rubber_hand.STL` 几何校准至 `-0.0445 m`（消除原 `-0.0270 m` 导致的 `-41 mm` 手掌深穿与 `-17 mm` 腕/肘穿模）；
  - 位置残差权重 `w_pos = 3.5`，在 7-DoF 肘部旋转零空间施加自然外展先验（`shoulder_roll ±25°`、`wrist_roll 0°`、`wrist_pitch 0°` 保护 5 N·m 4010 电机）。
- `source/sugar_rl/sugar_rl/carrybox/retarget.py`
  - `_plan_bipedal_walk` 导出平滑世界系中心线 `center_xy`；搬运段取消 `bob_dz` 与横向骨盆摆动传递（世界系箱体 `Z` 峰峰值 `< 0.56 mm`）；
  - 抬高摆动脚净空：接近 `step_height = 0.068 m`、搬运 `step_height = 0.065 m`；
  - 搬运步频解谐至 `carry_fps = 32`（`1.56 Hz`，远离 `3.03 Hz` 手臂-箱体耦合共振峰）、`sway_amp = 0.014 m`、`bob_amp = 0.002 m`；
  - 抬箱/放箱改为 `u**2.2` 非线性“先抬后收 / 先伸后蹲”，消除中段上臂/肘部剐蹭箱体顶角。
- `scripts/sugar_rl/build_unified_carrybox.py`
  - 默认 `mirror_min_asym = 0.0` 并修复 `_can_mirror`，保证 **100% 严格左右镜像配对（0 未配对）**；
  - 将 `carry_h` 及全部 16 个 `_v5_boundary_anchors` 统一重映射至人类胸腹抱箱高度 `[0.83, 0.90] m`。

## 一键复现 V2.0 数据集命令
```bash
# 1. 克隆原仓库并覆盖本目录中的 3 个 V2.0 文件
git clone https://github.com/lhy964183-spec/sugar-g1-carrybox.git ../sugar-g1-carrybox
cp -r third_party/sugar_g1_carrybox_v2/{source,scripts} ../sugar-g1-carrybox/

# 2. 合成 100% 镜像平衡原始轨迹（140×2 train + 20×2 val + 15×2 test）
cd ../sugar-g1-carrybox
PYTHONPATH="$PWD/source/sugar_rl" python -u scripts/sugar_rl/build_unified_carrybox.py \
  --version v5 --split-dirs --num-train 140 --num-val 20 --num-test 15 \
  --mirror-splits all --mirror-min-asym 0.0 --seed 2026 --workers 32 \
  --output-dir ../tmp_v2_raw_build

# 3. 使用本仓库 V2.0 import_carrybox_unified.py 转换为 fusion BFS 35-body 格式
cd ../SUGAR-supervisualmimic
python -u scripts/sugar_rl/import_carrybox_unified.py \
  --src_dir ../tmp_v2_raw_build/test --dst_dir data/CarryBoxUnified_V2_HumanSmooth_test \
  --src_palm_offset_y -0.0445 --squeeze_m 0.001 --palm_toe_in_deg 0.0 --workers 16
```
