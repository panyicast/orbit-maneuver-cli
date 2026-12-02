# 变轨策略 CLI 能力升级实施计划

## 目标概述

在保持 **零新增第三方依赖**（继续仅依赖 `numpy`、`scipy`、`spiceypy`，兼容 Python 3.8.10 / Win7 / PyInstaller 打包）与 **现有 18 项回归测试 100% 向后兼容** 的前提下，围绕两条主线对 `d:\Orbit\1.变轨策略CLI` 实施六阶段能力升级：

1. **动力学与姿态建模升级**：
   - 支持 4 大类初轨输入格式（扩展开普勒、J2000 笛卡尔、ECEF/ITRF93 笛卡尔、基于 SPICE 原生 SGP4 的 TLE）；
   - 支持 3 种推力姿态控制律（`local_horizontal_yaw`、`inertial_fixed`、`vnc_fixed`，可全局或按单次点火覆写）；
   - 打通 HPOP 全约束闭环（终端 `a/e/i/lon/hp` + `RAAN/ΔRAAN` 偏拱点闭环）及 `stk_ephemeris` 跨历元 `ITRF93 -> IAU_EARTH` 回退与 J2000 惯性星历导出。
2. **高阶任务分析功能**：
   - 通用化 $N$ 次变轨引擎（标准转移 $N\text{A}$、超同步 $(N-1)\text{A}+1\text{P}$，支持 $N=2\sim 8$）与赤道面/大进动残余偏心率自动补修圆（`NA+1Trim`）；
   - 统一中段实测状态接续与在轨故障应急重规划（`maneuver_replan`：欠推/提前关机、错过/推迟、自动增补 1 次点火 + 可选 HPOP 微调）；
   - 多进程并行蒙特卡洛打靶与误差包络分析（`maneuver_monte_carlo`：开环 / 半闭环，HPOP / J2 切换，5 类偏差源，均值/3σ/P99 与燃料裕度统计）。

---

## 整体架构与依赖关系

```mermaid
flowchart TD
    P1["Phase 1: 多格式初轨解析<br/>Keplerian / J2000 / ECEF / TLE(SPICE)"] --> P2["Phase 2: 三种推力姿态控制律<br/>local_horizontal_yaw / inertial_fixed / vnc_fixed"]
    P2 --> P3["Phase 3: HPOP全约束闭环 & 星历增强<br/>HPOP RAAN闭环 + IAU_EARTH回退 + J2000 .e"]
    P2 --> P4["Phase 4: 通用N次变轨 & 赤道面修圆<br/>N-A / (N-1)A+1P / NA+1Trim"]
    P1 --> P5["Phase 5: 在轨故障应急重规划<br/>maneuver_replan（实测接续 / 欠推 / 错过）"]
    P4 --> P5
    P3 --> P5
    P2 --> P6["Phase 6: 蒙特卡洛打靶分析<br/>maneuver_monte_carlo（开环/半闭环 并行HPOP/J2）"]
    P3 --> P6
```

---

## 关键设计决策

> [!IMPORTANT]
> **1. 惯性定姿（`inertial_fixed`）基准指向历元**：默认取每次点火**燃烧中点**（`t_mid`）处由当地水平偏航角计算的 J2000 单位矢量作为全程恒定惯性推力方向（物理上最接近脉冲等效、重力/转向损耗最低，也与 STK Astrogator 常见配置一致），并支持通过 `engine.inertial_anchor` 切换为 `"ignition"`；在 `maneuver_strategy.json` 中同步导出 `inertial_thrust_unit_j2000: [ux, uy, uz]` 供下游直接上注或复现。

> [!IMPORTANT]
> **2. TLE 解析零依赖实现**：使用 `spiceypy` 内置的 NAIF 官方 C 实现 `spice.getelm` + `spice.evsgp4`（配合内置地球物理常量 `geophs`），并将 TEME 输出通过精确赤道岁差/章动矩阵转至 `J2000`，无需安装 `sgp4` 等新包，保证 PyInstaller 单包与 Win7 兼容性不变。

> [!NOTE]
> **3. 现有 API 与预设 100% 向后兼容**：
> - `mission_mode="supersync_5burn"` 保留为 `(N-1)A+1P, N=5` 的兼容别名；
> - `mission_mode="standard_4burn"` 保留为 `N-A, N=4` 的兼容别名；
> - 未指定新字段时，默认仍为 `state_input_type="keplerian"`、`attitude_mode="local_horizontal_yaw"`、`coordinate_system="Fixed"`。

---

## 分阶段详细变更方案

### Phase 1：多格式初始轨道状态解析（Initial State Ingestion）

#### [NEW] `engine/src/smart/services/maneuver_strategy/initial_state.py`
统一封装初轨解析与归一化，返回 `(r_j2000_km, v_j2000_km_s, normalized_keplerian_dict, source_meta)`：
- `state_input_type = "keplerian"`（默认，完全兼容现有格式）：
  - 节点经度支持二选一：`lon_node_deg`（升交点地理经度，现有默认）或 `raan_deg`（J2000 惯性升交点赤经）；
  - 形状支持二选一：`a_km` + `e` 或 `hp_km` + `ha_km`（自动按 $r_p = R_e + h_p, r_a = R_e + h_a$ 反算 $a, e$）；
  - 相位支持二选一：`mean_anomaly_deg` 或 `true_anomaly_deg`（自动互转）。
- `state_input_type = "cartesian_j2000"`：
  - 输入 `r_km: [rx, ry, rz]`、`v_km_s: [vx, vy, vz]`（亦兼容 `r_m`/`v_m_s`），直接作为 J2000 初态并反算等效开普勒根数回填供脉冲规划器使用。
- `state_input_type = "cartesian_ecef"`：
  - 输入 `r_ecef_km`、`v_ecef_km_s`，调用 `spice.sxform("ITRF93", "J2000", et)`（越界历元自动回退 `IAU_EARTH`）完成含地球自转牵连速度 $\boldsymbol{\omega}_e \times \mathbf{r}$ 的精确状态转换。
- `state_input_type = "tle"`：
  - 输入 `tle_line1`、`tle_line2` 与可选目标历元 `t0_epoch`（默认取 TLE 自身历元），通过 `spice.getelm` + `spice.evsgp4` 推演到 `t0_epoch` 并从 TEME 转换至 J2000。

#### [MODIFY] `engine/src/smart/services/maneuver_strategy/config.py`
#### [MODIFY] `engine/src/smart/services/maneuver_strategy/propagator.py`
- 在 `normalize_design_maneuver_strategy_payload` 中规范化上述新增 `initial` 字段；
- `_initial_state_km(config)` 委托给 `initial_state.resolve_initial_state_km(config)`，确保脉冲规划、连续推力优化与 HPOP 验算/微调共享完全一致的初态矢量。

---

### Phase 2：三种推力姿态控制律（`local_horizontal_yaw` / `inertial_fixed` / `vnc_fixed`）

#### [MODIFY] `engine/src/smart/services/thrust_direction.py`
扩展统一推力方向计算原语：
- `local_horizontal_yaw_direction(r_km, yaw_deg)`（保留现有实现）
- `vnc_yaw_pitch_direction(r_km, v_km_s, yaw_deg, pitch_deg=0.0)`：
  $$\hat{\mathbf{v}} = \frac{\mathbf{v}}{\|\mathbf{v}\|}, \quad \hat{\mathbf{n}} = \frac{\mathbf{r}\times\mathbf{v}}{\|\mathbf{r}\times\mathbf{v}\|}, \quad \hat{\mathbf{c}} = \hat{\mathbf{v}}\times\hat{\mathbf{n}}$$
  $$\hat{\mathbf{u}}_{\text{VNC}} = \cos\beta\cos\alpha\,\hat{\mathbf{v}} - \cos\beta\sin\alpha\,\hat{\mathbf{n}} + \sin\beta\,\hat{\mathbf{c}}$$
  （符号约定与现有当地水平偏航一致：$\alpha > 0$ 向南/负法向偏转以降低倾角）。
- `resolve_burn_attitude_mode(config, burn_index)`：读取 `engine.per_burn_attitude_modes[str(burn_index)]` 或 `engine.attitude_mode`（默认 `"local_horizontal_yaw"`）。

#### [MODIFY] `engine/src/smart/services/maneuver_strategy/config.py`
#### [MODIFY] `engine/src/smart/services/maneuver_strategy/models.py`
- `engine` 新增配置：`attitude_mode: "local_horizontal_yaw"`、`per_burn_attitude_modes: {}`、`inertial_anchor: "midpoint"`（`"midpoint"` | `"ignition"`）；
- `ContinuousThrustManeuverParameter` 新增 `attitude_mode: str = "local_horizontal_yaw"` 与 `inertial_thrust_unit_j2000: list[float] | None = None`（带默认值，兼容旧 JSON 反序列化）。

#### [MODIFY] `engine/src/smart/services/maneuver_strategy/low_thrust.py`
#### [MODIFY] `engine/src/smart/services/maneuver_strategy/hpop_verifier.py`
#### [MODIFY] `engine/src/smart/services/maneuver_strategy/exporters.py`
#### [MODIFY] `engine/engine_cli.py`
- 在 J2 RK4（`_rk4_low_thrust_scalar_step`）与 HPOP RK4（`_hpop_rk4_low_thrust_step`）中同时支持三种控制律：
  - `inertial_fixed`：使用预计算好的恒定单位矢量 `(ux, uy, uz)`（燃烧中点先按滑行至中点估算或两步自洽迭代锁定）；
  - `vnc_fixed`：每步按瞬时 $(\mathbf{r}, \mathbf{v})$ 实时计算 VNC 方向；
- `maneuver_strategy.json` 与 `astrogator_burns` 准确写入 `direction_mode`、`inertial_thrust_unit_j2000` 及对应 VNC 矢量。

---

### Phase 3：HPOP 全约束闭环与星历导出增强

#### [MODIFY] `engine/src/smart/services/maneuver_strategy/hpop_verifier.py`
- 在 `refine_continuous_thrust_in_hpop` 中增加 **HPOP RAAN / ΔRAAN 闭环步骤**：
  - 末段闭合后若开启了 `raan_constraint_enabled` 或 `raan_delta_constraint_enabled` 且 HPOP 结果越界，自动利用 `apsis.off_apsis_burn_indices`（默认前段点火）在 HPOP 下做一维有符号割线偏拱点微调，每步重新闭合末段，直至 RAAN 落回窗口内；
- 增加 **HPOP 单次经度窗口校验与告警提示**（若 HPOP 漂移导致某次点火逼近或越界经度窗，给出诊断字段与偏置微调尝试）；
- `comparison` 中新增 `earth_fixed_frame`（`"ITRF93"` 或 `"IAU_EARTH"`）透明告知调用方。

#### [MODIFY] `engine/src/smart/services/earth_orientation.py`
#### [MODIFY] `engine/src/smart/services/stk_ephemeris.py`
#### [MODIFY] `engine/engine_cli.py`
- 统一 `earth_orientation.ecef_state_from_eci` 在 `ITRF93` 越界时自动回退至 `IAU_EARTH`（修复未来历元导出 `.e` 与 HPOP 不一致问题）；
- `write_stk_ephemeris` 与 CLI `export_ephemeris` / `maneuver_optimize` / `maneuver_hpop_refine` 新增可选参数 `coordinate_system: "Fixed" | "J2000"`（默认 `"Fixed"` 保持兼容），支持直接导出 J2000 惯性系 `.e` 星历。

---

### Phase 4：通用化 $N$ 次变轨引擎与赤道面修圆策略

#### [MODIFY] `engine/src/smart/services/maneuver_strategy/config.py`
#### [MODIFY] `engine/src/smart/services/maneuver_strategy/constraints.py`
- 扩展 `mission_mode` 支持：
  - `"supersync_na1p"`（别名 `"supersync_5burn"` 固定 $N=5$）：$(N-1)\text{A}+1\text{P}$，支持 $N \in [3, 8]$（即 `2A+1P` 至 `7A+1P`）；
  - `"standard_na"`（别名 `"standard_4burn"` 固定 $N=4$）：$N\text{A}$，支持 $N \in [2, 8]$（即 `2A` 至 `8A`）；
- `standard_transfer` 新增可选开关 `allow_equatorial_trim_burn: bool = False`（或 `"auto"`）与 `equatorial_trim_e_threshold: float = 5.0e-3`：
  - 当标准转移目标为小倾角/赤道面（`target.i_deg <= 0.5°`）且末次远地点归零倾角后残余偏心率 $e > \text{threshold}$ 时，自动在后续半圈远/近地点增补 1 次面内纯修圆小点火（`NA+1Trim`），将残余 $e$ 压至 $< 10^{-3}$ 并同时闭合同步半长轴与定点经度。

#### [MODIFY] `engine/src/smart/services/maneuver_strategy/supersync_pulse_planner.py`
#### [MODIFY] `engine/src/smart/services/maneuver_strategy/supersync_continuous_optimizer.py`
#### [MODIFY] `engine/src/smart/services/maneuver_strategy/standard_pulse_planner.py`
#### [MODIFY] `engine/src/smart/services/maneuver_strategy/standard_continuous_optimizer.py`
#### [MODIFY] `engine/src/smart/services/maneuver_strategy/hpop_verifier.py`
- 将脉冲规划器的 `q_AA` 长度从写死 3 项（5 次）/ 3 项（4 次）推广为 `N - 2`（超同步）与 `N - 1`（标准转移），自动等分/按权重分配前段 ΔV 并满足 `max_total_burn_time_min`；
- 连续推力优化器与 HPOP 微调器同步泛化前段遍历 `front_count = N - 2` 及末段修圆点火（若存在 `Trim` 点火，HPOP 微调同样闭环精修）。

---

### Phase 5：在轨应急与故障重规划（`maneuver_replan`）

#### [NEW] `engine/src/smart/services/maneuver_strategy/contingency_replanner.py`
提供两层接口：
1. **核心重规划函数 `replan_from_mid_mission_state(...)`**：
   - 输入当前实测状态（复用 Phase 1 全部 4 种格式）、当前历元 `t_current_utc`、剩余质量 `remaining_mass_kg`、已完成点火序号 `completed_burn_count`（可选）、目标轨道配置及可选 `remaining_burn_count`（设为 `0` / `"auto"` 时自动按剩余所需 ΔV 与 `max_total_burn_time_min` 估算所需剩余点火次数，并决定是否增补 +1 次补救点火）；
   - 自动识别当前轨道处于超同步（$r_a > a_{\text{GEO}} + \text{margin}$）还是标准转移，调用 Phase 4 的通用 $N$ 次优化器生成最优剩余变轨策略，并支持一键衔接 HPOP 微调。
2. **故障仿真封装 `replan_after_burn_fault(...)`**：
   - 接收基准 `continuous_result` + 故障描述 `fault`：
     - `{"type": "early_cutoff", "burn_index": k, "actual_duration_ratio": 0.6}`（或 `actual_duration_min`）：在 HPOP/J2 下仿真执行至故障关机点，得到故障后真实状态并触发重规划；
     - `{"type": "thrust_degradation", "burn_index": k, "thrust_scale": 0.85, "persist_remaining": true}`：仿真欠推执行，并可选将降级推力沿用至后续点火；
     - `{"type": "missed_burn", "burn_index": k, "min_delay_revs": 1}`：跳过第 $k$ 次点火，顺延至安全圈次后重规划剩余序列。
   - 输出：故障后即时轨道诊断、原始计划 vs 补救方案对比（增补次数、额外燃料消耗 Δm、延后入轨时长 ΔT）、完整剩余变轨参数与可选 HPOP 轨迹文件。

#### [MODIFY] `engine/engine_cli.py`
注册新 CLI 命令 `maneuver_replan`。

---

### Phase 6：蒙特卡洛打靶与误差包络分析（`maneuver_monte_carlo`）

#### [NEW] `engine/src/smart/services/maneuver_strategy/monte_carlo.py`
- **支持 2 种动力学后端**：`dynamics: "hpop" | "j2"`（默认 `"hpop"`，配合 0.5~1.1s 高速 HPOP 验算引擎，多核并行 100 靶约 10~18s）。
- **支持 3 种关机执行口径（`guidance_mode`）**：
  - `"open_loop"`（开环定燃烧时长：精确复现名义关机时刻，评估开环最大漂移）；
  - `"closed_loop_dv"`（半闭环定 ΔV / 加速度计积分关机：模拟星上加速度计测速关机，消解推力大小偏差）；
  - `"closed_loop_a"`（半闭环定目标半长轴关机：模拟星上导航按轨道半长轴关机）。
- **覆盖 5 类高斯/均匀随机偏差源（`dispersions`，均支持 1σ/3σ 配置与固定随机种子 `seed` 保证可复现）**：
  1. 初始轨道偏差：`a_km`、`e`、`i_deg`、`raan_deg`、`argp_deg`、`mean_anomaly_deg`（或笛卡尔 `pos_km`/`vel_mps`）+ `m0_kg`；
  2. 发动机推力偏差：`main_thrust_rel_1sigma`、`settle_thrust_rel_1sigma`；
  3. 比冲偏差：`main_isp_rel_1sigma`、`settle_isp_rel_1sigma`；
  4. 姿态指向偏差：`yaw_1sigma_deg`、`pitch_1sigma_deg`（支持逐次独立或系统性常值偏差）；
  5. 点火时刻偏差：`burn_start_1sigma_s`、`burn_duration_1sigma_s`。
- **并行执行与统计产出**：
  - 采用 `concurrent.futures.ProcessPoolExecutor`（支持 `workers` 配置，且在 PyInstaller 冻结环境安全回退串行）；
  - 输出每项终端指标（`a_err_km`, `e`, `i_err_deg`, `lon_err_deg`, `raan_deg`, `total_propellant_kg`, `mv4_hp_err_km`）的 `mean / std / p50 / p95 / p99 / 3sigma_bound / min / max`、各硬约束通过率、**99% / 3σ 燃料裕度建议值**、最恶劣边界样本（worst-case samples）索引及可选逐靶明细 CSV（`monte_carlo_samples.csv`）。

#### [MODIFY] `engine/engine_cli.py`
#### [MODIFY] `engine/smart_stk_engine.spec`
#### [MODIFY] `README.md`
- 注册 CLI 命令 `maneuver_monte_carlo`；
- 将新增模块加入 `smart_stk_engine.spec` 的 `hiddenimports`；
- 更新 `README.md` 文档与示例请求。

---

## 验证计划

### 自动化测试（`engine/tests/test_engine_cli.py` + 专项测试文件）
全部通过以下单命令验证（且保证现有 18 项测试 100% 不回归）：
```powershell
.\.venv\Scripts\python.exe -m compileall -q engine\src engine\engine_cli.py engine\tests
.\.venv\Scripts\python.exe -m pytest engine\tests -v
```
各阶段新增专项测试用例：
1. **Phase 1 测试**：验证同一轨道以 `keplerian(lon_node / raan / hp+ha / true_anomaly)`、`cartesian_j2000`、`cartesian_ecef` 与 `tle`（SPICE SGP4）4 种形式输入时，解析出的 J2000 初态一致性与端到端优化成功。
2. **Phase 2 测试**：在 F4 与 GTO4A 上分别测试 `local_horizontal_yaw`、`inertial_fixed`、`vnc_fixed` 及混合逐次指定姿态，验证 J2 与 HPOP 微调均满足硬约束且导出矢量一致。
3. **Phase 3 测试**：构造 HPOP 下 RAAN 越界的 F4 场景验证 HPOP 偏拱点 RAAN 闭环恢复通过；验证 `2027-06-15` 历元下 `Fixed` 与 `J2000` 两种 `.e` 星历导出正常。
4. **Phase 4 测试**：验证 `standard_na`（`3A`、`5A`）、`supersync_na1p`（`3A+1P`、`5A+1P`），以及 S6/S7 赤道面 `i=0°` 开启 `allow_equatorial_trim_burn=True` 后成功将残余偏心率从 `0.01~0.027` 压降至 `< 1e-3` 且全硬约束通过。
5. **Phase 5 测试**：模拟 F4 第 2 次点火 60% 提前关机、推力降级 15%、以及第 1 次点火错过推迟 1 圈，验证 `maneuver_replan` 自动生成补救方案并在 HPOP 微调后全部硬约束通过。
6. **Phase 6 测试**：运行 24~50 靶并行 HPOP 开环与半闭环蒙特卡洛打靶，验证统计指标、确定性种子复现、CSV 导出以及半闭环 3σ 误差显著低于开环。

### 人工与工程核验
- 使用 STK 11.6（或 Astrogator）抽检 `inertial_fixed` 模式导出的 `maneuver_strategy.json` 与 `J2000` / `Fixed` `.e` 星历；
- 在多种发射倾角（7°、16.5°、28.5°）和跨年历元下检查 `replan` 与 `monte_carlo` 耗时与内存占用。
