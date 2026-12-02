Analyzed q_search.py:L1-158
Analyzed v51_planner.py:L1520-1780
Analyzed design_continuous_thrust_optimizer.py:L830-1135
Analyzed config.py:L1-260
Analyzed design_continuous_thrust_optimizer.py:L160-480
Analyzed v51_planner.py:L1-320
Analyzed phase_planner.py:L1-260
Ran benchmark feasible q-sequence scan on F4
Analyzed design_maneuver_strategy.json:L1-210
Ran benchmark free-hp F4 feasible q-sequence scan
Analyzed design_maneuver_strategy.py:L1-80
Analyzed engine_cli.py:L650-783
Analyzed v51_planner.py:L970-1100
Analyzed v51_planner.py:L1250-1400
Analyzed test_engine_cli.py:L200-280
Analyzed low_thrust.py:L1-120
Analyzed low_thrust.py:L420-490
Analyzed smart_stk_engine.spec:L1-100

已完成代码调研与本机基准测试，以下是针对**“脉冲规划给出所有可能的 `q` 序列，连续推力计算支持全局最优解与指定 `q` 序列最优解”**的详细实施方案，请确认后我将立即进入编码与测试阶段。

---

## 一、调研发现的关键现状与 Bug

在本机对现有引擎做只读基准扫描时，发现了两个必须随本次重构一并解决的关键问题：

1. **脉冲规划目前没有输出全部 `q` 序列**：
   - [v51_planner.py](file:///d:/Orbit/%E9%A3%9E%E8%A1%8C%E7%A8%8B%E5%BA%8F/stk11-plugin/engine/src/smart/services/maneuver_strategy/v51_planner.py#L222) 中 `feasible_q_sequences = []` 目前是硬编码空列表；且自动规划仅测试前 `prefilter_top_k` 组，只向下游交接 Top-1。
   - [q_search.py](file:///d:/Orbit/%E9%A3%9E%E8%A1%8C%E7%A8%8B%E5%BA%8F/stk11-plugin/engine/src/smart/services/maneuver_strategy/q_search.py#L17-L158) 的 `find_feasible_q_sequences` 虽然扫全量（F4 预设 81 组仅需 **1.48 s**，找到 `[3,3,2,0]` 与 `[3,3,3,0]`），但没有保留每个 `q` 序列的推进剂、RAAN/ΔRAAN 和 `burns` 初值种子，不能直接喂给连续推力优化器。
2. **两体 `q` 扫描存在误杀 RAAN/ΔRAAN 约束的 Bug**：
   - 实测在 `ΔRAAN ∈ [-60.5°, -59.5°]` + `allow_off_apsis_burn=True` 下，`find_feasible_q_sequences` 返回了 **0 个**序列（而 `[3,3,2,0]` 在连续推力下实际完全可行）。
   - **根因**：`_find_feasible_q_sequences_two_body` 关闭了 J2 摄动（两体模型下 `ΔRAAN ≈ 0°`），但 `_v51_is_feasible` 仍强制检查 `terminal_raan_delta_excess_deg`，导致 81 组候选在两体阶段被全军覆没；此外 J2 校验阶段开启了 `feasibility_only=True`，未考虑脉冲与连续推力的 `1°~2°` ΔRAAN 系统差及偏拱点可达范围。

---

## 二、目标架构设计

```mermaid
flowchart TD
    Cfg["策略配置 config"] --> Mode{"连续推力模式"}

    subgraph Stage1["阶段 1：脉冲规划（给出所有可能 q 序列）"]
        TB["两体全量拓扑扫描<br/>(仅筛经度/时长/相位，忽略两体无效的 i 与 RAAN)"] --> J2["J2 脉冲精验全量候选<br/>(记录脉冲真值 + 连续推力可达标记 + burns 初值)"]
        J2 --> QList["全部可能 q 序列列表<br/>feasible_q_sequences (按可行性+推进剂排序)"]
    end

    Cfg --> Stage1

    Mode -- "模式 A：全局最优<br/>(pattern_mode=auto 且未指定 q)" --> AllQ["遍历全部候选 q 序列<br/>(或已传入 plan_result 中的候选列表)"]
    QList --> AllQ
    AllQ --> FastCT["连续推力快速优化 (step=60s, 无历史)<br/>含 MV4/MV5 闭环 + 按需偏拱点搜索"]
    FastCT --> Judge["统一硬约束裁决 (constraints.py)<br/>可行优先 -> 违约最小 -> 推进剂最少"]
    Judge --> BestQ["选出全局最优 q 序列"]

    Mode -- "模式 B：用户指定 q 序列<br/>(q_sequence 或 pattern_mode=user)" --> SingleQ["复用已有种子 / 仅对该 q 跑 J2 脉冲初值"]
    SingleQ --> FineCT

    BestQ --> FineCT["最终高精度复算 (step=10s)<br/>生成完整 10s 轨道历史 & burn_states"]
    FineCT --> Result["ContinuousThrustOptimizationResult<br/>+ selected_q_sequence + q_sequence_evaluations 对比表"]
```

### 关键设计决策（请审阅）

1. **脉冲端对 RAAN/ΔRAAN 的防漏杀策略**：
   - 两体全扫阶段：强制 `ignore_raan=True`（与现有 `ignore_terminal_i=True` 一致），只过滤经度窗口、单次时长、相位闭环拓扑。
   - J2 校验阶段：对每个候选同时输出：
     - `feasible`（脉冲严格可行）
     - `continuous_eligible`（允许进入连续推力全局竞选）：当启用 RAAN/ΔRAAN 约束时，允许偏差裕度为 `pulse_raan_margin_deg`（默认 `2.5°`）；若同时开启 `allow_off_apsis_burn=True`，放宽为 `max(pulse_raan_margin_deg, 2.5 + 0.15 * off_apsis_max_offset_min)`（±45 min 约 `±9.25°`），避免在脉冲端耗费十几秒做近似偏拱点搜索，直接交由连续推力真值端寻优。
2. **连续推力全局最优的耗时控制**：
   - 常规场景（F4 预设 2~6 个可行 `q`）：全部 `q` 序列均参与连续推力快速评估（`step=60s` + 跳过 10s 轨道历史生成，单候选约 `0.25~0.5 s`），仅对胜出的 1 个最优 `q` 执行 `step=10s` 精算 + 轨道历史生成（`~2.5 s`）。预计 F4 全局最优总耗时 **~3.5~4.5 s**（仍在现有 `< 8.0 s` 性能单测内）。
   - 极端宽窗口保护：在 `continuous_thrust_optimizer` 下增加 `max_global_q_candidates`（默认 `12`，设为 `0` 表示不限上限全量评估），按脉冲可行性 + 推进剂排序取前 N 个。
3. **指定 `q` 序列的 3 种入口（优先级从高到低）**：
   - 显式参数 `q_sequence: list[int]`（Python API 与 CLI `maneuver_optimize` / `maneuver_plan` payload 均支持，例如 `[3, 3, 2, 0]`）；
   - 配置中 `apsis.pattern_mode == "user"` 且 `hard_constraint_planner.q_AA_user`（或 `apsis.q_sequence_user`）非空；
   - CLI `maneuver_optimize` 传入 `optimize_mode="single_plan"`（强制仅对传入的 `plan_result` 单一 `q` 序列计算）。
4. **范围与兼容性保证**：
   - 遵循 `mv` 分支约定：**仅修改 Python 引擎与 Python 单测，不动 `stk11-plugin/plugin/` 下任何 C# UI 文件**。
   - 所有既有 Python 函数签名、CLI 命令及返回 JSON 字段 100% 向后兼容；全部代码维持 Python 3.8 兼容（`from __future__ import annotations`，无 3.10+ 运行时语法）。

---

## 三、逐文件变更清单

### 1. 统一约束与数据模型层

- **[NEW]** `stk11-plugin/engine/src/smart/services/maneuver_strategy/constraints.py`
  - 统一收口连续推力硬约束评估 `evaluate_continuous_hard_constraints(config, parameters)`（返回 `failed_constraints`、定量 `violation_score`、逐项明细），以及候选排序函数 `continuous_candidate_rank_key(...)`（`hard_constraint_passed` 优先 → `violation_score` 最小 → `total_propellant_kg` 最小）。
  - 提供脉冲粗筛 RAAN/ΔRAAN 连续推力可达裕度辅助函数 `pulse_raan_eligibility_margin_deg(config)`。
- **[MODIFY]** [config.py](file:///d:/Orbit/%E9%A3%9E%E8%A1%8C%E7%A8%8B%E5%BA%8F/stk11-plugin/engine/src/smart/services/maneuver_strategy/config.py)
  - 在 `continuous_thrust_optimizer` 下新增向后兼容默认字段：
    - `max_global_q_candidates: 12`（全局最优模式下最多评估的候选 `q` 数，`0` 表示全部）
    - `pulse_raan_margin_deg: 2.5`（脉冲初筛保留连续推力候选的 RAAN/ΔRAAN 裕度）
  - 新增配置辅助函数 `apply_user_q_sequence_override(config, q_sequence)`：将显式 `q_sequence`（如 `[3,3,2,0]`）规范写入 `pattern_mode="user"`、`q_AA_user`、`q_AP_user`、`maneuver_count.user`。
- **[MODIFY]** [models.py](file:///d:/Orbit/%E9%A3%9E%E8%A1%8C%E7%A8%8B%E5%BA%8F/stk11-plugin/engine/src/smart/services/maneuver_strategy/models.py)
  - 为 `ContinuousThrustOptimizationResult` 增加可选默认字段（不破坏既有位置/关键字构造和反序列化）：
    - `selected_q_sequence: list[int] = field(default_factory=list)`
    - `optimization_scope: str = "single_q"`（`"global_all_q"` 或 `"user_q"` / `"single_q"`）
    - `q_sequence_evaluations: list[dict[str, Any]] = field(default_factory=list)`（记录全局模式下每个候选 `q` 序列的连续推力真值评估摘要：`q_sequence`, `hard_constraint_passed`, `failed_constraints`, `total_propellant_kg`, `terminal_raan_deg`, `terminal_raan_delta_deg`, `max_burn_duration_min`, `apsis_offsets_min`, `selected`）
  - 同步更新 `continuous_thrust_result_to_payload` / `continuous_thrust_result_from_payload`。

---

### 2. 脉冲规划：完整枚举所有可能 `q` 序列

- **[MODIFY]** [v51_planner.py](file:///d:/Orbit/%E9%A3%9E%E8%A1%8C%E7%A8%8B%E5%BA%8F/stk11-plugin/engine/src/smart/services/maneuver_strategy/v51_planner.py)
  - `_v51_is_feasible(..., ignore_terminal_i=False, ignore_raan=False, raan_margin_deg=0.0)`：增加 `ignore_raan` 与 `raan_margin_deg` 参数。
  - `_v51_scan_feasible_q_sequences(..., ignore_raan=False)`：两体扫描传入 `ignore_raan=True`，彻底修复两体误杀 RAAN/ΔRAAN 的 Bug。
  - `_plan_v51_hard_constrained`：
    - 在 `pattern_mode == "auto"` 且 `not feasibility_only` 时，合并利用快速两体全扫描发现的全部候选 `q` 序列 + J2 共享 `apsis_cache` / `front_alpha_cache` 评估，将**所有可行及连续推力可达的 `q` 序列**（含完整字段：`q_sequence`、`feasible`、`continuous_eligible`、`propellant_kg`、`total_dv_mps`、`lon_error_deg`、`max_burn_duration_min`、`terminal_raan_deg`、`terminal_raan_delta_deg`、`hp_targets_km`、以及序列化 `burns` 初值）真实写入 `summary["phase_diagnostics"]["feasible_q_sequences"]`（替换原来的空列表 `[]`）。
    - 在 `pattern_mode == "user"` 时，仅精确求解用户指定的那个 `q` 序列并写入 `feasible_q_sequences`（长度 1）。
- **[MODIFY]** [q_search.py](file:///d:/Orbit/%E9%A3%9E%E8%A1%8C%E7%A8%8B%E5%BA%8F/stk11-plugin/engine/src/smart/services/maneuver_strategy/q_search.py)
  - 修复 `_find_feasible_q_sequences_two_body` 传入 `ignore_raan=True`。
  - 升级 `_j2_validate_q_sequence_candidates`：支持连续推力可达裕度（`continuous_eligible`），补充返回 `propellant_kg`、`total_dv_mps`、`terminal_raan_deg`、`terminal_raan_delta_deg`、`pulse_feasible`、`continuous_eligible`、`burns`（可选开关 `include_burns: bool = False`，保持 `maneuver_q_sequences` 响应精简，同时供全局连续推力优化直接复用）。

---

### 3. 连续推力计算：全局最优 vs 指定 `q` 序列最优

- **[MODIFY]** [design_continuous_thrust_optimizer.py](file:///d:/Orbit/%E9%A3%9E%E8%A1%8C%E7%A8%8B%E5%BA%8F/stk11-plugin/engine/src/smart/services/design_continuous_thrust_optimizer.py)
  - `optimize_continuous_thrust_chain_parameters(result, *, include_orbit_history=True, final_step_override_s=None)`：
    - 接入 `constraints.py` 的统一硬约束裁决。
    - 支持 `include_orbit_history=False` + `final_step_override_s=60.0` 快速评分模式（避免对落选 `q` 序列浪费 10s 全程历史积分）。
    - 自动填充 `selected_q_sequence` 与 `optimization_scope`。
  - **新增**核心编排函数 `optimize_continuous_thrust_strategy(config, *, q_sequence=None, plan_result=None, optimize_mode="auto", max_candidates=None, progress_callback=None) -> tuple[DesignManeuverResult, ContinuousThrustOptimizationResult]`：
    - **模式 B（指定 `q` 序列）**：若传入 `q_sequence` 或 `config["apsis"]["pattern_mode"] == "user"` 或 `optimize_mode == "single_plan"`：
      1. 优先从 `plan_result` 的 `feasible_q_sequences` 或 `burns` 中直接提取匹配 `q_sequence` 的脉冲种子；未命中则调用 `plan_design_maneuver_strategy(apply_user_q_sequence_override(config, q_sequence))` 快速生成单序列脉冲初值；
      2. 运行完整连续推力优化（含偏拱点搜索 + `step=10s` 精算 + 轨迹历史），返回 `(selected_plan, opt_result)`，`optimization_scope="user_q"`。
    - **模式 A（全局最优）**：未指定 `q` 且 `optimize_mode in ("auto", "global")`：
      1. 若 `plan_result` 中已有 `feasible_q_sequences` 且含完整 `burns` 种子则直接复用；否则调用脉冲全序列扫描获取所有 `continuous_eligible` 候选 `q` 序列（按脉冲可行性 + 推进剂排序，受 `max_global_q_candidates` 保护）；
      2. 对全部候选 `q` 序列逐个运行快速连续推力优化（`final_step_override_s=60.0`, `include_orbit_history=False`，含按需偏拱点搜索）；
      3. 按 `constraints.py` 的 `continuous_candidate_rank_key` 选出**全局最优候选**；
      4. 仅对全局最优候选运行 `final_step=10s` + `include_orbit_history=True` 最终精算；
      5. 将所有候选的连续推力对比结果写入 `opt_result.q_sequence_evaluations`，设置 `selected_q_sequence`、`optimization_scope="global_all_q"`，返回 `(winning_plan, opt_result)`。

---

### 4. 门面导出、CLI 与打包配置

- **[MODIFY]** [__init__.py](file:///d:/Orbit/%E9%A3%9E%E8%A1%8C%E7%A8%8B%E5%BA%8F/stk11-plugin/engine/src/smart/services/maneuver_strategy/__init__.py) 与 [design_maneuver_strategy.py](file:///d:/Orbit/%E9%A3%9E%E8%A1%8C%E7%A8%8B%E5%BA%8F/stk11-plugin/engine/src/smart/services/design_maneuver_strategy.py)
  - 导出 `optimize_continuous_thrust_strategy`，同时保留原有 `plan_design_maneuver_strategy`、`find_feasible_q_sequences`、`optimize_continuous_thrust_model_parameters` 完全兼容。
- **[MODIFY]** [engine_cli.py](file:///d:/Orbit/%E9%A3%9E%E8%A1%8C%E7%A8%8B%E5%BA%8F/stk11-plugin/engine/engine_cli.py)
  - `_handle_maneuver_plan`：支持可选 `q_sequence` 字段覆盖；返回结果中 `summary.phase_diagnostics.feasible_q_sequences` 自动包含全部可能 `q` 序列。
  - `_handle_maneuver_optimize`：支持可选 `q_sequence`（指定 `q` 序列最优）与 `optimize_mode`（`"auto"` 默认全局最优 / `"global"` / `"user_q"` / `"single_plan"`），调用 `optimize_continuous_thrust_strategy`；保留全部既有返回字段，并新增 `selected_q_sequence`、`optimization_scope`、`q_sequence_evaluations`。
- **[MODIFY]** [smart_stk_engine.spec](file:///d:/Orbit/%E9%A3%9E%E8%A1%8C%E7%A8%8B%E5%BA%8F/stk11-plugin/engine/smart_stk_engine.spec)
  - 在 `hiddenimports` 中补入 `"smart.services.maneuver_strategy.constraints"`，确保 Win7 PyInstaller 打包不缺模块。

---

## 四、验证计划

1. **静态与语法检查**：
   - `D:\miniconda3\python.exe -m compileall -q stk11-plugin/engine/src stk11-plugin/engine/engine_cli.py`
2. **全量回归与新增专项自动化测试**（[test_engine_cli.py](file:///d:/Orbit/%E9%A3%9E%E8%A1%8C%E7%A8%8B%E5%BA%8F/stk11-plugin/engine/tests/test_engine_cli.py)）：
   - 运行 `D:\miniconda3\python.exe -m pytest stk11-plugin/engine/tests/test_engine_cli.py -v`，确保原有 8 项测试（含 F4 `< 8.0s` 性能门限）全部通过；
   - **新增测试 1（脉冲全 `q` 序列枚举 + RAAN-delta 防误杀）**：验证 F4 默认配置下 `maneuver_plan` 与 `maneuver_q_sequences` 均能输出全部可行 `q` 序列（包含 `[3,3,2,0]` 与 `[3,3,3,0]`），且开启 `ΔRAAN ∈ [-60.5°, -59.5°]` + `allow_off_apsis_burn=True` 时不再返回 0 个序列；
   - **新增测试 2（连续推力全局最优模式）**：不指定 `q` 序列调用 `maneuver_optimize` / `optimize_continuous_thrust_strategy`，验证 `optimization_scope == "global_all_q"`、`len(q_sequence_evaluations) >= 2`、选出燃料更少且 `hard_constraint_passed=True` 的全局最优 `q` 序列；
   - **新增测试 3（用户指定 `q` 序列最优模式）**：分别指定 `q_sequence=[3,3,2,0]` 和 `q_sequence=[3,3,3,0]`，验证 `optimization_scope == "user_q"`、`selected_q_sequence` 严格匹配指定序列、各项终端误差与硬约束全部达标，并对比两组 `q` 序列的推进剂消耗。

---

请确认以上方案是否符合您的预期？如有需要调整的细节（例如全局模式默认候选上限 `12`、或返回字段命名）请直接告知；若认可，回复确认后我将立即开始实施。
