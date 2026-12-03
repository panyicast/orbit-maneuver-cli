# 变轨策略 CLI & 本地 WebUI（独立运行版）

本目录为从 `stk11-plugin` 提取并持续升级的**变轨策略与轨道计算 CLI 引擎及本地 WebUI 工作台**，不包含任何 STK 11 Plugin C# UI 文件、DLL 或构建缓存，并自带独立的 Python 3.8.10 运行环境（`.venv`）。

## 目录结构

- `.venv/`：独立的 Python 3.8.10 虚拟环境（依赖清单见 `requirements.txt`）
- `engine/engine_cli.py`：无头计算 CLI 入口（UTF-8 NDJSON 输入输出）
- `engine/src/smart/`：变轨策略、多格式初始状态、三类推力姿态控制律、通用 N 次点火、HPOP 高精度动力学与全约束闭合、在轨应急重规划、并行蒙特卡洛打靶、SPICE 与 STK `.e` 星历导出核心源码
- `engine/data/kernels/`：SPICE 星历与地球定向内核文件（大体积二进制内核按需下载）
- `engine/tests/test_engine_cli.py`：原始引擎 CLI 回归测试（18 项）
- `engine/tests/test_upgrade_features.py`：六大升级能力全链路测试
- `engine/tests/test_high_severity_fixes.py`：Fixed 星历精度、BOM 与 WebUI 路径/命令安全测试
- `engine/tests/test_medium_severity_fixes.py`：物理常数统一、HPOP 缓存上限、WebUI HTTP/SSE 限流、蒙特卡洛异常与前端 XSS 防护测试
- `engine/smart_stk_engine.spec`：PyInstaller 打包配置
- `webui/`：零第三方依赖本地 WebUI 服务（`webui/server.py`）与前端交互界面（`webui/static/`，支持参数配置、3D/2D 轨道可视化、SSE 实时进度、HPOP、在轨重规划、蒙特卡洛打靶与星历/Excel 导出）
- `presets/F4/`、`presets/GTO4A/`：超同步 5 次（`4A+1P`）与标准转移 4 次（`4A`）预设配置示例
- `scripts/download_kernels.py`：SPICE 二进制星历/地球定向内核按需下载与完整性校验脚本
- `scripts/build-engine.ps1`：本地独立引擎打包脚本（已指向当前目录 `.venv`）
- `run_cli.bat`：CLI 便捷启动脚本（自动清空 `PYTHONPATH` / `PYTHONHOME`）
- `run_webui.bat`：本地 WebUI 一键启动脚本（默认监听 `http://127.0.0.1:8765/`）

## 环境依赖与 SPICE 内核准备

```powershell
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

小体积文本内核（`naif0012.tls`、`pck00011.tpc`、`earth_assoc_itrf93.tf`）已随仓库提供；大体积二进制内核（`de440s.bsp`、`earth_latest_high_prec.bpc`）默认不纳入 Git 追踪，可通过脚本按需下载并校验：

```powershell
.venv\Scripts\python.exe scripts\download_kernels.py               # 下载缺失的二进制内核
.venv\Scripts\python.exe scripts\download_kernels.py --verify-only # 仅校验本地内核完整性
.venv\Scripts\python.exe scripts\download_kernels.py --force       # 强制刷新最新滚动 EOP 内核
```

## 本地 WebUI 启动方式

直接双击或命令行运行 `run_webui.bat`（支持传入 `--host`、`--port` 覆盖默认绑定地址）：

```powershell
.\run_webui.bat
# 或自定义端口：
.\run_webui.bat --port 8899
```

启动后在浏览器访问 `http://127.0.0.1:8765/`。WebUI 后端内置常驻 `engine_cli.py --serve` 桥接与 SSE 实时进度流，并限定文件读写与下载沙箱在 `webui/runs/`（以及只读 `presets/`）范围内。

主要依赖（`requirements.txt`，零新增第三方包）：
- `numpy==1.24.4`
- `scipy==1.10.1`
- `spiceypy==6.0.0`
- `pytest==7.4.4`
- `pyinstaller==5.13.2`

## CLI 使用方式

### 1. 通过请求文件运行（单次请求）

```powershell
.\run_cli.bat --request-file request.json
```

`request.json` 示例（如健康检查）：

```json
{"command": "health", "payload": {}}
```

### 2. 通过标准输入流运行（常驻 `--serve` 模式）

```powershell
.\run_cli.bat --serve
```

每行输入一条 JSON 请求（UTF-8），程序逐行输出 `type: "progress"` 或 `type: "result"` 的 NDJSON 响应；发送 `{"command": "shutdown", "payload": {}}` 退出。

### 3. 支持的 CLI 命令

- `health`：检查 Python 版本、NumPy/SciPy/SPICE/HPOP 状态与内核路径
- `defaults`：获取默认配置与 F4 / GTO4A 预设配置
- `maneuver_q_sequences`：筛选可行的变轨相位序列 `q`（支持超同步 `supersync_5burn`/`supersync_na1p` 与标准转移 `standard_4burn`/`standard_na`）
- `maneuver_plan`：执行 V5.1 脉冲变轨策略规划
- `maneuver_optimize`：执行连续推力链参数优化与轨迹/Excel/STK `.e` 导出；支持：
  - `mission_mode`：`"auto"` / `"supersync_5burn"` / `"supersync_na1p"`（`N=3..8`）/ `"standard_4burn"` / `"standard_na"`（`N=2..8`）
  - `hpop_mode`：`"none"` / `"verify"` / `"refine"`，及 `hpop_config`
  - `coordinate_system`：STK `.e` 星历坐标系 `"Fixed"`（默认）或 `"J2000"`
- `maneuver_hpop_verify`：在高精度 HPOP 动力学模型下对已有连续推力策略进行复算验算，输出 J2 与 HPOP 终端及逐次点火偏差对比、地球固连系状态（`ITRF93` / `IAU_EARTH`）与经度窗口诊断
- `maneuver_hpop_refine`：在高精度 HPOP 动力学模型下执行基准验算与差分修正微调（含 RAAN / ΔRAAN 偏拱点闭环与赤道圆化 `NA+1Trim` 闭环），输出微调前后对比及高精度轨迹文件
- `maneuver_replan`：在轨异常与任务中途重规划（支持 `early_cutoff` 提前关机、`thrust_degradation` 推力降级、`missed_burn` 漏点，或任意时刻 `current_state` 续算，并可选 HPOP 精修）
- `maneuver_monte_carlo`：并行蒙特卡洛打靶与误差包络分析（支持 HPOP / J2、开环定时与闭环 ΔV / 半长轴关机、5 类随机偏差源、确定性随机种子、统计包络、3σ/P99 推进剂余量建议与 CSV 导出）
- `maneuver_export_xlsx`：将已有连续推力优化结果导出为 Excel
- `export_ephemeris`：根据轨道历史 CSV 导出指定历元及坐标系（`"Fixed"` / `"J2000"`）的 STK `.e` 星历文件

## 六大核心增强能力说明

### 1. 多格式初始轨道注入（`initial.state_input_type`）

- `"keplerian"`（默认）：支持 `a_km`/`e` 或 `hp_km`/`ha_km`、`lon_node_deg` 或 `raan_deg`、`mean_anomaly_deg` 或 `true_anomaly_deg`
- `"cartesian_j2000"`：输入 `r_km: [rx, ry, rz]` 与 `v_km_s: [vx, vy, vz]`（亦支持 `r_m`/`v_m_s`）
- `"cartesian_ecef"`：输入 `r_ecef_km`/`v_ecef_km_s`（或 `r_km`/`v_km_s`，ITRF93/ECEF 经 SPICE 自动转 J2000）
- `"tle"`：输入 `tle_line1`、`tle_line2`（通过 SPICE SGP4 外推至 `t0_epoch` 并执行 IAU-76/FK5 TEME→J2000 精确旋转）

### 2. 三种推力姿态控制律（`engine.attitude_mode`）

- `"local_horizontal_yaw"`（默认）：局部水平面偏航跟踪
- `"inertial_fixed"`：惯性定向推力，支持 `engine.inertial_anchor`（`"midpoint"` 燃烧中点锚定，默认；或 `"ignition"` 点火时刻锚定）
- `"vnc_fixed"`：VNC 速度坐标系常值偏航/俯仰跟踪
- 支持 `engine.per_burn_attitude_modes`（如 `{"1": "local_horizontal_yaw", "4": "inertial_fixed"}`）按点火序号混配，并自动导出至 `maneuver_strategy.json`、`astrogator_burns` 与 Excel

### 3. HPOP 全约束闭合与多坐标系 `.e` 星历

- HPOP 模型（`smart.services.maneuver_strategy.hpop_force_model`）包含 EGM2008（默认 8×8，最高 12×12）非球形引力、SPICE `de440s.bsp` 日月三体引力、球面太阳光压+地月影、可选大气阻力
- 地球定向支持 `ITRF93 -> IAU_EARTH -> GMST` 自动分级回退（超 2026-08 等未来历元不中断），并在报告 `comparison.earth_fixed_frame` 中显式标注实际坐标系
- `refine_continuous_thrust_in_hpop` 新增 RAAN / ΔRAAN 偏拱点割线闭环及逐次点火经度窗口安全裕度诊断
- `coordinate_system` 支持 `"Fixed"` 与 `"J2000"` STK `.e` 星历输出

### 4. 通用 N 次点火与赤道圆化修圆（`NA+1Trim`）

- `supersync_na1p`：支持任意 `(N-1)A+1P`（`N=3..8`），自动 q 序列相链搜索与全局竞争
- `standard_na`：支持任意 `NA`（`N=2..8`），保持 `supersync_5burn`（`N=5`）与 `standard_4burn`（`N=4`）100% 向后兼容
- `standard_transfer.allow_equatorial_trim_burn`（默认 `false`）：对 `i_target ≈ 0°` 偏拱点降倾角场景，若末次主点火后偏心率超过 `equatorial_trim_e_threshold`（默认 `3e-3`），自动在 `|r| == a_target` 交点追加短时惯性定向修圆脉冲（`NA+1Trim`），将 J2 与 HPOP 终端偏心率收敛至 `< 1e-3`

### 5. 在轨应急重规划（`maneuver_replan`）

故障重规划示例（MV2 提前关机至 60% 推力时长，HPOP 精修）：

```json
{
  "command": "maneuver_replan",
  "payload": {
    "config": { "...": "原始任务配置" },
    "continuous_result": { "...": "基准连续推力结果" },
    "fault": {
      "type": "early_cutoff",
      "burn_index": 2,
      "actual_duration_ratio": 0.6
    },
    "dynamics": "hpop",
    "hpop_mode": "refine",
    "output_dir": "./out_replan"
  }
}
```

亦支持 `"type": "thrust_degradation"`（`thrust_scale`、`persist_remaining`）、`"type": "missed_burn"`（`min_delay_revs`），以及直接传入 `"current_state"`（任意 4 种初始状态格式）+ `"remaining_mass_kg"` 进行任务中途续算。

### 6. 并行蒙特卡洛打靶（`maneuver_monte_carlo`）

```json
{
  "command": "maneuver_monte_carlo",
  "payload": {
    "config": { "...": "任务配置" },
    "continuous_result": { "...": "标称连续推力结果" },
    "num_samples": 100,
    "dynamics": "hpop",
    "guidance_mode": "closed_loop_dv",
    "seed": 42,
    "workers": 4,
    "dispersions": {
      "distribution": "normal",
      "main_thrust_rel_1sigma": 0.01,
      "main_isp_rel_1sigma": 0.005,
      "yaw_1sigma_deg": 0.2,
      "pitch_1sigma_deg": 0.2,
      "burn_start_1sigma_s": 1.0,
      "burn_duration_1sigma_s": 0.5
    },
    "output_dir": "./out_mc"
  }
}
```

> 注：发射窗口扫描功能已拆分至独立项目 `D:\Orbit\2.发射窗口CLI`，通过本 CLI 导出的 `full_orbit_history.csv` 与 `maneuver_strategy.json` 衔接调用。

## 运行单元测试

> 注意：由于工作目录包含中文路径，建议通过 `.venv\Scripts\python.exe -m pytest` 调用，并避免设置外部 `PYTHONPATH`。

```powershell
$env:PYTHONPATH = ""
$env:PYTHONHOME = ""
.\.venv\Scripts\python.exe -m pytest engine\tests -v
```
