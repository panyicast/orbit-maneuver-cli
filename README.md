# 变轨策略 CLI（独立运行版）

本目录为从 `stk11-plugin` 提取的**纯变轨策略与轨道计算 CLI 引擎**，不包含任何 STK 11 Plugin C# UI 文件、DLL 或构建缓存，并自带独立的 Python 3.8.10 运行环境（`.venv`）。

## 目录结构

- `.venv/`：独立的 Python 3.8.10 虚拟环境（依赖清单见 `requirements.txt`）
- `engine/engine_cli.py`：无头计算 CLI 入口（UTF-8 NDJSON 输入输出）
- `engine/src/smart/`：变轨策略、脉冲规划、连续推力优化、SPICE 与 STK `.e` 星历导出核心源码
- `engine/data/kernels/`：SPICE 星历与地球定向内核文件
- `engine/tests/test_engine_cli.py`：引擎 CLI 与端到端回归测试
- `engine/smart_stk_engine.spec`：PyInstaller 打包配置
- `presets/F4/`、`presets/GTO4A/`：超同步 5 次（`4A+1P`）与标准转移 4 次（`4A`）预设配置示例
- `scripts/build-engine.ps1`：本地独立引擎打包脚本（已指向当前目录 `.venv`）
- `run_cli.bat`：CLI 便捷启动脚本（自动清空 `PYTHONPATH` / `PYTHONHOME`）

## 环境依赖

```powershell
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

主要依赖（`requirements.txt`）：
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
- `maneuver_q_sequences`：筛选可行的变轨相位序列 `q`
- `maneuver_plan`：执行 V5.1 脉冲变轨策略规划
- `maneuver_optimize`：执行连续推力链参数优化（支持超同步 5 次与标准转移 4 次）与星历/Excel 导出；支持可选 `hpop_mode`（`"none"` / `"verify"` / `"refine"`）与 `hpop_config`
- `maneuver_hpop_verify`：在高精度 HPOP 动力学模型下对已有连续推力策略进行复算验算，输出 J2 与 HPOP 终端及逐次点火偏差对比（可选导出 `hpop_` 前缀轨迹与 STK `.e` 星历）
- `maneuver_hpop_refine`：在高精度 HPOP 动力学模型下对已有连续推力策略执行基准验算与差分修正微调（5 次超同步对齐 MV1~MV3 关机半长轴、MV4 近地点高度与倾角/经度联合微调及 MV5 近地点圆化；4 次标准转移对齐 MV1~MV2、MV3 经度闭合及 MV4 倾角/圆化），并输出微调前后对比及高精度轨迹文件
- `maneuver_export_xlsx`：将已有连续推力优化结果导出为 Excel
- `export_ephemeris`：根据轨道历史 CSV 导出指定历元的 STK `.e` 星历文件

### 4. HPOP 高精度动力学模型说明

HPOP 模型（`smart.services.maneuver_strategy.hpop_force_model`）零新增第三方依赖，包含：
- **地球非球形引力**：内嵌 EGM2008 4π 归一化系数（默认 8×8，最高支持 12×12），采用无奇点 Pines/Helmholtz 笛卡尔递推 + SPICE `J2000 <-> ITRF93` 高精度地球定向转换；
- **日月三体引力**：基于 SPICE `de440s.bsp` 精确星历（带可配置时间桶缓存）；
- **太阳光压（SRP）**：球面模型（默认 `srp_area_m2=20.0`、`srp_cr=1.0`），支持地球与月球圆柱地影判断；
- **大气阻力（可选）**：默认关闭（`drag_enabled=false`），开启后对 2000 km 以下计算共转指数大气阻力。

配置位于 `config["hpop"]`（或请求体 `hpop_config`），常用字段：`gravity_lmax`、`third_body_enabled`、`srp_enabled`、`srp_shadow_enabled`、`srp_area_m2`、`srp_cr`、`drag_enabled`、`drag_area_m2`、`drag_cd`、`body_cache_step_s`、`coast_rtol`、`coast_atol`。

> 注：发射窗口扫描功能已拆分至独立项目 `D:\Orbit\2.发射窗口CLI`，通过本 CLI 导出的 `full_orbit_history.csv` 与 `maneuver_strategy.json` 衔接调用。

## 运行单元测试

> 注意：由于工作目录包含中文路径，建议通过 `.venv\Scripts\python.exe -m pytest` 调用，并避免设置外部 `PYTHONPATH`。

```powershell
$env:PYTHONPATH = ""
$env:PYTHONHOME = ""
.\.venv\Scripts\python.exe -m pytest engine\tests\test_engine_cli.py -v
```
