# SMART Orbit Maneuver CLI & WebUI

<p align="center">
  <strong>面向地球同步轨道（GEO / 超同步 / 标准 GTO）的多脉冲与连续有限推力变轨策略规划、HPOP 高精度精修、在轨应急重规划与并行蒙特卡洛分析套件</strong>
</p>

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/Python-3.8%2B-3776AB?logo=python&logoColor=white" />
  <img alt="Astrodynamics" src="https://img.shields.io/badge/Dynamics-J2%20%7C%20HPOP%20(EGM2008%20%2B%20DE440s)-0EA5E9" />
  <img alt="SPICE" src="https://img.shields.io/badge/SPICE-ITRF93%20%2F%20IAU__EARTH%20%2F%20J2000-10B981" />
  <img alt="WebUI" src="https://img.shields.io/badge/WebUI-Zero--Dep%20HTTP%2FSSE-6366F1" />
  <img alt="STK" src="https://img.shields.io/badge/STK%2011.6-.e%20Ephemeris%20%26%20Astrogator-F59E0B" />
</p>

---

## 项目简介

`orbit-maneuver-cli` 是一套独立可运行的航天轨道变轨策略计算引擎与本地可视化工作台，同时支持：

- **无头 CLI 引擎（`engine/engine_cli.py`）**：基于 UTF-8 NDJSON 协议，支持单次 `--request-file` 与常驻 `--serve` 两种模式，便于集成到自动化流水线、桌面客户端或外部任务系统。
- **零第三方依赖本地 WebUI（`webui/server.py`）**：基于 Python 标准库 `http.server` + SSE 实时进度流与原生 ES Modules 前端，开箱提供参数配置、3D/2D 轨道可视化、HPOP 验算精修、在轨应急重规划、蒙特卡洛打靶与星历/Excel 导出中心。

---

## 核心特性

| 能力域 | 核心内容 |
| --- | --- |
| **多格式初始状态注入** | 支持开普勒根数（`a/e` 或 `Hp/Ha`、`λΩ/RAAN`、`M/ν`）、J2000 笛卡尔矢量、ECEF/ITRF93 笛卡尔矢量与双行根数 TLE（SPICE SGP4 + IAU-76/FK5 TEME→J2000） |
| **通用 N 次变轨与相位规划** | 覆盖超同步转移（`supersync_5burn` / `supersync_na1p`，`N=3..8`）与标准转移（`standard_4burn` / `standard_na`，`N=2..8`）；自动搜索可行相位圈数 `q` 序列并执行全局多 `q` 连续推力竞争 |
| **三种推力姿态控制律** | 支持局部水平面偏航（`local_horizontal_yaw`）、惯性定向（`inertial_fixed`，支持中点/点火锚定）、VNC 常值偏航（`vnc_fixed`），并支持按点火序号混配 |
| **HPOP 高精度动力学与精修** | 纯 NumPy + SPICE 实现 EGM2008（默认 8×8，最高 12×12）、DE440s 日月三体、球面太阳光压+地月影、可选大气阻力；支持 `ITRF93 → IAU_EARTH → GMST` 分级地球定向回退、终端 RAAN 偏拱点闭环与赤道圆化修圆（`NA+1Trim`） |
| **在轨应急重规划** | 支持 `early_cutoff`（提前关机）、`thrust_degradation`（推力降级）、`missed_burn`（漏点）及任务中途任意状态（`current_state`）续算，可选 HPOP 精修与测控经度窗口重设 |
| **并行蒙特卡洛打靶** | 支持 HPOP / J2 动力学、开环定时与闭环 ΔV / 半长轴关机模式、5 类偏差源、确定性随机种子、3σ / P99 推进剂余量建议及多进程并行加速 |
| **工程交付导出** | 输出精确 J2000 → 地固系（`Fixed`）或 `J2000` STK 11.6 `.e` 星历、全轨道历史 CSV（UTF-8 BOM）、`maneuver_strategy.json`、Astrogator 机动描述与工程策略 Excel（`.xlsx`） |

---

## 系统架构

```mermaid
flowchart LR
    UI["本地 WebUI<br/>webui/static (3D/2D + SSE)"] -->|HTTP / SSE| SRV["WebUI 桥接服务<br/>webui/server.py"]
    CLIUser["脚本 / 外部系统"] -->|NDJSON stdin/file| CLI["无头计算 CLI<br/>engine/engine_cli.py"]
    SRV -->|持久 --serve 管道| CLI

    CLI --> Core["smart.services.maneuver_strategy"]
    Core --> Init["多格式初轨解析<br/>initial_state.py"]
    Core --> Plan["脉冲/连续推力优化<br/>V5.1 + Global-Q + NA+1Trim"]
    Core --> HPOP["HPOP 动力学与精修<br/>EGM2008 + DE440s + SRP"]
    Core --> Replan["在轨应急重规划<br/>contingency_replanner.py"]
    Core --> MC["并行蒙特卡洛<br/>monte_carlo.py"]
    Core --> Exp["STK .e / CSV / Excel 导出<br/>stk_ephemeris.py & exporters.py"]

    SPICE["SPICE 内核<br/>de440s.bsp / bpc / tls / tpc"] --> HPOP
    SPICE --> Exp
```

---

## 快速开始

### 1. 克隆仓库并准备 Python 环境

推荐使用 Python 3.8+（项目默认验证环境为 Python 3.8.10，依赖仅 5 个核心包）：

```bash
git clone https://github.com/panyicast/orbit-maneuver-cli.git
cd orbit-maneuver-cli

# 创建并安装虚拟环境依赖（Windows）
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt

# Linux / macOS
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

主要依赖（`requirements.txt`）：`numpy==1.24.4`、`scipy==1.10.1`、`spiceypy==6.0.0`、`pytest==7.4.4`、`pyinstaller==5.13.2`。

### 2. 下载并校验 SPICE 二进制内核

小体积文本内核（`naif0012.tls`、`pck00011.tpc`、`earth_assoc_itrf93.tf`）已随仓库提供；大体积二进制内核（`de440s.bsp`、`earth_latest_high_prec.bpc`）不纳入 Git 追踪，需按需下载（自动执行 SHA-256 与 DAF 二进制头完整性校验）：

```powershell
# Windows
.venv\Scripts\python.exe scripts\download_kernels.py               # 下载缺失的二进制内核
.venv\Scripts\python.exe scripts\download_kernels.py --verify-only # 仅校验本地内核完整性
.venv\Scripts\python.exe scripts\download_kernels.py --force       # 刷新最新滚动 EOP (.bpc) 内核
```

```bash
# Linux / macOS
.venv/bin/python scripts/download_kernels.py
```

### 3. 启动本地 WebUI（推荐）

**Windows 一键启动：**

```powershell
.\run_webui.bat
# 自定义监听端口：
.\run_webui.bat --port 8899
```

**跨平台命令行启动：**

```bash
.venv/bin/python webui/server.py --host 127.0.0.1 --port 8765
```

启动后访问 `http://127.0.0.1:8765/`。

### 4. 无头 CLI 调用

**单次请求文件模式：**

```powershell
.\run_cli.bat --request-file request.json
```

`request.json` 示例：

```json
{"command": "health", "payload": {}}
```

**常驻 NDJSON 服务模式（`--serve`）：**

```powershell
.\run_cli.bat --serve
```

每行输入一条 UTF-8 JSON 请求，标准输出逐行返回 `{"type": "progress", ...}` 与 `{"type": "result", "ok": true, "data": ...}`；诊断日志全部输出至 `stderr`。发送 `{"command": "shutdown", "payload": {}}` 可优雅退出。

---

## 本地 WebUI 工作台

WebUI 面向工程全流程划分 6 大工作模块，默认按**北京时间（UTC+8）**录入历元并自动换算 UTC，支持预设切换（`F4 超同步 4A+1P` / `GTO4A 标准转移 4A` / `引擎默认`）与原始 JSON 导入导出：

| 模块 | 功能说明 |
| --- | --- |
| **参数配置** | 分层管理初始轨道（4 种格式切换）、目标轨与 RAAN 窗口、发动机与姿态律、测控经度窗口及 V5.1 底层求解超参，支持关键词检索与核心/全部折叠 |
| **策略规划与优化** | 筛选可行 `q` 序列、V5.1 脉冲规划、全局连续推力优化；实时渲染 3D 交互地球轨道视图、2D 星下点轨迹（含逐次点火弧段与经度走廊）、轨道根数演化曲线与结构化失败诊断日志 |
| **HPOP 验算与精修** | 一键对连续推力策略执行 HPOP 验算或差分修正精修，展示 J2 vs HPOP 偏差对比、地球固连系标识（`ITRF93` / `IAU_EARTH`）与收敛曲线 |
| **在轨应急重规划** | 模拟提前关机 / 推力降级 / 漏点或注入任意在轨状态续算，支持自定义重规划测控经度窗口与新旧策略对比 |
| **蒙特卡洛打靶** | 配置 5 类偏差源、开环/闭环关机模式与样本数，展示终端误差分布直方图、散点包络、硬约束通过率与 3σ/P99 推进剂余量建议 |
| **星历与导出中心** | 基于轨道历史 CSV 独立重导 `Fixed` / `J2000` STK `.e` 星历、导出工程策略 Excel、浏览历史运行记录与查看 SPICE/HPOP 环境诊断 |

---

## CLI 命令参考

| 命令 | 说明 |
| --- | --- |
| `health` | 检测 Python / NumPy / SciPy / SPICE / HPOP 环境与内核路径 |
| `defaults` | 返回默认任务配置及 `F4` / `GTO4A` 预设配置 |
| `maneuver_q_sequences` | 筛选可行变轨相位序列 `q`（支持超同步与标准转移） |
| `maneuver_plan` | 执行 V5.1 脉冲变轨策略规划 |
| `maneuver_optimize` | 执行连续推力链参数优化，可选衔接 HPOP 验算/精修并导出轨迹、JSON、Excel 与 STK `.e` |
| `maneuver_hpop_verify` | 在高精度 HPOP 模型下复算验算已有连续推力策略 |
| `maneuver_hpop_refine` | 在 HPOP 模型下执行差分修正精修（含 RAAN 偏拱点闭环与 `NA+1Trim` 赤道修圆） |
| `maneuver_replan` | 故障（提前关机/推力降级/漏点）或在轨中途状态应急重规划 |
| `maneuver_monte_carlo` | 并行蒙特卡洛打靶、误差包络统计、推进剂余量建议与样本 CSV 导出 |
| `maneuver_export_xlsx` | 将已有连续推力结果导出为工程策略 Excel（`.xlsx`） |
| `export_ephemeris` | 从轨道历史 CSV 导出指定历元与坐标系（`Fixed` / `J2000`）的 STK `.e` 星历 |

<details>
<summary><strong>点击展开：典型 CLI JSON 请求示例（连续推力优化 / 应急重规划 / 蒙特卡洛）</strong></summary>

#### 1. 连续推力优化 + HPOP 精修（`maneuver_optimize`）

```json
{
  "command": "maneuver_optimize",
  "payload": {
    "config": { "...": "可从 defaults 或 presets/F4/design_maneuver_strategy.json 获取" },
    "mission_mode": "auto",
    "optimize_mode": "global_q",
    "hpop_mode": "refine",
    "coordinate_system": "Fixed",
    "satellite_name": "SMART_Sat",
    "export_xlsx": true,
    "output_dir": "./out_opt"
  }
}
```

#### 2. 在轨应急重规划（`maneuver_replan`）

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

> 亦支持 `"type": "thrust_degradation"`（`thrust_scale`、`persist_remaining`）、`"type": "missed_burn"`（`min_delay_revs`），或直接传入 `"current_state"` + `"remaining_mass_kg"` 进行中途续算。

#### 3. 并行蒙特卡洛打靶（`maneuver_monte_carlo`）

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

</details>

---

## 目录结构

```text
orbit-maneuver-cli/
├── engine/
│   ├── engine_cli.py                      # 无头计算 CLI 主入口（NDJSON / --serve）
│   ├── smart_stk_engine.spec              # PyInstaller 独立可执行打包配置
│   ├── data/kernels/                      # SPICE 文本内核及按需下载的二进制内核
│   ├── src/smart/
│   │   ├── constants.py                   # WGS-84 地球物理常数单一真源
│   │   ├── runtime_paths.py               # 源码/PyInstaller 路径解析与中文路径兼容
│   │   └── services/
│   │       ├── earth_orientation.py       # 地球定向（ITRF93 / IAU_EARTH / GMST）
│   │       ├── spice_service.py           # SPICE 内核管理（中文路径安全加载）
│   │       ├── stk_ephemeris.py           # STK 11.6 .e 星历读写与精确地固系转换
│   │       ├── thrust_direction.py        # 三类推力姿态控制律
│   │       └── maneuver_strategy/         # 脉冲规划、连续推力、HPOP、重规划、蒙特卡洛与导出
│   └── tests/
│       ├── test_engine_cli.py             # CLI 核心链路回归测试
│       ├── test_upgrade_features.py       # 六大增强能力端到端测试
│       ├── test_high_severity_fixes.py    # Fixed 星历精度、BOM 与 WebUI 沙箱安全测试
│       └── test_medium_severity_fixes.py  # 物理常数、LRU 缓存、HTTP/SSE 限流与 XSS 守卫测试
├── webui/
│   ├── server.py                          # 零依赖 HTTP/SSE 本地服务与引擎进程桥接
│   └── static/                            # 原生前端（app.js / config_editor.js / orbit3d.js / charts.js 等）
├── presets/
│   ├── F4/                                # 超同步 5 次（4A+1P）预设配置
│   └── GTO4A/                             # 标准转移 4 次（4A）预设配置
├── scripts/
│   ├── download_kernels.py                # SPICE 二进制内核按需下载与完整性校验
│   └── build-engine.ps1                   # PyInstaller 本地引擎打包脚本
├── docs/                                  # 设计规划文档
├── requirements.txt                       # Python 依赖清单
├── run_cli.bat                            # Windows CLI 启动脚本
└── run_webui.bat                          # Windows WebUI 启动脚本
```

---

## 单元测试与独立打包

### 运行测试套件

> 注意：在 Windows 中文路径下运行测试时，建议清空外部 `PYTHONPATH` / `PYTHONHOME` 并直接使用 `.venv` 解释器。

```powershell
$env:PYTHONPATH = ""
$env:PYTHONHOME = ""

# 快速核心安全与稳定性测试（约 2 秒）
.\.venv\Scripts\python.exe -m pytest engine\tests\test_high_severity_fixes.py engine\tests\test_medium_severity_fixes.py -v

# 全量回归测试（含 HPOP 精修、重规划与并行蒙特卡洛）
.\.venv\Scripts\python.exe -m pytest engine\tests -v
```

### PyInstaller 打包独立引擎

```powershell
.\scripts\build-engine.ps1
```

---

## 工程安全与稳定性说明

- **WebUI 命令与路径沙箱**：`webui/server.py` 强制校验命令白名单（拦截 `shutdown` 与未授权命令），基于 `os.path.commonpath` 防止兄弟目录前缀绕过，写入严格限定在 `webui/runs/` 内，读取/下载限定在 `webui/runs/` 与 `presets/` 内；并配置请求体大小上限（`32 MiB`）、采样点数上限（`20000`）及 RFC 5987 安全下载头。
- **前端防 XSS**：所有后端消息、表单属性与路径渲染均使用 `textContent` 或统一 `escHtml()` 完整转义。
- **常驻服务内存与子进程管理**：HPOP 旋转矩阵与日月几何缓存采用定长 `@lru_cache`，引擎重启/退出时确保子进程 `wait`/`kill` 回收并关闭管道。
- **物理常数单一真源**：WGS-84 地球半径（`6378.137 km`）、扁率（`1 / 298.257223563`）、引力常数与地球自转角速度统一维护于 `engine/src/smart/constants.py`，避免跨模块基准漂移。
- **中文路径兼容**：CSPICE 内核加载与 `run_cli.bat` / `run_webui.bat` 均针对 Windows 非 ASCII 路径做了安全隔离处理。
