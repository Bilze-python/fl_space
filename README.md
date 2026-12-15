# SpaceFL — 太空联邦学习研究框架

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue)](https://python.org)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)
[![Ruff](https://img.shields.io/badge/Linting-Ruff-ok)](https://github.com/astral-sh/ruff)

模块化、可扩展的开源框架，用于研究太空联邦学习（Space Federated Learning）中的**轨道环境模拟**、**星地/星间通信**与 **FL 算法对比实验**。

> **v0.2 更新**：平台升级为面向科研的「太空联邦学习科研智能平台」——内置期刊文献知识库（PDF 全文解析 +
> 中文检索 + AI 精读）、前沿情报雷达（arXiv / 航天 RSS 主动抓取）与研究智能体（自然语言指令 → 实验计划 →
> 批量执行 → 带文献引用的结果解读）。详见 [科研智能平台（v1）](#科研智能平台v1)。

## 在线演示（公网作品链接）

- **主链接（Render 免费 Web Service）**：**https://spacefl-research-agent.onrender.com**
  （访问账号 `spaceTS` / `11451467`；只读演示模式；首次打开约 30–60 秒冷启动）
- **备用入口（Hugging Face 免费静态 Space）**：**https://bilzepython-spacefl-agent-demo.static.hf.space**
  （固定域名跳转页，引导到 Render 主站）
- 可体验：文献检索 / AI 精读 / 知识库问答、前沿情报、自然语言实验计划与实验档案结果解读
- 说明：未登录访问会跳转登录页，API 返回 401；登录后研究助手使用服务端 DeepSeek（失败回退离线规则引擎），
  公网调用无限额；演示数据和配置保持只读，真实训练可在本地完整版执行。
- 部署方式与保活说明：[`deploy/README.md`](deploy/README.md)；
  链接与稳定性说明：[`docs/COMPETITION_LINK.md`](docs/COMPETITION_LINK.md)；
  Render/HF 部署步骤：[`docs/RENDER_DEPLOY.md`](docs/RENDER_DEPLOY.md)；
  实验数据可靠性分析：[`docs/analysis/SIMULATION_RELIABILITY_ANALYSIS.md`](docs/analysis/SIMULATION_RELIABILITY_ANALYSIS.md)

---

## 特性

| 特性 | 说明 |
|------|------|
| 📚 **期刊文献知识库** | PDF/Markdown 自动解析、分块、BM25 中文全文检索、AI 精读与带页码引用的知识库问答 |
| 📡 **前沿情报雷达** | 主动抓取 arXiv 空间联邦学习论文与太空日报/SpaceNews/NASA 资讯，按研究目标相关度重排并可一键归档 |
| ✦ **研究智能体** | 自然语言驱动：生成实验计划、评审设计、后台批量执行、结果解读与文献对照（无 Key 时离线规则兜底） |
| 🛰️ **双轨道后端** | Kepler 二体近似（极速） / Skyfield SGP4 + JPL DE421（高精度） |
| 📡 **接触矩阵通信模型** | 地面站-卫星接触窗口 + ISL 星间链路 |
| 🧠 **3 种 FL 算法** | FedAvg / FedProx / FedBuff，可插拔架构 |
| 🔗 **FedLEO 去中心化** | 分层聚合 + 离散卸载，消除地面站瓶颈 (Zhai 2024) |
| ⏱️ **可插拔时间模型** | SlotTimeModel / PhysicsTimeModel (FLOPs/带宽驱动) |
| 📊 **4 种数据集** | MNIST / Fashion-MNIST / CIFAR-10 / **FEMNIST** (writer-level non-IID) |
| 🖥️ **专用终端 + 控制面板** | `fls` CLI 全命令 + 交互式 PySimpleGUI 面板 |
| 📈 **标准化输出** | 准确率曲线、热力图、接触统计、轨道可视化、JSON 记录 |

---

## 架构

```
fl_space/
├── environment/      # 环境模拟层 — 天体、大气、地面站、坐标工具
├── orbit/            # 轨道力学层 — Kepler/SGP4 双后端、可见性判断
├── simulator/        # 模拟器层 — 接触矩阵、主模拟引擎
├── mission/          # 航天任务层 — 火箭、载荷、卫星设计、部署与低阶物理
├── fl/               # FL 核心层 — 算法、服务器、Runner、时间模型、FEMNIST 加载器
│   ├── algorithms/   # FedAvg / FedProx / FedBuff
│   ├── server.py     # 联邦服务器 (FedAvg/FedProx/FedBuff)
│   ├── runner.py     # 实验编排器
│   ├── config.py     # 数据集预设 & 超参数
│   ├── models.py     # MLP / SimpleCNN
│   └── femnist_loader.py  # FEMNIST writer-level 加载器
└── fedleo/           # FedLEO 去中心化算法 — 卸载规划器、分层聚合、合规声明
```

### 航天任务扩展

`fl_space.mission` 提供面向早期研究和开放式模拟的发射部署基础：

- 用 `LaunchVehicle` / `RocketStage` 表示多级火箭；
- 用 `SatelliteDesign` / `VisualAppearance` 分离卫星物理参数和自定义外观；
- 用 `MissionSimulator` 输出倒计时、上升、入轨、部署和失败事件；
- 部署成功后直接返回现有 `KeplerOrbit`，可继续接入可见性、ISL 和 FL 时序；
- `fl_space.integrations.spacex_api` 以只读方式读取 `r-spacex/SpaceX-API` 目录数据。

```bash
python examples/mission_deployment_demo.py
```

该层是 `first_order` 研究模型，不代表真实 SpaceX 运载火箭性能或飞行认证结果。
设计边界和扩展路线见 [`docs/SPACE_MISSION_FRAMEWORK.md`](docs/SPACE_MISSION_FRAMEWORK.md)。

### 独立局部星簇实验

`fl_space.local_cluster` 是与主训练隔离的局部星簇实验模块。它支持论文
arXiv:2511.19468v2 中的 81 星、650 km、1 km 星簇半径、10 cm 口径、5 km
光链路、24 路 DWDM 和并行链路等参数，并输出链路预算、训练/聚合时延、样本吞吐
以及 `local_cluster_profile_v1`。该 profile 只有在调用全局 FedLEO 时显式传入才会
生效，默认不会改变既有全局实验参数。

```python
from fl_space.local_cluster import LocalClusterConfig, OpticalLinkConfig, run_local_cluster

result = run_local_cluster(
    LocalClusterConfig.paper_reference(link=OpticalLinkConfig(parallel_links=4))
)
profile = result.to_federated_profile()
```

Web 控制台的“局部星簇”页面对应 `/api/local-cluster/run`。保留默认 81 星基准，
可选择“4 星 · AsterMind”或调用 `LocalClusterConfig.astermind_reference()`。
四星预设结合[光终端预算](https://arxiv.org/html/2611.35599v1#S4.SS4)和 Ring600 单向速率上限，
假设链路等长且已捕获，分别估算逐跳传播与序列化耗时。可导出配置和结果、导入重算。
上述指标使用解析式联邦学习负载，不能据此推断训练准确率。

**双后端设计：**
| 后端 | 精度 | 依赖 | 适用场景 |
|------|------|------|---------|
| `kepler` (默认) | 二体近似 | 仅 numpy | 快速原型、概念验证 |
| `skyfield` | SGP4 + JPL DE421 | `pip install skyfield` | 高精度研究、真实任务规划 |

---

## 快速开始

### Windows 11 一键启动

源码用户优先双击项目根目录的 `start_spacefl.bat`。首次启动会自动创建项目专用 Python 虚拟环境、安装 Web 依赖和 Cesium/D3 前端资源，然后打开浏览器中的三维演示；后续启动通常只需再次双击。首次准备环境需要联网，并要求 Windows 11 已安装 Python 3.9+ 和 Node.js LTS；如果系统提供 `winget`，启动器会在缺少它们时尝试自动安装。

需要使用交互式实验控制台时，双击 `control_panel.bat`，它会复用同一个项目环境。服务日志保存在 `venv\spacefl-web.out.log` 和 `venv\spacefl-web.err.log`；默认端口 `8700` 被占用时，启动器会自动选择 `8701` 到 `8710` 中的空闲端口。

```bash
git clone git@github.com:Bilze-python/fl_space.git
cd fl_space
pip install -e .                    # 开发模式安装
pip install -e ".[skyfield]"        # 含 Skyfield 高精度后端
pip install datasets                # FEMNIST 数据集支持
```

### 5 分钟示例

```python
from fl_space.environment import CelestialBody, create_default_network
from fl_space.orbit import KeplerOrbit, create_circular_orbit
from fl_space.simulator import OrbitSimulator

# 创建地球 + 3颗卫星 + 7个地面站
earth = CelestialBody.earth()
gss = create_default_network(7)
orbits = [create_circular_orbit(500, 53, 0, i * 120, earth) for i in range(3)]

sim = OrbitSimulator(
    body=earth,
    orbits=orbits,
    ground_stations=gss,
    duration_hours=24,
)
print(f"接触率: {sim.contact_rate:.1%}")
```

### 专用终端 (CLI)

```bash
# 查看所有命令
python -m fl_space.cli --help

# 切换数据集
python -m fl_space.cli tune dataset femnist

# 运行 FL 实验 (FedAvg/FedProx/FedBuff)
python -m fl_space.cli run train --algorithm fedprox --mu 0.05 --rounds 100

# 运行分组交付驱动的同步与缓冲聚合对照
python -m fl_space.cli run delivery

# 运行 FedLEO 去中心化实验 (自动对比 FedAvg 基线)
python -m fl_space.cli run fedleo --planes 3 --sats-per-plane 5 --rounds 30

# 三算法对比
python examples/compare_all_three.py --dataset femnist --sats 50
```

[交付驱动实验说明](docs/DELIVERY_DRIVEN_FL.md)

### 控制面板

```bash
python control_panel.py
# → 交互式菜单：调参面板 / FL训练 / FedLEO实验 / 数据分析
```

---

## 科研智能平台（v1）

在原有可视化实验台之上，v1 增加了面向科研工作流的三个核心能力，构成
「研究目标 → 文献依据 → 实验计划 → 批量执行 → 结果解读」的研究闭环：

| 模块 | 能力 | 入口 |
|------|------|------|
| 📚 期刊文献知识库 | 扫描/导入 PDF、Markdown；pypdf 全文解析、分块与 BM25 中文全文检索；单篇 AI 精读；带页码引用的知识库问答 | 顶部导航「文献库」 |
| 📡 前沿情报雷达 | 主动抓取 arXiv（4 组空间 FL 检索式）+ 太空日报 + SpaceNews + NASA RSS，按研究目标相关度重排，一键归档进文献库 | 「前沿情报」 |
| ✦ 研究智能体 | 自然语言描述目标 → 结构化实验计划（假设/变量/对照/指标/风险/预计耗时）→ 计划评审 → 后台批量执行 → 带文献引用的结果解读 | 「研究助手」 |
| 公开链路轨迹回放 | 回放 WetLinks 两站同一时段的实测吞吐、往返时延、丢包和降雨，可按时间或采样点浏览 | 首页「公开链路轨迹回放」 |
| 编队与拓扑设计 | 联动 2D 相位与 3D 地球，对照几何、AsterMind 光预算和 Clockwork 定速链路，比较终端占用、整圈连通性、桥边与最近距离 | 实验配置 → 星座与链路，或轨道视图 |

[编队与拓扑设计使用说明](docs/FORMATION_TOPOLOGY.md)

打开本地服务的 `/formation#joint` 运行[编队与拓扑联合实验](docs/JOINT_EXPERIMENT.md)。在同一组轨道窗口内比较普通业务和单边故障的限期交付。命令行 `python -m fl_space.cli run joint` 可单独运行，添加 `--fl-seeds 17 42 97` 启用配对训练。另见[课题组复现实验单](docs/JOINT_REPRODUCTION.md)和[星载供电资料清单](docs/SOLAR_POWER_EVIDENCE.md)。

打开本地服务的 `/formation#optimizer` 可运行[动态图拓扑优化与故障分析](docs/DYNAMIC_TOPOLOGY_OPTIMIZATION.md)。选择源宿、链路预算与最低容错时间，比较不同部署的整圈连通性、单链路容错、最大流与终端开销。支持将候选方案应用到 2D 和 3D 编队，并导出报告复算。

本地服务的 `/formation#bridge` 提供六星终端争用对照。用相同输入离线重算与核对报告可运行下列命令。

```powershell
.\venv\Scripts\python.exe -m fl_space.cli run formation --input web/assets/formation-bridge.json -o output/formation-bridge.json
.\venv\Scripts\python.exe -m fl_space.cli run formation --input output/formation-bridge.json --verify
```

所有 AI 能力都有**离线兜底**：未配置大模型 API Key 时，规划、分析、精读、问答使用确定性规则引擎，
界面以「离线规则引擎 / 大模型」徽章如实标注；配置兼容 OpenAI 的 API 后自动切换大模型。

![SpaceFL 科研智能平台总览](docs/screenshots/overview.png)

| 研究助手（计划 + 结果解读） | 期刊文献库（AI 精读） | 前沿情报（相关度排序） |
| --- | --- | --- |
| ![研究助手](docs/screenshots/agent-analysis.png) | ![文献库](docs/screenshots/library-digest.png) | ![前沿情报](docs/screenshots/intel-brief.png) |

### 启动

```bash
pip install -e ".[web]"                      # 含 pypdf（PDF 全文解析）
python -m web.server --host 127.0.0.1 --port 8700
# 或双击 start_spacefl.bat / control_panel.bat
```

### 使用流程（5 分钟演示）

1. **设置研究目标**：研究助手页「研究目标」，例如「研究星地链路受限条件下 LEO 星座联邦学习的数据卸载与聚合策略」。
2. **看文献**：文献库页自动索引 `文献/` 目录；搜索「卸载 时延」可命中 FedLEO 论文及中文精读；
   点击文献 →「AI 精读」→ 查看摘要 / 主要贡献 / 方法 / 局限 / 与研究目标相关度。
3. **看情报**：前沿情报页点击「刷新情报」，arXiv 新论文按相关度排前；可「加入文献库」归档；
   「让研究助手生成简报」输出与目标对齐的情报简报。
4. **下指令**：研究助手输入自然语言，例如 *「对比 FedLEO 数据卸载开启/关闭在 3 轨面 2 星与 3 轨面 3 星下的准确率差异，3 轮，seed 42」*
   → 得到实验计划、评审得分与文献依据；点击「运行计划」提交后台批量实验，页面实时显示进度。
5. **读结果**：任务完成后点击「解读这批结果」，或对既有档案点「解读最新档案」，
   得到带 `[n]` 文献引用、并显式写出「尚不能支持的结论」的报告。

### 配置与持久化

- 研究目标 / 订阅主题：`.spacefl_research_config.json`（界面可改）。
- 大模型：研究助手页「AI 供应商」填写 provider / model / base_url / api_key，或「从 CC Switch 导入」；
  也支持环境变量 `DEEPSEEK_API_KEY` / `OPENAI_API_KEY` 自动识别。
- 文献目录：`.literature_config.json`，默认 `文献/`；PDF 抽取缓存位于 `文献/extracted/`。
- 后台批量实验产物：`research_results/<job_id>/`（plan / progress / research_result / runner.log）。

接口契约见 [`docs/RESEARCH_PLATFORM_V1.md`](docs/RESEARCH_PLATFORM_V1.md)，
架构与演示指南见 [`docs/RESEARCH_PLATFORM_GUIDE.md`](docs/RESEARCH_PLATFORM_GUIDE.md)。

```bash
python -m pytest tests/test_research_*.py -q   # 科研平台离线测试：文献/情报/规划/分析/编排
```

---

## FL 算法

| 算法 | CLI 名称 | 论文 | 关键参数 |
|------|---------|------|---------|
| **FedAvg** | `fedavg` | McMahan 2017 | 标准加权平均 |
| **FedProx** | `fedprox` | Li 2020 | `--mu` 近端约束系数 (推荐 0.01-0.1) |
| **FedBuff** | `fedbuff` | Nguyen 2022 | `--buffer-size` / `--staleness-thresh` 异步缓冲 |
| **FedLEO** | `fedleo` | Zhai 2024 | `--offload-every` / `--max-offload-iter` 去中心化卸载 |

---

## 数据集

| 数据集 | CLI 名称 | 类别 | 样本尺寸 | non-IID 方式 |
|--------|---------|------|---------|-------------|
| MNIST | `mnist` | 10 | 28×28×1 | Dirichlet shard |
| Fashion-MNIST | `fashion_mnist` | 10 | 28×28×1 | Dirichlet shard |
| CIFAR-10 | `cifar10` | 10 | 32×32×3 | Dirichlet shard |
| **FEMNIST** | `femnist` | **62** | 28×28×1 | **Writer-level** (3597 writers) |

> FEMNIST 是 LEAF benchmark 的核心数据集，62 个类别（0-9/A-Z/a-z），每个 writer 的数据天然异构，
> 比 MNIST shard 更接近真实联邦学习场景。首次使用自动从 HuggingFace 下载并缓存 (~664MB)。

---

## 时间模型

| 模型 | CLI 参数 | 适用场景 |
|------|---------|---------|
| `SlotTimeModel` | `--time-model slot` | 概念验证、算法对比（默认） |
| `PhysicsTimeModel` | `--time-model physics` | FLOPs/带宽驱动的秒级精度 |

```bash
python -m fl_space.cli run train --time-model physics --time-model-args '{"link_bw_mbps":10}'
```

---

## 标准化实验输出

每次实验自动生成 `output/` 目录，包含：

- `_ckpt_*.json` — 每轮完整状态（accuracy, loss, 卫星参与, 时间分解）
- `_accuracy_curve.html` — Plotly 交互式准确率曲线
- `_contact_heatmap.html` — 卫星-地面站接触热力图
- `_orbit_demo.png` — 轨道剖面可视化
- `_contact_stats.png` — 接触次数统计条形图

---

## 运行测试

```bash
# 全部测试
pytest tests/ -v

# FL 算法语义测试
pytest tests/test_fl_algorithms.py -v

# FedLEO 合规性测试
pytest tests/test_fedleo_conformance.py -v

# PR#2 安全优化回归测试
pytest tests/test_pr2_safe_optimizations.py -v

# 代码规范
ruff check fl_space/
```

---

## 项目开发状态

- [x] 环境模拟 (Kepler + Skyfield 双后端)
- [x] 接触矩阵通信模型
- [x] 3 种 FL 算法 (FedAvg / FedProx / FedBuff)
- [x] FedLEO 去中心化算法
- [x] 4 种数据集 (MNIST / Fashion-MNIST / CIFAR-10 / FEMNIST)
- [x] 可插拔时间模型 (Slot / Physics)
- [x] 专用终端 + 控制面板
- [x] 标准化实验输出与可视化
- [x] 接触矩阵向量化优化 (79s → 1.4s)
- [ ] Web 可视化面板
- [ ] 地面站部署优化算法

---

## 贡献指南 (CONTRIBUTING)

欢迎提交 PR，请遵守以下规则：

### PR 规范
- **单个 PR 不超过 30 文件 / 1000 行**
- 提交前运行 `ruff check fl_space/` 和 `pytest tests/`
- 大功能请拆分为多个独立 PR（每 PR 一个主题）

### 禁止事项
- ❌ 删除他人模块目录（`fedleo/`、`fl/` 等）
- ❌ 删除测试文件（`tests/` 下）
- ❌ 删除 `.codebuddy/` 工作记忆
- ❌ 提交二进制文件（`de421.bsp`、`.pkl`、`.pyc`、`.tar.gz`）
- ❌ 提交数据集文件（MNIST/FEMNIST 数据）
- ❌ 使用 UTF-16 编码（统一 UTF-8）

### 提交信息格式
```
type: 简短描述

- 具体变更1
- 具体变更2
```

Type: `feat` / `fix` / `perf` / `test` / `docs` / `chore`

---

## 相关论文

| 论文 | 标题 | 用途 |
|------|------|------|
| Matthiesen 2023 | 卫星星座联邦学习综述 | 框架设计参考 |
| Li 2020 (FedProx) | 异构网络联邦优化 | FedProx 算法 |
| Nguyen 2022 (FedBuff) | 异步联邦学习缓冲聚合 | FedBuff 算法 |
| Zhai 2024 (FedLEO) | 去中心化卸载辅助 FL | FedLEO 算法 |
| 主论文 (arXiv:2511.14889) | Bringing Federated Learning to Space | 整体框架 |

---

## 许可证

MIT License — 详见 [LICENSE](LICENSE)
