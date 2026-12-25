# Alpha Garden

**让 WorldQuant BRAIN 公式成为可观察、可改进、可积累的研究资产。**

[English](README.md) · **简体中文** · [English Guide](docs/guide.en.md)

[![CI](https://github.com/i9880612/Alpha-Garden/actions/workflows/ci.yml/badge.svg)](https://github.com/i9880612/Alpha-Garden/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](pyproject.toml)
[![MCP Ready](https://img.shields.io/badge/MCP-zero--dependency-green.svg)](#ai-agent--mcp-接入)
[![License: MITNC-1.1](https://img.shields.io/badge/license-MITNC--1.1-lightgrey.svg)](LICENSE)

Alpha Garden 是面向 **WorldQuant BRAIN** 的**无人值守本地公式研究工作台**：零第三方 Python 依赖的研究引擎负责批量探索、定向变异、回测与严格 **本地自相关性（SC）治理**；配合中英文网页控制台与内置 **MCP Server + Agent Skill**，让你可以用 AI Agent 辅助诊断短板、提出金融逻辑并做本地预检，再安全地持续挖矿。

**Python（零三方依赖）· React · TypeScript · Ant Design · ECharts · SQLite WAL · Docker**

[为什么不用简单脚本？](#为什么不用-200-行脚本而是-alpha-garden) · [实测研究表现](#实测研究表现脱敏汇总) · [快速开始](#快速开始) · [AI Agent & MCP](#ai-agent--mcp-接入) · [研究流程](#研究流程) · [更多文档](#更多文档)

![Alpha Garden 中文工作台：研究统计、近 15 天回测趋势、评级分布和批次进度](assets/screenshots/dashboard.zh-CN.jpg)

> 时序与年度检查截图使用经授权的已保存平台回测数据（隐去公式标识）；其他界面中的表达式、父子关系和日志均为合成示例。

---

## 为什么不用 200 行脚本，而是 Alpha Garden？

普通自动化脚本很容易把宝贵的日回测额度烧在重复公式和 `SELF_CORRELATION` 失败上。Alpha Garden 把公式研究做成了完整闭环：

| 能力维度 | 普通随机 / LLM 脚本 | Alpha Garden |
| --- | --- | --- |
| **自相关（SC）控制** | 等提交平台才发现高相关打回 | **本地近 4 年每日 PnL 精确对比**（`>= 0.7` 且 Sharpe 未高出 `10%` 即拦截），贯通入种子、选伴侣、入队与提交 |
| **探索与优化策略** | 盲目随机树或无状态提示词堆砌 | **27 条金融逻辑模板** + 自定义声明 + **按换手/收益/Sharpe 短板定向变异** + **组合防过拟合**（`<= 4` 项、分期/年度稳健、等波收缩加权） |
| **额度与谱系治理** | 反复跑出相似变体浪费额度 | 按 `(账号, 公式, 设置)` 严格去重，近重复合并代表，限额 `20次/父代` 与 `80次/根谱系`，**提交后整族退役** |
| **限流与断点恢复** | 遇到 429 或断网即丢失在途任务 | **SQLite WAL 事务级断点**、精确遵循 `Retry-After` 退避、支持网页/CLI 随时安全暂停与恢复 |
| **AI Agent 协同** | 需手写接口并暴露账号凭据 | **内置零依赖 stdio MCP Server（`alpha-garden mcp`）+ 便携 `SKILL.md`**，在本地查短板、加逻辑、做语法与 SC 预检，不触碰自动回测与提交 |
| **可视化控制台** | 翻终端日志、靠脚本导出 CSV | **中英文网页控制台**，实时日志、谱系衍生树、PnL 曲线、失败归因、按峰顶排序提交 |

---

## 实测研究表现（脱敏汇总）

以下为单账号研究库（`USA / TOP3000 / delay=1`，**10 个活跃研究日**、**31 次自动运行**、**53 个已结算轮次**）的脱敏聚合统计（已隐去全部公式、Alpha ID 与账号标识）：

### 1. 不同来源的回测质量对比（已完成 `3,839 / 3,920` 条任务 — **97.9% 完成率**）

| 候选来源 | 已完成回测 | 全部非 SC 检查通过 | `GOOD+` | `EXCELLENT+` | `SPECTACULAR` |
| --- | ---: | ---: | ---: | ---: | ---: |
| 浅层随机探针 | 136 | 0 (`0.0%`) | 0 | 0 | 0 |
| 金融逻辑想法模板 | 1,256 | 85 (`6.8%`) | 25 (`2.0%`) | 3 (`0.24%`) | 0 |
| 种子短板变异与组合优化 | 2,447 | **892 (`36.5%`)** | **435 (`17.8%`)** | **154 (`6.3%`)** | **20 (`0.82%`)** |
| **全部合计** | **3,839** | **977 (`25.4%`)** | **460 (`12.0%`)** | **157 (`4.1%`)** | **20 (`0.52%`)** |

### 2. 本地 SC 拦截与正式提交结果

- **种子与高分储备**：累计发现 **64 个**独立信号种子，沉淀 **329 条**合格归档与 **17 条** `SPECTACULAR` 队列候选。
- **本地 SC 预筛价值**：在具备本地 PnL 证据的 **1,007 条**已核对回测中（通过 `825`、拦截 `177`、已提交参照 `5`；其余 `1,393` 条缺曲线或共同区间不足按规则保留待定，不误放行），**本地直接拦截了 177 条高自相关冲突**，并精准识别出 **8 条**满足“Sharpe 高出至少 10%”平台豁免规则的高相关候选。
- **正式提交表现**：经由本系统发起的 **7 / 7** 次正式提交全部确认成功（0 失败 / 0 未决），当前账号已提交组合包含 **2 条 `SPECTACULAR` + 6 条 `EXCELLENT`**。

> *口径说明：以上为作者个人库在特定数据权限与配置下的真实历史聚合，不构成未来产出或通过率保证；实际结果取决于账号数据权限、Region 与参数设置。*

---

## 快速开始

### 方式一：Docker 预构建镜像（推荐）

仓库根目录直接拉取 GHCR 多架构镜像（`linux/amd64` / `linux/arm64`），无需本机安装 Python、Node.js 或等待前端编译：

```sh
docker compose up -d --wait
```

如需从本机源码构建镜像，运行 `docker compose up -d --build --wait`（Windows 也可直接双击 [start-docker.cmd](start-docker.cmd)）：

1. 打开 <http://127.0.0.1:8787>，用本地控制台账号 `admin` / `123123` 登录。
2. 在「连接 WorldQuant BRAIN」页面填写 BRAIN 邮箱和密码开始同步，系统会建库并拉取字段、算子、已提交公式和收益曲线基线。容器启动与同步不会发起回测或提交。
3. **冷启动开箱即用**：即使仓库内不含私密 `data/field-profiles.json`，系统也会在冷启动时自动按内置规则对平台目录做字段画像，直接启用 **27 条金融逻辑模板**、**金融逻辑库**与**字段替换变异**。
4. **Linux 服务器 / VPS 挂机**：[compose.yaml](compose.yaml) 默认仅监听 `127.0.0.1:8787`，避免明文凭据暴露在公网。在云主机上 24 小时挂机时，于本地电脑用 SSH 端口转发访问：
   ```sh
   ssh -L 8787:127.0.0.1:8787 user@your-vps-ip
   ```

停止容器请使用 `docker compose down`（**切勿加 `-v`**，否则会删除 `alpha-garden_state` 数据卷）。换端口及升级详见[运维手册](docs/operations.zh-CN.md#docker)。

### 方式二：手动安装

需要 **Python 3.11+**、**Node.js 24 + pnpm 11** 和 **WorldQuant BRAIN 账号**：

```powershell
python -m pip install --no-deps -e .
if (-not (Test-Path .env)) { Copy-Item .env.example .env }   # 填写 WQB_ACCOUNT_SCOPE 与认证信息
alpha-garden init                                           # 建库并同步字段、算子（可断点续传）
alpha-garden sync-submitted                                 # 同步已提交基线与 PnL（SC 检查依赖）
pnpm --dir webui install --frozen-lockfile
pnpm --dir webui build
alpha-garden web                                            # 打开 http://127.0.0.1:8787
```

### 多区域与账号并发适配

默认配置为 `EQUITY / USA / TOP3000 / delay=1`（见 [config/backtest.default.json](config/backtest.default.json)）及 `maxInFlightBacktests: 3`（见 [config/run.default.json](config/run.default.json)）。你可以按账号权限修改 `catalogContext` 切换到 `ASI`、`EUR`、`GLB`、`CHN` 等区域（修改后重新运行 `alpha-garden init` 同步目录），并将 `maxInFlightBacktests` 调整为与顾问（Consultant）权限匹配的并发数。

---

## AI Agent & MCP 接入

Codex 用户请看[本地接入步骤](docs/operations.zh-CN.md#codex-本地接入)。下面的 JSON 适合使用 `mcpServers` 的客户端，示例以仓库根目录为工作目录。可直接预览未入库的金融假设。MCP 保存的新逻辑默认停用，启用时重新验证。

Alpha Garden 内置**零第三方依赖的 stdio MCP Server**（`alpha-garden mcp`）与便携技能文件 [skills/alpha-garden/SKILL.md](skills/alpha-garden/SKILL.md)，可无缝接入 **OpenAI Codex、Cursor、Windsurf、Gemini CLI、Antigravity** 等支持 MCP 的客户端：

```json
{
  "mcpServers": {
    "alpha-garden": {
      "command": "python",
      "args": [
        "-m", "alpha_garden.cli", "mcp",
        "--database", "data/alpha_garden.sqlite3",
        "--settings", "config/backtest.default.json",
        "--env", ".env"
      ]
    }
  }
}
```

- **11 个本地工具**：`research_overview`、`search_catalog`、`list_formulas`、`get_formula_detail`、`list_seeds`、`diagnose_quality`、`validate_formula`（语法/类型/风控/本地查重）、`check_local_sc`（`0.7` / `+10%` Sharpe 本地预检）、`list_financial_logics`、`preview_financial_logic`、`save_financial_logic`。
- **安全边界**：支持 `--read-only` 禁用写入；**MCP 不提供任何触发平台回测或正式提交的接口**，AI 只负责读库诊断、提出金融假设与本地预检，执行与提交始终由你授权控制。

---

## 功能工作区

| 工作区 | 可以做什么 |
| --- | --- |
| **工作台** | 近 15 天回测趋势、评级分布、剩余优化机会、批次进度。 |
| **运行中心** | 启动普通回测或专项优化（`-opt`），设轮数，看实时日志，安全暂停与恢复。 |
| **种子池与专项优化** | 查看种子和研究分支、父子关系与剩余变异机会。 |
| **公式库与回测分析** | 按 Sharpe / Fitness、换手、未通过检查和平台/本地相关性面板定位瓶颈。 |
| **金融逻辑库** | 浏览 27 条预设逻辑、自定义经济学声明，或直接本地预览候选表达式。 |
| **合格归档与提交** | 按单条、按评级，或「全部评级（从高到低）」提交，提交前平台复检。 |
| **数据目录与算子库** | 检索已同步的字段、数据集与算子参数签名。 |

<details>
<summary>查看更多界面截图</summary>

![运行日志：彩色结果、对齐的指标和实时进度](assets/screenshots/run-logs.zh-CN.jpg)
![公式详情：表达式、父代关系、剩余额度和回测指标](assets/screenshots/formula-details.zh-CN.jpg)
![公式时序：保留原始历史数据的 PnL 曲线](assets/screenshots/formula-timeseries.zh-CN.jpg)
![五年年度表现与对应的平台检查结果](assets/screenshots/formula-yearly-checks.zh-CN.jpg)
![研究设置、内部算子替换与直接衍生公式](assets/screenshots/formula-research-lineage.zh-CN.jpg)
![质量诊断：Sharpe 与 Fitness 散点图、换手率分布](assets/screenshots/analysis.zh-CN.jpg)
![检测未通过原因及平台、本地相关性检查](assets/screenshots/analysis-checks.zh-CN.jpg)
![可编辑的回测设置：数据范围与信号处理](assets/screenshots/settings.zh-CN.jpg)

</details>

---

## 研究流程

```text
探索（27 条逻辑模板 + 浅层探针）→ 有研究价值的独立信号入种子池 → 短板变异 / 组合增强 → 专项优化
→ 本地入队与 SC 预检 → 按评级从高到低提交（提交前平台复检）
```

- **种子与额度**：满足 `Sharpe >= 1`、`Fitness >= 0.7`、`1% < 换手率 < 70%` 等门槛的独立信号成为种子；每条父代最多 `20` 次变异，每个根谱系累计最多 `80` 次质量研究。
- **组合防过拟合**：向合格父代叠加低相关伴侣（`<= 4` 项），经过信号源多样性、分期稳健、多年年度稳健及 `50%` 等波收缩加权过滤。
- **峰顶与家族退役**：按 `评级 → 年度稳健性 → Fitness → Sharpe` 排序，同一谱系仅提交峰顶公式，正式提交后整族自动退役。

---

## 常用命令

| 操作 | 命令 |
| --- | --- |
| 运行一轮 / 五轮 / 持续运行 | `alpha-garden run` / `run 5` / `run -1` |
| 专项优化合格公式 | `alpha-garden run -opt` |
| 恢复中断的运行 | `alpha-garden resume <run_id>` |
| 从 Spectacular 队列或按等级提交两条 | `alpha-garden submit 2` / `submit good 2` |
| 同步已提交基线与 PnL / 更新算子 | `alpha-garden sync-submitted` / `sync-operators` |
| 查看本地容量与清理旧失败 PnL | `alpha-garden storage inspect` / `storage prune --dry-run` |
| 启动网页控制台 / 本地 MCP 服务 | `alpha-garden web` / `alpha-garden mcp [--read-only]` |

---

## 更多文档

- [English Guide](docs/guide.en.md)：面向海外用户的一站式英文手册（GHCR/VPS 部署、多区域配置、MCP 接入与运维）。
- [Agent Skill 定义](skills/alpha-garden/SKILL.md)：适配支持 MCP 与 Agent Skills 的客户端。
- [研究规则](docs/research-rules.zh-CN.md)：核心流程、组合防过拟合、SC 治理与提交排序（含关键阈值速查）。
- [运维手册](docs/operations.zh-CN.md)：初始化、日常运行、提交、存储清理、限流处理与 MCP 边界。
- [架构](docs/architecture.zh-CN.md)：模块分层、单轮主流程与 SQLite 数据边界。
- [前端说明](webui/README.md)：网页控制台启动、页面导航与本地开发（`alpha-garden web --read-only` + `pnpm --dir webui dev`）。

## 许可证

Alpha Garden 采用 [MIT + No Capture 许可证（MITNC-1.1）](LICENSE)，源码公开（非 OSI 开源协议）。许可证第 2 条基于不对称研究限制或不对称 VIP 准入行为排除了其定义的受限主体（Excluded Party）。其他用户可在遵守许可条款的前提下使用、修改和分发本软件，包括商业使用。
