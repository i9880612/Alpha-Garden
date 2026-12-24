# 运维手册

[返回 README](../README.zh-CN.md) · [研究规则](research-rules.zh-CN.md) · [架构](architecture.zh-CN.md)

本文面向日常使用与维护，按常见任务说明命令行操作、存储清理与异常处理。命令行默认使用 `data/alpha_garden.sqlite3`、`config/` 和 `.env`，可通过 `--database`、`--settings`、`--env` 覆盖。

## Docker

默认可直接拉取 GHCR 多架构预构建镜像（无需本机安装 Python、Node.js 或现编前端），在仓库根目录运行：

```sh
docker compose up -d --wait
```

如需从本地源码自行构建镜像，可运行 `docker compose up -d --build --wait`（Windows 也可双击 `start-docker.cmd`，脚本会检查 Docker Desktop 并在服务就绪后打开浏览器）。首次登录流程见[快速开始](../README.zh-CN.md#快速开始)。

- **访问与 VPS 挂机**　默认仅绑定到 `127.0.0.1:8787`，严禁将控制台端口直接暴露在公网。如部署在 Linux 服务器 / 云主机上 24 小时挂机，可在本地电脑通过 SSH 端口转发安全访问：

  ```sh
  ssh -L 8787:127.0.0.1:8787 user@your-vps-ip
  ```

  随后在本机浏览器打开 `http://127.0.0.1:8787`。若本机端口冲突，先设置 `$env:ALPHA_GARDEN_PORT = "18787"`（Linux/macOS 为 `export ALPHA_GARDEN_PORT=18787`）再启动。不要用 `--container` 在宿主机直接启动服务，它只用于容器内部监听。
- **状态**　`docker compose ps` 显示容器状态，`docker compose logs --tail 60 web` 查看启动日志。健康检查只验证本地网页服务。BRAIN 账号认证和同步由登录后的页面单独显示。未完成时使用相同邮箱重试，保留已经下载的目录分页。
- **持久化**　命名卷挂载在 `/app/state`，包括 `data/` 下的 SQLite 研究库和金融逻辑库、`config/` 下的运行设置及凭据文件 `.env`。同步成功前不会启用新凭据。Docker 管理员能读取卷内文件。不要上传数据卷、泄露日志或公开服务端口。已有本地安装独立保留，不要让两个实例同时操作同一账号或研究库。
- **更新和停止**　先在运行中心暂停任务，等当前请求结束。更新仓库后再次运行启动命令，已有数据卷继续使用。用 `docker compose stop` 暂停服务，`docker compose start` 恢复服务。移除容器保留数据用 `docker compose down`。删除数据卷会清除该实例的账号、设置和研究记录。
- **日常操作**　登录后用原有网页流程管理研究。需要主动重新同步已提交基线时，先确认没有其他操作，再执行 `docker compose exec web python -m alpha_garden.cli sync-submitted`。重启服务不会自动续跑、回测或提交。

## 高频命令速查

| 场景 | 命令 | 访问平台 |
| --- | --- | --- |
| 初始化建库与同步目录 | `alpha-garden init` | 按需同步 |
| 同步已提交公式与 PnL 基线 | `alpha-garden sync-submitted` | 是 |
| 单独更新算子列表 | `alpha-garden sync-operators` | 是 |
| 预检一条历史研究成果 | `alpha-garden reuse-result <alpha_id> --source <来源库>` | 否 |
| 复核并接回独立种子 | `alpha-garden reuse-result <alpha_id> --source <来源库> --apply` | 只读原 Alpha |
| 启动 N 轮普通研究（`-1` 持续跑） | `alpha-garden run [N]` | 是 |
| 启动专项优化 | `alpha-garden run -opt [N]` | 是 |
| 从断点恢复已有运行 | `alpha-garden resume <run_id>` | 是 |
| 提交队列或指定等级的公式 | `alpha-garden submit [N]` / `submit <评级> [N]` | 是 |
| 只读查看容量与增长估算 | `alpha-garden storage inspect` | 否 |
| 预览 / 清理旧失败 PnL 并压缩 | `alpha-garden storage prune --dry-run / --apply` | 否 |
| 压缩空闲页与截断 WAL | `alpha-garden storage vacuum` | 否 |
| 启动网页控制台 | `alpha-garden web [--read-only]` | 按操作 |
| 启动本地 MCP stdio 服务 | `alpha-garden mcp [--read-only]` | 否 |

---

## 场景 1：首次初始化与基线同步

1. **建库与目录同步**：运行 `alpha-garden init`。字段下载每页都会暂存，中途断网用原参数重跑即可接续；全部校验通过后才整体生效，不污染旧目录。
   - **冷启动自动字段画像**：如果本机尚未手工准备 `data/field-profiles.json`，引擎与金融逻辑库会自动按内置规则（`profile_field_by_rules`）对已同步目录做首轮画像，开箱即可启用预设想法模板与字段替换变异。
2. **建立已提交基线**：运行 `alpha-garden sync-submitted` 分页拉取当前账号全部已提交公式（含隐藏与停用历史）和 PnL。
   - **硬前提**：未完成全量同步的账号不能启动或恢复研究（确认零提交的新账号可直接冷启动）。
   - **账号隔离**：保持 `.env` 中的 `WQB_ACCOUNT_SCOPE` 与实际登录账号一一对应，不要混用。
3. **权限变动同步**：算子权限调整时执行 `alpha-garden sync-operators`；存在活动运行或待恢复的手动、自动提交时会拒绝切换目录。目录读取期间需要重新登录时，临时认证故障共用本次读取的重试额度。

## 场景 2：日常运行、暂停与恢复

普通批次在既有额度内处理 SC 修复。历史独立 SC 专项记录只供查阅，不能按普通批次恢复。评级提升专项仍使用 `alpha-garden run -opt`。

- **启动与自动提交**：`run` 每次新建一个批次并自动收尾已停止的旧批次；**正式提交默认关闭**，只有命令行显式加 `--auto-submit` 才会在周期末自动提（网页启动一律不自动提）。
- **暂停与浏览器关闭**：网页上的暂停会让引擎在安全边界完成当前请求后停下，不丢已完成成果；关闭浏览器不会中断正在运行的任务。
- **恢复原则**：用 `alpha-garden resume <run_id>` 沿用原配置继续，直接读取冻结任务而不重新生成；已发出去向不明的请求先核对状态，不盲目重发。修改设置后只作用于后续新启动的运行。

### 接回已审定的历史成果

运行空闲时指定来源库和单条 Alpha ID。默认仅做本地预检。仅支持同账号、符合当前设置、通过完整检查的独立模板或双信号组合。组合的两个输入须在日常库中可唯一追溯且未退役。变异子代不能借此另开家族。

加 `--apply` 后复核原 Alpha 的公式、设置、指标、年度记录、PnL 和全量检查。平台 SC 与本地已提交集合的最大 SC 均须低于 0.7，且须通过现有种子独立性检查。年度数据和全量检查待定时各最多读取 3 次，单次等待超过 15 秒则停止。PnL 沿用平台客户端的短暂重查。核验失败或仍待定时不接回。写入在一个事务中完成，保留原任务号、回测时间、模板和历史检查状态，另存本次完整复检。

接回的结果参与日常去重和种子排期。不启动回测、不提交公式、不扫描其他实验库。再次接回同一条不访问平台，也不重置额度。原始回测计入原完成日期。

## 场景 3：提交公式

- **按条数提交**：`submit 2` 从 Spectacular 队列成功提交 2 条；`submit good 2` 从合格归档按指定等级（支持 `inferior` / `average` / `excellent` / `spectacular`）提交 2 条，**计数均按实际成功条数统计**。
- **网页端提交**：提交页默认「全部评级（从高到低）」，在满足质量与峰顶规则下逐条提交。
- **操作范围**　控制台受理操作时锁定账号和目标服务。执行前或按评级逐条领取时检测到连接配置变化，本次操作停止。没有符合条件的候选且没有待恢复的提交时，提交命令保留原研究计划。网页收到操作回执后，即使该作业移出最近 20 条记录，也不会再次进入等待。若 30 秒内未看到回执，请先核对运行记录，系统不会自动重发。
- **中断恢复**　综合评级提交先核对同账号未完成的手动尝试。尚未发送的任务要符合本次来源和评级范围，超出范围时使用原来源继续。已经发送且结果未知的任务只做对账，未核实前不发送下一条。自动提交中断时沿原运行恢复。
- **空候选诊断**　当本账号在来源和评级筛选前就没有可提交候选，且存在相关性拦截时，进度日志分别显示证据不足和明确冲突的条数。数字只统计本次规划中受相关性检查影响的候选。两条曲线缺少共同区间时，其他证据完整的独立候选仍可入选。
- **复检超时**　原定等待时间结束后，可从原来的队列、合格归档或专项优化页重新发起复检。仍在优化的 Good 公式使用「复检并提交」，综合入口沿用 Excellent 及以上的优化评级范围。列表和预检只读，认证成功后才在领取时更新选中的那一条。未选中的记录保留原状。每次手动命令只允许同一条超时任务重新领取一次。提交结果未知时仅对账。
- **平台复检与对账**：每次正式提交前必向平台拉取最新检查；若平台返回的 SC 与本地偏差超过 `0.05`，日志会记一行提醒供复核，但不拦截提交状态机。

## 场景 4：查看与清理本地存储

数据库默认在写连接启用 **SQLite WAL 模式**，网页端和只读查询不会阻塞回测写入。随着历史运行积累，超出 30 天的无研究依赖失败 PnL 可安全清理：

```powershell
alpha-garden storage inspect --daily-curves 1000
alpha-garden storage prune --dry-run --retention-days 30
alpha-garden storage prune --apply --retention-days 30 --vacuum
```

- **清理安全边界**：`prune` 只删超出保留期（默认 90 天、最少 30 天）、非 SC 检查明确失败且没有任何依赖的 `platform_pnl_series` 行；**任务、回测结果、检查记录与年度统计全部保留**，已提交参照、种子、活跃前沿、SC 恢复父子与可用单模板组合伴侣也会完整保留。
- **加 `--vacuum` 立刻缩容**：单删行只标记空闲页，加上 `--vacuum`（或单独运行 `storage vacuum`）才会压缩数据库文件并截断 WAL。写操作需确保没有正在跑的研究进程占用数据库锁。
- **不丢失前端查看能力**：被清理或跳过的失败公式，之后在网页详情抽屉打开时仍会自动直连平台拉取实时曲线展示（不写库）。

## 场景 5：限流与常见故障处理

- **认证与限流**　正式复检、提交和提交确认遇到 429 时至少等 60 秒，平台给出的 `Retry-After` 更长时以平台为准。支持等待秒数和带时区的 HTTP 日期，无法解析或已过期时仍按原有退避规则处理。请求重试耗尽后恢复研究仍须等满剩余冷却时间。手动提交已明确被限流拒绝时，冷却结束后可重新复检或开始新研究，页面会自动更新复检资格。基线同步及研究采集 PnL 时，两次采集之间至少间隔 2 秒。
- **提交结果未知**　确认请求遇到权限或认证拒绝、重试次数用尽，或下次允许读取的时间超出本轮等待上限时，停止等待并保留未决记录和平台冷却时间。恢复时只查询结果。平台明确返回检查失败后才能按该检查拒绝处理。
- **平台同义归并**：平台若因字段别名把新公式归入既有 Alpha，任务直接记为 `platform_duplicate_alpha` 结束，不再反复查询。
- **运行保护上限**：单次连续失败、总请求错误与等待超时由 `config/` 中的 `maxConsecutiveFailures`、`maxRequestFailures`、`maxPendingSeconds` 控制，可在网页「运行设置」中调整。

## 场景 6：MCP Server 与 AI Agent 接入

仓库内置零第三方依赖的 stdio MCP Server（`alpha-garden mcp`）和便携技能定义 [skills/alpha-garden/SKILL.md](../skills/alpha-garden/SKILL.md)，支持 OpenAI Codex、Cursor、Windsurf、Gemini CLI、Antigravity 等通用 MCP 客户端。

- **严格权限边界**：MCP 仅暴露 **11 个本地工具**（研究概览、目录检索、公式列表与详情、种子查询、质量诊断、FASTEXPR 语法与选股风控校验、本地 SC 冲突检测，以及金融逻辑库列表/预览/写入），**不提供任何平台回测或正式提交工具**。
- **只读分析**：加上 `--read-only` 后会关闭逻辑库写入；若只分析脱敏或导出的数据库而无 `.env`，服务会自动从已同步目录读取 `account_scope`。
- **查询口径**　`check_local_sc` 和 `diagnose_quality` 复用运行前基线校验。全量同步未完成、参照记录缺失或已提交曲线缺失时，SC 返回 `baseline_ready=false`、`pending` 和原因，不报告通过。同步确认零提交且候选曲线可用时为 `no_references`。基线同步需要单独运行 `sync-submitted`。
- **查重与退役**　`validate_formula` 按同账号、同公式跨设置统计。仅创建、送测前取消不算测试。分别查看 `planned_count`、`tested_count`、`accepted_count`、`completed_count`，这些数量不能相加。`list_seeds` 的 `roots` 保留历史根，退役以 `retired` 为准，`normal` 仅列普通研究活跃分支。
- **金融逻辑**　向 `preview_financial_logic` 传 `logic_id` 或未入库的 `name`、`hypothesis`、`claim`。无条件时可省略 `claim.condition` 或填 `null`。只读预览返回最多三个示例。经授权用 `save_financial_logic` 保存的草稿默认停用。另行明确启用时传 `{"id":"逻辑编号","enabled":true}`，系统用当前目录重新预览，无法生成有效样例就拒绝启用。网页原有的手工添加方式保持不变。

### Codex 本地接入

原生安装可在项目根目录用 PowerShell 注册。以下示例使用当前 Python 解释器和绝对路径，不把凭据写入命令行。纯分析可在末尾加 `--read-only`。Docker 命名卷与宿主机的数据库相互独立。

```powershell
$root = (Get-Location).Path
codex mcp add alpha-garden --env "PYTHONPATH=$root/src" -- (Get-Command python.exe).Source -X utf8 -B -P -m alpha_garden.cli mcp --database "$root/data/alpha_garden.sqlite3" --settings "$root/config/backtest.default.json" --run-config "$root/config/run.default.json" --env "$root/.env"
codex mcp get alpha-garden
```

将仓库中的 `skills/alpha-garden` 目录安装到 Codex 的个人技能目录后，在新会话中使用 `$alpha-garden`。若保留写工具，可在 Codex 用户配置中单独设置写入确认。

```toml
[mcp_servers.alpha-garden.tools.save_financial_logic]
approval_mode = "prompt"
```

---

<details>
<summary>展开：低频维护（研究反馈、导出与旧库升级）</summary>

- **研究反馈统计**：`alpha-garden research-status <run_id>` 只读查看各来源的冻结/送测/合格/拒收数与本次运行近 30 天内的质量改善、无进展、冲突及待定数量。这些统计仅供查看。
- **导出已提交清单**：`alpha-garden export-submitted` 根据本地已确认事实重建 `data/submitted-formulas.md`。
- **网页操作日志**：每次网页操作最多在内存中保留 500 条日志，重启清空，不影响数据库已保存的成果。
- **历史旧库升级**：运行命令**不会自动修改库结构**；旧库如需补表升级，须在确认授权后于同一 `BEGIN IMMEDIATE` 事务内显式执行 `src/persistence/schema.py` 中对应的增量升级函数（分表分页升级可直接执行 `alpha-garden init --upgrade-catalog-storage`）。

</details>
