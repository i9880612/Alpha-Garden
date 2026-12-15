# 运维手册

[返回 README](../README.zh-CN.md) · [研究规则](research-rules.zh-CN.md) · [架构](architecture.zh-CN.md)

本文面向日常使用与维护，按常见任务说明命令行操作、存储清理与异常处理。命令行默认使用 `data/alpha_garden.sqlite3`、`config/` 和 `.env`，可通过 `--database`、`--settings`、`--env` 覆盖。

## 高频命令速查

| 场景 | 命令 | 访问平台 |
| --- | --- | --- |
| 初始化建库与同步目录 | `alpha-garden init` | 按需同步 |
| 同步已提交公式与 PnL 基线 | `alpha-garden sync-submitted` | 是 |
| 单独更新算子列表 | `alpha-garden sync-operators` | 是 |
| 启动 N 轮普通研究（`-1` 持续跑） | `alpha-garden run [N]` | 是 |
| 启动专项优化 | `alpha-garden run -opt [N]` | 是 |
| 从断点恢复已有运行 | `alpha-garden resume <run_id>` | 是 |
| 提交队列或指定等级的公式 | `alpha-garden submit [N]` / `submit <评级> [N]` | 是 |
| 只读查看容量与增长估算 | `alpha-garden storage inspect` | 否 |
| 预览 / 清理旧失败 PnL 并压缩 | `alpha-garden storage prune --dry-run / --apply` | 否 |
| 压缩空闲页与截断 WAL | `alpha-garden storage vacuum` | 否 |
| 启动网页控制台 | `alpha-garden web [--read-only]` | 按操作 |

---

## 场景 1：首次初始化与基线同步

1. **建库与目录同步**：运行 `alpha-garden init`。字段下载每页都会暂存，中途断网用原参数重跑即可接续；全部校验通过后才整体生效，不污染旧目录。
2. **建立已提交基线**：运行 `alpha-garden sync-submitted` 分页拉取当前账号全部已提交公式（含隐藏与停用历史）和 PnL。
   - **硬前提**：未完成全量同步的账号不能启动或恢复研究（确认零提交的新账号可直接冷启动）。
   - **账号隔离**：保持 `.env` 中的 `WQB_ACCOUNT_SCOPE` 与实际登录账号一一对应，不要混用。
3. **权限变动同步**：算子权限调整时执行 `alpha-garden sync-operators`；存在活动运行或未决提交时会拒绝切换目录。

## 场景 2：日常运行、暂停与恢复

普通批次在既有额度内处理 SC 修复。历史独立 SC 专项记录只供查阅，不能按普通批次恢复。评级提升专项仍使用 `alpha-garden run -opt`。

- **启动与自动提交**：`run` 每次新建一个批次并自动收尾已停止的旧批次；**正式提交默认关闭**，只有命令行显式加 `--auto-submit` 才会在周期末自动提（网页启动一律不自动提）。
- **暂停与浏览器关闭**：网页上的暂停会让引擎在安全边界完成当前请求后停下，不丢已完成成果；关闭浏览器不会中断正在运行的任务。
- **恢复原则**：用 `alpha-garden resume <run_id>` 沿用原配置继续，直接读取冻结任务而不重新生成；已发出去向不明的请求先核对状态，不盲目重发。修改设置后只作用于后续新启动的运行。

## 场景 3：提交公式

- **按条数提交**：`submit 2` 从 Spectacular 队列成功提交 2 条；`submit good 2` 从合格归档按指定等级（支持 `inferior` / `average` / `excellent` / `spectacular`）提交 2 条，**计数均按实际成功条数统计**。
- **网页端提交**：提交页默认「全部评级（从高到低）」，在满足质量与峰顶规则下逐条提交。
- **中断恢复**　综合评级提交先核对同账号未完成的手动尝试。尚未发送的任务要符合本次来源和评级范围，超出范围时使用原来源继续。已经发送且结果未知的任务只做对账，未核实前不发送下一条。自动提交中断时沿原运行恢复。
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

- **认证失效与 429 限流**：遇认证失效或 429 耗尽重试时，系统立即停止后续平台请求并输出等待时间（`Retry-After`），正式复检及正式提交被限速至少等 60 秒，平台要求更长时遵守其等待时间。手动提交等待超过原预算时停止，冷却期内再次启动仍受限制；PnL 采集固定保留至少 2 秒间隔，遇到 429 会整轮退避并在重启后继续遵守。
- **平台同义归并**：平台若因字段别名把新公式归入既有 Alpha，任务直接记为 `platform_duplicate_alpha` 结束，不再反复查询。
- **运行保护上限**：单次连续失败、总请求错误与等待超时由 `config/` 中的 `maxConsecutiveFailures`、`maxRequestFailures`、`maxPendingSeconds` 控制，可在网页「运行设置」中调整。

---

<details>
<summary>展开：低频维护（研究反馈、导出与旧库升级）</summary>

- **研究反馈统计**：`alpha-garden research-status <run_id>` 只读查看各来源的冻结/送测/合格/拒收数与本次运行近 30 天内的质量改善、无进展、冲突及待定数量。这些统计仅供查看。
- **导出已提交清单**：`alpha-garden export-submitted` 根据本地已确认事实重建 `data/submitted-formulas.md`。
- **网页操作日志**：每次网页操作最多在内存中保留 500 条日志，重启清空，不影响数据库已保存的成果。
- **历史旧库升级**：运行命令**不会自动修改库结构**；旧库如需补表升级，须在确认授权后于同一 `BEGIN IMMEDIATE` 事务内显式执行 `src/persistence/schema.py` 中对应的增量升级函数（分表分页升级可直接执行 `alpha-garden init --upgrade-catalog-storage`）。

</details>
