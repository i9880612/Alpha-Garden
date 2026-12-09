# Alpha Garden 网页控制台

基于 React、TypeScript、Ant Design 与 ECharts 构建的本地研究控制台，直接读取本地 SQLite 中的真实运行与回测事实（不使用示例数据兜底）。

## 启动与开发

使用前需先按 [根目录 README](../README.zh-CN.md) 完成 Python 安装、`.env` 配置以及 `alpha-garden init` / `sync-submitted`。

**构建并启动（Node.js 24 + pnpm 11）**：

```powershell
pnpm --dir webui install --frozen-lockfile
pnpm --dir webui build
alpha-garden web              # 只查看不操作可加 --read-only
```

启动后打开 <http://127.0.0.1:8787>，使用本机登录账号 `admin` / `123123`（与 WorldQuant 账号无关，仅监听 `127.0.0.1`）。

**前端开发模式（开两个终端）**：

```powershell
alpha-garden web --read-only   # 终端 1：只读后端服务
pnpm --dir webui dev           # 终端 2：访问 http://127.0.0.1:5173（代理 /api 到 8787）
```

## 页面导航

| 分组 | 路由与功能 |
| --- | --- |
| **总览** | `/`：近 15 天回测动态、已提交评级分布、剩余研究机会与最新批次进度 |
| **研究** | `/runs`（运行与日志）、`/seeds`（种子与活跃分支）、`/optimization`（专项优化父代）、`/formulas`（已送测公式库）、`/data`（字段目录）、`/operators`（算子库） |
| **结果** | `/analysis`（质量诊断散点图与本地相关性）、`/archive`（合格归档）、`/submissions`（按质量优先提交）、`/submitted`（已提交列表） |
| **系统** | `/settings`（回测默认设置、研究比例、预算、并发与故障边界） |

## 关键行为边界

- **后台运行独立**：网页启动的运行**默认不自动提交**；关闭浏览器不会中止任务，点击暂停后会在当前请求结束的安全边界停下，之后可继续恢复。
- **详情抽屉按需拉取曲线**：公式详情优先直接展示本地已保存的 PnL 曲线；若某条公式因跳过落库或被清理而本地无曲线，打开抽屉时自动从平台实时读取展示，**不会写回 SQLite**。Sharpe / Turnover 切换到对应标签时按需读取（`--read-only` 模式禁用平台曲线）。
- **代码变更提醒**：网页操作运行在服务进程内；开发时若修改了 `src/**/*.py`，需重启 `alpha-garden web`，否则触发新任务会按安全策略拒绝启动（HTTP `409`）。
- **只读与安全隔离**：默认仅绑定本机回环地址，所有只读查询均打开只读事务，不触发平台同步、回测或提交。后端接口实现见 [src/alpha_garden/web.py](../src/alpha_garden/web.py)。

## 检查与测试

```powershell
pnpm --dir webui lint
pnpm --dir webui test
pnpm --dir webui build
python -m pytest tests/alpha_garden/test_web.py tests/alpha_garden/test_web_events.py tests/execution/test_console.py tests/execution/test_console_jobs.py
```

所有测试均使用临时数据库与模拟客户端，不访问真实账号。依赖目录、`webui/dist`、本地数据库与运行日志均不进 Git。
