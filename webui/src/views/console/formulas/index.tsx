import { ExclamationCircleOutlined, QuestionCircleOutlined } from "@ant-design/icons";
import { Button, Drawer, Input, Modal, Select, Space, Tag, Tooltip, Typography, theme } from "antd";
import { useState } from "react";
import { useOutletContext, useSearchParams } from "react-router-dom";
import type { ConsoleLocale } from "@/layouts/console/locale";
import type { Formula, Page } from "@/api/console";
import { useApi } from "@/api/use-api";
import { useConsole } from "@/api/use-console";
import { grades, gradeName, sourceName } from "@/api/presentation";
import ModulePage from "../components/module-page";
import { FormulaTable } from "../components/formula-table";
import { JobPanel } from "../components/job-panel";

import FormulaDetails from "./formula-details";

export default function FormulasPage({ category = "all" }: { category?: string }) {
  const { locale } = useOutletContext<{ locale: ConsoleLocale }>();
  const zh = locale === "zh-CN";
  const { token } = theme.useToken();
  const [params, setParams] = useSearchParams();
  const taskId = params.get("task"), runId = params.get("run_id");
  const [search, setSearch] = useState("");
  const [grade, setGrade] = useState<string>();
  const [source, setSource] = useState<string>();
  const [page, setPage] = useState(1);
  const [pageSize, setPageSize] = useState(10);
  const query = new URLSearchParams({ category, run_id: runId || "", search, grade: grade || "", page: String(page), page_size: String(pageSize) });
  if (category === "all") query.set("execution", "started");
  if (category === "optimization" && source) query.set("source", source);
  const data = useApi<Page<Formula>>(`/api/formulas?${query}`);
  const { canOperate, pending, start } = useConsole();
  const [modal, modalContext] = Modal.useModal();
  const [submissionJob, setSubmissionJob] = useState<string>();
  const submit = (row: Formula) => modal.confirm({
    centered: true,
    title: row.can_retry_submission
      ? (zh ? "复检并提交这条公式" : "Recheck and submit this alpha")
      : (zh ? "提交公式到 WorldQuant BRAIN" : "Submit Alpha to WorldQuant BRAIN"),
    content: <Space direction="vertical">
      <Typography.Text strong>{row.alpha_id} · {gradeName(row.grade)}</Typography.Text>
      <Typography.Text>{row.can_retry_submission
        ? (zh ? "上次尝试未完成。本次仅重新检查这条公式，确认符合平台检查、相关性和谱系要求后才会提交。" : "The last attempt did not complete. Only this alpha will be rechecked and submitted if it passes platform, correlation and lineage checks.")
        : (zh ? "仅提交这条公式。提交前会重新核对相关性、10% 改善机会和平台检查，条件变化时暂缓提交。" : "Submit only this formula. Correlation, 10% improvement opportunities and platform checks are rechecked before submission; changed eligibility defers the action.")}
      </Typography.Text>
      <Typography.Text type="secondary">{zh ? "如有中断的回测，会先取消未发送的任务并收取已发送任务的结果。" : "Interrupted research is settled first. Unsent tasks are cancelled and results of sent backtests are collected."}</Typography.Text>
    </Space>,
    okText: zh ? "确认提交" : "Confirm submission", cancelText: zh ? "取消" : "Cancel",
    okButtonProps: { disabled: !canOperate },
    onOk: async () => {
      const jobId = await start({ kind: "submit", task_id: row.task_id, ...(category === "archive" ? { source: "qualified_archive" as const } : {}) });
      if (jobId) setSubmissionJob(jobId);
    },
  });
  return <ModulePage>
    {modalContext}
    <div><Space className="ag-filter-row" wrap>
      <Input.Search placeholder={zh ? "搜索 Alpha ID" : "Search Alpha ID"} aria-label={zh ? "搜索 Alpha ID" : "Search Alpha ID"} maxLength={128} allowClear onSearch={value => { setSearch(value); setPage(1); }} style={{ width: 240 }} />
      <Select allowClear aria-label={zh ? "筛选评级" : "Filter by grade"} placeholder={zh ? "全部评级" : "All grades"} value={grade} options={[...grades, "UNKNOWN"].map(value => ({ value, label: gradeName(value) }))} onChange={value => { setGrade(value); setPage(1); }} style={{ width: 180 }} />
      {category === "optimization" && <Select allowClear aria-label={zh ? "筛选来源" : "Filter by source"} placeholder={zh ? "全部来源" : "All sources"} value={source} options={["exploration", "sc", "mutation", "reversal"].map(value => ({ value, label: sourceName(value, zh) }))} onChange={value => { setSource(value); setPage(1); }} style={{ width: 180 }} />}
    </Space>
    {runId && <Tag closable onClose={() => { const next = new URLSearchParams(params); next.delete("run_id"); setParams(next); setPage(1); }}>{zh ? "指定运行" : "Selected run"} · {runId.slice(0, 18)}</Tag>}
    {category === "all" && <Typography.Paragraph type="secondary" className="ag-formula-note">
      <QuestionCircleOutlined aria-hidden style={{ color: token.colorPrimary, fontSize: 16 }} />
      <span>{zh ? "展示已发起回测的公式及其结果；尚未发起回测的候选可在运行详情的“未开始”中查看。点击整行可打开详情。" : "Browse formulas whose backtests have started and their results. Unsent candidates are listed under Not started in run details. Click a row to view details."}</span>
    </Typography.Paragraph>}
    {category !== "all" && <Typography.Paragraph type="secondary" className="ag-formula-note"><QuestionCircleOutlined aria-hidden style={{ color: token.colorPrimary, fontSize: 16 }} /><span>{category === "optimization" ? (zh ? "每条公式最多有 20 次变异机会。标注「复检并提交」的公式可以重新发起检查，提交前仍需通过平台复检与谱系筛选。" : "Each formula has up to 20 mutation attempts. Recheck runs fresh platform and lineage checks before submission.") : category === "archive" ? (zh ? "展示已结束优化且当前可以发起提交或复检的公式。根据本地相关性与 Sharpe 提升 10% 的条件安排提交顺序，保护继续研究的公式；每次提交后重新评估。" : "Formulas available for submission or rechecking after optimization ends. Local correlation and 10% Sharpe improvements determine the submission order while protecting ongoing research. Eligibility is recalculated after each submission.") : (zh ? "已同步的平台提交结果。" : "Synced platform submission results.")}</span></Typography.Paragraph>}
    {category === "optimization" && <Typography.Paragraph type="danger" className="ag-formula-note">
      <ExclamationCircleOutlined aria-hidden style={{ fontSize: 16 }} />
      <span>{zh ? "批次回测过程中不支持提交公式，会导致平台接口报429。" : "Submitting formulas during batch backtests is not supported because it causes the platform API to return HTTP 429."}</span>
    </Typography.Paragraph>}
    <div className="ag-list-table"><FormulaTable {...data} zh={zh} page={page} pageSize={pageSize} actions={category === "optimization" || category === "archive" ? row => (
      <Tooltip title={row.can_submit ? undefined : (zh ? "需保留其他公式的改善机会，或相关性证据尚不完整。" : "Other improvement opportunities are protected, or correlation evidence is incomplete.")}>
        <span><Button type="link" className="ag-table-action"
          disabled={!canOperate || pending || !row.can_submit || (!row.can_retry_submission && row.full_check !== "passed") || !row.alpha_id}
          onClick={() => submit(row)}>
          {row.can_retry_submission ? (zh ? "复检并提交" : "Recheck") : (zh ? "提交" : "Submit")}
        </Button></span>
      </Tooltip>
    ) : undefined} onOpen={task => { const next = new URLSearchParams(params); next.set("task", task); setParams(next); }} onPage={(nextPage, nextSize) => { setPage(nextSize === pageSize ? nextPage : 1); setPageSize(nextSize); }} /></div>
    </div>
    {taskId && <FormulaDetails key={taskId} taskId={taskId} zh={zh} onClose={() => { const next = new URLSearchParams(params); next.delete("task"); setParams(next); }} />}
    <Drawer title={zh ? "提交操作与日志" : "Operations and logs"} open={Boolean(submissionJob)} onClose={() => setSubmissionJob(undefined)} width="min(960px, 100vw)" destroyOnHidden>{submissionJob && <JobPanel zh={zh} scope={{ jobId: submissionJob }} />}</Drawer>
  </ModulePage>;
}
