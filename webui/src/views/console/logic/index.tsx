import { useRef, useState } from "react";
import { useOutletContext, useSearchParams } from "react-router-dom";
import {
  Alert, Button, Checkbox, Drawer, Empty, Grid, Input, Modal, Select, Space, Spin, Switch, Table,
  Tag, Typography, Upload, message, theme,
} from "antd";
import { CloudUploadOutlined, FileSearchOutlined, PlusOutlined, SearchOutlined } from "@ant-design/icons";
import { useApi } from "@/api/use-api";
import { useConsole } from "@/api/use-console";
import { requireLogin } from "@/api/auth";
import type { ConsoleLocale } from "@/layouts/console/locale";
import ModulePage from "../components/module-page";
import LogicEditor from "./editor";
import { type Definition, describe } from "./logic";
import "./logic.css";

type Origin = "preset" | "manual" | "report";
interface Row extends Definition {
  template_id: string; family: string; source: Origin; evidence: string[];
  enabled: boolean; available: boolean; uses: number;
}
interface Library {
  scope: string; items: Row[]; families: Record<string, string>; concepts: string[];
  aliases: Record<string, string[]>; report_ready: boolean;
}
interface Preview {
  status: string; examples: { formula: string; fields: string[]; operators: string[] }[];
}
const colors: Record<string, string> = {
  price_action: "blue", valuation: "cyan", quality: "green", analyst: "geekblue",
  alternative: "gold", growth_financing: "purple", linked: "magenta",
};
const extensions = ["pdf", "docx", "doc", "pptx", "ppt", "txt", "md"];

export default function LogicPage() {
  const { locale } = useOutletContext<{ locale: ConsoleLocale }>();
  const zh = locale === "zh-CN";
  const compact = Grid.useBreakpoint().xs;
  const { token } = theme.useToken();
  const { data, error, loading } = useApi<Library>("/api/logic");
  const { session, canOperate } = useConsole();
  const [messages, holder] = message.useMessage();
  const [params, setParams] = useSearchParams();
  const query = params.get("search") ?? "";
  const setQuery = (value: string) => setParams(value ? {search: value} : {}, {replace: true});
  const [source, setSource] = useState<Origin | undefined>();
  const [family, setFamily] = useState<string>();
  const [page, setPage] = useState(1);
  const [detail, setDetail] = useState("");
  const [editor, setEditor] = useState(false);
  const [upload, setUpload] = useState(false);
  const [file, setFile] = useState<File>();
  const [consent, setConsent] = useState(false);
  const [retry, setRetry] = useState(false);
  const [busy, setBusy] = useState("");
  const sending = useRef(false);
  const [problem, setProblem] = useState("");
  const items = data?.items ?? [];
  const selected = items.find(item => item.template_id === detail);
  const preview = useApi<Preview>(selected ? "/api/logic/preview?id=" + selected.template_id : null);
  const origins = zh ? { preset: "系统预设", manual: "手工添加", report: "研报提取" }
    : { preset: "Preset", manual: "Manual", report: "Report" };
  const familyLabel = (key: string) => zh ? data?.families[key] ?? key : key.replaceAll("_", " ");
  const list = items.filter(row => (!family || row.family === family) && (!source || row.source === source)
    && [row.name, row.hypothesis, row.claim?.concept, row.claim?.condition?.concept, row.template_id]
      .join(" ").toLowerCase().includes(query.trim().toLowerCase()));
  const disabled = !canOperate || !data || !!busy;
  const problems: Record<string, string> = {
    console_logic_duplicate: zh ? "库中已有相同的逻辑，请检查已有条目。" : "This claim is already in the library.",
    console_logic_horizon: zh ? "请检查观察期，历史异常和波动至少需要两个交易日。" : "Check the observation windows.",
    console_logic_scope_changed: zh ? "账号已变化，请刷新后再操作。" : "The account changed. Refresh first.",
    console_report_duplicate: zh ? "相同文件已处理，未再次调用 DeepSeek。" : "File already processed. No new request sent.",
    console_report_retry_required: zh ? "上次未完成，已阻止重复上传。再次提取可能重复计费，请确认后再试。" : "Previous request incomplete. Retrying may incur charges.",
    console_report_busy: zh ? "研报正在处理中，请稍后查看。" : "An import is in progress.",
    console_report_failed: zh ? "提取未完成，未入库。服务商可能已计费，请先核对再重试。" : "Import failed. Verify possible charges before retrying.",
    console_report_key_missing: zh ? "请先在本地配置 DEEPSEEK_API_KEY。" : "Configure DEEPSEEK_API_KEY locally first.",
  };
  function resetFilters() { setQuery(""); setSource(undefined); setFamily(undefined); setPage(1); }
  function selectFile(next?: File) {
    setFile(next); setRetry(false); setConsent(false); setProblem("");
  }
  async function send(action: string, body: unknown) {
    if (disabled || sending.current || !session.data || !data) return;
    const report = body instanceof File;
    sending.current = true;
    setBusy(action); setProblem("");
    try {
      const headers: Record<string, string> = {
        "X-Console-Token": session.data.csrf_token, "X-Logic-Scope": encodeURIComponent(data.scope),
        "Content-Type": report ? "application/octet-stream" : "application/json",
      };
      if (report) headers["X-Confirm-Report"] = retry ? "retry" : "extract";
      const res = await fetch(report ? "/api/logic/report?ext=" + body.name.split(".").pop()?.toLowerCase() : "/api/logic", {
        method: "POST", headers, body: report ? body : JSON.stringify(body),
        signal: AbortSignal.timeout(report ? 360000 : 15000),
      });
      if (res.status === 401) requireLogin();
      const result = await res.json();
      if (!res.ok) throw new Error(result.error);
      if (report) {
        const summary = zh ? `新增 ${result.added} 条（待映射 ${result.unmapped}），重复 ${result.duplicate}，无效 ${result.invalid}`
          : `Added ${result.added}, unmapped ${result.unmapped}, duplicates ${result.duplicate}, invalid ${result.invalid}`;
        messages.info(summary, 8); setUpload(false); selectFile(); resetFilters();
      } else if (action === "create") {
        messages.success(result.enabled ? (zh ? "金融逻辑已保存并启用" : "Logic added and enabled")
          : (zh ? "已保存为待映射逻辑" : "Saved for mapping"));
        setEditor(false); resetFilters(); setDetail(result.id);
      } else messages.success(zh ? "已更新，下次排期生效" : "Updated for the next planning cycle");
    } catch (e) {
      const code = e instanceof Error ? e.message : "";
      const reason = problems[code] ?? (report ? (zh ? "未确认提取结果，请先检查记录，避免重复计费。" : "Unknown import result. Check before retrying.")
        : (zh ? "未保存，请检查输入和当前连接。" : "Could not save. Check the form and connection."));
      if (report || action === "create") setProblem(reason); else messages.error(reason);
      if (report) { setConsent(false); setRetry(code === "console_report_retry_required"); }
    } finally { sending.current = false; setBusy(""); }
  }

  return <ModulePage>
    {holder}
    <div className="logic-library">
      <div className="logic-top">
        <div>
          <Typography.Title level={4} style={{ margin: 0 }}>{zh ? "金融逻辑库" : "Financial logic"}</Typography.Title>
          <Typography.Text type="secondary">{zh
            ? `已启用 ${items.filter(r => r.enabled).length} / ${items.length} 条 · 普通探索按逻辑轮换，自动匹配字段与算子`
            : `${items.filter(r => r.enabled).length} of ${items.length} enabled · Applied during ordinary exploration`}</Typography.Text>
        </div>
        <Space wrap>
          <Button icon={<CloudUploadOutlined />} disabled={disabled} onClick={() => { selectFile(); setUpload(true); }}>
            {zh ? "导入研报" : "Import report"}</Button>
          <Button type="primary" icon={<PlusOutlined />} disabled={disabled} onClick={() => { setProblem(""); setEditor(true); }}>
            {zh ? "新增逻辑" : "Add logic"}</Button>
        </Space>
      </div>
      {error && <Alert type="error" showIcon message={zh ? "逻辑库读取失败" : "Could not load library"} />}
      <Space wrap>
        <Input prefix={<SearchOutlined style={{ color: token.colorTextQuaternary }} />} style={{ width: 268 }}
          value={query} allowClear placeholder={zh ? "搜索逻辑名称、假设或概念" : "Search name, claim or concept"}
          onChange={e => { setQuery(e.target.value); setPage(1); }} />
        <Select placeholder={zh ? "全部来源" : "Source"} style={{ width: 132 }} allowClear value={source}
          options={Object.entries(origins).map(([value, label]) => ({ value, label }))}
          onChange={key => { setPage(1); setSource(key); }} />
        <Select placeholder={zh ? "全部类别" : "Category"} style={{ width: 150 }} allowClear value={family}
          options={Object.keys(data?.families ?? {}).map(value => ({ value, label: familyLabel(value) }))}
          onChange={key => { setPage(1); setFamily(key); }} />
      </Space>
      <Table<Row> size="middle" rowKey="template_id" dataSource={list} loading={loading && !data}
        scroll={compact ? undefined : { x: 860 }} pagination={{ current: page, pageSize: 10, showSizeChanger: false, onChange: setPage,
          showTotal: n => zh ? `共 ${n} 条` : `${n} entries` }}
        columns={[
          { title: zh ? "逻辑与假设" : "Logic and hypothesis", render: (_, r) => <div className="logic-cell">
            <button type="button" className="logic-name" style={{ color: token.colorPrimary }} onClick={() => setDetail(r.template_id)}>{r.name}</button>
            <Typography.Text type="secondary">{r.hypothesis}</Typography.Text>
            {compact && <Typography.Text type="secondary">{familyLabel(r.family)} · {origins[r.source]} · {zh ? "已送测 " : "Attempts "}{r.uses}</Typography.Text>}
          </div> },
          { responsive: ["sm"], title: zh ? "研究类别" : "Category", width: 138, render: (_, r) => <Tag color={colors[r.family]}>{familyLabel(r.family)}</Tag> },
          { responsive: ["sm"], title: zh ? "来源" : "Source", width: 108, render: (_, r) => origins[r.source] },
          { responsive: ["sm"], title: zh ? "已送测" : "Attempts", dataIndex: "uses", width: 108, sorter: (a,b) => a.uses-b.uses },
          { title: zh ? (compact ? "启用" : "参与探索") : "Enabled", width: compact ? 90 : 106, render: (_,r) => r.available
            ? <Switch aria-label={r.name} checked={r.enabled} disabled={disabled} loading={busy === r.template_id}
                onChange={enabled => send(r.template_id, { id: r.template_id, enabled })} />
            : <Tag>{zh ? "待映射" : "Unmapped"}</Tag> },
          { responsive: ["sm"], title: zh ? "操作" : "Actions", width: 100, render: (_,r) =>
            <Button className="ag-table-action" type="link" onClick={() => setDetail(r.template_id)}>{zh ? "查看详情" : "Details"}</Button> },
        ]} />
    </div>
    {editor && <LogicEditor zh={zh} concepts={data?.concepts ?? []} aliases={data?.aliases ?? {}} busy={!!busy} disabled={disabled}
      onClose={() => setEditor(false)} problem={problem} onSave={v => send("create", v)} />}
    <Drawer title={zh ? "逻辑详情" : "Logic details"} width={576} open={!!selected} onClose={() => setDetail("")}>
      {selected && <Space direction="vertical" size={16} style={{width:"100%"}}>
        <div><Space><Typography.Title level={4} style={{margin:0}}>{selected.name}</Typography.Title>
          <Tag>{origins[selected.source]}</Tag><Tag color={colors[selected.family]}>{familyLabel(selected.family)}</Tag></Space>
          <Typography.Paragraph style={{marginTop:10}}>{selected.hypothesis}</Typography.Paragraph>
          {selected.claim && <Alert type="info" message={describe(selected.claim, zh)} />}</div>
        {selected.evidence.map((text, i) => <Typography.Paragraph key={i} type="secondary">{zh ? "研报依据 · " : "Evidence · "}{text}</Typography.Paragraph>)}
        <div><Typography.Text strong><FileSearchOutlined /> {zh ? "本地公式预览" : "Local formula preview"}</Typography.Text>
          <div><Typography.Text type="secondary">{zh ? "最多显示 3 条通过本地校验的示例，未发起回测。" : "Up to three locally validated examples. No simulations."}</Typography.Text></div></div>
        {preview.loading ? <Spin /> : preview.error ? <Alert type="error" message={zh ? "无法读取本地目录" : "Catalog unavailable"} /> :
          preview.data?.examples.length ? preview.data.examples.map(v => <div key={v.formula} className="logic-example"
            style={{background: token.colorFillQuaternary, borderColor: token.colorBorderSecondary}}>
            <Typography.Paragraph copyable className="logic-expression">{v.formula}</Typography.Paragraph>
            <Space wrap size={[0,5]}>{v.fields.map(x => <Tag key={x} color="blue">{x}</Tag>)}
              {v.operators.filter(x=>x.length>1).map(x => <Tag key={x}>{x}</Tag>)}</Space></div>)
            : <Empty description={preview.data?.status === "unmapped" ? (zh ? "概念或关系待映射，暂不参与生成" : "Waiting for mapping")
              : (zh ? "当前字段画像或算子无法生成可用候选" : "No eligible candidates with the current catalog")} />}
      </Space>}
    </Drawer>
    <Modal title={zh ? "从研报提取金融逻辑" : "Extract logic from a report"} open={upload} closable={!busy}
      maskClosable={!busy} onCancel={() => setUpload(false)} cancelButtonProps={{ disabled: !!busy }}
      okText={retry ? (zh ? "确认重新提取" : "Retry extraction") : (zh ? "上传并提取" : "Upload and extract")}
      confirmLoading={busy === "report"} okButtonProps={{disabled: !file || !consent || !data?.report_ready || disabled}}
      onOk={() => file && send("report", file)}>
      <Space direction="vertical" size={16} style={{width:"100%"}}>
        <Typography.Text type="secondary">{zh ? "仅提取正文中的金融关系。通过格式校验和查重的逻辑将入库，缺少映射的条目保持停用。" : "Text-only extraction. Valid unique claims are saved. Unmapped claims stay disabled."}</Typography.Text>
        {!data?.report_ready && <Alert type="warning" showIcon message={zh ? "未配置 DEEPSEEK_API_KEY，可在本地 .env 中设置。手工添加不需要密钥。" : "Set DEEPSEEK_API_KEY in the local .env to enable imports."} />}
        <Upload.Dragger accept={extensions.map(x => "."+x).join(",")} disabled={!!busy || !data?.report_ready}
          maxCount={1} showUploadList={false} beforeUpload={f => {
            const ext = f.name.split(".").pop()?.toLowerCase() ?? "";
            if (!extensions.includes(ext) || !f.size || f.size > (["md","txt"].includes(ext)?8:32)*1024*1024) {
              selectFile(); setProblem(zh ? "请检查文件格式和大小。" : "Invalid file size or format.");
            } else selectFile(f);
            return false;
          }}>
          <CloudUploadOutlined style={{ fontSize: 32, color: token.colorPrimary }}/>
          <p>{file?.name ?? (zh ? "点击或拖入一份研报" : "Choose or drop one report")}</p>
          <Typography.Text type="secondary">PDF / Word / PowerPoint ≤ 32 MiB · TXT / MD ≤ 8 MiB</Typography.Text>
        </Upload.Dragger>
        {problem && <Alert type="error" message={problem} showIcon />}
        <Checkbox disabled={!file || !!busy} checked={consent} onChange={e => setConsent(e.target.checked)}>
          {zh ? "我有权将此文件发送给 DeepSeek，并同意可能产生的解析和模型费用。远端文件设置为 1 小时后过期。" : "I can share this report with DeepSeek and accept possible charges. Remote file expires in one hour."}
        </Checkbox>
      </Space>
    </Modal>
  </ModulePage>;
}
