import { useMemo, useState } from "react";
import { Alert, AutoComplete, Button, Drawer, Form, Input, InputNumber, Select, Space, Switch, Typography } from "antd";
import { labels, type Claim, type Condition, type Definition } from "./logic";

const initial: Claim = { concept: "股价", horizon: 5, behavior: "return", direction: "negative",
  reference: "industry", forecast: 5, condition: null };
const defaultCondition: Condition = { concept: "成交量", horizon: 22, state: "high", effect: "strengthen" };

interface Props {
  zh: boolean; concepts: string[]; busy: boolean; disabled: boolean; problem: string;
  aliases: Record<string, string[]>;
  onClose: () => void; onSave: (value: Definition) => void;
}

const term = (text: string) => text.normalize("NFKC").trim().replace(/\s+/g, " ").toLowerCase();

export default function LogicEditor({ zh, concepts, aliases, busy, disabled, onSave, onClose, problem }: Props) {
  const [form] = Form.useForm();
  const [claim, set] = useState<Claim>(initial);
  const cond = claim.condition;
  const catalog = useMemo(() => {
    const names = new Map<string, Set<string>>();
    const terms = new Map<string, string[]>();
    function add(word: string, label: string) {
      const key = term(word);
      if (!names.has(key)) names.set(key, new Set());
      names.get(key)!.add(label);
      terms.set(label, [...(terms.get(label) ?? []), key]);
    }
    for (const label of concepts) {
      add(label, label);
      if (label.includes(" · ")) add(label.split(" · ")[0], label);
    }
    for (const [word, matches] of Object.entries(aliases)) for (const label of matches) add(word, label);
    return { names, choices: concepts.map(value => ({value, terms: terms.get(value) ?? []})) };
  }, [concepts, aliases]);
  const matches = (text: string) => catalog.names.get(term(text));
  const price = (text: string) => matches(text)?.has("股价") ?? false;
  const options = (keys: string[]) => keys.map(value => ({value, label:labels[value][zh ? 0 : 1]}));
  const patch = (change: Partial<Claim>) => set({ ...claim, ...change });
  const changeCondition = (change: Partial<Condition>) => patch({ condition: { ...(cond ?? defaultCondition), ...change } });
  const concept = (value: string, onChange: (v: string) => void) => <AutoComplete value={value} onChange={onChange}
    style={{width:"100%"}} popupMatchSelectWidth={Math.min(460, window.innerWidth - 42)} allowClear
    options={catalog.choices} optionRender={opt => <span title={String(opt.value)}>{opt.value}</span>}
    filterOption={(input, opt) => !!opt?.terms.some((s: string) => s.includes(term(input)))}
    placeholder={zh ? "搜索中英文指标" : "Search economic metrics"} />;
  const days = (value: number, change: (days:number) => void) => <InputNumber style={{width:"100%"}}
    precision={0} value={value || null} min={1} max={2500} onChange={v => change(v ?? 0)}
    placeholder={zh ? "未指定" : "Unspecified"} />;
  const inputs = [claim.concept, cond?.concept ?? ""];
  const ambiguous = inputs.some(x => (matches(x)?.size ?? 0) > 1);
  const needMapping = inputs.some(x => x && !matches(x));
  const valid = claim.concept.trim() && (!cond || cond.concept.trim());
  return <Drawer title={zh ? "新增金融逻辑" : "Add financial logic"} width={548} open onClose={onClose} closable={!busy}
    maskClosable={!busy} footer={<Space style={{display:"flex",justifyContent:"end"}}>
      <Button disabled={busy} onClick={onClose}>{zh ? "取消" : "Cancel"}</Button>
      <Button type="primary" loading={busy} disabled={disabled || !valid} onClick={() => form.submit()}>{zh ? "保存逻辑" : "Save logic"}</Button>
    </Space>}>
    <Form form={form} layout="vertical" className="logic-editor" requiredMark={false} onFinish={values => onSave({ ...values, claim })}>
      <Form.Item name="name" label={zh ? "逻辑名称" : "Name"} rules={[{required:true,whitespace:true,message:zh?"请输入名称":"Name required"}]}>
        <Input maxLength={80} placeholder={zh ? "例如，行业内放量反转" : "e.g. Volume-confirmed reversal"} /></Form.Item>
      <Form.Item name="hypothesis" label={zh ? "金融假设" : "Hypothesis"} rules={[{required:true,whitespace:true,message:zh?"请描述假设":"Hypothesis required"}]}>
        <Input.TextArea maxLength={600} rows={3} placeholder={zh ? "用自然语言说明预期关系及依据" : "Describe the expected relationship"} /></Form.Item>
      <Typography.Title level={5}>{zh ? "观察与预测" : "Observation and forecast"}</Typography.Title>
      <Typography.Paragraph type="secondary">{zh
        ? `本地目录可选 ${concepts.length.toLocaleString()} 个指标口径。支持中文别名和英文指标名，不需要填写字段或算子。`
        : `${concepts.length.toLocaleString()} local metric definitions. Search by name, not by formula.`}</Typography.Paragraph>
      <div className="logic-grid">
        <Form.Item label={zh ? "金融概念" : "Concept"}>{concept(claim.concept, v => {
          const changeMeasure = claim.behavior === "return" && v && matches(v) && !price(v);
          patch({concept:v ?? "", ...(changeMeasure ? {behavior:"level", horizon:0} : {})});
        })}</Form.Item>
        <Form.Item label={zh ? "观测方式" : "Measurement"}>
          <Select value={claim.behavior} options={options(["level","change","return","volatility","abnormal_level"]
            .filter(k=>k!=="return" || price(claim.concept) || !matches(claim.concept)))}
            onChange={v => patch({behavior:v, horizon:v==="level"?0:claim.horizon})} /></Form.Item>
        <Form.Item label={zh ? "比较范围" : "Comparison"}><Select value={claim.reference}
          options={options(["cross_section","industry","subindustry"])} onChange={v=>patch({reference:v})} /></Form.Item>
        <Form.Item label={zh ? "与未来相对收益的关系" : "Expected direction"}><Select value={claim.direction}
          options={options(["positive","negative"])} onChange={v=>patch({direction:v})} /></Form.Item>
        {claim.behavior!=="level" && <Form.Item label={zh ? "观察期（交易日）" : "Lookback (days)"}>{days(claim.horizon,v=>patch({horizon:v}))}</Form.Item>}
        <Form.Item label={zh ? "预测期（交易日）" : "Forecast (days)"}>{days(claim.forecast,v=>patch({forecast:v}))}</Form.Item>
      </div>
      <Typography.Paragraph type="secondary">{zh ? "观察期留空时由系统选择。预测期只记录研究目标，不参与信号计算。" : "Blank lookbacks are selected locally. The forecast horizon is not a signal input."}</Typography.Paragraph>
      <Space style={{marginBottom:16}}><Switch checked={!!cond} onChange={checked=>patch({condition:checked?defaultCondition:null})}/>
        <Typography.Text strong>{zh ? "附加条件" : "Condition"}</Typography.Text></Space>
      {cond && <div className="logic-grid">
        <Form.Item label={zh ? "条件概念" : "Condition concept"}>{concept(cond.concept, v=>changeCondition({concept:v ?? ""}))}</Form.Item>
        <Form.Item label={zh ? "历史参照期（交易日）" : "History (days)"}>{days(cond.horizon,v=>changeCondition({horizon:v}))}</Form.Item>
        <Form.Item label={zh ? "条件状态" : "State"}><Select value={cond.state} options={options(["high","low"])} onChange={v=>changeCondition({state:v})}/></Form.Item>
        <Form.Item label={zh ? "作用方式" : "Effect"}><Select value={cond.effect}
          options={options(["strengthen","weaken","require","reverse"])} onChange={v=>changeCondition({effect:v})}/></Form.Item>
      </div>}
      {ambiguous && <Alert type="warning" message={zh ? "同名指标有多个口径。请从列表中选择，留空口径时仅保存为待映射。" : "Multiple definitions match. Choose one or save as unmapped."} />}
      {needMapping && <Alert type="info" message={zh ? "未识别的概念将保留为待映射，不参与排期。" : "Unmapped concepts are stored but not scheduled."} />}
      {problem && <Alert type="error" showIcon message={problem} />}
    </Form>
  </Drawer>;
}
