export type Condition = { concept: string; horizon: number; state: string; effect: string };
export type Claim = { concept: string; horizon: number; behavior: string; direction: string;
  reference: string; forecast: number; condition: Condition | null };
export type Definition = { name: string; hypothesis: string; claim: Claim | null };
export const labels = {
  level: ["当前水平", "Level"], change: ["绝对变化", "Change"], return: ["价格涨跌幅", "Price return"],
  volatility: ["历史波动", "Volatility"], abnormal_level: ["偏离自身常态", "Historical deviation"],
  cross_section: ["全市场", "Market"], industry: ["行业内", "Industry"], subindustry: ["子行业内", "Subindustry"],
  positive: ["正向", "Positive"], negative: ["负向", "Negative"],
  strengthen: ["增强", "Strengthen"], weaken: ["减弱", "Weaken"], require: ["仅此时生效", "Required"],
  reverse: ["方向翻转", "Reverse"], high: ["高于自身常态", "Above normal"], low: ["低于自身常态", "Below normal"],
} as Record<string, string[]>;
export function describe(c: Claim, zh: boolean) {
  const label = (s: string) => labels[s]?.[zh ? 0 : 1] ?? s;
  const period = (n: number) => n ? (zh ? n + " 日" : n + "d") : (zh ? "未指定" : "unspecified");
  const b = c.condition;
  const window = c.behavior === "level" ? "" : " (" + period(c.horizon) + ")";
  const target = (zh ? "未来相对收益" : "Future relative return") + " (" + period(c.forecast) + ")";
  return [c.concept, label(c.behavior) + window, label(c.reference), label(c.direction), target,
    b && [b.concept, label(b.state) + " (" + period(b.horizon) + ")", label(b.effect)].join(" ")].filter(Boolean).join(" · ");
}
