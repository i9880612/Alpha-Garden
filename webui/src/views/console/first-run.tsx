import { useState, type ReactNode } from "react";
import { Alert, Button, Form, Input, Spin, Typography } from "antd";
import { LockOutlined, MailOutlined } from "@ant-design/icons";
import { postJson } from "@/api/console";
import { useConsole } from "@/api/use-console";
import logoUrl from "@/assets/logo/logo-full.svg";

function setupError(code: string, zh: boolean) {
  switch (code) {
    case "worldquant_authentication_rejected":
    case "console_setup_invalid":
      return zh ? "请检查 BRAIN 邮箱和密码，再试一次。" : "Check your BRAIN email and password, then try again.";
    case "console_setup_pending":
      return zh ? "部分收益曲线尚未就绪，请稍后用相同账号重试。" : "Some PnL curves are pending. Retry with the same account later.";
    case "console_setup_scope_changed":
      return zh ? "此数据卷已关联其他账号。请使用上次同步的邮箱。" : "This volume belongs to another account. Use the original email.";
    default:
      return zh ? "同步尚未完成。请检查网络并用相同账号重试，已保存的进度会保留。" : "Sync incomplete. Check your connection and retry with the same account. Saved progress is retained.";
  }
}

export default function FirstRun({ zh, children }: { zh: boolean; children: ReactNode }) {
  const { session } = useConsole();
  if (!session.data && !session.error) return <div className="grid min-h-screen place-items-center"><Spin /></div>;
  if (!session.data?.setup_required) return children;
  return <ConnectAccount zh={zh} token={session.data.csrf_token} />;
}

function ConnectAccount({ zh, token }: { zh: boolean; token: string }) {
  const { jobs } = useConsole();
  const [form] = Form.useForm();
  const [sending, setSending] = useState(false);
  const [error, setError] = useState("");
  const setup = jobs.data?.setup;
  const busy = sending || !!jobs.data?.busy || setup?.status === "completed";
  const failure = error || setup?.error;

  async function connect(values: { email: string; password: string }) {
    setSending(true);
    setError("");
    try {
      await postJson("/api/setup", values, token, crypto.randomUUID());
    } catch (err) {
      setError(err instanceof Error ? err.message : "console_setup_failed");
    } finally {
      form.resetFields(["password"]);
      setSending(false);
    }
  }

  return (
    <main className="grid min-h-screen place-items-center bg-slate-50 px-5 py-10 dark:bg-neutral-950">
      <section className="w-full max-w-md rounded-3xl border border-black/10 bg-white p-7 shadow-lg sm:p-10 dark:border-white/10 dark:bg-neutral-900">
        <img src={logoUrl} alt="Alpha Garden" width="188" height="47" className="mb-6 h-auto max-w-full dark:invert" />
        <h1 className="mb-3 text-xl font-semibold sm:text-2xl">{zh ? "连接 WorldQuant BRAIN" : "Connect WorldQuant BRAIN"}</h1>
        <Typography.Paragraph type="secondary">
          {zh ? "首次使用会同步字段、算子、已提交公式和收益曲线。完成后自动进入工作台，不会启动回测或提交公式。"
              : "Sync fields, operators, submitted alphas and PnL to open your workspace. Setup never starts backtests or submits alphas."}
        </Typography.Paragraph>
        <Form form={form} layout="vertical" size="large" onFinish={connect} disabled={busy} requiredMark={false}>
          <Form.Item name="email" label={zh ? "BRAIN 登录邮箱" : "BRAIN email"}
            rules={[{ required: true, type: "email", message: zh ? "请输入有效的邮箱地址" : "Enter a valid email address" }]}>
            <Input type="email" autoComplete="username" prefix={<MailOutlined />} />
          </Form.Item>
          <Form.Item name="password" label={zh ? "BRAIN 密码" : "BRAIN password"}
            rules={[{ required: true, message: zh ? "请输入密码" : "Enter your password" }]}>
            <Input.Password autoComplete="current-password" prefix={<LockOutlined />} />
          </Form.Item>
          <Button htmlType="submit" type="primary" block loading={busy}>
            {busy ? (zh ? "正在同步…" : "Syncing…") : (zh ? "连接并同步" : "Connect and sync")}
          </Button>
        </Form>
        <div className="mt-4" aria-live="polite">
          {busy ? <Alert type="info" showIcon message={setup?.status === "running" && setup.message
            ? setup.message : (zh ? "同步可能需要几分钟，关闭页面不会中断任务。" : "Sync may take several minutes. You can close this tab.")} />
            : failure && <Alert type="error" showIcon message={setupError(failure, zh)} />}
        </div>
        <Typography.Text type="secondary" className="text-xs">
          {zh ? "同步成功后，登录凭据以明文保存在本机 Docker 数据卷中。仅在可信设备上使用。" :
            "After sync, credentials are stored in plain text in your local Docker volume. Use a trusted device."}
        </Typography.Text>
      </section>
    </main>
  );
}
