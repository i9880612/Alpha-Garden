import { createContext, useContext, useEffect, useRef, useState } from "react";
import { awaitingReceipt, postJson, requestIdentity, type JobReceipt, type JobRequest, type Jobs, type PendingRequest, type Session } from "./console";
import { useApi } from "./use-api";
import { useConsoleEvents } from "./use-events";

export function useConsoleConnection() {
  const events = useConsoleEvents();
  const session = useApi<Session>("/api/session", events.stream);
  const jobs = useApi<Jobs>("/api/jobs", events.stream);
  const [pending, setPending] = useState(false);
  const [acceptedJob, setAcceptedJob] = useState<JobReceipt | null>(null);
  const [actionError, setActionError] = useState<string | null>(null);
  const pendingRequest = useRef<PendingRequest | null>(null);
  const requestInFlight = useRef(false);
  const receipt = awaitingReceipt(acceptedJob, session.data?.csrf_token, jobs.data);
  // An observed receipt stays cleared when the history window rolls forward.
  if (acceptedJob !== receipt) setAcceptedJob(receipt);
  const awaitingJob = receipt !== null;
  useEffect(() => {
    if (!receipt) return;
    const timer = window.setTimeout(() => {
      setAcceptedJob(null);
      setActionError("console_job_receipt_missing");
    }, 30_000);
    return () => window.clearTimeout(timer);
  }, [receipt]);
  const act = async (path: string, request: unknown) => {
    if (!session.data || requestInFlight.current || awaitingJob) return;
    if (path === "/api/jobs" && jobs.data?.busy) return;
    requestInFlight.current = true;
    setPending(true);
    setActionError(null);
    const body = JSON.stringify({ path, request });
    pendingRequest.current = requestIdentity(pendingRequest.current, body, jobs.data);
    try {
      const result = await postJson(path, request, session.data.csrf_token, pendingRequest.current.id);
      pendingRequest.current = null;
      if (path === "/api/jobs") {
        setAcceptedJob({ id: result.job_id, sessionToken: session.data.csrf_token });
        return result.job_id as string;
      }
    } catch (error) {
      setActionError(error instanceof Error ? error.message : "console_operation_failed");
    } finally {
      requestInFlight.current = false;
      setPending(false);
    }
  };
  return { session, jobs, events, pending: pending || awaitingJob, actionError,
    awaitingJobId: receipt?.id ?? null,
    canOperate: events.connected && !!session.data?.ready && !session.data.read_only && !jobs.error && !!jobs.data && !jobs.data.busy && !pending && !awaitingJob,
    start: (request: JobRequest) => act("/api/jobs", request), stop: (id: string) => act("/api/jobs/stop", { job_id: id }) };
}

export const Context = createContext<ReturnType<typeof useConsoleConnection> | null>(null);
export const useConsole = () => {
  const value = useContext(Context);
  if (!value) throw new Error("Console provider missing");
  return value;
};
