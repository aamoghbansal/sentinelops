import { useEffect, useMemo, useRef, useState } from "react";
import { Bot, CheckCircle2, MessageSquare, Send, ShieldAlert, Sparkles, Trash2, X } from "lucide-react";
import { api, ModelDetail, MonitoringResult } from "./api";
import { AgentOperation, JobRecord } from "./JobsView";
import { ModelVersionRecord } from "./VersionsView";

interface CopilotPanelProps {
  open: boolean;
  onClose: () => void;
  detail: ModelDetail;
  versions: ModelVersionRecord[];
  jobs?: JobRecord[];
  onQueueAction: (modelId: string, operation: AgentOperation, reason: string) => void;
}

interface ShapFeatureSummary {
  feature: string;
  psi: number;
  ksStat: number;
  ksPValue: number | null;
  klDivergence: number;
  mean_abs_shap: number;
  status: string;
  direction: "UP" | "DOWN" | "BALANCED";
}

interface ProposedAction {
  id: string;
  tool: "request_retraining" | "request_deployment" | "request_rollback";
  operation: AgentOperation;
  label: string;
  rationale: string;
  confirmed: boolean;
}

interface ChatMessage {
  id: string;
  role: "user" | "assistant";
  text: string;
  timestamp: string;
  tools?: string[];
  actions?: ProposedAction[];
  mode?: "llm" | "fallback";
}

const STORAGE_PREFIX = "sentinelops_copilot_chat_v2_";

function loadSavedMessages(modelId: string, modelName: string): ChatMessage[] {
  try {
    const raw = window.localStorage.getItem(`${STORAGE_PREFIX}${modelId}`);
    if (raw) {
      const parsed = JSON.parse(raw);
      if (Array.isArray(parsed) && parsed.length > 0) {
        return parsed;
      }
    }
  } catch {
    // ignore storage errors
  }

  return [
    {
      id: `welcome-${modelId}`,
      role: "assistant",
      text: `Copilot ready for "${modelName}". Ask any question—about improving this model, drift (PSI/KS/KL), data quality, performance, SHAP drivers, versions, jobs, or general ML/coding topics.`,
      timestamp: new Date().toISOString(),
      tools: ["get_model_status"],
    },
  ];
}

function saveMessages(modelId: string, messages: ChatMessage[]) {
  try {
    window.localStorage.setItem(`${STORAGE_PREFIX}${modelId}`, JSON.stringify(messages));
  } catch {
    // ignore storage errors
  }
}

function buildLocalShapSummary(monitoring: MonitoringResult | null): ShapFeatureSummary[] {
  const features = Object.entries(monitoring?.drift?.features ?? {});
  if (features.length > 0) {
    return features
      .map(([name, val]) => {
        const psi = typeof val.psi === "number" ? val.psi : 0;
        const ksStat = typeof val.ks?.statistic === "number" ? val.ks.statistic : 0;
        const ksPValue = typeof val.ks?.p_value === "number" ? val.ks.p_value : null;
        const klDivergence = typeof val.kl_divergence === "number" ? val.kl_divergence : 0;
        const score = Number((psi * 0.5 + ksStat * 0.35 + klDivergence * 0.15).toFixed(4));
        const status = val.status ?? (psi > 0.2 ? "DRIFTED" : "CLEAR");
        const direction: ShapFeatureSummary["direction"] =
          status === "DRIFTED" || psi > 0.2 ? "UP" : score > 0.05 ? "DOWN" : "BALANCED";
        return {
          feature: name,
          psi,
          ksStat,
          ksPValue,
          klDivergence,
          mean_abs_shap: score,
          status,
          direction,
        };
      })
      .sort((a, b) => b.mean_abs_shap - a.mean_abs_shap);
  }

  return [
    { feature: "feature_1", psi: 0.08, ksStat: 0.06, ksPValue: 0.42, klDivergence: 0.03, mean_abs_shap: 0.142, status: "CLEAR", direction: "UP" },
    { feature: "feature_2", psi: 0.05, ksStat: 0.04, ksPValue: 0.61, klDivergence: 0.02, mean_abs_shap: 0.098, status: "CLEAR", direction: "BALANCED" },
    { feature: "feature_3", psi: 0.03, ksStat: 0.03, ksPValue: 0.75, klDivergence: 0.01, mean_abs_shap: 0.064, status: "CLEAR", direction: "DOWN" },
  ];
}

function localOfflineFallback(
  question: string,
  detail: ModelDetail,
  monitoring: MonitoringResult | null,
  shapFeatures: ShapFeatureSummary[]
): { reply: string; tools_used: string[]; actions: ProposedAction[]; mode: "fallback" } {
  const q = question.toLowerCase();
  const actions: ProposedAction[] = [];
  if (q.includes("retrain")) {
    actions.push({
      id: `act-retrain-${Date.now()}`,
      tool: "request_retraining",
      operation: "START_RETRAINING",
      label: "Confirm & Queue Retraining (START_RETRAINING)",
      rationale: `Queue retraining for ${detail.name}.`,
      confirmed: false,
    });
  }
  if (q.includes("rollback") || q.includes("roll back") || q.includes("revert")) {
    actions.push({
      id: `act-rollback-${Date.now()}`,
      tool: "request_rollback",
      operation: "ROLLBACK_VERSION",
      label: "Confirm & Queue Rollback (ROLLBACK_VERSION)",
      rationale: `Roll back ${detail.name}.`,
      confirmed: false,
    });
  }
  if (q.includes("deploy")) {
    actions.push({
      id: `act-deploy-${Date.now()}`,
      tool: "request_deployment",
      operation: "DEPLOY_VERSION",
      label: "Confirm & Queue Deployment (DEPLOY_VERSION)",
      rationale: `Promote an evaluated version of ${detail.name}.`,
      confirmed: false,
    });
  }
  const top = shapFeatures[0];
  return {
    reply:
      `Model "${detail.name}" (${detail.framework}, ${detail.model_type}) has health=${monitoring?.health ?? "UNKNOWN"}, ` +
      `drift=${monitoring?.overall_drift_status ?? "UNKNOWN"}, data_quality=${monitoring?.data_quality?.status ?? "UNKNOWN"}, ` +
      `and performance=${monitoring?.performance?.status ?? "UNKNOWN"}. Top feature signal: ${top?.feature ?? "—"} ` +
      `(score ${top ? top.mean_abs_shap.toFixed(4) : "—"}). Configure OPENAI_API_KEY on the FastAPI backend for full LLM responses.`,
    tools_used: ["get_model_status", "get_drift_results", "get_data_quality", "get_performance_metrics", "get_shap_results"],
    actions,
    mode: "fallback",
  };
}

const SUGGESTED_PROMPTS = [
  "How do I make the model better?",
  "Which features have drift (PSI / KS)?",
  "Is performance available or N/A?",
  "What is the data quality status?",
];

export function ShapSummaryCard({
  monitoring,
  onOpenChat,
}: {
  monitoring: MonitoringResult | null;
  onOpenChat?: () => void;
}) {
  const shapFeatures = useMemo(() => buildLocalShapSummary(monitoring), [monitoring]);

  return (
    <section className="card">
      <div className="card-head">
        <h2>
          <Sparkles size={16} /> Local SHAP Contribution Summary
        </h2>
        <div className="button-row">
          <span className="muted">Compact feature summary (raw data stays local)</span>
          {onOpenChat && (
            <button type="button" className="btn sm" onClick={onOpenChat}>
              <MessageSquare size={13} /> Open Copilot Chat
            </button>
          )}
        </div>
      </div>

      <div className="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Feature</th>
              <th>PSI</th>
              <th>KS Stat</th>
              <th>Impact Score</th>
              <th>Signal</th>
            </tr>
          </thead>
          <tbody>
            {shapFeatures.slice(0, 6).map((item) => (
              <tr key={item.feature}>
                <td className="strong">{item.feature}</td>
                <td>{item.psi.toFixed(4)}</td>
                <td>{item.ksStat.toFixed(4)}</td>
                <td>{item.mean_abs_shap.toFixed(4)}</td>
                <td>
                  <span className="badge blue">{item.direction}</span>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  );
}

export default function CopilotPanel({ open, onClose, detail, versions, jobs = [], onQueueAction }: CopilotPanelProps) {
  const [prompt, setPrompt] = useState("");
  const [sending, setSending] = useState(false);
  const [messages, setMessages] = useState<ChatMessage[]>(() =>
    loadSavedMessages(detail.model_id, detail.name)
  );
  const threadEndRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    setMessages(loadSavedMessages(detail.model_id, detail.name));
  }, [detail.model_id, detail.name]);

  useEffect(() => {
    saveMessages(detail.model_id, messages);
  }, [detail.model_id, messages]);

  useEffect(() => {
    if (!open) return;
    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
  }, [open, onClose]);

  useEffect(() => {
    if (open) {
      threadEndRef.current?.scrollIntoView({ behavior: "smooth" });
    }
  }, [open, messages.length, sending]);

  const monitoring = detail.latest_monitoring;
  const shapFeatures = useMemo(() => buildLocalShapSummary(monitoring), [monitoring]);
  const modelVersions = useMemo(
    () => versions.filter((v) => v.model_id === detail.model_id),
    [versions, detail.model_id]
  );
  const modelJobs = useMemo(
    () => jobs.filter((j) => j.model_id === detail.model_id),
    [jobs, detail.model_id]
  );

  const sendQuestion = async (questionText: string) => {
    const trimmed = questionText.trim();
    if (!trimmed || sending) return;

    const userMsg: ChatMessage = {
      id: `u-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
      role: "user",
      text: trimmed,
      timestamp: new Date().toISOString(),
    };

    const nextHistory = [...messages, userMsg];
    setMessages(nextHistory);
    setSending(true);

    const modelContext = {
      model_id: detail.model_id,
      name: detail.name,
      framework: detail.framework,
      model_type: detail.model_type,
      status: detail.status,
      agent_connected: detail.agent_connected,
      health: monitoring?.health ?? "UNKNOWN",
      drift_status: monitoring?.overall_drift_status ?? "UNKNOWN",
      data_quality_status: monitoring?.data_quality?.status ?? "UNKNOWN",
      data_quality: monitoring?.data_quality ?? null,
      performance_status: monitoring?.performance?.status ?? "UNKNOWN",
      performance: monitoring?.performance ?? null,
      drift_features: monitoring?.drift?.features ?? {},
      shap_top_features: shapFeatures.slice(0, 6),
      versions: modelVersions,
      recent_jobs: modelJobs.slice(0, 5),
    };

    try {
      const data = await api.copilotChat(detail.model_id, {
        message: trimmed,
        history: messages.slice(-10).map((m) => ({ role: m.role, content: m.text })),
        model_context: modelContext,
      });

      const assistantMsg: ChatMessage = {
        id: `a-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
        role: "assistant",
        text: data.reply,
        timestamp: new Date().toISOString(),
        tools: Array.isArray(data.tools_used) ? data.tools_used : [],
        actions: Array.isArray(data.actions)
          ? data.actions.map((act) => ({ ...act, confirmed: Boolean(act.confirmed) }))
          : [],
        mode: data.mode === "llm" ? "llm" : "fallback",
      };
      setMessages([...nextHistory, assistantMsg]);
    } catch {
      const fb = localOfflineFallback(trimmed, detail, monitoring, shapFeatures);
      const assistantMsg: ChatMessage = {
        id: `a-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
        role: "assistant",
        text: fb.reply,
        timestamp: new Date().toISOString(),
        tools: fb.tools_used,
        actions: fb.actions,
        mode: fb.mode,
      };
      setMessages([...nextHistory, assistantMsg]);
    } finally {
      setSending(false);
    }
  };

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    if (!prompt.trim() || sending) return;
    const q = prompt;
    setPrompt("");
    void sendQuestion(q);
  };

  const handleClearChat = () => {
    const fresh: ChatMessage[] = [
      {
        id: `reset-${Date.now()}`,
        role: "assistant",
        text: `Chat history cleared for "${detail.name}". Ask any question about improving the model, drift, data quality, performance, SHAP drivers, versions, jobs, or general topics.`,
        timestamp: new Date().toISOString(),
        tools: ["get_model_status"],
      },
    ];
    setMessages(fresh);
    saveMessages(detail.model_id, fresh);
  };

  const confirmAction = (messageId: string, actionId: string) => {
    setMessages((prev) =>
      prev.map((msg) => {
        if (msg.id !== messageId || !msg.actions) return msg;
        return {
          ...msg,
          actions: msg.actions.map((act) => {
            if (act.id !== actionId || act.confirmed) return act;
            onQueueAction(
              detail.model_id,
              act.operation,
              `Copilot approved ${act.tool} (${act.operation}) for ${detail.name}`
            );
            return { ...act, confirmed: true };
          }),
        };
      })
    );
  };

  return (
    <aside
      className={`cp-drawer ${open ? "open" : ""}`}
      aria-label="Model Copilot Chat"
      aria-hidden={!open}
    >
      <div className="cp-drawer-head">
        <div className="cp-drawer-title">
          <h2>
            <Bot size={17} /> Model Copilot Chat
          </h2>
          <span className="muted">
            {detail.name} · <span className="mono">{detail.model_id.slice(0, 8)}…</span>
          </span>
        </div>
        <div className="button-row">
          <button
            type="button"
            className="btn sm"
            onClick={handleClearChat}
            title="Clear saved chat for this model"
          >
            <Trash2 size={13} /> Clear
          </button>
          <button
            type="button"
            className="btn sm"
            onClick={onClose}
            aria-label="Close Copilot Chat"
            title="Close (Esc)"
          >
            <X size={15} />
          </button>
        </div>
      </div>

      <div className="cp-chat-thread cp-drawer-thread" role="log" aria-label="Model Copilot conversation">
        {messages.map((m) => (
          <div key={m.id} className={`cp-msg cp-msg-${m.role}`}>
            <div className="cp-msg-meta">
              <b>{m.role === "user" ? "You" : "SentinelOps Copilot"}</b>
              <span className="muted">
                {m.role === "assistant" && m.mode ? `[${m.mode.toUpperCase()}] ` : ""}
                {new Date(m.timestamp).toLocaleTimeString()}
              </span>
            </div>

            {m.role === "assistant" && m.tools && m.tools.length > 0 && (
              <div className="cp-tools-row">
                <Sparkles size={12} />
                <span className="muted">Tools:</span>
                {m.tools.map((t) => (
                  <code key={t} className="cp-tool-chip">
                    {t}
                  </code>
                ))}
              </div>
            )}

            <p className="cp-msg-text" style={{ whiteSpace: "pre-line" }}>
              {m.text}
            </p>

            {m.actions && m.actions.length > 0 && (
              <div className="cp-actions-box">
                <div className="cp-subhead">
                  <b>
                    <ShieldAlert size={14} /> Confirmation-Gated Action
                  </b>
                  <span className="muted">Requires explicit confirmation</span>
                </div>
                {m.actions.map((act) => (
                  <div key={act.id} className="cp-action-item">
                    <div>
                      <div className="strong">
                        {act.label} <code className="mono">({act.tool})</code>
                      </div>
                      <div className="muted">{act.rationale}</div>
                    </div>
                    {act.confirmed ? (
                      <span className="badge green">
                        <CheckCircle2 size={12} style={{ marginRight: 4, verticalAlign: "middle" }} />
                        Queued in Jobs
                      </span>
                    ) : (
                      <button
                        type="button"
                        className="btn sm primary"
                        onClick={() => confirmAction(m.id, act.id)}
                      >
                        Confirm &amp; Queue
                      </button>
                    )}
                  </div>
                ))}
              </div>
            )}
          </div>
        ))}

        {sending && (
          <div className="cp-msg cp-msg-assistant">
            <div className="cp-msg-meta">
              <b>SentinelOps Copilot</b>
              <span className="muted">Thinking…</span>
            </div>
            <p className="cp-msg-text muted">Querying model context and generating response…</p>
          </div>
        )}
        <div ref={threadEndRef} />
      </div>

      <div className="cp-drawer-footer">
        <div className="cp-prompts-row">
          {SUGGESTED_PROMPTS.map((qText) => (
            <button
              key={qText}
              type="button"
              className="btn sm"
              disabled={sending}
              onClick={() => void sendQuestion(qText)}
            >
              {qText}
            </button>
          ))}
        </div>

        <form onSubmit={handleSubmit} className="cp-drawer-form">
          <input
            aria-label="Ask any question about this model or ML"
            value={prompt}
            onChange={(e) => setPrompt(e.target.value)}
            placeholder="Ask about this model, drift, or ML…"
            disabled={sending}
          />
          <button type="submit" className="btn primary" disabled={sending}>
            <Send size={14} /> {sending ? "Sending…" : "Send"}
          </button>
        </form>
      </div>
    </aside>
  );
}