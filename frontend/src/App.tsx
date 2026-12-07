import CopilotPanel, { ShapSummaryCard } from "./CopilotPanel";
import { useCallback, useEffect, useRef, useState } from "react";
import {
  AlertTriangle,
  Bot,
  Check,
  Trash2,
  Square,
  ChevronLeft,
  Copy,
  Download,
  GitBranch,
  Home,
  KeyRound,
  LayoutDashboard,
  ListChecks,
  Activity,
  Play,
  RefreshCw,
  Settings,
  Boxes,
  ShieldCheck,
  Sparkles,
} from "lucide-react";
import { API, api, BackendModelVersion, ModelDetail, ModelSummary, MonitoringModel, MonitoringResult } from "./api";
import LandingPage, { LandingTarget } from "./LandingPage";
import ModelGenerator from "./ModelGenerator";
import VersionsView, { ModelVersionRecord } from "./VersionsView";
import JobsView, { AgentOperation, JobRecord } from "./JobsView";
import SettingsView, { PolicySettings } from "./SettingsView";

type View =
  | "landing"
  | "dashboard"
  | "models"
  | "monitoring"
  | "detail"
  | "generator"
  | "versions"
  | "jobs"
  | "settings";

type WorkspacePage = Exclude<View, "landing">;

/* ---------- helpers ---------- */

function statusTone(status: string | null | undefined) {
  switch ((status ?? "").toUpperCase()) {
    case "READY":
    case "PASSED":
    case "HEALTHY":
    case "CLEAR":
    case "GOOD":
    case "NORMAL":
      return "green";
    case "CONNECTED":
      return "blue";
    case "ERROR":
    case "FAILED":
    case "CRITICAL":
    case "DRIFTED":
      return "red";
    case "PENDING":
    case "WARNING":
    case "DEGRADED":
      return "amber";
    default:
      return "gray";
  }
}

function Badge({ status, label }: { status: string | null | undefined; label?: string }) {
  const text = label ?? status ?? "NONE";
  return <span className={`badge ${statusTone(status)}`}>{String(text).toUpperCase()}</span>;
}

function parseUtcDate(value: unknown): Date | null {
  if (typeof value !== "string") return null;
  const trimmed = value.trim();
  if (!trimmed) return null;
  // SQLite / naive ISO datetimes omit timezone info; interpret them as UTC rather than local time.
  const hasZone = /(?:Z|[+-]\d{2}:?\d{2})$/i.test(trimmed);
  const isoCandidate = /^\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}/.test(trimmed)
    ? `${trimmed.replace(" ", "T")}${hasZone ? "" : "Z"}`
    : trimmed;
  const d = new Date(isoCandidate);
  return Number.isNaN(d.getTime()) ? null : d;
}

function formatTime(value: unknown) {
  const d = parseUtcDate(value);
  return d ? d.toLocaleString() : "—";
}

function formatElapsed(value: string | null | undefined, nowMs = Date.now()) {
  const startedDate = parseUtcDate(value);
  if (!startedDate) return "00:00";
  const totalSeconds = Math.max(0, Math.floor((nowMs - startedDate.getTime()) / 1000));
  const hours = Math.floor(totalSeconds / 3600);
  const minutes = Math.floor((totalSeconds % 3600) / 60);
  const seconds = totalSeconds % 60;
  if (hours > 0) {
    return `${String(hours).padStart(2, "0")}:${String(minutes).padStart(2, "0")}:${String(seconds).padStart(2, "0")}`;
  }
  return `${String(minutes).padStart(2, "0")}:${String(seconds).padStart(2, "0")}`;
}

function errMsg(e: unknown) {
  return e instanceof Error ? e.message : String(e);
}

type CheckResult = {
  status?: string;
  prediction_test_status?: string;
  sample_prediction?: unknown;
  expected_features?: number | null;
  model_loaded?: boolean;
  model_file_exists?: boolean;
  model_path?: string;
  errors?: string[];
  received_at?: string;
};

/* ---------- small components & graphs ---------- */

function StatCard({ label, value, hint }: { label: string; value: number; hint: string }) {
  return (
    <div className="stat">
      <span className="stat-label">{label}</span>
      <b className="stat-value">{value}</b>
      <span className="stat-hint">{hint}</span>
    </div>
  );
}

function metric(value: unknown) {
  return typeof value === "number" ? value.toFixed(4) : "—";
}

type DriftMetricKey = "psi" | "ks_stat" | "kl_divergence";

type FeatureDriftEntry = NonNullable<NonNullable<MonitoringResult["drift"]>["features"]>[string];

function FeatureDriftChart({ features }: { features: [string, FeatureDriftEntry][] }) {
  const [metricKey, setMetricKey] = useState<DriftMetricKey>("psi");

  const getVal = (v: FeatureDriftEntry): number | null => {
    if (metricKey === "psi") return typeof v.psi === "number" ? v.psi : null;
    if (metricKey === "kl_divergence") return typeof v.kl_divergence === "number" ? v.kl_divergence : null;
    return typeof v.ks?.statistic === "number" ? v.ks.statistic : null;
  };

  const rows = features
    .map(([name, val]) => ({ name, value: getVal(val), status: val.status }))
    .filter((item): item is { name: string; value: number; status: string | undefined } => item.value !== null);

  if (!rows.length) return null;

  const threshold = metricKey === "psi" ? 0.2 : null;
  const maxVal = Math.max(...rows.map((r) => r.value), threshold ?? 0, 0.25) * 1.15;
  const chartW = 640;
  const rowH = 30;
  const padTop = 14;
  const padBottom = 18;
  const labelW = 130;
  const rightPad = 56;
  const plotW = chartW - labelW - rightPad;
  const chartH = padTop + padBottom + rows.length * rowH;

  const barColor = (status?: string) => {
    const s = (status ?? "").toUpperCase();
    if (s === "CRITICAL" || s === "DRIFTED" || s === "FAILED") return "#dc2626";
    if (s === "WARNING" || s === "DEGRADED") return "#d97706";
    return "#16a34a";
  };

  return (
    <div className="card" style={{ marginTop: "0.75rem" }}>
      <div className="card-head">
        <h2>Feature drift chart</h2>
        <div className="button-row">
          {(
            [
              ["psi", "PSI"],
              ["ks_stat", "KS Stat"],
              ["kl_divergence", "KL Div"],
            ] as const
          ).map(([key, label]) => (
            <button
              key={key}
              type="button"
              className={`btn sm ${metricKey === key ? "primary" : ""}`}
              onClick={() => setMetricKey(key)}
            >
              {label}
            </button>
          ))}
        </div>
      </div>

      <div style={{ width: "100%", overflowX: "auto" }}>
        <svg viewBox={`0 0 ${chartW} ${chartH}`} style={{ width: "100%", height: "auto", display: "block" }}>
          {threshold !== null && (
            <line
              x1={labelW + (threshold / maxVal) * plotW}
              y1={padTop - 4}
              x2={labelW + (threshold / maxVal) * plotW}
              y2={chartH - padBottom + 4}
              stroke="#d97706"
              strokeDasharray="4 3"
              strokeWidth={1.5}
            />
          )}
          {rows.map((item, idx) => {
            const y = padTop + idx * rowH;
            const w = Math.max(2, (item.value / maxVal) * plotW);
            return (
              <g key={item.name}>
                <text x={labelW - 8} y={y + 16} textAnchor="end" fontSize="11" fill="#334155">
                  {item.name.length > 18 ? `${item.name.slice(0, 17)}…` : item.name}
                </text>
                <rect x={labelW} y={y + 5} width={plotW} height={16} rx={4} fill="#f1f5f9" />
                <rect x={labelW} y={y + 5} width={w} height={16} rx={4} fill={barColor(item.status)} />
                <text x={labelW + w + 6} y={y + 17} fontSize="11" fontWeight="600" fill="#0f172a">
                  {item.value.toFixed(4)}
                </text>
              </g>
            );
          })}
        </svg>
      </div>
      {threshold !== null && (
        <p className="muted" style={{ marginTop: "0.35rem" }}>
          Dashed amber line marks the {threshold.toFixed(2)} PSI warning threshold.
        </p>
      )}
    </div>
  );
}

function MonitoringHistoryChart({ history }: { history: MonitoringResult[] }) {
  if (history.length < 2) return null;

  const ordered = [...history].reverse().map((run, idx) => {
    const psiValues = Object.values(run.drift?.features ?? {})
      .map((f) => f.psi)
      .filter((v): v is number => typeof v === "number");
    const maxPsi = psiValues.length ? Math.max(...psiValues) : 0;
    const f1 =
      run.performance?.status === "AVAILABLE" && typeof run.performance.f1 === "number"
        ? run.performance.f1
        : null;
    return {
      idx,
      label: formatTime(run.last_run),
      maxPsi,
      f1,
    };
  });

  const w = 640;
  const h = 210;
  const padL = 44;
  const padR = 44;
  const padT = 20;
  const padB = 28;
  const plotW = w - padL - padR;
  const plotH = h - padT - padB;
  const maxPsiScale = Math.max(...ordered.map((d) => d.maxPsi), 0.25) * 1.15;

  const xPos = (i: number) =>
    ordered.length === 1 ? padL + plotW / 2 : padL + (i / (ordered.length - 1)) * plotW;
  const yPsi = (v: number) => padT + plotH - (v / maxPsiScale) * plotH;
  const yF1 = (v: number) => padT + plotH - Math.min(1, Math.max(0, v)) * plotH;

  const psiPoints = ordered.map((d) => `${xPos(d.idx)},${yPsi(d.maxPsi)}`).join(" ");
  const f1Points = ordered
    .filter((d): d is typeof d & { f1: number } => d.f1 !== null)
    .map((d) => `${xPos(d.idx)},${yF1(d.f1)}`)
    .join(" ");

  return (
    <section className="card">
      <div className="card-head">
        <h2>Monitoring trend</h2>
        <span className="muted">Max PSI (left axis) &amp; F1 when labels exist (right axis)</span>
      </div>
      <div style={{ width: "100%", overflowX: "auto" }}>
        <svg viewBox={`0 0 ${w} ${h}`} style={{ width: "100%", height: "auto", display: "block" }}>
          <line x1={padL} y1={padT + plotH} x2={w - padR} y2={padT + plotH} stroke="#cbd5e1" />
          <line x1={padL} y1={padT} x2={padL} y2={padT + plotH} stroke="#cbd5e1" />
          <line x1={w - padR} y1={padT} x2={w - padR} y2={padT + plotH} stroke="#cbd5e1" />

          <polyline fill="none" stroke="#2563eb" strokeWidth={2.2} points={psiPoints} />
          {ordered.map((d) => (
            <circle key={`psi-${d.idx}`} cx={xPos(d.idx)} cy={yPsi(d.maxPsi)} r={3.5} fill="#2563eb">
              <title>{`${d.label} — Max PSI: ${d.maxPsi.toFixed(4)}`}</title>
            </circle>
          ))}

          {f1Points && (
            <>
              <polyline
                fill="none"
                stroke="#16a34a"
                strokeWidth={2.2}
                strokeDasharray="5 3"
                points={f1Points}
              />
              {ordered
                .filter((d): d is typeof d & { f1: number } => d.f1 !== null)
                .map((d) => (
                  <circle key={`f1-${d.idx}`} cx={xPos(d.idx)} cy={yF1(d.f1)} r={3.5} fill="#16a34a">
                    <title>{`${d.label} — F1: ${d.f1.toFixed(4)}`}</title>
                  </circle>
                ))}
            </>
          )}

          <text x={padL} y={h - 8} fontSize="10" fill="#64748b">
            {ordered[0]?.label}
          </text>
          <text x={w - padR} y={h - 8} textAnchor="end" fontSize="10" fill="#64748b">
            {ordered[ordered.length - 1]?.label}
          </text>
        </svg>
      </div>
    </section>
  );
}

function MonitoringPanel({ monitoring }: { monitoring: MonitoringResult | null }) {
  if (!monitoring) {
    return (
      <section className="card">
        <div className="card-head">
          <h2>Monitoring</h2>
        </div>
        <div className="empty">
          No monitoring run yet. The local Agent keeps the datasets on disk and uploads only calculated results.
        </div>
      </section>
    );
  }
  const performance = monitoring.performance ?? {};
  const features = Object.entries(monitoring.drift?.features ?? {});
  return (
    <section className="card">
      <div className="card-head">
        <h2>Monitoring</h2>
        <span className="muted">Last run {formatTime(monitoring.last_run)}</span>
      </div>
      <div className="monitor-summary">
        <div>
          <span>Model health</span>
          <Badge status={monitoring.health} />
        </div>
        <div>
          <span>Overall drift</span>
          <Badge status={monitoring.overall_drift_status} />
        </div>
        <div>
          <span>Data quality</span>
          <Badge status={monitoring.data_quality?.status} />
        </div>
        <div>
          <span>Performance</span>
          <Badge status={performance.status} />
        </div>
      </div>
      {performance.status === "AVAILABLE" ? (
        <div className="metric-grid">
          {(["accuracy", "precision", "recall", "f1"] as const).map((name) => (
            <div key={name}>
              <span>{name.toUpperCase()}</span>
              <b>{metric(performance[name])}</b>
            </div>
          ))}
        </div>
      ) : (
        <p className="muted">
          Performance = UNKNOWN{performance.reason ? ` — ${performance.reason}` : ""}
        </p>
      )}
      <div className="card-head section-head">
        <h2>Feature-level drift</h2>
        <span className="muted">Drift is an input signal, not automatic model failure.</span>
      </div>
      {features.length ? (
        <>
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Feature</th>
                  <th>PSI</th>
                  <th>KS statistic</th>
                  <th>KS p-value</th>
                  <th>KL divergence</th>
                  <th>Status</th>
                </tr>
              </thead>
              <tbody>
                {features.map(([name, value]) => (
                  <tr key={name}>
                    <td className="strong">{name}</td>
                    <td>{metric(value.psi)}</td>
                    <td>{metric(value.ks?.statistic)}</td>
                    <td>{metric(value.ks?.p_value)}</td>
                    <td>{metric(value.kl_divergence)}</td>
                    <td>
                      <Badge status={value.status} />
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <FeatureDriftChart features={features} />
        </>
      ) : (
        <div className="empty">No comparable numeric features were available.</div>
      )}
    </section>
  );
}

function qualityCheck(status: string | undefined, label: string) {
  return (
    <div className="quality-item" key={label}>
      <span>{label}</span>
      <Badge status={status ?? "UNKNOWN"} label={status === "CLEAR" ? "Good" : status} />
    </div>
  );
}

function MonitoringWorkspace({
  rows,
  selected,
  history,
  onSelect,
}: {
  rows: MonitoringModel[];
  selected?: MonitoringModel;
  history: MonitoringResult[];
  onSelect: (row: MonitoringModel) => void;
}) {
  const monitored = rows.filter((row) => row.monitoring);
  const count = (health: string) => monitored.filter((row) => row.monitoring?.health === health).length;
  const current = selected?.monitoring;
  const quality = current?.data_quality;
  const nullWarning = Object.values(quality?.null_rates ?? {}).some((value) => value > 0);
  const outlierWarning = Object.values(
    (quality as { iqr_outliers?: Record<string, { count: number }> } | undefined)?.iqr_outliers ?? {}
  ).some((value) => value.count > 0);
  const schema = (
    quality as { schema?: { missing_columns?: unknown[]; added_columns?: unknown[]; type_mismatches?: unknown[] } } | undefined
  )?.schema;
  const schemaBad = Boolean(
    schema?.missing_columns?.length || schema?.added_columns?.length || schema?.type_mismatches?.length
  );
  const performanceStatus =
    current?.performance?.status === "AVAILABLE" ? ((current.performance.f1 ?? 1) < 0.7 ? "DEGRADED" : "HEALTHY") : "UNKNOWN";

  return (
    <>
      <div className="page-head">
        <div>
          <h1>Monitoring</h1>
          <p>Centralized health and drift results from local Agent monitoring runs.</p>
        </div>
      </div>
      <section className="stats">
        <StatCard label="Models Monitored" value={monitored.length} hint={`${rows.length} registered`} />
        <StatCard label="Healthy" value={count("HEALTHY")} hint="Latest run" />
        <StatCard label="Warning" value={count("WARNING")} hint="Latest run" />
        <StatCard label="Critical" value={count("CRITICAL")} hint="Latest run" />
      </section>
      <section className="card">
        <div className="card-head">
          <h2>Model monitoring</h2>
          <span className="muted">Select a model for detailed results</span>
        </div>
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Model name</th>
                <th>Model ID</th>
                <th>Health</th>
                <th>Drift status</th>
                <th>Performance</th>
                <th>Last check</th>
                <th aria-label="Action" />
              </tr>
            </thead>
            <tbody>
              {rows.map((row) => {
                const run = row.monitoring;
                const perf =
                  run?.performance?.status === "AVAILABLE" ? ((run.performance.f1 ?? 1) < 0.7 ? "DEGRADED" : "HEALTHY") : "UNKNOWN";
                return (
                  <tr key={row.model_id} className={selected?.model_id === row.model_id ? "selected" : ""}>
                    <td className="strong">{row.name}</td>
                    <td className="mono">{row.model_id.slice(0, 8)}…</td>
                    <td>{run ? <Badge status={run.health} /> : <span className="muted">Not monitored</span>}</td>
                    <td>
                      {run ? (
                        <Badge status={run.overall_drift_status === "CLEAR" ? "NORMAL" : run.overall_drift_status} />
                      ) : (
                        "—"
                      )}
                    </td>
                    <td>{run ? <Badge status={perf} /> : "—"}</td>
                    <td>{run ? formatTime(run.last_run) : "Never"}</td>
                    <td className="right">
                      <button className="btn sm" onClick={() => onSelect(row)}>
                        View
                      </button>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </section>
      {!selected ? (
        <section className="card">
          <div className="empty">
            Select a model to inspect its stored monitoring results. No values are generated by the dashboard.
          </div>
        </section>
      ) : !current ? (
        <section className="card">
          <div className="card-head">
            <h2>{selected.name}</h2>
          </div>
          <div className="empty">No monitoring data available. Run local Agent monitoring to generate results.</div>
        </section>
      ) : (
        <>
          <section className="card">
            <div className="card-head">
              <h2>{selected.name}</h2>
              <span className="muted">Last monitoring run {formatTime(current.last_run)}</span>
            </div>
            <dl className="dl">
              <dt>Model ID</dt>
              <dd className="mono">{selected.model_id}</dd>
              <dt>Framework</dt>
              <dd>{selected.framework}</dd>
              <dt>Current version</dt>
              <dd>{selected.current_version}</dd>
              <dt>Health</dt>
              <dd>
                <Badge status={current.health} />
              </dd>
              <dt>Drift</dt>
              <dd>
                <Badge status={current.overall_drift_status === "CLEAR" ? "NORMAL" : current.overall_drift_status} />
              </dd>
              <dt>Performance</dt>
              <dd>
                <Badge status={performanceStatus} />
              </dd>
              <dt>Data quality</dt>
              <dd>
                <Badge status={quality?.status === "CLEAR" ? "GOOD" : quality?.status} />
              </dd>
            </dl>
          </section>
          <section className="two-col">
            <div className="card">
              <div className="card-head">
                <h2>Data quality</h2>
              </div>
              <div className="quality-list">
                {qualityCheck(nullWarning ? "WARNING" : "CLEAR", "Missing values")}
                {qualityCheck((quality?.duplicate_rows ?? 0) > 0 ? "WARNING" : "CLEAR", "Duplicate rows")}
                {qualityCheck(outlierWarning ? "WARNING" : "CLEAR", "Outliers")}
                {qualityCheck(schemaBad ? "CRITICAL" : "CLEAR", "Schema consistency")}
                {qualityCheck(undefined, "Invalid/unexpected values")}
              </div>
            </div>
            <div className="card">
              <div className="card-head">
                <h2>Performance</h2>
              </div>
              {current.performance?.status === "AVAILABLE" ? (
                <div className="metric-grid">
                  {(["accuracy", "precision", "recall", "f1"] as const).map((name) => (
                    <div key={name}>
                      <span>{name.toUpperCase()}</span>
                      <b>{metric(current.performance[name])}</b>
                    </div>
                  ))}
                </div>
              ) : (
                <div className="empty">Performance: UNKNOWN. Ground-truth labels were unavailable for this run.</div>
              )}
            </div>
          </section>
          <MonitoringPanel monitoring={current} />
          <MonitoringHistoryChart history={history} />
          <section className="card">
            <div className="card-head">
              <h2>Monitoring history</h2>
              <span className="muted">Stored local-Agent results</span>
            </div>
            {history.length ? (
              <div className="table-wrap">
                <table>
                  <thead>
                    <tr>
                      <th>Timestamp</th>
                      <th>Health</th>
                      <th>Drift</th>
                      <th>Performance</th>
                      <th>Data quality</th>
                    </tr>
                  </thead>
                  <tbody>
                    {history.map((run) => (
                      <tr key={`${run.last_run}-${run.health}`}>
                        <td>{formatTime(run.last_run)}</td>
                        <td>
                          <Badge status={run.health} />
                        </td>
                        <td>
                          <Badge status={run.overall_drift_status === "CLEAR" ? "NORMAL" : run.overall_drift_status} />
                        </td>
                        <td>
                          <Badge status={run.performance?.status === "AVAILABLE" ? "HEALTHY" : "UNKNOWN"} />
                        </td>
                        <td>
                          <Badge status={run.data_quality?.status === "CLEAR" ? "GOOD" : run.data_quality?.status} />
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            ) : (
              <div className="empty">No monitoring history is available.</div>
            )}
          </section>
        </>
      )}
    </>
  );
}

function ModelsTable({
  models,
  selectedId,
  onView,
}: {
  models: ModelSummary[];
  selectedId?: string;
  onView: (id: string) => void;
}) {
  if (models.length === 0) {
    return <div className="empty">No models registered yet. Register a model from the Models page.</div>;
  }
  return (
    <div className="table-wrap">
      <table>
        <thead>
          <tr>
            <th>Model</th>
            <th>Model ID</th>
            <th>Framework</th>
            <th>Status</th>
            <th>Agent</th>
            <th>Last check</th>
            <th aria-label="Action" />
          </tr>
        </thead>
        <tbody>
          {models.map((m) => (
            <tr key={m.model_id} className={m.model_id === selectedId ? "selected" : ""}>
              <td className="strong">{m.name}</td>
              <td className="mono" title={m.model_id}>
                {m.model_id.slice(0, 8)}…
              </td>
              <td>{m.framework}</td>
              <td>
                <Badge status={m.status} />
              </td>
              <td>
                <Badge
                  status={m.agent_connected ? "CONNECTED" : "REGISTERED"}
                  label={m.agent_connected ? "Connected" : "Not connected"}
                />
              </td>
              <td>{m.last_check_status ? <Badge status={m.last_check_status} /> : <span className="muted">Never</span>}</td>
              <td className="right">
                <button className="btn sm" onClick={() => onView(m.model_id)}>
                  View
                </button>
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

/* ---------- app ---------- */

export default function App() {
  const [view, setView] = useState<View>("landing");
  const [loaded, setLoaded] = useState(false);
  const [models, setModels] = useState<ModelSummary[]>([]);
  const [monitoringRows, setMonitoringRows] = useState<MonitoringModel[]>([]);
  const [monitoringSelected, setMonitoringSelected] = useState<MonitoringModel>();
  const [monitoringHistory, setMonitoringHistory] = useState<MonitoringResult[]>([]);
  const [selectedId, setSelectedId] = useState<string>();
  const [detail, setDetail] = useState<ModelDetail>();
  const [name, setName] = useState("");
  const [modelPath, setModelPath] = useState("../demo_project/model.joblib");
  const [token, setToken] = useState("");
  const [busy, setBusy] = useState(false);
  const [copied, setCopied] = useState(false);
  const [copiedCommand, setCopiedCommand] = useState(false);
  const [error, setError] = useState("");
  const [nowMs, setNowMs] = useState(() => Date.now());
  const [copilotOpen, setCopilotOpen] = useState(false);

  const [versions, setVersions] = useState<ModelVersionRecord[]>([
    {
      version_id: "v1",
      model_id: "demo-model-1",
      model_name: "Baseline Model",
      artifact_hash: "sha256:8f94c2e10b7a",
      training_reason: "Initial registered baseline",
      deployment_status: "ACTIVE",
      traffic_share: 100,
      metrics: { accuracy: 0.91, precision: 0.9, recall: 0.89, f1: 0.895 },
      created_at: new Date().toISOString(),
    },
  ]);

  const [jobs, setJobs] = useState<JobRecord[]>([]);

  const [policySettings, setPolicySettings] = useState<PolicySettings>({
    psiThreshold: 0.2,
    ksPValueThreshold: 0.05,
    consecutiveChecksRequired: 2,
    autoRetrainEnabled: false,
    webhookUrl: "",
  });

  const selectedIdRef = useRef<string | undefined>(selectedId);
  selectedIdRef.current = selectedId;

  const loadModels = useCallback(async (preferId?: string) => {
    try {
      const list = await api.models();
      setModels(list);
      const activeId = preferId ?? selectedIdRef.current ?? list[0]?.model_id;
      if (activeId) {
        setSelectedId(activeId);
        setDetail(await api.model(activeId));
      }
    } catch (e) {
      setError(errMsg(e));
    } finally {
      setLoaded(true);
    }
  }, []);

  useEffect(() => {
    loadModels();
  }, [loadModels]);

  const loadMonitoring = useCallback(async () => {
    try {
      const rows = await api.monitoring();
      setMonitoringRows(rows);
      const active = rows.find((row) => row.model_id === monitoringSelected?.model_id) ?? rows[0];
      if (active) {
        setMonitoringSelected(active);
        setMonitoringHistory((await api.monitoringHistory(active.model_id)).runs);
      }
    } catch (e) {
      setError(errMsg(e));
    }
  }, [monitoringSelected?.model_id]);

  useEffect(() => {
    if (view === "monitoring") loadMonitoring();
  }, [view, loadMonitoring]);

  const loadJobs = useCallback(async () => {
    try {
      const rows = await api.jobs();
      setJobs(
        rows.map((j) => ({
          job_id: j.job_id,
          model_id: j.model_id,
          model_name: j.model_name,
          operation: j.operation,
          status: j.status,
          summary: j.summary,
          created_at: j.created_at,
        }))
      );
    } catch (e) {
      setError(errMsg(e));
    }
  }, []);

  useEffect(() => {
    if (view === "jobs") loadJobs();
  }, [view, loadJobs]);

  useEffect(() => {
    const timer = window.setInterval(async () => {
      try {
        const list = await api.models();
        setModels((prev) => (JSON.stringify(prev) !== JSON.stringify(list) ? list : prev));
        const activeId = selectedIdRef.current;
        if (activeId) {
          const d = await api.model(activeId);
          setDetail((prev) => (JSON.stringify(prev) !== JSON.stringify(d) ? d : prev));
        }
        const rows = await api.jobs();
        setJobs((prev) => {
          const mapped: JobRecord[] = rows.map((j) => ({
            job_id: j.job_id,
            model_id: j.model_id,
            model_name: j.model_name,
            operation: j.operation,
            status: j.status,
            summary: j.summary,
            created_at: j.created_at,
          }));
          return JSON.stringify(prev) !== JSON.stringify(mapped) ? mapped : prev;
        });
      } catch {
        // ignore polling network errors
      }
    }, 2000);
    return () => window.clearInterval(timer);
  }, []);

  useEffect(() => {
    if (!detail?.check_pending) return;
    setNowMs(Date.now());
    const timer = window.setInterval(() => setNowMs(Date.now()), 1000);
    return () => window.clearInterval(timer);
  }, [detail?.check_pending]);

  const handleEnterApp = (target: LandingTarget = "dashboard") => {
    setError("");
    setView(target);
  };

  const handleGeneratedModelCreated = async (created: ModelDetail) => {
    setSelectedId(created.model_id);
    setDetail(created);
    setToken("");
    setError("");
    setVersions((prev) => [
      {
        version_id: "v1",
        model_id: created.model_id,
        model_name: created.name,
        artifact_hash: `sha256:${created.model_id.replace(/[^a-zA-Z0-9]/g, "").slice(0, 12) || "generated01"}`,
        training_reason: `Generated (${created.model_type}) at ${created.local_model_path ?? "local path"}`,
        deployment_status: "ACTIVE",
        traffic_share: 100,
        metrics: {},
        created_at: new Date().toISOString(),
      },
      ...prev,
    ]);
    await loadModels(created.model_id);
    setView("detail");
  };

  const dispatchOperation = async (targetModelId: string, operation: AgentOperation): Promise<boolean> => {
    try {
      switch (operation) {
        case "CHECK_MODEL":
          await api.triggerCheck(targetModelId);
          break;
        case "RUN_MONITORING":
          await api.triggerMonitoring(targetModelId);
          break;
        case "START_RETRAINING":
          await api.triggerRetrain(targetModelId);
          break;
        default:
          setError(`${operation} has no generic trigger — use the Versions page for a specific version.`);
          return false;
      }
      if (targetModelId === selectedIdRef.current) {
        setDetail(await api.model(targetModelId));
      }
      return true;
    } catch (e) {
      setError(errMsg(e));
      return false;
    }
  };

  const handleEnqueueJob = async (targetModelId: string, operation: AgentOperation) => {
    const ok = await dispatchOperation(targetModelId, operation);
    if (ok) await loadJobs();
  };

  const handleCopilotAction = async (targetModelId: string, operation: AgentOperation, _reason: string) => {
    const ok = await dispatchOperation(targetModelId, operation);
    if (ok) await loadJobs();
  };

  const toVersionRecord = (v: BackendModelVersion): ModelVersionRecord => ({
    version_id: v.version_id,
    model_id: v.model_id,
    model_name: v.model_name,
    artifact_hash: v.artifact_hash,
    training_reason: v.training_reason,
    deployment_status: v.deployment_status,
    traffic_share: v.traffic_share,
    metrics: v.metrics,
    created_at: v.created_at,
  });

  const loadVersions = async (modelId: string) => {
    try {
      const rows = await api.modelVersions(modelId);
      setVersions(rows.map(toVersionRecord));
    } catch (e) {
      setError(errMsg(e));
    }
  };

  const handleDeployVersion = async (versionId: string, strategy: "DIRECT" | "CANARY") => {
    const activeId = selectedIdRef.current;
    if (!activeId || busy) return;
    setBusy(true);
    setError("");
    try {
      await api.deployVersion(activeId, versionId, strategy);
      await loadVersions(activeId);
    } catch (e) {
      setError(errMsg(e));
    } finally {
      setBusy(false);
    }
  };

  const handleRollbackVersion = async (versionId: string) => {
    const activeId = selectedIdRef.current;
    if (!activeId || busy) return;
    setBusy(true);
    setError("");
    try {
      await api.rollbackVersion(activeId, versionId);
      await loadVersions(activeId);
    } catch (e) {
      setError(errMsg(e));
    } finally {
      setBusy(false);
    }
  };

  const openModel = async (id: string) => {
    setSelectedId(id);
    setToken("");
    setError("");
    setView("detail");
    try {
      setDetail(await api.model(id));
      await loadVersions(id);
    } catch (e) {
      setError(errMsg(e));
    }
  };

  const openMonitoringModel = async (row: MonitoringModel) => {
    setMonitoringSelected(row);
    try {
      setMonitoringHistory((await api.monitoringHistory(row.model_id)).runs);
    } catch (e) {
      setError(errMsg(e));
    }
  };

  const handleRegister = async () => {
    if (busy || name.trim().length < 2 || modelPath.trim().length < 3) return;
    setBusy(true);
    setError("");
    try {
      const r = await api.registerModel({
        name: name.trim(),
        framework: "scikit-learn",
        model_type: "classification",
        local_model_path: modelPath.trim(),
      });
      setName("");
      setToken("");
      setSelectedId(r.model_id);
      setDetail(r);
      setModels(await api.models());
      setView("detail");
    } catch (e) {
      setError(errMsg(e));
    } finally {
      setBusy(false);
    }
  };

  const handleCreateToken = async () => {
    const activeId = selectedIdRef.current;
    if (!activeId || busy) return;
    setBusy(true);
    setError("");
    try {
      const r = await api.modelCredential(activeId);
      if (r?.token) setToken(r.token);
      setDetail(await api.model(activeId));
    } catch (e) {
      setError(errMsg(e));
    } finally {
      setBusy(false);
    }
  };

  const handleRotateToken = async () => {
    const activeId = selectedIdRef.current;
    if (!activeId || busy || !window.confirm("Rotate this Agent credential? The existing token will stop working immediately.")) {
      return;
    }
    setBusy(true);
    setError("");
    try {
      const r = await api.rotateModelCredential(activeId);
      setToken(r.token);
      setDetail(await api.model(activeId));
    } catch (e) {
      setError(errMsg(e));
    } finally {
      setBusy(false);
    }
  };

  const handleDisconnectAgent = async () => {
    const activeId = selectedIdRef.current;
    if (
      !activeId ||
      busy ||
      !window.confirm("Disconnect this Agent? Its active credential will be revoked. The registered model and monitoring history remain.")
    ) {
      return;
    }
    setBusy(true);
    setError("");
    try {
      await api.disconnectModelAgent(activeId);
      setToken("");
      await loadModels(activeId);
    } catch (e) {
      setError(errMsg(e));
    } finally {
      setBusy(false);
    }
  };

  const handleTriggerMonitoring = async () => {
    const activeId = selectedIdRef.current;
    if (!activeId || busy || detail?.check_pending) return;
    setBusy(true);
    setError("");
    try {
      setDetail(await api.triggerMonitoring(activeId));
    } catch (e) {
      setError(errMsg(e));
    } finally {
      setBusy(false);
    }
  };

  const handleCancelJob = async () => {
    const activeId = selectedIdRef.current;
    if (!activeId || busy || !detail?.check_pending) return;
    setBusy(true);
    setError("");
    try {
      setDetail(await api.cancelJob(activeId));
    } catch (e) {
      setError(errMsg(e));
    } finally {
      setBusy(false);
    }
  };

  const handleDeleteModel = async () => {
    const activeId = selectedIdRef.current;
    if (!activeId || busy) return;
    const confirmed = window.confirm(
      'Remove "' +
        (detail?.name ?? "this model") +
        '" from SentinelOps? Registry metadata, credentials, and stored monitoring history will be removed. Local model files will not be deleted.'
    );
    if (!confirmed) return;
    setBusy(true);
    setError("");
    try {
      await api.deleteModel(activeId);
      setSelectedId(undefined);
      setDetail(undefined);
      setToken("");
      setView("models");
      await loadModels();
    } catch (e) {
      setError(errMsg(e));
    } finally {
      setBusy(false);
    }
  };

  const handleTriggerRetrain = async () => {
    const activeId = selectedIdRef.current;
    if (!activeId || busy || detail?.check_pending) return;
    setBusy(true);
    setError("");
    try {
      setDetail(await api.triggerRetrain(activeId));
      await loadJobs();
    } catch (e) {
      setError(errMsg(e));
    } finally {
      setBusy(false);
    }
  };

  const handleTriggerCheck = async () => {
    const activeId = selectedIdRef.current;
    if (!activeId || busy) return;
    setBusy(true);
    setError("");
    try {
      setDetail(await api.triggerCheck(activeId));
    } catch (e) {
      setError(errMsg(e));
    } finally {
      setBusy(false);
    }
  };

  const handleRefresh = async () => {
    setBusy(true);
    setError("");
    try {
      await loadModels(selectedIdRef.current);
      if (view === "monitoring") {
        await loadMonitoring();
      }
    } finally {
      setBusy(false);
    }
  };

  const copyToken = () => {
    if (!token) return;
    navigator.clipboard.writeText(token);
    setCopied(true);
    setTimeout(() => setCopied(false), 2000);
  };

  const copyStartupCommand = () => {
    if (!token || !detail) return;
    const command = `sentinelops-agent serve --api-url ${API} --model-id ${detail.model_id} --token "${token}"`;
    navigator.clipboard.writeText(command);
    setCopiedCommand(true);
    setTimeout(() => setCopiedCommand(false), 2000);
  };

  if (!loaded) {
    return (
      <div className="loading">
        <ShieldCheck size={26} />
        <b>SentinelOps</b>
        <p>{error || "Loading…"}</p>
      </div>
    );
  }

  const connectedAgents = models.filter((m) => m.agent_connected).length;
  const healthy = models.filter((m) => m.status.toUpperCase() === "READY").length;
  const issues = models.filter((m) => m.status.toUpperCase() === "ERROR").length;

  if (view === "landing") {
    return <LandingPage modelCount={models.length} connectedAgents={connectedAgents} onEnterApp={handleEnterApp} />;
  }

  const workspacePage: WorkspacePage = view;
  const navItems: {
    id: Exclude<WorkspacePage, "detail" | "generator">;
    label: string;
    icon: JSX.Element;
  }[] = [
    { id: "dashboard", label: "Dashboard", icon: <LayoutDashboard size={16} /> },
    { id: "models", label: "Models", icon: <Boxes size={16} /> },
    { id: "monitoring", label: "Monitoring", icon: <Activity size={16} /> },
    { id: "versions", label: "Versions", icon: <GitBranch size={16} /> },
    { id: "jobs", label: "Jobs", icon: <ListChecks size={16} /> },
    { id: "settings", label: "Settings", icon: <Settings size={16} /> },
  ];
  const activeNav: WorkspacePage = workspacePage === "detail" ? "models" : workspacePage;

  const check = (detail?.last_check ?? null) as CheckResult | null;

  return (
    <div className="shell">
      <header className="topbar">
        <div className="brand">
          <ShieldCheck size={20} />
          <b>SentinelOps</b>
        </div>
        <div className="topbar-right">
          <button className="btn sm" onClick={() => setView("landing")}>
            <Home size={14} /> Home
          </button>
          <button className="btn sm" onClick={() => setView("generator")}>
            <Sparkles size={14} /> Model Generator
          </button>
          <button className="btn sm" onClick={handleRefresh} disabled={busy}>
            <RefreshCw size={14} /> Refresh
          </button>
          <button
            className={`btn sm ${copilotOpen ? "primary" : ""}`}
            onClick={() => setCopilotOpen((prev) => !prev)}
            disabled={!detail}
            title={detail ? `Open Copilot Chat for ${detail.name}` : "Select or register a model first"}
          >
            <Bot size={14} /> Copilot Chat
          </button>
          <div className="user" title="Local workspace">
            <span className="avatar">LW</span>
            <span className="user-name">Local workspace</span>
          </div>
        </div>
      </header>

      <div className="body">
        <nav className="sidebar" aria-label="Main">
          {navItems.map((item) => (
            <button
              key={item.label}
              className={`nav-item ${activeNav === item.id ? "active" : ""}`}
              onClick={() => setView(item.id)}
            >
              {item.icon} {item.label}
            </button>
          ))}
        </nav>

        <main className="content">
          {error && (
            <div className="alert error" role="alert">
              <AlertTriangle size={16} />
              <span>{error}</span>
            </div>
          )}

          {workspacePage === "generator" && (
            <ModelGenerator onBack={() => setView("models")} onModelCreated={handleGeneratedModelCreated} />
          )}

          {workspacePage === "versions" && (
            <VersionsView
              models={models}
              versions={versions}
              onDeployVersion={handleDeployVersion}
              onRollbackVersion={handleRollbackVersion}
            />
          )}

          {workspacePage === "jobs" && <JobsView models={models} jobs={jobs} onEnqueueJob={handleEnqueueJob} />}

          {workspacePage === "settings" && <SettingsView settings={policySettings} onSave={setPolicySettings} />}

          {workspacePage === "dashboard" && (
            <>
              <div className="page-head">
                <div>
                  <h1>Dashboard</h1>
                  <p>Overview of registered models and their local Agents.</p>
                </div>
              </div>
              <section className="stats">
                <StatCard label="Models" value={models.length} hint="Registered" />
                <StatCard label="Connected Agents" value={connectedAgents} hint="Reporting to backend" />
                <StatCard label="Healthy Models" value={healthy} hint="Last check passed" />
                <StatCard label="Issues Detected" value={issues} hint="Last check failed" />
              </section>
              <section className="card">
                <div className="card-head">
                  <h2>Registered models</h2>
                </div>
                <ModelsTable models={models} selectedId={selectedId} onView={openModel} />
              </section>
            </>
          )}

          {workspacePage === "models" && (
            <>
              <div className="page-head">
                <div>
                  <h1>Models</h1>
                  <p>Register scikit-learn classification models. Artifacts stay on your machine.</p>
                </div>
                <button className="btn sm" onClick={() => setView("generator")}>
                  <Sparkles size={14} /> Generate Model (No Code)
                </button>
              </div>
              <section className="card">
                <div className="card-head">
                  <h2>Register model</h2>
                  <span className="muted">Stored with a unique Model ID</span>
                </div>
                <div className="form-row">
                  <label className="field">
                    <span>Model name</span>
                    <input value={name} onChange={(e) => setName(e.target.value)} placeholder="e.g. Iris Classifier" />
                  </label>
                  <label className="field grow">
                    <span>Local model path</span>
                    <input
                      value={modelPath}
                      onChange={(e) => setModelPath(e.target.value)}
                      placeholder="Path to model.joblib"
                    />
                  </label>
                  <button
                    className="btn primary"
                    disabled={busy || name.trim().length < 2 || modelPath.trim().length < 3}
                    onClick={handleRegister}
                  >
                    Register
                  </button>
                </div>
              </section>
              <section className="card">
                <div className="card-head">
                  <h2>All models</h2>
                </div>
                <ModelsTable models={models} selectedId={selectedId} onView={openModel} />
              </section>
            </>
          )}

          {workspacePage === "monitoring" && (
            <MonitoringWorkspace
              rows={monitoringRows}
              selected={monitoringSelected}
              history={monitoringHistory}
              onSelect={openMonitoringModel}
            />
          )}

          {workspacePage === "detail" && !detail && (
            <section className="card">
              <div className="empty">No model selected.</div>
            </section>
          )}

          {workspacePage === "detail" && detail && (
            <>
              <button className="back" onClick={() => setView("models")}>
                <ChevronLeft size={14} /> Models
              </button>
              <div className="page-head">
                <div>
                  <h1>
                    {detail.name} <Badge status={detail.status} />
                  </h1>
                  <p className="mono">{detail.model_id}</p>
                </div>
                <div className="button-row">
                  {detail.check_pending ? (
                    <button className="btn danger" disabled={busy} onClick={handleCancelJob}>
                      <Square size={13} /> Stop {detail.pending_action === "monitor_model" ? "Monitoring" : "Check"}
                    </button>
                  ) : (
                    <>
                      <button
                        className="btn primary"
                        disabled={busy || !detail.agent_connected}
                        onClick={handleTriggerCheck}
                        title={!detail.agent_connected ? "Connect the local Agent first" : undefined}
                      >
                        <Play size={14} /> Run Model Check
                      </button>
                      <button
                        className="btn"
                        disabled={busy || !detail.agent_connected}
                        onClick={handleTriggerMonitoring}
                        title={!detail.agent_connected ? "Connect the local Agent first" : undefined}
                      >
                        <Activity size={14} /> Run Monitoring
                      </button>
                      <button
                        className="btn"
                        disabled={busy || !detail.agent_connected}
                        onClick={handleTriggerRetrain}
                        title={!detail.agent_connected ? "Connect the local Agent first" : undefined}
                      >
                        <RefreshCw size={14} /> Retrain Model
                      </button>
                    </>
                  )}
                  <button className="btn" onClick={() => setCopilotOpen((prev) => !prev)}>
                    <Bot size={14} /> {copilotOpen ? "Hide Copilot" : "Copilot Chat"}
                  </button>
                  <button className="btn danger" disabled={busy} onClick={handleDeleteModel}>
                    <Trash2 size={14} /> Remove Model
                  </button>
                </div>
              </div>

              {detail.check_pending && (
                <div className="alert info">
                  <RefreshCw size={16} />
                  <span>
                    {detail.pending_action === "monitor_model" ? "Monitoring" : "Model check"} in progress ·{" "}
                    {formatElapsed(detail.check_requested_at, nowMs)} elapsed. The connected local Agent will execute it automatically.
                  </span>
                </div>
              )}

              <div className="two-col">
                <section className="card">
                  <div className="card-head">
                    <h2>Model information</h2>
                  </div>
                  <dl className="dl">
                    <dt>Model name</dt>
                    <dd>{detail.name}</dd>
                    <dt>Model ID</dt>
                    <dd className="mono">{detail.model_id}</dd>
                    <dt>Framework</dt>
                    <dd>{detail.framework}</dd>
                    <dt>Model type</dt>
                    <dd>{detail.model_type}</dd>
                    <dt>Local path</dt>
                    <dd className="mono">{detail.local_model_path ?? "—"}</dd>
                    <dt>Agent status</dt>
                    <dd>
                      <Badge
                        status={detail.agent_connected ? "CONNECTED" : "REGISTERED"}
                        label={detail.agent_connected ? "Connected" : "Not connected"}
                      />
                    </dd>
                    <dt>Model status</dt>
                    <dd>
                      <Badge status={detail.check_pending ? "PENDING" : detail.status} />
                    </dd>
                    <dt>Last check</dt>
                    <dd>{check ? formatTime(check.received_at) : "Never"}</dd>
                  </dl>
                </section>

                <section className="card">
                  <div className="card-head">
                    <h2>Latest check result</h2>
                    {check && <Badge status={check.status ?? detail.last_check_status} />}
                  </div>
                  {check ? (
                    <>
                      <dl className="dl">
                        <dt>Prediction test</dt>
                        <dd>
                          <Badge status={check.prediction_test_status} />
                        </dd>
                        <dt>Sample prediction</dt>
                        <dd>
                          {check.sample_prediction !== null && check.sample_prediction !== undefined
                            ? String(check.sample_prediction)
                            : "—"}
                        </dd>
                        <dt>Expected features</dt>
                        <dd>{check.expected_features ?? "—"}</dd>
                        <dt>Model loaded</dt>
                        <dd>{check.model_loaded ? "Yes (scikit-learn)" : "No"}</dd>
                        <dt>Artifact file</dt>
                        <dd>{check.model_file_exists ? "Found on disk" : "Missing"}</dd>
                        <dt>Resolved path</dt>
                        <dd className="mono">{String(check.model_path || detail.local_model_path || "—")}</dd>
                      </dl>
                      {Array.isArray(check.errors) && check.errors.length > 0 && (
                        <div className="alert error">
                          <AlertTriangle size={16} />
                          <div>
                            <b>Validation errors</b>
                            <ul>
                              {check.errors.map((err, i) => (
                                <li key={i}>{String(err)}</li>
                              ))}
                            </ul>
                          </div>
                        </div>
                      )}
                      <details className="raw">
                        <summary>View JSON payload</summary>
                        <pre>{JSON.stringify(check, null, 2)}</pre>
                      </details>
                    </>
                  ) : (
                    <div className="empty">
                      No check has run yet. Once the local Agent is connected, use the buttons above. Routine Agent work runs automatically in the background.
                    </div>
                  )}
                </section>
              </div>

              <MonitoringPanel monitoring={detail.latest_monitoring} />

              <ShapSummaryCard
                monitoring={detail.latest_monitoring}
                onOpenChat={() => setCopilotOpen(true)}
              />

              <section className="card">
                <div className="card-head">
                  <h2>Agent connection</h2>
                  <span className="muted">Scoped token for the local Agent</span>
                </div>
                <div className="form-row">
                  {detail.credential_configured ? (
                    <>
                      <span className="muted">
                        <Badge
                          status={detail.agent_connected ? "CONNECTED" : "REGISTERED"}
                          label={detail.agent_connected ? "Connected" : "Credential configured"}
                        />{" "}
                        {detail.agent_connected
                          ? "The local Agent is ready for automatic jobs."
                          : "Start the Agent once to enable automatic jobs."}
                      </span>
                      <button className="btn" disabled={busy} onClick={handleRotateToken}>
                        <RefreshCw size={14} /> Rotate credential
                      </button>
                      <button className="btn danger" disabled={busy} onClick={handleDisconnectAgent}>
                        Disconnect Agent
                      </button>
                    </>
                  ) : (
                    <button className="btn" disabled={busy} onClick={handleCreateToken}>
                      <KeyRound size={14} /> Create token
                    </button>
                  )}
                </div>
                {token && (
                  <div className="token-row">
                    <code className="token">{token}</code>
                    <button className="btn sm" type="button" onClick={copyToken}>
                      {copied ? <Check size={13} /> : <Copy size={13} />} {copied ? "Copied" : "Copy"}
                    </button>
                  </div>
                )}

                {!detail.agent_connected && token && (
                  <div className="card agent-start-card">
                    <div className="card-head">
                      <h2>Start the local Agent</h2>
                      <span className="muted">One-time setup for this model</span>
                    </div>
                    <p className="muted">
                      Copy this exact command into the SentinelOps Agent terminal. You do not need to type or replace anything.
                    </p>
                    <div className="token-row">
                      <code className="cmd">
                        sentinelops-agent serve --api-url {API} --model-id {detail.model_id} --token "{token}"
                      </code>
                      <button className="btn sm" type="button" onClick={copyStartupCommand}>
                        {copiedCommand ? <Check size={13} /> : <Copy size={13} />}{" "}
                        {copiedCommand ? "Copied" : "Copy command"}
                      </button>
                    </div>
                    <div className="button-row">
                      <a
                        className="btn sm"
                        href={api.agentFilesUrl(detail.model_id, token)}
                        download
                      >
                        <Download size={13} /> Download agent files (.env + run script)
                      </a>
                    </div>
                  </div>
                )}

                {!detail.agent_connected && detail.credential_configured && !token && (
                  <div className="empty">
                    This model already has an Agent credential, but the secret is hidden after its first display. Use{" "}
                    <b>Rotate credential</b> to generate a new token and reveal the exact startup command.
                  </div>
                )}

                {detail.agent_connected && (
                  <div className="empty">
                    Agent connected. You do not need to run model-check or monitoring commands in the terminal. Use the buttons above; the Agent picks up and executes jobs automatically.
                  </div>
                )}
              </section>
            </>
          )}
        </main>
      </div>

      {detail && (
        <CopilotPanel
          open={copilotOpen}
          onClose={() => setCopilotOpen(false)}
          detail={detail}
          versions={versions}
          jobs={jobs}
          onQueueAction={handleCopilotAction}
        />
      )}
    </div>
  );
}
