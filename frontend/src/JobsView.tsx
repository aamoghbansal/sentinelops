import { useState } from "react";
import { ListChecks, Play } from "lucide-react";
import { ModelSummary } from "./api";

export type AgentOperation =
  | "CHECK_MODEL"
  | "RUN_MONITORING"
  | "START_RETRAINING"
  | "EVALUATE_MODEL"
  | "DEPLOY_VERSION"
  | "ROLLBACK_VERSION";

export interface JobRecord {
  job_id: string;
  model_id: string;
  model_name: string;
  operation: AgentOperation;
  status: "QUEUED" | "RUNNING" | "COMPLETED" | "FAILED";
  summary: string;
  created_at: string;
}

interface JobsViewProps {
  models: ModelSummary[];
  jobs: JobRecord[];
  onEnqueueJob: (modelId: string, operation: AgentOperation) => void;
}

// Only operations with a real, generic (no specific version/target needed)
// backend trigger endpoint are dispatchable here. DEPLOY_VERSION and
// ROLLBACK_VERSION act on one specific version and are handled from the
// Versions page instead; EVALUATE_MODEL has no backend endpoint yet.
const ALLOW_LISTED_OPERATIONS: AgentOperation[] = ["CHECK_MODEL", "RUN_MONITORING", "START_RETRAINING"];

export default function JobsView({ models, jobs, onEnqueueJob }: JobsViewProps) {
  const [selectedModelId, setSelectedModelId] = useState<string>(models[0]?.model_id ?? "");
  const [operation, setOperation] = useState<AgentOperation>("RUN_MONITORING");

  const activeModelId = selectedModelId || models[0]?.model_id || "";

  const handleDispatch = (e: React.FormEvent) => {
    e.preventDefault();
    if (!activeModelId) return;
    onEnqueueJob(activeModelId, operation);
  };

  return (
    <>
      <div className="page-head">
        <div>
          <h1>
            <ListChecks size={20} style={{ verticalAlign: "middle", marginRight: 6 }} />
            Jobs &amp; Agent Operations
          </h1>
          <p>Queue allow-listed Agent operations and inspect execution history and status updates.</p>
        </div>
      </div>

      <section className="card">
        <div className="card-head">
          <h2>Dispatch Allow-Listed Operation</h2>
          <span className="muted">Closed allow-list enforced across Agent &amp; Copilot</span>
        </div>

        <form onSubmit={handleDispatch} className="form-row">
          <label className="field grow">
            <span>Target model</span>
            <select
              value={activeModelId}
              onChange={(e) => setSelectedModelId(e.target.value)}
              disabled={models.length === 0}
            >
              {models.length === 0 ? (
                <option value="">No models registered</option>
              ) : (
                models.map((m) => (
                  <option key={m.model_id} value={m.model_id}>
                    {m.name} ({m.model_id.slice(0, 8)}…)
                  </option>
                ))
              )}
            </select>
          </label>

          <label className="field grow">
            <span>Operation</span>
            <select value={operation} onChange={(e) => setOperation(e.target.value as AgentOperation)}>
              {ALLOW_LISTED_OPERATIONS.map((op) => (
                <option key={op} value={op}>
                  {op}
                </option>
              ))}
            </select>
          </label>

          <button type="submit" className="btn primary" disabled={!activeModelId}>
            <Play size={14} /> Queue Job
          </button>
        </form>
      </section>

      <section className="card">
        <div className="card-head">
          <h2>Job Queue &amp; Activity Log</h2>
          <span className="muted">{jobs.length} job(s)</span>
        </div>

        {jobs.length === 0 ? (
          <div className="empty">No jobs queued yet. Dispatch an operation above or confirm an action in Copilot.</div>
        ) : (
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Job ID</th>
                  <th>Model</th>
                  <th>Operation</th>
                  <th>Status</th>
                  <th>Details</th>
                  <th>Created</th>
                </tr>
              </thead>
              <tbody>
                {jobs.map((job) => (
                  <tr key={job.job_id}>
                    <td className="mono">{job.job_id}</td>
                    <td className="strong">{job.model_name}</td>
                    <td>
                      <code>{job.operation}</code>
                    </td>
                    <td>
                      <span
                        className={`badge ${
                          job.status === "COMPLETED" ? "green" : job.status === "FAILED" ? "red" : "amber"
                        }`}
                      >
                        {job.status}
                      </span>
                    </td>
                    <td>{job.summary}</td>
                    <td>{new Date(job.created_at).toLocaleString()}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>
    </>
  );
}
