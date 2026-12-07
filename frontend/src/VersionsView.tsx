import { useMemo, useState } from "react";
import { GitBranch, RotateCcw, UploadCloud } from "lucide-react";
import { ModelSummary } from "./api";

export interface ModelVersionRecord {
  version_id: string;
  model_id: string;
  model_name: string;
  artifact_hash: string;
  training_reason: string;
  deployment_status: "ACTIVE" | "CANARY" | "STAGED" | "ROLLED_BACK";
  traffic_share: number;
  metrics: {
    accuracy?: number;
    precision?: number;
    recall?: number;
    f1?: number;
  };
  created_at: string;
}

interface VersionsViewProps {
  models: ModelSummary[];
  versions: ModelVersionRecord[];
  onDeployVersion: (versionId: string, strategy: "DIRECT" | "CANARY") => void;
  onRollbackVersion: (versionId: string) => void;
}

function fmtMetric(v: number | undefined) {
  return typeof v === "number" ? v.toFixed(4) : "N/A";
}

export default function VersionsView({
  models,
  versions,
  onDeployVersion,
  onRollbackVersion,
}: VersionsViewProps) {
  const [selectedModelFilter, setSelectedModelFilter] = useState<string>("ALL");
  const [leftVersionId, setLeftVersionId] = useState<string>(versions[0]?.version_id ?? "");
  const [rightVersionId, setRightVersionId] = useState<string>(
    versions[1]?.version_id ?? versions[0]?.version_id ?? ""
  );

  const filteredVersions = useMemo(() => {
    if (selectedModelFilter === "ALL") return versions;
    return versions.filter((v) => v.model_id === selectedModelFilter);
  }, [versions, selectedModelFilter]);

  const leftVer = versions.find((v) => v.version_id === leftVersionId) ?? filteredVersions[0];
  const rightVer = versions.find((v) => v.version_id === rightVersionId) ?? filteredVersions[0];

  return (
    <>
      <div className="page-head">
        <div>
          <h1>
            <GitBranch size={20} style={{ verticalAlign: "middle", marginRight: 6 }} />
            Model Versions &amp; Rollouts
          </h1>
          <p>Inspect version lineage, compare evaluation metrics, and execute controlled deployments or rollbacks.</p>
        </div>
        <label className="field" style={{ minWidth: 220 }}>
          <span>Filter by model</span>
          <select value={selectedModelFilter} onChange={(e) => setSelectedModelFilter(e.target.value)}>
            <option value="ALL">All models ({versions.length})</option>
            {models.map((m) => (
              <option key={m.model_id} value={m.model_id}>
                {m.name}
              </option>
            ))}
          </select>
        </label>
      </div>

      <section className="card">
        <div className="card-head">
          <h2>Version Registry</h2>
          <span className="muted">Artifact hashes, traffic allocation, and rollout controls</span>
        </div>

        {filteredVersions.length === 0 ? (
          <div className="empty">No model versions recorded yet.</div>
        ) : (
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Version</th>
                  <th>Model</th>
                  <th>Artifact Hash</th>
                  <th>Reason</th>
                  <th>Status</th>
                  <th>Traffic</th>
                  <th>F1 / Acc</th>
                  <th aria-label="Actions" />
                </tr>
              </thead>
              <tbody>
                {filteredVersions.map((ver) => (
                  <tr key={`${ver.model_id}-${ver.version_id}`}>
                    <td className="strong">{ver.version_id}</td>
                    <td>{ver.model_name}</td>
                    <td className="mono">{ver.artifact_hash}</td>
                    <td>{ver.training_reason}</td>
                    <td>
                      <span className="badge blue">{ver.deployment_status}</span>
                    </td>
                    <td>{ver.traffic_share}%</td>
                    <td className="mono">
                      {fmtMetric(ver.metrics.f1)} / {fmtMetric(ver.metrics.accuracy)}
                    </td>
                    <td className="right">
                      <div className="button-row" style={{ justifyContent: "flex-end" }}>
                        <button
                          type="button"
                          className="btn sm primary"
                          onClick={() => onDeployVersion(ver.version_id, "DIRECT")}
                        >
                          <UploadCloud size={13} /> Deploy
                        </button>
                        <button
                          type="button"
                          className="btn sm"
                          onClick={() => onDeployVersion(ver.version_id, "CANARY")}
                        >
                          Canary 10%
                        </button>
                        <button
                          type="button"
                          className="btn sm danger"
                          onClick={() => onRollbackVersion(ver.version_id)}
                        >
                          <RotateCcw size={13} /> Rollback
                        </button>
                      </div>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>

      {versions.length > 0 && (
        <section className="card">
          <div className="card-head">
            <h2>Side-by-Side Version Comparison</h2>
            <span className="muted">Compare metrics and deployment state</span>
          </div>
          <div className="form-row" style={{ marginBottom: 12 }}>
            <label className="field grow">
              <span>Baseline / Left Version</span>
              <select value={leftVer?.version_id ?? ""} onChange={(e) => setLeftVersionId(e.target.value)}>
                {versions.map((v) => (
                  <option key={v.version_id} value={v.version_id}>
                    {v.version_id} — {v.model_name} ({v.deployment_status})
                  </option>
                ))}
              </select>
            </label>
            <label className="field grow">
              <span>Candidate / Right Version</span>
              <select value={rightVer?.version_id ?? ""} onChange={(e) => setRightVersionId(e.target.value)}>
                {versions.map((v) => (
                  <option key={v.version_id} value={v.version_id}>
                    {v.version_id} — {v.model_name} ({v.deployment_status})
                  </option>
                ))}
              </select>
            </label>
          </div>

          <div className="two-col">
            {[leftVer, rightVer].map((item, idx) =>
              item ? (
                <div key={`${item.version_id}-${idx}`} className="card">
                  <div className="card-head">
                    <h2>
                      {item.version_id} ({item.model_name})
                    </h2>
                    <span className="badge blue">{item.deployment_status}</span>
                  </div>
                  <dl className="dl">
                    <dt>Artifact hash</dt>
                    <dd className="mono">{item.artifact_hash}</dd>
                    <dt>Traffic share</dt>
                    <dd>{item.traffic_share}%</dd>
                    <dt>Accuracy</dt>
                    <dd>{fmtMetric(item.metrics.accuracy)}</dd>
                    <dt>Precision</dt>
                    <dd>{fmtMetric(item.metrics.precision)}</dd>
                    <dt>Recall</dt>
                    <dd>{fmtMetric(item.metrics.recall)}</dd>
                    <dt>F1 score</dt>
                    <dd>{fmtMetric(item.metrics.f1)}</dd>
                  </dl>
                </div>
              ) : null
            )}
          </div>
        </section>
      )}
    </>
  );
}