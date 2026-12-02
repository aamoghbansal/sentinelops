import { useState } from "react";
import { Check, Save, Settings } from "lucide-react";
import { API } from "./api";

export interface PolicySettings {
  psiThreshold: number;
  ksPValueThreshold: number;
  consecutiveChecksRequired: number;
  autoRetrainEnabled: boolean;
  webhookUrl: string;
}

interface SettingsViewProps {
  settings: PolicySettings;
  onSave: (next: PolicySettings) => void;
}

export default function SettingsView({ settings, onSave }: SettingsViewProps) {
  const [draft, setDraft] = useState<PolicySettings>(settings);
  const [savedNotice, setSavedNotice] = useState(false);

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    onSave(draft);
    setSavedNotice(true);
    setTimeout(() => setSavedNotice(false), 2000);
  };

  return (
    <>
      <div className="page-head">
        <div>
          <h1>
            <Settings size={20} style={{ verticalAlign: "middle", marginRight: 6 }} />
            Policy &amp; Workspace Settings
          </h1>
          <p>Configure drift thresholds, consecutive-check persistence rules, and backend connection info.</p>
        </div>
      </div>

      <section className="card">
        <div className="card-head">
          <h2>Drift &amp; Retraining Policy</h2>
          <span className="muted">Defaults: PSI &gt; 0.20, KS p &lt; 0.05</span>
        </div>

        <form onSubmit={handleSubmit}>
          <div className="form-row">
            <label className="field">
              <span>PSI Drift Threshold</span>
              <input
                type="number"
                step="0.01"
                min="0.01"
                max="2"
                value={draft.psiThreshold}
                onChange={(e) => setDraft({ ...draft, psiThreshold: Number(e.target.value) || 0.2 })}
              />
            </label>

            <label className="field">
              <span>KS P-Value Threshold</span>
              <input
                type="number"
                step="0.01"
                min="0.001"
                max="1"
                value={draft.ksPValueThreshold}
                onChange={(e) => setDraft({ ...draft, ksPValueThreshold: Number(e.target.value) || 0.05 })}
              />
            </label>

            <label className="field">
              <span>Consecutive Checks (N)</span>
              <input
                type="number"
                step="1"
                min="1"
                max="20"
                value={draft.consecutiveChecksRequired}
                onChange={(e) =>
                  setDraft({ ...draft, consecutiveChecksRequired: Math.max(1, Number(e.target.value) || 1) })
                }
              />
            </label>
          </div>

          <div className="form-row" style={{ marginTop: 12 }}>
            <label className="field grow">
              <span>Alert Webhook URL (optional)</span>
              <input
                value={draft.webhookUrl}
                onChange={(e) => setDraft({ ...draft, webhookUrl: e.target.value })}
                placeholder="https://hooks.example.com/sentinelops"
              />
            </label>

            <label className="field" style={{ justifyContent: "flex-end" }}>
              <span>Auto-Retrain Proposal</span>
              <div style={{ display: "flex", alignItems: "center", gap: 8, paddingTop: 6 }}>
                <input
                  type="checkbox"
                  checked={draft.autoRetrainEnabled}
                  onChange={(e) => setDraft({ ...draft, autoRetrainEnabled: e.target.checked })}
                />
                <span className="muted">{draft.autoRetrainEnabled ? "Enabled" : "Manual confirmation only"}</span>
              </div>
            </label>
          </div>

          <div className="button-row" style={{ marginTop: 16 }}>
            <button type="submit" className="btn primary">
              {savedNotice ? <Check size={14} /> : <Save size={14} />}{" "}
              {savedNotice ? "Saved" : "Save Policy"}
            </button>
          </div>
        </form>
      </section>

      <section className="card">
        <div className="card-head">
          <h2>Control Plane Endpoint</h2>
        </div>
        <dl className="dl">
          <dt>Backend API URL</dt>
          <dd className="mono">{API}</dd>
          <dt>Local-First Guarantee</dt>
          <dd>Raw datasets, training scripts, and model files remain on the local Agent host.</dd>
        </dl>
      </section>
    </>
  );
}