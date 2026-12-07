import { ArrowRight, Boxes, Cpu, ShieldCheck, Sparkles } from "lucide-react";

export type LandingTarget = "dashboard" | "models" | "monitoring" | "generator";

interface LandingPageProps {
  modelCount: number;
  connectedAgents: number;
  onEnterApp: (target?: LandingTarget) => void;
}

const LIFECYCLE_STAGES = [
  {
    step: "01",
    title: "Monitor",
    text: "Track PSI, KS test, and KL drift alongside data quality and label-aware performance signals.",
  },
  {
    step: "02",
    title: "Understand",
    text: "Inspect local SHAP feature summaries and ask grounded questions in the model Copilot.",
  },
  {
    step: "03",
    title: "Retrain & Version",
    text: "Run policy-gated retraining jobs and track model versions (v1, v2, ...) with artifact lineage.",
  },
  {
    step: "04",
    title: "Deploy & Roll Back",
    text: "Promote evaluated versions or roll back safely while keeping raw data and models local.",
  },
];

export default function LandingPage({ modelCount, connectedAgents, onEnterApp }: LandingPageProps) {
  return (
    <div className="lp-shell">
      <header className="lp-topbar">
        <div className="brand">
          <ShieldCheck size={20} />
          <b>SentinelOps</b>
        </div>
        <div className="button-row">
          <button type="button" className="btn sm" onClick={() => onEnterApp("generator")}>
            <Sparkles size={14} /> Model Generator
          </button>
          <button type="button" className="btn sm primary" onClick={() => onEnterApp("dashboard")}>
            Open Workspace <ArrowRight size={14} />
          </button>
        </div>
      </header>

      <main className="lp-main">
        <section className="lp-hero card">
          <div className="lp-eyebrow">Local-First Post-Deployment MLOps Control Plane</div>
          <h1>Keep production ML models reliable—without shipping raw data off your machine.</h1>
          <p className="lp-subtitle">
            SentinelOps pairs a local Python Agent with a centralized observability and lifecycle workspace. Detect
            input drift and data quality issues early, manage model versions, or generate a starter model with zero
            coding.
          </p>

          <div className="button-row" style={{ marginTop: 18 }}>
            <button type="button" className="btn primary" onClick={() => onEnterApp("dashboard")}>
              Go to Dashboard <ArrowRight size={14} />
            </button>
            <button type="button" className="btn" onClick={() => onEnterApp("generator")}>
              <Sparkles size={14} /> Generate Model (No Code)
            </button>
            <button type="button" className="btn" onClick={() => onEnterApp("models")}>
              <Boxes size={14} /> View Models
            </button>
          </div>

          <div className="lp-metrics-strip">
            <div>
              <span>Registered Models</span>
              <b>{modelCount}</b>
            </div>
            <div>
              <span>Connected Agents</span>
              <b>{connectedAgents}</b>
            </div>
            <div>
              <span>Data Residency</span>
              <b>Local-First</b>
            </div>
          </div>

          <div className="lp-cli-box">
            <span className="muted">
              <Cpu size={14} style={{ verticalAlign: "middle", marginRight: 6 }} />
              Local Agent Workflow:
            </span>
            <code>pip install sentinelops</code>
            <code>sentinelops connect</code>
            <code>sentinelops start</code>
          </div>
        </section>

        <section className="card" style={{ marginTop: 18 }}>
          <div className="card-head">
            <h2>Post-Deployment Lifecycle</h2>
            <span className="muted">Local execution · Centralized visibility</span>
          </div>
          <div className="lp-grid">
            {LIFECYCLE_STAGES.map((stage) => (
              <article key={stage.step} className="lp-step-card">
                <span className="lp-step-num">{stage.step}</span>
                <h3>{stage.title}</h3>
                <p>{stage.text}</p>
              </article>
            ))}
          </div>
        </section>
      </main>
    </div>
  );
}