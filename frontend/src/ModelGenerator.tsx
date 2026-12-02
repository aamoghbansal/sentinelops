import { useState } from "react";
import { Check, CheckCircle2, ChevronLeft, Copy, Sparkles } from "lucide-react";
import { API, api, ModelDetail } from "./api";

interface ModelGeneratorProps {
  onBack: () => void;
  onModelCreated: (created: ModelDetail) => Promise<void> | void;
}

type TaskPreset = "classification" | "regression";
type ModelPreset = "RandomForest" | "LogisticRegression" | "GradientBoosting";

export default function ModelGenerator({ onBack, onModelCreated }: ModelGeneratorProps) {
  const [modelName, setModelName] = useState("Starter Churn Classifier");
  const [datasetPreset, setDatasetPreset] = useState("synthetic_tabular_v1");
  const [targetColumn, setTargetColumn] = useState("target");
  const [taskType, setTaskType] = useState<TaskPreset>("classification");
  const [algorithm, setAlgorithm] = useState<ModelPreset>("RandomForest");
  const [outputDir, setOutputDir] = useState("./generated_models/starter_model");
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState("");
  const [created, setCreated] = useState<ModelDetail | null>(null);
  const [copiedScript, setCopiedScript] = useState(false);

  const starterScript = `# Local starter generator for "${modelName.trim() || "Starter Model"}"
# Scenario: ${datasetPreset}
# Run on your machine so datasets and model artifacts stay local:
#   python generate_starter.py
import os
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression

os.makedirs("${outputDir}", exist_ok=True)
rng = np.random.default_rng(42)
X = pd.DataFrame({
    "feature_1": rng.normal(0, 1, 300),
    "feature_2": rng.normal(10, 2.5, 300),
    "feature_3": rng.uniform(0, 1, 300),
})
y = (X["feature_1"] * 0.9 - X["feature_2"] * 0.2 + rng.normal(0, 0.4, 300) > 0).astype(int)
${
  taskType === "regression"
    ? "model = RandomForestRegressor(random_state=42)"
    : algorithm === "LogisticRegression"
      ? "model = LogisticRegression(max_iter=500)"
      : algorithm === "GradientBoosting"
        ? "model = GradientBoostingClassifier(random_state=42)"
        : "model = RandomForestClassifier(random_state=42)"
}
model.fit(X, y)
joblib.dump(model, os.path.join("${outputDir}", "model.joblib"))
df = X.copy()
df["${targetColumn}"] = y
df.to_csv(os.path.join("${outputDir}", "reference.csv"), index=False)
print("Saved model.joblib and reference.csv to ${outputDir}")
`;

  const handleCopyScript = () => {
    navigator.clipboard.writeText(starterScript);
    setCopiedScript(true);
    setTimeout(() => setCopiedScript(false), 2000);
  };

  const handleGenerateAndRegister = async () => {
    if (submitting || modelName.trim().length < 2 || outputDir.trim().length < 2) return;
    setSubmitting(true);
    setError("");
    try {
      const normalizedPath = `${outputDir.replace(/\/+$/, "")}/model.joblib`;
      const registered = await api.registerModel({
        name: modelName.trim(),
        framework: "scikit-learn",
        model_type: taskType,
        local_model_path: normalizedPath,
      });
      setCreated(registered);
      await onModelCreated(registered);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <>
      <button type="button" className="back" onClick={onBack}>
        <ChevronLeft size={14} /> Back to Models
      </button>

      <div className="page-head">
        <div>
          <h1>
            <Sparkles size={20} style={{ verticalAlign: "middle", marginRight: 6 }} />
            No-Code Model Generator
          </h1>
          <p>Configure a starter baseline model and local dataset setup without writing ML code from scratch.</p>
        </div>
      </div>

      {error && (
        <div className="alert error" role="alert">
          <span>{error}</span>
        </div>
      )}

      <section className="card">
        <div className="card-head">
          <h2>1. Guided Setup</h2>
          <span className="muted">Artifacts remain on your local machine</span>
        </div>

        <div className="form-row">
          <label className="field grow">
            <span>Model name</span>
            <input
              value={modelName}
              onChange={(e) => setModelName(e.target.value)}
              placeholder="e.g. Starter Churn Classifier"
            />
          </label>
          <label className="field">
            <span>Task type</span>
            <select value={taskType} onChange={(e) => setTaskType(e.target.value as TaskPreset)}>
              <option value="classification">Classification (Yes/No or Categories)</option>
              <option value="regression">Regression (Numeric Score)</option>
            </select>
          </label>
          <label className="field">
            <span>Starter preset</span>
            <select value={algorithm} onChange={(e) => setAlgorithm(e.target.value as ModelPreset)}>
              <option value="RandomForest">Random Forest (Recommended)</option>
              <option value="GradientBoosting">Gradient Boosting</option>
              <option value="LogisticRegression">Logistic Regression</option>
            </select>
          </label>
        </div>

        <div className="form-row" style={{ marginTop: 12 }}>
          <label className="field">
            <span>Sample data scenario</span>
            <select value={datasetPreset} onChange={(e) => setDatasetPreset(e.target.value)}>
              <option value="synthetic_tabular_v1">Synthetic Tabular + Drift Sample</option>
              <option value="iris_style_tabular">Iris-Style Tabular Benchmark</option>
            </select>
          </label>
          <label className="field">
            <span>Target column</span>
            <input value={targetColumn} onChange={(e) => setTargetColumn(e.target.value)} />
          </label>
          <label className="field grow">
            <span>Local output folder</span>
            <input value={outputDir} onChange={(e) => setOutputDir(e.target.value)} />
          </label>
        </div>

        <div className="button-row" style={{ marginTop: 16 }}>
          <button
            type="button"
            className="btn primary"
            disabled={submitting || modelName.trim().length < 2 || outputDir.trim().length < 2}
            onClick={handleGenerateAndRegister}
          >
            <Sparkles size={14} /> {submitting ? "Registering…" : "Register Starter Model & Open"}
          </button>
        </div>
      </section>

      <section className="card">
        <div className="card-head">
          <h2>2. Local Starter Script (No-Code Copy &amp; Run)</h2>
          <button type="button" className="btn sm" onClick={handleCopyScript}>
            {copiedScript ? <Check size={13} /> : <Copy size={13} />}{" "}
            {copiedScript ? "Copied script" : "Copy script"}
          </button>
        </div>
        <p className="muted">
          Save this as <code>generate_starter.py</code> locally to generate <code>model.joblib</code> and{" "}
          <code>reference.csv</code> in <code>{outputDir}</code>, then connect your local Agent to{" "}
          <code>{API}</code>.
        </p>
        <details className="raw" open>
          <summary>View generated local script</summary>
          <pre>{starterScript}</pre>
        </details>
        {created && (
          <div className="alert info" style={{ marginTop: 12 }}>
            <CheckCircle2 size={16} />
            <span>
              Registered <b>{created.name}</b> ({created.model_id}). Next, create an Agent token on the model page and
              run your local Agent.
            </span>
          </div>
        )}
      </section>
    </>
  );
}