from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field


class ProjectCreate(BaseModel):
    name: str = Field(..., min_length=1, max_length=120)
    task_type: str = Field(default="classification", min_length=1, max_length=64)


class ModelCreate(BaseModel):
    name: str = Field(..., min_length=1, max_length=120)
    framework: str = Field(default="scikit-learn", min_length=1, max_length=64)
    model_type: str = Field(default="classification", min_length=1, max_length=64)
    local_model_path: str | None = Field(default=None, max_length=512)


class ModelSummary(BaseModel):
    model_id: str
    name: str
    framework: str
    model_type: str
    local_model_path: str | None = None
    status: str
    registered_at: datetime
    agent_connected: bool = False
    last_check_status: str | None = None


class ModelDetail(ModelSummary):
    last_check: dict[str, Any] | None = None
    check_pending: bool = False
    check_requested_at: datetime | None = None
    pending_action: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    credential_configured: bool = False
    latest_monitoring: dict[str, Any] | None = None


class VersionRegisterPayload(BaseModel):
    artifact_hash: str | None = None
    training_reason: str = Field(..., min_length=1)
    metrics: dict[str, Any] = Field(default_factory=dict)


class VersionDeployPayload(BaseModel):
    strategy: Literal["DIRECT", "CANARY"] = "DIRECT"


class ModelVersionOut(BaseModel):
    id: int
    version_id: str
    model_id: str
    model_name: str
    artifact_hash: str
    training_reason: str
    deployment_status: str
    traffic_share: int
    metrics: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime


class CredentialCreate(BaseModel):
    label: str = Field(default="sentinelops-agent", min_length=1, max_length=120)
    scopes: list[str] = Field(default_factory=lambda: ["model:check", "project:scan", "monitor:write"])


class AgentWorkResponse(BaseModel):
    action: str | None = None
    model_id: str | None = None
    local_model_path: str | None = None
    framework: str | None = None
    model_type: str | None = None


class AgentModelCheckPayload(BaseModel):
    model_id: str
    status: Literal["READY", "ERROR"] = "READY"
    details: dict[str, Any] = Field(default_factory=dict)


class AgentScanPayload(BaseModel):
    findings: dict[str, Any] = Field(default_factory=dict)


class MonitoringPayload(BaseModel):
    health: str = Field(default="HEALTHY")
    overall_drift_status: str = Field(default="CLEAR")
    data_quality: dict[str, Any] = Field(default_factory=dict)
    drift: dict[str, Any] = Field(default_factory=dict)
    performance: dict[str, Any] = Field(default_factory=dict)