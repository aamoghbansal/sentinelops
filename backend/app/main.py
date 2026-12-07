import io
import logging
import sys
import uuid
import zipfile
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated

from fastapi import Depends, FastAPI, Header, HTTPException, Response, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from sklearn.datasets import load_iris
from sqlalchemy import select
from sqlalchemy.orm import Session

# Ensure `backend/` (parent of `app/`) is importable regardless of working directory
BACKEND_ROOT = str(Path(__file__).resolve().parent.parent)
if BACKEND_ROOT not in sys.path:
    sys.path.insert(0, BACKEND_ROOT)

from app.config import settings
from app.copilot_router import router as copilot_router
from app.db import Base, SessionLocal, engine, get_session
from app.migrate import apply_sqlite_migrations
from app.models import ActivityEvent, AgentCredential, ModelVersion, MonitoringWindow, Project
from app.schemas import (
    AgentModelCheckPayload,
    AgentScanPayload,
    AgentWorkResponse,
    CredentialCreate,
    ModelCreate,
    ModelDetail,
    ModelSummary,
    ModelVersionOut,
    MonitoringPayload,
    ProjectCreate,
    VersionDeployPayload,
    VersionRegisterPayload,
)
from app.security import digest_token, mint_agent_token, token_matches
from app.services.drift import compute_drift, drift_detected
from app.services.quality import data_quality_report

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s [backend] %(message)s")
logger = logging.getLogger(__name__)


def _init_database_safely() -> None:
    try:
        Base.metadata.create_all(bind=engine)
        apply_sqlite_migrations(engine)
        _backfill_model_ids()
        with SessionLocal() as session:
            seed_demo(session)
    except Exception:
        logger.exception("Database initialization during startup encountered an error")


@asynccontextmanager
async def lifespan(_: FastAPI):
    _init_database_safely()
    yield


app = FastAPI(title="SentinelOps", version="0.1.0", lifespan=lifespan)

cors_origins = [origin.strip().rstrip("/") for origin in settings.cors_origins.split(",") if origin.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins or ["*"],
    allow_origin_regex=r"^https://.*\.vercel\.app$",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.include_router(copilot_router)
DbSession = Annotated[Session, Depends(get_session)]


def _backfill_model_ids() -> None:
    with SessionLocal() as session:
        rows = session.scalars(select(Project).where(Project.model_id.is_(None))).all()
        for row in rows:
            row.model_id = str(uuid.uuid4())
        if rows:
            session.commit()


def get_project(session: Session, project_id: int) -> Project:
    project = session.get(Project, project_id)
    if not project:
        raise HTTPException(404, "Project not found")
    return project


def get_project_by_model_id(session: Session, model_id: str) -> Project:
    project = session.scalar(select(Project).where(Project.model_id == model_id))
    if not project:
        raise HTTPException(404, "Model not found")
    return project


def require_agent_for_model(
    model_id: str,
    session: DbSession,
    authorization: Annotated[str | None, Header()] = None,
) -> AgentCredential:
    project = get_project_by_model_id(session, model_id)
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Bearer credential required")
    token = authorization.removeprefix("Bearer ")
    credential = session.scalar(
        select(AgentCredential).where(
            AgentCredential.project_id == project.id,
            AgentCredential.token_digest == digest_token(token),
        )
    )
    if not credential or credential.revoked or not token_matches(token, credential.token_digest):
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Invalid or revoked Agent credential")
    if "model:check" not in (credential.scopes or []):
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Credential missing model:check scope")
    credential.last_used_at = datetime.now(timezone.utc)
    project.agent_connected_at = datetime.now(timezone.utc)
    if project.status == "REGISTERED":
        project.status = "CONNECTED"
    session.commit()
    return credential


def require_monitor_agent_for_model(
    model_id: str,
    session: DbSession,
    authorization: Annotated[str | None, Header()] = None,
) -> AgentCredential:
    project = get_project_by_model_id(session, model_id)
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Bearer credential required")
    token = authorization.removeprefix("Bearer ")
    credential = session.scalar(
        select(AgentCredential).where(
            AgentCredential.project_id == project.id,
            AgentCredential.token_digest == digest_token(token),
        )
    )
    if not credential or credential.revoked or not token_matches(token, credential.token_digest):
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Invalid or revoked Agent credential")
    if "monitor:write" not in (credential.scopes or []):
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Credential missing monitor:write scope")
    now = datetime.now(timezone.utc)
    credential.last_used_at = now
    project.agent_connected_at = now
    session.commit()
    return credential


def require_agent(
    project_id: int, session: DbSession, authorization: Annotated[str | None, Header()] = None
) -> AgentCredential:
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Bearer credential required")
    token = authorization.removeprefix("Bearer ")
    credential = session.scalar(
        select(AgentCredential).where(
            AgentCredential.project_id == project_id,
            AgentCredential.token_digest == digest_token(token),
        )
    )
    if not credential or credential.revoked or not token_matches(token, credential.token_digest):
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Invalid or revoked Agent credential")
    credential.last_used_at = datetime.now(timezone.utc)
    session.commit()
    return credential


def model_summary(project: Project) -> ModelSummary:
    last = project.last_check_json or {}
    return ModelSummary(
        model_id=project.model_id,
        name=project.name,
        framework=project.framework,
        model_type=project.task_type,
        local_model_path=project.local_model_path,
        status=project.status,
        registered_at=project.created_at,
        agent_connected=project.agent_connected_at is not None,
        last_check_status=last.get("status") if last else None,
    )


def model_detail(project: Project) -> ModelDetail:
    summary = model_summary(project)
    active_credential = next((c for c in project.credentials if not c.revoked), None)
    latest = max(project.monitoring_windows, key=lambda window: window.id, default=None)
    return ModelDetail(
        **summary.model_dump(),
        last_check=project.last_check_json,
        check_pending=project.check_requested_at is not None,
        check_requested_at=project.check_requested_at,
        pending_action=project.metadata_json.get("pending_agent_action") if project.check_requested_at else None,
        metadata=project.metadata_json,
        credential_configured=active_credential is not None,
        latest_monitoring=None
        if latest is None
        else {
            "id": latest.id,
            "source": latest.source,
            "last_run": latest.created_at,
            "health": latest.severity.upper(),
            "overall_drift_status": latest.drift_json.get("overall_status", "UNKNOWN"),
            "data_quality": latest.data_quality_json,
            "drift": latest.drift_json,
            "performance": latest.performance_json,
        },
    )


def monitoring_window_payload(window: MonitoringWindow) -> dict:
    quality = window.data_quality_json or {}
    drift = window.drift_json or {}
    performance = window.performance_json or {}
    return {
        "id": window.id,
        "source": window.source,
        "last_run": window.created_at,
        "health": window.severity.upper(),
        "overall_drift_status": drift.get("overall_status", "UNKNOWN"),
        "data_quality": quality,
        "drift": drift,
        "performance": performance,
    }


def latest_monitoring_window(session: Session, project_id: int) -> MonitoringWindow | None:
    return session.scalar(
        select(MonitoringWindow)
        .where(MonitoringWindow.project_id == project_id)
        .order_by(MonitoringWindow.id.desc())
    )


def seed_demo(session: Session) -> None:
    existing = session.scalar(select(Project).where(Project.name == "Iris classification demo"))
    if existing:
        if not existing.local_model_path:
            existing.local_model_path = "../demo_project/model.joblib"
        if existing.status == "connected":
            existing.status = "REGISTERED"
        session.commit()
        return
    project = Project(
        model_id=str(uuid.uuid4()),
        name="Iris classification demo",
        framework="scikit-learn",
        task_type="classification",
        local_model_path="../demo_project/model.joblib",
        status="REGISTERED",
        metadata_json={"dataset": "scikit-learn Iris", "stage": "foundation"},
    )
    session.add(project)
    session.flush()
    session.add(ActivityEvent(project_id=project.id, kind="model.seeded", message="Iris demo model registered."))
    session.commit()


@app.get("/health")
def health():
    return {"status": "ok", "scope": "stage-1 model registration + agent model check"}


@app.get("/models", response_model=list[ModelSummary])
def list_models(session: DbSession):
    rows = session.scalars(select(Project).order_by(Project.id)).all()
    return [model_summary(p) for p in rows]


@app.post("/models", response_model=ModelDetail, status_code=201)
def register_model(payload: ModelCreate, session: DbSession):
    logger.info("Registering model name=%s framework=%s", payload.name, payload.framework)
    if payload.framework != "scikit-learn":
        raise HTTPException(400, "Stage 1 supports scikit-learn only")
    if payload.model_type != "classification":
        raise HTTPException(400, "Stage 1 supports tabular classification only")
    project = Project(
        model_id=str(uuid.uuid4()),
        name=payload.name,
        framework=payload.framework,
        task_type=payload.model_type,
        local_model_path=payload.local_model_path,
        status="REGISTERED",
        metadata_json={"stage": "foundation"},
    )
    session.add(project)
    try:
        session.commit()
    except Exception as exc:
        session.rollback()
        raise HTTPException(409, "Model name already exists") from exc
    session.refresh(project)
    session.add(
        ActivityEvent(
            project_id=project.id,
            kind="model.registered",
            message=f"Registered model: {project.name} ({project.model_id}).",
        )
    )
    session.commit()
    return model_detail(project)


@app.get("/models/{model_id}", response_model=ModelDetail)
def get_model(model_id: str, session: DbSession):
    return model_detail(get_project_by_model_id(session, model_id))


@app.get("/monitoring")
def list_monitoring(session: DbSession):
    projects = session.scalars(select(Project).order_by(Project.id)).all()
    rows = []
    for project in projects:
        window = latest_monitoring_window(session, project.id)
        rows.append(
            {
                "model_id": project.model_id,
                "name": project.name,
                "framework": project.framework,
                "current_version": project.metadata_json.get("current_version", "—"),
                "agent_connected": project.agent_connected_at is not None,
                "monitoring": monitoring_window_payload(window) if window else None,
            }
        )
    return rows


@app.get("/models/{model_id}/monitoring")
def get_latest_model_monitoring(model_id: str, session: DbSession):
    project = get_project_by_model_id(session, model_id)
    window = latest_monitoring_window(session, project.id)
    return {"model_id": model_id, "monitoring": monitoring_window_payload(window) if window else None}


@app.get("/models/{model_id}/monitoring/history")
def get_model_monitoring_history(model_id: str, session: DbSession):
    project = get_project_by_model_id(session, model_id)
    windows = session.scalars(
        select(MonitoringWindow)
        .where(MonitoringWindow.project_id == project.id)
        .order_by(MonitoringWindow.id.desc())
    ).all()
    return {"model_id": model_id, "runs": [monitoring_window_payload(window) for window in windows]}


@app.post("/models/{model_id}/credentials", status_code=201)
def create_model_credential(
    model_id: str,
    session: DbSession,
    payload: CredentialCreate | None = None,
):
    try:
        project = get_project_by_model_id(session, model_id)
        cred_payload = payload or CredentialCreate()
        existing = session.scalar(
            select(AgentCredential)
            .where(
                AgentCredential.project_id == project.id,
                AgentCredential.revoked.is_(False),
            )
            .order_by(AgentCredential.id.desc())
        )
        if existing:
            return {
                "token": None,
                "credential_configured": True,
                "created": False,
                "scopes": existing.scopes,
                "model_id": project.model_id,
            }
        token = mint_agent_token()
        credential = AgentCredential(
            project_id=project.id,
            token_digest=digest_token(token),
            label=cred_payload.label,
            scopes=cred_payload.scopes,
        )
        session.add(credential)
        session.add(
            ActivityEvent(
                project_id=project.id,
                kind="agent.credential_created",
                message=f"Created scoped Agent credential for model {project.name}.",
            )
        )
        session.commit()
        logger.info("Agent credential created for model_id=%s", model_id)
        return {
            "token": token,
            "credential_configured": True,
            "created": True,
            "scopes": credential.scopes,
            "model_id": project.model_id,
        }
    except HTTPException:
        raise
    except Exception as exc:
        session.rollback()
        logger.exception("Failed creating credential for model_id=%s", model_id)
        raise HTTPException(status_code=500, detail=f"{type(exc).__name__}: {exc}") from exc


def _revoke_active_credentials(session: Session, project: Project) -> int:
    credentials = session.scalars(
        select(AgentCredential).where(
            AgentCredential.project_id == project.id,
            AgentCredential.revoked.is_(False),
        )
    ).all()
    for credential in credentials:
        credential.revoked = True
    return len(credentials)


@app.post("/models/{model_id}/credentials/rotate", status_code=201)
def rotate_model_credential(
    model_id: str,
    payload: CredentialCreate | None = None,
    session: DbSession = None,
):
    project = get_project_by_model_id(session, model_id)
    revoked_count = _revoke_active_credentials(session, project)
    credential_payload = payload or CredentialCreate()
    token = mint_agent_token()
    credential = AgentCredential(
        project_id=project.id,
        token_digest=digest_token(token),
        label=credential_payload.label,
        scopes=credential_payload.scopes,
    )
    session.add(credential)
    session.add(
        ActivityEvent(
            project_id=project.id,
            kind="agent.credential_rotated",
            message="Agent credential rotated; previous credential revoked.",
            details_json={"revoked_count": revoked_count},
        )
    )
    session.commit()
    return {
        "token": token,
        "credential_configured": True,
        "scopes": credential.scopes,
        "model_id": project.model_id,
    }


@app.post("/models/{model_id}/credentials/disconnect")
def disconnect_model_agent(model_id: str, session: DbSession):
    project = get_project_by_model_id(session, model_id)
    revoked_count = _revoke_active_credentials(session, project)
    cancelled_check = project.check_requested_at is not None
    project.check_requested_at = None
    project.agent_connected_at = None
    if project.status == "CONNECTED":
        project.status = "REGISTERED"
    session.add(
        ActivityEvent(
            project_id=project.id,
            kind="agent.disconnected",
            message=(
                "Agent disconnected; active credential revoked and pending check cancelled."
                if cancelled_check
                else "Agent disconnected; active credential revoked."
            ),
            details_json={"revoked_count": revoked_count, "cancelled_pending_check": cancelled_check},
        )
    )
    session.commit()
    return {
        "model_id": model_id,
        "disconnected": True,
        "revoked_count": revoked_count,
        "cancelled_pending_check": cancelled_check,
    }


@app.post("/models/{model_id}/checks/trigger", response_model=ModelDetail)
def trigger_model_check(model_id: str, session: DbSession):
    project = get_project_by_model_id(session, model_id)
    logger.info("Model check requested for model_id=%s (waiting for local Agent)", model_id)
    if project.check_requested_at:
        raise HTTPException(409, "An Agent job is already pending for this model.")
    project.check_requested_at = datetime.now(timezone.utc)
    project.metadata_json = {**project.metadata_json, "pending_agent_action": "model_check"}
    project.status = "CONNECTED" if project.agent_connected_at else project.status
    session.add(
        ActivityEvent(
            project_id=project.id,
            kind="model.check_requested",
            message="UI requested a local Agent model check.",
        )
    )
    session.commit()
    session.refresh(project)
    return model_detail(project)


@app.post("/models/{model_id}/monitoring/trigger", response_model=ModelDetail)
def trigger_model_monitoring(model_id: str, session: DbSession):
    project = get_project_by_model_id(session, model_id)
    if project.check_requested_at:
        raise HTTPException(409, "An Agent job is already pending for this model.")
    project.check_requested_at = datetime.now(timezone.utc)
    project.metadata_json = {**project.metadata_json, "pending_agent_action": "monitor_model"}
    project.status = "CONNECTED" if project.agent_connected_at else project.status
    session.add(
        ActivityEvent(
            project_id=project.id,
            kind="monitoring.requested",
            message="UI requested local Agent monitoring with automatic data discovery.",
        )
    )
    session.commit()
    session.refresh(project)
    return model_detail(project)


@app.post("/models/{model_id}/checks/cancel", response_model=ModelDetail)
def cancel_model_job(model_id: str, session: DbSession):
    project = get_project_by_model_id(session, model_id)
    if not project.check_requested_at:
        return model_detail(project)
    action = project.metadata_json.get("pending_agent_action", "model_check")
    project.check_requested_at = None
    project.metadata_json = {k: v for k, v in project.metadata_json.items() if k != "pending_agent_action"}
    session.add(
        ActivityEvent(
            project_id=project.id,
            kind="agent.job_cancelled",
            message=f"Cancelled pending Agent job: {action}.",
        )
    )
    session.commit()
    session.refresh(project)
    return model_detail(project)


@app.delete("/models/{model_id}")
def delete_model(model_id: str, session: DbSession):
    project = get_project_by_model_id(session, model_id)
    if project.check_requested_at:
        project.check_requested_at = None
        project.metadata_json = {k: v for k, v in project.metadata_json.items() if k != "pending_agent_action"}
    session.delete(project)
    session.commit()
    return {"model_id": model_id, "deleted": True}


@app.get("/agent/models/{model_id}")
def agent_model_config(model_id: str, session: DbSession, _: AgentCredential = Depends(require_agent_for_model)):
    project = get_project_by_model_id(session, model_id)
    return {
        "model_id": project.model_id,
        "local_model_path": project.local_model_path,
        "framework": project.framework,
        "model_type": project.task_type,
    }


@app.get("/agent/models/{model_id}/work", response_model=AgentWorkResponse)
def agent_work(
    model_id: str,
    response: Response,
    session: DbSession,
    _: AgentCredential = Depends(require_agent_for_model),
):
    response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
    response.headers["CDN-Cache-Control"] = "no-store"
    response.headers["Vercel-CDN-Cache-Control"] = "no-store"
    project = get_project_by_model_id(session, model_id)
    if project.check_requested_at:
        return AgentWorkResponse(
            action=project.metadata_json.get("pending_agent_action", "model_check"),
            model_id=project.model_id,
            local_model_path=project.local_model_path,
            framework=project.framework,
            model_type=project.task_type,
        )
    return AgentWorkResponse(action=None)


@app.post("/agent/models/{model_id}/check")
def agent_model_check(
    model_id: str,
    payload: AgentModelCheckPayload,
    session: DbSession,
    _: AgentCredential = Depends(require_agent_for_model),
):
    project = get_project_by_model_id(session, model_id)
    if payload.model_id != model_id:
        raise HTTPException(400, "model_id mismatch")
    if project.metadata_json.get("pending_agent_action") != "model_check":
        raise HTTPException(409, "Model check was cancelled or is no longer pending.")
    logger.info("Agent model check received model_id=%s status=%s", model_id, payload.status)
    check = payload.model_dump()
    check["received_at"] = datetime.now(timezone.utc).isoformat()
    project.last_check_json = check
    project.check_requested_at = None
    project.metadata_json = {k: v for k, v in project.metadata_json.items() if k != "pending_agent_action"}
    project.status = payload.status if payload.status in {"READY", "ERROR"} else "ERROR"
    session.add(
        ActivityEvent(
            project_id=project.id,
            kind="model.check_completed",
            message=f"Agent model check completed: {project.status}.",
            details_json=check,
        )
    )
    session.commit()
    return {"model_id": model_id, "status": project.status, "check": check}


@app.post("/agent/models/{model_id}/monitoring")
def agent_model_monitoring(
    model_id: str,
    payload: MonitoringPayload,
    session: DbSession,
    _: AgentCredential = Depends(require_monitor_agent_for_model),
):
    project = get_project_by_model_id(session, model_id)
    if project.metadata_json.get("pending_agent_action") != "monitor_model":
        raise HTTPException(409, "Monitoring job was cancelled or is no longer pending.")
    detected = payload.overall_drift_status.upper() == "DRIFTED"
    project.drift_status = "detected" if detected else "clear"
    project.check_requested_at = None
    project.metadata_json = {k: v for k, v in project.metadata_json.items() if k != "pending_agent_action"}
    drift = {**payload.drift, "overall_status": payload.overall_drift_status.upper()}
    health = payload.health.upper()
    if health not in {"HEALTHY", "WARNING", "CRITICAL"}:
        raise HTTPException(400, "Invalid monitoring health status")
    window = MonitoringWindow(
        project_id=project.id,
        source="agent",
        data_quality_json=payload.data_quality,
        drift_json=drift,
        performance_json=payload.performance,
        severity=health,
    )
    session.add(window)
    session.add(
        ActivityEvent(
            project_id=project.id,
            kind="monitoring.completed",
            message=f"Agent monitoring completed: {health} (drift: {payload.overall_drift_status.upper()}).",
            details_json={"health": health, "drift_status": payload.overall_drift_status.upper()},
        )
    )
    session.commit()
    return {"id": window.id, "health": health, "overall_drift_status": payload.overall_drift_status.upper()}


def version_out(version: ModelVersion, project: Project) -> ModelVersionOut:
    return ModelVersionOut(
        id=version.id,
        version_id=version.version_label,
        model_id=project.model_id,
        model_name=project.name,
        artifact_hash=version.artifact_hash,
        training_reason=version.training_reason,
        deployment_status=version.deployment_status,
        traffic_share=version.traffic_share,
        metrics=version.metrics_json,
        created_at=version.created_at,
    )


def get_version_by_label(session: Session, project: Project, version_label: str) -> ModelVersion:
    version = session.scalar(
        select(ModelVersion).where(
            ModelVersion.project_id == project.id,
            ModelVersion.version_label == version_label,
        )
    )
    if not version:
        raise HTTPException(404, "Model version not found")
    return version


@app.get("/models/{model_id}/versions", response_model=list[ModelVersionOut])
def list_model_versions(model_id: str, session: DbSession):
    project = get_project_by_model_id(session, model_id)
    versions = session.scalars(
        select(ModelVersion).where(ModelVersion.project_id == project.id).order_by(ModelVersion.id.desc())
    ).all()
    return [version_out(v, project) for v in versions]


@app.post("/models/{model_id}/versions", response_model=ModelVersionOut, status_code=201)
def register_model_version(model_id: str, payload: VersionRegisterPayload, session: DbSession):
    project = get_project_by_model_id(session, model_id)
    next_index = len(project.versions) + 1
    version = ModelVersion(
        project_id=project.id,
        version_label=f"v{next_index}",
        artifact_hash=payload.artifact_hash or uuid.uuid4().hex[:16],
        training_reason=payload.training_reason,
        deployment_status="STAGED",
        traffic_share=0,
        metrics_json=payload.metrics,
    )
    session.add(version)
    session.add(
        ActivityEvent(
            project_id=project.id,
            kind="version.registered",
            message=f"Registered model version {version.version_label}: {payload.training_reason}",
        )
    )
    session.commit()
    session.refresh(version)
    return version_out(version, project)


@app.post("/models/{model_id}/versions/{version_label}/deploy", response_model=ModelVersionOut)
def deploy_model_version(model_id: str, version_label: str, payload: VersionDeployPayload, session: DbSession):
    project = get_project_by_model_id(session, model_id)
    version = get_version_by_label(session, project, version_label)
    version.deployment_status = "CANARY" if payload.strategy == "CANARY" else "ACTIVE"
    version.traffic_share = 10 if payload.strategy == "CANARY" else 100
    if payload.strategy == "DIRECT":
        for other in project.versions:
            if other.id != version.id and other.deployment_status == "ACTIVE":
                other.deployment_status = "ROLLED_BACK"
                other.traffic_share = 0
    session.add(
        ActivityEvent(
            project_id=project.id,
            kind="version.deployed",
            message=f"Deployed version {version.version_label} ({payload.strategy}).",
        )
    )
    session.commit()
    session.refresh(version)
    return version_out(version, project)


@app.post("/models/{model_id}/versions/{version_label}/rollback", response_model=ModelVersionOut)
def rollback_model_version(model_id: str, version_label: str, session: DbSession):
    project = get_project_by_model_id(session, model_id)
    version = get_version_by_label(session, project, version_label)
    version.deployment_status = "ROLLED_BACK"
    version.traffic_share = 0
    session.add(
        ActivityEvent(
            project_id=project.id,
            kind="version.rolled_back",
            message=f"Rolled back version {version.version_label}.",
        )
    )
    session.commit()
    session.refresh(version)
    return version_out(version, project)


@app.post("/models/{model_id}/retrain/trigger", response_model=ModelDetail)
def trigger_model_retrain(model_id: str, session: DbSession):
    project = get_project_by_model_id(session, model_id)
    if project.check_requested_at:
        raise HTTPException(409, "An Agent job is already pending for this model.")
    project.check_requested_at = datetime.now(timezone.utc)
    project.metadata_json = {**project.metadata_json, "pending_agent_action": "retrain_model"}
    project.status = "CONNECTED" if project.agent_connected_at else project.status
    session.add(
        ActivityEvent(
            project_id=project.id,
            kind="retrain.requested",
            message="UI requested a local Agent retraining run.",
        )
    )
    session.commit()
    session.refresh(project)
    return model_detail(project)


@app.post("/agent/models/{model_id}/retrain", response_model=ModelVersionOut)
def agent_model_retrain(
    model_id: str,
    payload: VersionRegisterPayload,
    session: DbSession,
    _: AgentCredential = Depends(require_agent_for_model),
):
    project = get_project_by_model_id(session, model_id)
    if project.metadata_json.get("pending_agent_action") != "retrain_model":
        raise HTTPException(409, "Retraining was cancelled or is no longer pending.")
    next_index = len(project.versions) + 1
    version = ModelVersion(
        project_id=project.id,
        version_label=f"v{next_index}",
        artifact_hash=payload.artifact_hash or uuid.uuid4().hex[:16],
        training_reason=payload.training_reason or "Retrained via website",
        deployment_status="STAGED",
        traffic_share=0,
        metrics_json=payload.metrics,
    )
    session.add(version)
    project.check_requested_at = None
    project.metadata_json = {k: v for k, v in project.metadata_json.items() if k != "pending_agent_action"}
    project.status = "READY"
    session.add(
        ActivityEvent(
            project_id=project.id,
            kind="retrain.completed",
            message=f"Agent completed retraining: new version {version.version_label}.",
            details_json=payload.metrics,
        )
    )
    session.commit()
    session.refresh(version)
    return version_out(version, project)


AGENT_PYPROJECT = '''[project]
name = "sentinelops-agent"
version = "0.1.0"
description = "SentinelOps local Agent"
requires-python = ">=3.11"
dependencies = [
  "pandas>=2.2,<3",
  "numpy>=2.0,<3",
  "scipy>=1.14,<2",
  "requests>=2.32,<3",
  "scikit-learn>=1.5,<2",
  "joblib>=1.4,<2",
]

[project.scripts]
sentinelops-agent = "sentinelops_agent.cli:main"
'''


def _agent_source_dir() -> Path:
    """Return the folder that contains the `sentinelops_agent/` package to bundle.

    Prefers the repo's top-level `agent/` folder; falls back to the copy in
    `app/agent_bundle/` (needed when only `backend/` is deployed, e.g. on Vercel).
    """
    here = Path(__file__).resolve().parent
    candidates = (here.parent.parent / "agent", here / "agent_bundle")
    for candidate in candidates:
        if (candidate / "sentinelops_agent" / "cli.py").is_file():
            return candidate
    raise HTTPException(
        500,
        "Agent source files are not available on this server. Looked in: "
        + ", ".join(str(c) for c in candidates),
    )


AGENT_RUN_SH = """#!/usr/bin/env bash
# SentinelOps Agent launcher (macOS/Linux). First run creates a local .venv and installs the agent.
set -e
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

PY="$(command -v python3 || command -v python || true)"
if [ -z "$PY" ]; then
  echo "Python 3.11+ is required but was not found. Install it from https://www.python.org/downloads/" >&2
  exit 1
fi
"$PY" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)' || {
  echo "Python 3.11 or newer is required." >&2
  exit 1
}

if [ ! -x ".venv/bin/sentinelops-agent" ]; then
  echo "[setup] Creating virtual environment and installing the SentinelOps agent (first run only)..."
  "$PY" -m venv .venv
  .venv/bin/python -m pip install --upgrade pip
  .venv/bin/python -m pip install .
fi

set -a
. "$SCRIPT_DIR/.env"
set +a
exec .venv/bin/sentinelops-agent serve --api-url "$SENTINELOPS_API_URL" --model-id "$SENTINELOPS_MODEL_ID" --token "$SENTINELOPS_AGENT_TOKEN"
"""

AGENT_RUN_BAT = (
    "@echo off\r\n"
    "setlocal\r\n"
    "cd /d \"%~dp0\"\r\n"
    "set \"PY=\"\r\n"
    "where py >nul 2>nul && set \"PY=py -3\"\r\n"
    "if not defined PY where python >nul 2>nul && set \"PY=python\"\r\n"
    "if not defined PY (\r\n"
    "  echo Python 3.11+ is required but was not found. Install it from https://www.python.org/downloads/\r\n"
    "  exit /b 1\r\n"
    ")\r\n"
    "if not exist \".venv\\Scripts\\sentinelops-agent.exe\" (\r\n"
    "  echo [setup] Creating virtual environment and installing the SentinelOps agent - first run only...\r\n"
    "  %PY% -m venv .venv || exit /b 1\r\n"
    "  .venv\\Scripts\\python.exe -m pip install --upgrade pip || exit /b 1\r\n"
    "  .venv\\Scripts\\python.exe -m pip install . || exit /b 1\r\n"
    ")\r\n"
    "for /f \"usebackq tokens=1* delims==\" %%A in (\".env\") do set \"%%A=%%B\"\r\n"
    ".venv\\Scripts\\sentinelops-agent.exe serve --api-url \"%SENTINELOPS_API_URL%\" "
    "--model-id \"%SENTINELOPS_MODEL_ID%\" --token \"%SENTINELOPS_AGENT_TOKEN%\"\r\n"
)


@app.get("/models/{model_id}/agent-files")
def download_agent_files(model_id: str, session: DbSession, token: str = "", api_url: str = ""):
    project = get_project_by_model_id(session, model_id)
    if not token:
        raise HTTPException(
            400, "Pass the Agent token as ?token=... (shown once after creating/rotating a credential)."
        )

    env_contents = (
        f"SENTINELOPS_API_URL={api_url}\n"
        f"SENTINELOPS_MODEL_ID={project.model_id}\n"
        f"SENTINELOPS_AGENT_TOKEN={token}\n"
    )
    readme = (
        f"SentinelOps Agent files for model: {project.name} ({project.model_id})\n\n"
        "This folder is self-contained: it includes the agent source code, so nothing needs to be\n"
        "downloaded separately. You only need Python 3.11 or newer installed.\n\n"
        "1. Keep all files in this folder together (.env, run scripts, pyproject.toml, sentinelops_agent/).\n"
        "2. Start the agent:\n"
        "   - macOS/Linux: bash run_agent.sh\n"
        "   - Windows:     run_agent.bat\n"
        "   The first run creates a local .venv and installs the dependencies (pandas, scikit-learn, etc.),\n"
        "   which can take a few minutes. Later runs start immediately.\n"
        "3. Leave the agent running; it handles model checks, monitoring and retraining requested\n"
        "   from the dashboard.\n\n"
        "This token is a secret credential for this model. Do not share this folder or commit it\n"
        "to version control. If it leaks, rotate the credential from the dashboard.\n"
    )

    agent_dir = _agent_source_dir()
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(".env", env_contents)
        zf.writestr("run_agent.sh", AGENT_RUN_SH)
        zf.writestr("run_agent.bat", AGENT_RUN_BAT)
        zf.writestr("README.txt", readme)
        pyproject = agent_dir / "pyproject.toml"
        zf.writestr("pyproject.toml", pyproject.read_text(encoding="utf-8") if pyproject.is_file() else AGENT_PYPROJECT)
        for src in sorted((agent_dir / "sentinelops_agent").rglob("*.py")):
            zf.write(src, f"sentinelops_agent/{src.relative_to(agent_dir / 'sentinelops_agent').as_posix()}")
    buffer.seek(0)

    filename = f"sentinelops-agent-{project.model_id[:8]}.zip"
    return StreamingResponse(
        buffer,
        media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


PENDING_ACTION_TO_OPERATION = {
    "model_check": "CHECK_MODEL",
    "monitor_model": "RUN_MONITORING",
    "retrain_model": "START_RETRAINING",
}

EVENT_KIND_TO_OPERATION = {
    "model.check_completed": "CHECK_MODEL",
    "monitoring.completed": "RUN_MONITORING",
    "retrain.completed": "START_RETRAINING",
    "agent.job_cancelled": None,  # resolved from the event message below
}


def _job_status_for_event(event: ActivityEvent) -> str:
    if event.kind == "agent.job_cancelled":
        return "FAILED"
    if event.kind == "model.check_completed":
        status = (event.details_json or {}).get("status", "")
        return "COMPLETED" if status == "READY" else "FAILED"
    return "COMPLETED"


def _operation_for_event(event: ActivityEvent) -> str | None:
    if event.kind == "agent.job_cancelled":
        for action, op in PENDING_ACTION_TO_OPERATION.items():
            if action in (event.message or ""):
                return op
        return None
    return EVENT_KIND_TO_OPERATION.get(event.kind)


@app.get("/jobs")
def list_jobs(session: DbSession, limit: int = 100):
    """Real, backend-backed job history: one row per pending Agent action plus
    completed/cancelled jobs reconstructed from ActivityEvent history. No
    client-side simulation involved."""
    projects = {p.id: p for p in session.scalars(select(Project)).all()}
    jobs: list[dict] = []

    for project in projects.values():
        if project.check_requested_at:
            pending_action = project.metadata_json.get("pending_agent_action", "model_check")
            operation = PENDING_ACTION_TO_OPERATION.get(pending_action, "CHECK_MODEL")
            jobs.append(
                {
                    "job_id": f"pending-{project.id}",
                    "model_id": project.model_id,
                    "model_name": project.name,
                    "operation": operation,
                    "status": "QUEUED",
                    "summary": (
                        f"Waiting for the local Agent to pick up {operation} for {project.name}."
                        if not project.agent_connected_at
                        else f"Queued for the connected Agent: {operation} on {project.name}."
                    ),
                    "created_at": project.check_requested_at,
                }
            )

    events = session.scalars(
        select(ActivityEvent)
        .where(
            ActivityEvent.kind.in_(
                ["model.check_completed", "monitoring.completed", "retrain.completed", "agent.job_cancelled"]
            )
        )
        .order_by(ActivityEvent.id.desc())
        .limit(limit)
    ).all()
    for event in events:
        operation = _operation_for_event(event)
        if operation is None:
            continue
        project = projects.get(event.project_id)
        if project is None:
            continue
        jobs.append(
            {
                "job_id": f"event-{event.id}",
                "model_id": project.model_id,
                "model_name": project.name,
                "operation": operation,
                "status": _job_status_for_event(event),
                "summary": event.message,
                "created_at": event.created_at,
            }
        )

    jobs.sort(key=lambda j: j["created_at"], reverse=True)
    return jobs[:limit]


@app.get("/projects")
def list_projects(session: DbSession):
    rows = session.scalars(select(Project).order_by(Project.id)).all()
    return [
        {
            "id": p.id,
            "model_id": p.model_id,
            "name": p.name,
            "status": p.status,
            "framework": p.framework,
            "drift_status": p.drift_status,
        }
        for p in rows
    ]


@app.post("/projects", status_code=201)
def create_project(payload: ProjectCreate, session: DbSession):
    project = Project(
        model_id=str(uuid.uuid4()),
        name=payload.name,
        task_type=payload.task_type,
        status="REGISTERED",
        metadata_json={"stage": "foundation"},
    )
    session.add(project)
    try:
        session.commit()
    except Exception as exc:
        session.rollback()
        raise HTTPException(409, "Project name already exists") from exc
    session.refresh(project)
    session.add(
        ActivityEvent(
            project_id=project.id,
            kind="project.registered",
            message=f"Registered model project: {project.name}.",
        )
    )
    session.commit()
    return {"id": project.id, "model_id": project.model_id, "name": project.name}


@app.get("/projects/{project_id}/dashboard")
def dashboard(project_id: int, session: DbSession):
    project = get_project(session, project_id)
    window = session.scalar(
        select(MonitoringWindow).where(MonitoringWindow.project_id == project_id).order_by(MonitoringWindow.id.desc())
    )
    events = session.scalars(
        select(ActivityEvent).where(ActivityEvent.project_id == project_id).order_by(ActivityEvent.id.desc()).limit(15)
    ).all()
    return {
        "project": {
            "id": project.id,
            "model_id": project.model_id,
            "name": project.name,
            "framework": project.framework,
            "task_type": project.task_type,
            "status": project.status,
            "local_model_path": project.local_model_path,
            "drift_status": project.drift_status,
            "metadata": project.metadata_json,
            "last_check": project.last_check_json,
            "check_pending": project.check_requested_at is not None,
            "agent_connected": project.agent_connected_at is not None,
        },
        "agent_scan": project.metadata_json.get("agent_scan"),
        "latest_window": None
        if not window
        else {
            "id": window.id,
            "severity": window.severity,
            "quality": window.data_quality_json,
            "drift": window.drift_json,
            "source": window.source,
        },
        "events": [{"kind": e.kind, "message": e.message, "created_at": e.created_at} for e in events],
    }


@app.post("/projects/{project_id}/credentials", status_code=201)
def create_credential(project_id: int, payload: CredentialCreate, session: DbSession):
    get_project(session, project_id)
    token = mint_agent_token()
    credential = AgentCredential(
        project_id=project_id,
        token_digest=digest_token(token),
        label=payload.label,
        scopes=payload.scopes,
    )
    session.add(credential)
    session.add(
        ActivityEvent(
            project_id=project_id,
            kind="agent.credential_created",
            message="Created scoped Agent credential.",
        )
    )
    session.commit()
    logger.info("Agent credential created for project_id=%s", project_id)
    return {"token": token, "scopes": credential.scopes, "model_id": get_project(session, project_id).model_id}


@app.post("/agent/projects/{project_id}/scan")
def agent_scan(project_id: int, payload: AgentScanPayload, session: DbSession, _: AgentCredential = Depends(require_agent)):
    project = get_project(session, project_id)
    project.metadata_json = {**project.metadata_json, "agent_scan": payload.model_dump()}
    session.add(
        ActivityEvent(
            project_id=project_id,
            kind="agent.scan",
            message="Agent scanned the local project and uploaded findings.",
            details_json=payload.findings,
        )
    )
    session.commit()
    return {"status": "recorded", "findings": payload.findings}


@app.post("/agent/projects/{project_id}/monitoring")
def agent_monitoring(
    project_id: int, payload: MonitoringPayload, session: DbSession, _: AgentCredential = Depends(require_agent)
):
    project = get_project(session, project_id)
    detected = drift_detected(payload.drift)
    severity = "critical" if detected else "healthy"
    project.drift_status = "detected" if detected else "clear"
    window = MonitoringWindow(
        project_id=project_id,
        source="agent",
        data_quality_json=payload.data_quality,
        drift_json=payload.drift,
        severity=severity,
    )
    session.add(window)
    session.add(
        ActivityEvent(
            project_id=project_id,
            kind="monitoring.completed",
            message=f"Agent monitoring completed: {severity}.",
            details_json={"drift_detected": detected},
        )
    )
    session.commit()
    return {"id": window.id, "severity": severity, "drift_detected": detected}


@app.post("/projects/{project_id}/monitoring/demo")
def demo_monitoring(project_id: int, session: DbSession):
    get_project(session, project_id)
    data = load_iris(as_frame=True).data
    reference = data.iloc[:75].copy()
    current = data.iloc[75:].copy()
    current["sepal length (cm)"] = current["sepal length (cm)"] + 1.7
    payload = {"data_quality": data_quality_report(current), "drift": compute_drift(reference, current)}
    project = get_project(session, project_id)
    detected = drift_detected(payload["drift"])
    project.drift_status = "detected" if detected else "clear"
    window = MonitoringWindow(
        project_id=project_id,
        source="demo",
        data_quality_json=payload["data_quality"],
        drift_json=payload["drift"],
        severity="critical" if detected else "healthy",
    )
    session.add(window)
    session.add(
        ActivityEvent(
            project_id=project_id,
            kind="demo.monitoring",
            message="Demo monitoring window computed.",
        )
    )
    session.commit()
    return {"id": window.id, "severity": window.severity, "drift_detected": detected}
