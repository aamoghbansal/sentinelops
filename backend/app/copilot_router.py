import json
import logging
import os
from typing import Any, Literal

from fastapi import APIRouter
from pydantic import BaseModel, Field

from app.config import settings

logger = logging.getLogger(__name__)
router = APIRouter(tags=["copilot"])


class ChatTurn(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class ProposedActionDTO(BaseModel):
    id: str
    tool: Literal["request_retraining", "request_deployment", "request_rollback"]
    operation: Literal["START_RETRAINING", "DEPLOY_VERSION", "ROLLBACK_VERSION"]
    label: str
    rationale: str
    confirmed: bool = False


class CopilotChatRequest(BaseModel):
    message: str = Field(..., min_length=1)
    history: list[ChatTurn] = Field(default_factory=list)
    model_context: dict[str, Any] = Field(default_factory=dict)


class CopilotChatResponse(BaseModel):
    reply: str
    tools_used: list[str]
    actions: list[ProposedActionDTO]
    mode: Literal["llm", "fallback"]


def _detect_actions(message: str, model_name: str) -> list[ProposedActionDTO]:
    q = message.lower()
    actions: list[ProposedActionDTO] = []
    if any(k in q for k in ("retrain", "train again", "champion", "challenger")):
        actions.append(
            ProposedActionDTO(
                id="act-retrain",
                tool="request_retraining",
                operation="START_RETRAINING",
                label="Confirm & Queue Retraining (START_RETRAINING)",
                rationale=f"Queue a retraining job for {model_name} after reviewing drift, data quality, and metrics.",
            )
        )
    if "rollback" in q or "roll back" in q or "revert" in q:
        actions.append(
            ProposedActionDTO(
                id="act-rollback",
                tool="request_rollback",
                operation="ROLLBACK_VERSION",
                label="Confirm & Queue Rollback (ROLLBACK_VERSION)",
                rationale=f"Revert {model_name} to a prior stable version.",
            )
        )
    if "deploy" in q:
        actions.append(
            ProposedActionDTO(
                id="act-deploy",
                tool="request_deployment",
                operation="DEPLOY_VERSION",
                label="Confirm & Queue Deployment (DEPLOY_VERSION)",
                rationale=f"Promote an evaluated version of {model_name}.",
            )
        )
    return actions


def _fallback_reply(message: str, ctx: dict[str, Any]) -> tuple[str, list[str]]:
    model_name = ctx.get("name") or "this model"
    health = ctx.get("health") or "UNKNOWN"
    drift_status = ctx.get("drift_status") or "UNKNOWN"
    dq_status = ctx.get("data_quality_status") or "UNKNOWN"
    perf_obj = ctx.get("performance") if isinstance(ctx.get("performance"), dict) else {}
    perf_status = ctx.get("performance_status") or perf_obj.get("status") or "UNKNOWN"
    agent_connected = bool(ctx.get("agent_connected"))

    q = message.lower()
    tools = [
        "get_model_status",
        "get_drift_results",
        "get_data_quality",
        "get_performance_metrics",
        "get_shap_results",
    ]

    if any(w in q for w in ("better", "improve", "accuracy", "f1", "tune", "feature")):
        return (
            f"To improve '{model_name}' (health: {health}, drift: {drift_status}, data quality: {dq_status}, performance: {perf_status}):\n"
            "1. Check data quality first (missing/null values, duplicates, IQR outliers, and schema consistency) on your local dataset.\n"
            "2. Inspect drifted or high-impact features (PSI, KS, KL, and SHAP contributions) and include recent representative samples.\n"
            "3. Ensure ground-truth labels are available for evaluation so performance isn't UNKNOWN/N/A, then compare challenger vs. champion before promoting a new version.\n"
            "(Set GROQ_API_KEY on the backend for full open-ended LLM answers.)"
        ), tools

    return (
        f"Snapshot for '{model_name}': Agent connected = {agent_connected}, health = {health}, "
        f"drift = {drift_status}, data quality = {dq_status}, performance = {perf_status}. "
        "Ask about improving the model, drift (PSI/KS/KL), data quality, performance, SHAP drivers, versions, jobs, or retraining/rollback. "
        "(Set GROQ_API_KEY on the backend to enable full general-purpose LLM chat.)"
    ), tools


@router.post("/api/models/{model_id}/copilot/chat", response_model=CopilotChatResponse)
async def copilot_chat(model_id: str, payload: CopilotChatRequest) -> CopilotChatResponse:
    ctx = {**payload.model_context, "model_id": model_id}
    model_name = str(ctx.get("name") or model_id)
    actions = _detect_actions(payload.message, model_name)

    api_key = (os.getenv("GROQ_API_KEY") or settings.groq_api_key or "").strip()
    model_name_llm = (os.getenv("GROQ_MODEL") or settings.groq_model or "llama-3.3-70b-versatile").strip()

    if not api_key:
        reply_text, tools = _fallback_reply(payload.message, ctx)
        return CopilotChatResponse(reply=reply_text, tools_used=tools, actions=actions, mode="fallback")

    try:
        from openai import OpenAI

        # Groq exposes a free, OpenAI-compatible Chat Completions API.
        client = OpenAI(api_key=api_key, base_url="https://api.groq.com/openai/v1")
        ctx_json = json.dumps(ctx, indent=2, default=str)

        instructions = (
            "You are SentinelOps Copilot, a helpful ML observability and general-purpose assistant. "
            "Answer ANY question the user asks clearly and thoroughly—whether about this specific model's telemetry, "
            "general machine learning / data science / coding / math, or open-ended questions like 'How do I make this model better?'. "
            "When referencing this model's metrics, ground your answer in the provided model_context JSON and do not fabricate "
            "drift/performance numbers. Note that performance is UNKNOWN/N/A when ground-truth labels are absent, and never "
            "execute retraining, deployment, or rollback directly—those always require explicit user confirmation via the "
            "confirmation-gated action cards.\n\n"
            f"Current model_context JSON:\n{ctx_json}"
        )

        messages: list[dict[str, Any]] = [{"role": "system", "content": instructions}]
        for turn in payload.history[-10:]:
            messages.append({"role": turn.role, "content": turn.content})
        messages.append({"role": "user", "content": payload.message})

        resp = client.chat.completions.create(
            model=model_name_llm,
            messages=messages,
        )
        reply_text = (resp.choices[0].message.content or "").strip()
        if not reply_text:
            reply_text, tools = _fallback_reply(payload.message, ctx)
            return CopilotChatResponse(reply=reply_text, tools_used=tools, actions=actions, mode="fallback")

        return CopilotChatResponse(
            reply=reply_text,
            tools_used=[
                "get_model_status",
                "get_drift_results",
                "get_data_quality",
                "get_performance_metrics",
                "get_shap_results",
            ],
            actions=actions,
            mode="llm",
        )
    except Exception:
        logger.exception("Copilot LLM request failed; falling back to structured summary")
        reply_text, tools = _fallback_reply(payload.message, ctx)
        return CopilotChatResponse(reply=reply_text, tools_used=tools, actions=actions, mode="fallback")