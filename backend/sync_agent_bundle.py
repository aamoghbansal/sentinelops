"""Refresh backend/app/agent_bundle from the top-level agent/ folder.

Run after changing anything in agent/:  python backend/sync_agent_bundle.py
"""
import shutil
from pathlib import Path

root = Path(__file__).resolve().parent.parent
src, dst = root / "agent", root / "backend" / "app" / "agent_bundle"
shutil.rmtree(dst / "sentinelops_agent", ignore_errors=True)
shutil.copytree(src / "sentinelops_agent", dst / "sentinelops_agent", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
shutil.copy2(src / "pyproject.toml", dst / "pyproject.toml")
print("Agent bundle synced.")
