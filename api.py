"""Entrypoint alias for running `uvicorn api:app`."""
from careerpilot.api import app, health_check

__all__ = ["app", "health_check"]
