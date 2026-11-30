"""Ops Guardrails for LLM Workflows.

Production-shaped reference service: retries with exponential backoff,
idempotency, a dead-letter queue with replay, structured logs with
correlation IDs, and metrics.
"""

__version__ = "1.0.0"

__all__ = ["__version__"]
