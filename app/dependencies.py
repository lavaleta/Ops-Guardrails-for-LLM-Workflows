"""FastAPI dependencies.

The service is built once in the lifespan handler and hung off
``app.state``; resolving it through a dependency keeps route signatures clean and
gives tests a single place to inject a fake.
"""

from __future__ import annotations

from fastapi import Request

from .errors import ServiceStarting
from .service import JobService


def get_service(request: Request) -> JobService:
    """Return the initialised :class:`JobService`."""
    service = getattr(request.app.state, "service", None)
    if service is None:
        raise ServiceStarting("job service is still starting up")
    return service
