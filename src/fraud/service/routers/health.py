"""GET /health: for load balancers and hosting platforms. Stays at the root."""

from fastapi import APIRouter

from fraud.service.core import get_scorer

router = APIRouter(tags=["system"])


@router.get("/health")
def health():
    scorer = get_scorer()
    return {"status": "ok", "model": {"name": scorer.name, "version": scorer.version}}
