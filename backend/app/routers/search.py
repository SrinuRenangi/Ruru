"""Search provider status endpoints."""

from fastapi import APIRouter, Depends, Query

from app.dependencies import get_search_provider
from app.research.brave_search import BraveSearchProvider
from app.research.free_search import FreeSearchProvider
from app.research.models import SearchProviderStatus

router = APIRouter(prefix="/api/search", tags=["search"])


@router.get("/status", response_model=SearchProviderStatus)
async def search_provider_status(
    verify: bool = Query(
        default=False,
        description="Force a fresh live check against the search provider.",
    ),
    search_provider: FreeSearchProvider | BraveSearchProvider = Depends(get_search_provider),
) -> SearchProviderStatus:
    """Return configured search provider availability without exposing API credentials."""
    return await search_provider.check_status(verify_live=verify)
