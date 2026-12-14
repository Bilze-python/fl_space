"""Read-only playback of the bundled public WetLinks measurements."""

from pathlib import Path

from fastapi import APIRouter
from fastapi.responses import FileResponse

WEB_DIR = Path(__file__).resolve().parent
WETLINKS_DATA = WEB_DIR.parent / "deploy" / "demo_data" / "wetlinks-replay.json"

router = APIRouter()


@router.get("/link-replay", include_in_schema=False)
async def link_replay_page() -> FileResponse:
    return FileResponse(WEB_DIR / "link_replay.html", media_type="text/html")


@router.get("/api/link-replay/wetlinks", response_class=FileResponse)
async def wetlinks_replay_data() -> FileResponse:
    return FileResponse(WETLINKS_DATA, media_type="application/json")
