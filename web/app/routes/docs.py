"""The docs page and the OpenAPI schema it renders."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import (
    FileResponse,
    HTMLResponse,
    PlainTextResponse,
    RedirectResponse,
)

from app.llms import build_llms_txt
from app.templating import render_page

router = APIRouter()


@router.get("/docs", response_class=HTMLResponse)
def docs(request: Request) -> HTMLResponse:
    """Quickstart and interactive reference, both from the OpenAPI schema."""
    return render_page(request, "docs.html", "docs")


@router.get("/openapi.json")
def openapi(request: Request) -> FileResponse:
    """The schema baked into the image at build time."""
    path = request.app.state.settings.openapi_path
    if not path.is_file():
        raise HTTPException(
            status_code=503,
            detail=(
                "OpenAPI schema is not bundled; run "
                "`uv run python scripts/export_openapi.py "
                "web/app/static/openapi.json`."
            ),
        )
    return FileResponse(
        path,
        media_type="application/json",
        headers={"Cache-Control": "public, max-age=300"},
    )


@router.get(
    "/llms.txt",
    response_class=PlainTextResponse,
    include_in_schema=False,
)
def llms_txt(request: Request) -> PlainTextResponse:
    """Plain-Markdown guide for agents and LLM tools."""
    settings = request.app.state.settings
    return PlainTextResponse(
        build_llms_txt(
            web_url=settings.app_base_url,
            api_url=settings.api_public_url,
        ),
        media_type="text/plain; charset=utf-8",
        headers={"Cache-Control": "public, max-age=300"},
    )


@router.get("/llm.txt", include_in_schema=False)
def llm_txt() -> RedirectResponse:
    """Short alias for /llms.txt."""
    return RedirectResponse("/llms.txt", status_code=308)
