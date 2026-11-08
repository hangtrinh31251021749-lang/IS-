"""Stage 05.5A same-origin API-connected workspace for SYNTHETIC demo data.

The legacy design prototype remains separately available at /demo and uses localStorage.
The connected workspace uses authenticated /api/v1 routes, never browser persistence.
"""
from pathlib import Path
from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

WEB_ROOT = Path(__file__).resolve().parent.parent / "web"


def attach_connected_ui(app: FastAPI):
    app.mount("/connected-assets", StaticFiles(directory=str(WEB_ROOT)), name="connected-assets")

    @app.get("/connected", include_in_schema=False)
    def connected():
        return FileResponse(
            WEB_ROOT / "connected.html",
            media_type="text/html",
            headers={"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff", "Referrer-Policy": "no-referrer"},
        )

    @app.get("/demo", include_in_schema=False)
    def original_design_demo():
        return FileResponse(
            WEB_ROOT / "demo.html",
            media_type="text/html",
            headers={"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"},
        )


# Stage 05.5B core — same-origin unified design language, backed by FastAPI.
def attach_portal(app: FastAPI):
    @app.get("/portal", include_in_schema=False)
    def portal():
        return FileResponse(
            WEB_ROOT / "portal.html",
            media_type="text/html",
            headers={"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff", "Referrer-Policy": "no-referrer", "Content-Security-Policy": "default-src 'self'; script-src 'self'; style-src 'self' https://fonts.googleapis.com; font-src 'self' https://fonts.gstatic.com; connect-src 'self'; img-src 'self' data: blob:; object-src 'none'; base-uri 'self'; frame-ancestors 'none'"},
        )
