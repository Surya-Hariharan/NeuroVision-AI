"""NeuroVision web server: the API under /api and, once built, the website.

Start everything from the repository root:
    python run.py
"""

import mimetypes

from fastapi import APIRouter, FastAPI, HTTPException
from fastapi.responses import FileResponse
from starlette.middleware.trustedhost import TrustedHostMiddleware

from src.app import config, lesion_inference, samples, studies, system


# Windows can map these to plain text in its registry, which browsers refuse to run.
mimetypes.add_type("text/javascript", ".js")
mimetypes.add_type("text/css", ".css")

app = FastAPI(title="NeuroVision AI", version="1.0.0", description="Research MRI lesion segmentation. Not for clinical use.",
              docs_url="/api/docs", redoc_url=None, openapi_url="/api/openapi.json")
app.add_middleware(TrustedHostMiddleware, allowed_hosts=config.ALLOWED_HOSTS)

api = APIRouter(prefix="/api")
for module in (system, lesion_inference, studies, samples):
    api.include_router(module.router)
app.include_router(api)


@app.get("/{path:path}", include_in_schema=False)
def website(path: str):
    """Serve the built frontend. Unknown paths get index.html so that page links work after a reload."""
    if path == "api" or path.startswith("api/"):
        raise HTTPException(404, "Unknown API endpoint.")
    index = config.FRONTEND_DIST / "index.html"
    if not index.is_file():
        raise HTTPException(404, "The website is not built. Start the app with: python run.py")
    file = (config.FRONTEND_DIST / path).resolve()
    if file.is_file() and file.is_relative_to(config.FRONTEND_DIST.resolve()):
        return FileResponse(file)
    return FileResponse(index)
