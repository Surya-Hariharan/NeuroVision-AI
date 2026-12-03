"""FastAPI server for the MRI lesion review page.

Start from the repository root:
    python -m uvicorn src.app.main:app --host 127.0.0.1 --port 8000
"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from src.app.lesion_inference import router as lesion_router
from src.app.samples import router as samples_router
from src.app.studies import router as studies_router


app = FastAPI(title="NeuroVision AI", description="Research MRI lesion segmentation. Not for clinical use.")
for router in (lesion_router, studies_router, samples_router):
    app.include_router(router)
app.add_middleware(CORSMiddleware, allow_origins=["http://127.0.0.1:5173", "http://localhost:5173"],
                   allow_methods=["GET", "POST", "DELETE"], allow_headers=["*"])


@app.get("/")
def root():
    return {"service": "NeuroVision AI", "status": "/lesion/status", "analyze": "/lesion/analyze",
            "history": "/studies", "samples": "/samples", "docs": "/docs"}
