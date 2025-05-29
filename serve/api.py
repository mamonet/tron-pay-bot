# repo path: serve/api.py
# FastAPI app scaffold. Health check only at this stage.
from __future__ import annotations

from fastapi import FastAPI

app = FastAPI(title="local-ai-stack", version="0.1.0")


@app.get("/health")
def health() -> dict:
    # Liveness only. Does not assert a model is loaded (see /generate for that).
    return {"status": "ok"}
