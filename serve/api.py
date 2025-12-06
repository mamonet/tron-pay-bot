# repo path: serve/api.py
# FastAPI app. Health + generation (batch + streaming) + embeddings over the registry.
# Concurrency: sync endpoints run in Starlette's threadpool, so two requests can
# hit the same model object at once. A single HF model + its KV cache is not
# reentrant, so concurrent generate() calls corrupt decode state. Serialize model
# access behind one lock (simple batch-of-one queue).
from __future__ import annotations

import threading

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from serve import registry
from serve.genparams import GenerationParams

app = FastAPI(title="local-ai-stack", version="0.1.0")

_model_lock = threading.Lock()


class GenerateRequest(BaseModel):
    prompt: str
    max_tokens: int = Field(default=256, ge=1)
    temperature: float = 0.7
    top_p: float = 0.95
    top_k: int = 50
    repetition_penalty: float = 1.0
    stream: bool = False

    def params(self) -> GenerationParams:
        return GenerationParams(
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            top_p=self.top_p,
            top_k=self.top_k,
            repetition_penalty=self.repetition_penalty,
        )


class GenerateResponse(BaseModel):
    text: str
    model: str


class EmbeddingsRequest(BaseModel):
    input: str | list[str]


class EmbeddingsResponse(BaseModel):
    embeddings: list[list[float]]
    model: str


def _require_backend():
    # No model loaded is a transient, operator-fixable state (load one, then retry),
    # not a server bug. Return 503 with a clear message so clients back off and retry
    # instead of seeing an opaque 500.
    backend = registry.active_backend()
    if backend is None:
        raise HTTPException(
            status_code=503,
            detail="no model loaded; load one via the registry before requesting inference",
        )
    return backend


@app.get("/health")
def health() -> dict:
    backend = registry.active_backend()
    return {"status": "ok", "model_loaded": backend is not None}


def _stream_tokens(backend, req: GenerateRequest):
    # Hold the model lock for the whole stream so the KV cache stays coherent.
    # Released in finally when the generator is exhausted or the client drops.
    _model_lock.acquire()
    try:
        for token in backend.generate_stream(req.prompt, req.params()):
            yield token
    finally:
        _model_lock.release()


@app.post("/generate")
def generate(req: GenerateRequest):
    backend = _require_backend()
    if req.stream:
        return StreamingResponse(
            _stream_tokens(backend, req), media_type="text/plain"
        )
    with _model_lock:
        text = backend.generate(req.prompt, req.params())
    return GenerateResponse(text=text, model=backend.name)


@app.post("/embeddings", response_model=EmbeddingsResponse)
def embeddings(req: EmbeddingsRequest) -> EmbeddingsResponse:
    backend = _require_backend()
    texts = [req.input] if isinstance(req.input, str) else req.input
    with _model_lock:
        vectors = backend.embed(texts)
    return EmbeddingsResponse(embeddings=vectors, model=backend.name)
