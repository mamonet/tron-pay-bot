# repo path: serve/api.py
# FastAPI app. Health + generation + embeddings over the model registry.
from __future__ import annotations

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from serve import registry
from serve.genparams import GenerationParams

app = FastAPI(title="local-ai-stack", version="0.1.0")


class GenerateRequest(BaseModel):
    prompt: str
    max_tokens: int = Field(default=256, ge=1)
    temperature: float = 0.7
    top_p: float = 0.95
    top_k: int = 50
    repetition_penalty: float = 1.0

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
    # Accept a single string or a list; normalize to a list internally.
    input: str | list[str]


class EmbeddingsResponse(BaseModel):
    embeddings: list[list[float]]
    model: str


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/generate", response_model=GenerateResponse)
def generate(req: GenerateRequest) -> GenerateResponse:
    backend = registry.active_backend()
    if backend is None:
        raise HTTPException(status_code=500, detail="no model loaded")
    text = backend.generate(req.prompt, req.params())
    return GenerateResponse(text=text, model=backend.name)


@app.post("/embeddings", response_model=EmbeddingsResponse)
def embeddings(req: EmbeddingsRequest) -> EmbeddingsResponse:
    backend = registry.active_backend()
    if backend is None:
        raise HTTPException(status_code=500, detail="no model loaded")
    texts = [req.input] if isinstance(req.input, str) else req.input
    vectors = backend.embed(texts)
    return EmbeddingsResponse(embeddings=vectors, model=backend.name)
