# repo path: serve/genparams.py
# Decoding parameters passed from the API down to a backend. Kept separate from the
# request models so backends don't depend on FastAPI/pydantic.
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class GenerationParams:
    max_tokens: int = 256
    temperature: float = 0.7
    top_p: float = 0.95
    top_k: int = 50
    repetition_penalty: float = 1.0

    def __post_init__(self) -> None:
        if self.max_tokens < 1:
            raise ValueError("max_tokens must be >= 1")
        if self.temperature < 0:
            raise ValueError("temperature must be >= 0")
        if not 0 < self.top_p <= 1:
            raise ValueError("top_p must be in (0, 1]")
        if self.top_k < 0:
            raise ValueError("top_k must be >= 0")
        if self.repetition_penalty <= 0:
            raise ValueError("repetition_penalty must be > 0")

    def to_hf(self) -> dict:
        # Map to transformers generate() kwargs. temperature 0 => greedy.
        greedy = self.temperature == 0
        kw = {
            "max_new_tokens": self.max_tokens,
            "do_sample": not greedy,
            "repetition_penalty": self.repetition_penalty,
        }
        if not greedy:
            kw["temperature"] = self.temperature
            kw["top_p"] = self.top_p
            kw["top_k"] = self.top_k
        return kw
