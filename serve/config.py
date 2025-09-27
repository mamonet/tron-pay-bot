# repo path: serve/config.py
# Load serving config from a YAML file, with env-var overrides. Env wins so you can
# tweak a deployment without editing the file. No secrets live here; model ids and
# paths only.
from __future__ import annotations

import os
from dataclasses import dataclass, field, asdict

import yaml

# env override -> (config attr, cast)
_ENV_MAP = {
    "LAS_MODEL_ID": ("model_id", str),
    "LAS_QUANT": ("quant", str),
    "LAS_BATCH_SIZE": ("batch_size", int),
    "LAS_CONTEXT_WINDOW": ("context_window", int),
    "LAS_HOST": ("host", str),
    "LAS_PORT": ("port", int),
}


@dataclass
class GenDefaults:
    max_tokens: int = 256
    temperature: float = 0.7
    top_p: float = 0.95
    top_k: int = 50
    repetition_penalty: float = 1.0


@dataclass
class Config:
    model_id: str = "meta-llama/Llama-3.1-8B-Instruct"
    quant: str | None = "4bit"        # "4bit" | "8bit" | None
    batch_size: int = 1
    context_window: int = 8192
    host: str = "127.0.0.1"
    port: int = 8000
    gen: GenDefaults = field(default_factory=GenDefaults)

    def __post_init__(self) -> None:
        if self.quant not in ("4bit", "8bit", None):
            raise ValueError(f"unknown quant: {self.quant!r}")

    def as_dict(self) -> dict:
        return asdict(self)


def _apply_env(cfg: Config) -> None:
    for env, (attr, cast) in _ENV_MAP.items():
        raw = os.environ.get(env)
        if raw is None:
            continue
        if attr == "quant" and raw.lower() in ("none", "null", ""):
            setattr(cfg, attr, None)
        else:
            setattr(cfg, attr, cast(raw))


def load_config(path: str | None = None) -> Config:
    data: dict = {}
    if path:
        with open(path, "r", encoding="utf-8") as fh:
            data = yaml.safe_load(fh) or {}

    gen_data = data.pop("gen", None) or {}
    cfg = Config(**data)
    if gen_data:
        cfg.gen = GenDefaults(**gen_data)

    _apply_env(cfg)
    # Re-validate after env overrides.
    cfg.__post_init__()
    return cfg
