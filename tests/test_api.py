# repo path: tests/test_api.py
# API tests with the model layer mocked. No torch/GPU: heavy deps are replaced with
# stub modules before serve.* is imported, and the backend is a fake.
import sys
import types
from unittest.mock import MagicMock

import pytest

# Stub the GPU/model deps so importing serve.* never pulls in torch.
for _name in ("torch", "transformers", "bitsandbytes", "accelerate", "pynvml"):
    sys.modules.setdefault(_name, MagicMock(name=_name))

from fastapi.testclient import TestClient  # noqa: E402

from serve import api, registry  # noqa: E402


class FakeBackend:
    name = "fake-model"

    def generate(self, prompt, params):
        return f"echo: {prompt}"

    def generate_stream(self, prompt, params):
        for tok in ("echo", ":", prompt):
            yield tok

    def embed(self, texts):
        return [[0.1, 0.2, 0.3] for _ in texts]


@pytest.fixture
def client():
    return TestClient(api.app)


@pytest.fixture
def loaded(monkeypatch):
    backend = FakeBackend()
    monkeypatch.setattr(registry, "active_backend", lambda: backend)
    return backend


@pytest.fixture
def empty(monkeypatch):
    monkeypatch.setattr(registry, "active_backend", lambda: None)


def test_health_ok(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_generate_returns_text(client, loaded):
    r = client.post("/generate", json={"prompt": "hi", "max_tokens": 8})
    assert r.status_code == 200
    body = r.json()
    assert body["text"] == "echo: hi"
    assert body["model"] == "fake-model"


def test_generate_streaming(client, loaded):
    r = client.post("/generate", json={"prompt": "hi", "stream": True})
    assert r.status_code == 200
    assert r.text == "echo:hi"


def test_embeddings(client, loaded):
    r = client.post("/embeddings", json={"input": ["a", "b"]})
    assert r.status_code == 200
    assert len(r.json()["embeddings"]) == 2


def test_no_model_loaded_returns_503(client, empty):
    r = client.post("/generate", json={"prompt": "hi"})
    assert r.status_code == 503
    assert "no model loaded" in r.json()["detail"]


def test_embeddings_no_model_503(client, empty):
    r = client.post("/embeddings", json={"input": "hi"})
    assert r.status_code == 503
