# repo path: tests/test_loader.py
# Loader tests. transformers/torch are stubbed so we assert on the config the loader
# builds (4bit vs 8bit, dtype) without loading real weights.
import sys
import types
from unittest.mock import MagicMock

import pytest


# --- fake torch: real dtype sentinels + toggleable bf16 support ---------------
def _make_torch(bf16_supported=True):
    t = types.ModuleType("torch")
    t.bfloat16 = "bfloat16"
    t.float16 = "float16"
    cuda = types.SimpleNamespace(
        is_available=lambda: True,
        is_bf16_supported=lambda: bf16_supported,
    )
    t.cuda = cuda
    return t


# --- fake transformers: BitsAndBytesConfig records kwargs ---------------------
class _BnbConfig:
    def __init__(self, **kw):
        self.kw = kw


def _make_transformers():
    m = types.ModuleType("transformers")
    m.BitsAndBytesConfig = _BnbConfig
    m.AutoModelForCausalLM = MagicMock(name="AutoModelForCausalLM")
    m.AutoModelForCausalLM.from_pretrained.return_value = MagicMock(name="model")
    m.AutoTokenizer = MagicMock(name="AutoTokenizer")
    m.AutoTokenizer.from_pretrained.return_value = MagicMock(name="tokenizer")
    return m


@pytest.fixture
def loader(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", _make_torch(bf16_supported=True))
    monkeypatch.setitem(sys.modules, "transformers", _make_transformers())
    monkeypatch.setitem(sys.modules, "bitsandbytes", MagicMock())
    monkeypatch.setitem(sys.modules, "accelerate", MagicMock())
    # Import fresh under the stubs.
    sys.modules.pop("serve.loader", None)
    import serve.loader as loader
    return loader


def test_4bit_config(loader):
    cfg = loader.build_quant_config("4bit")
    assert cfg.kw.get("load_in_4bit") is True
    assert cfg.kw.get("load_in_8bit") in (None, False)


def test_8bit_config(loader):
    cfg = loader.build_quant_config("8bit")
    assert cfg.kw.get("load_in_8bit") is True
    assert cfg.kw.get("load_in_4bit") in (None, False)


def test_no_quant_config(loader):
    assert loader.build_quant_config(None) is None


def test_dtype_prefers_bf16_when_supported(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", _make_torch(bf16_supported=True))
    monkeypatch.setitem(sys.modules, "transformers", _make_transformers())
    monkeypatch.setitem(sys.modules, "bitsandbytes", MagicMock())
    monkeypatch.setitem(sys.modules, "accelerate", MagicMock())
    sys.modules.pop("serve.loader", None)
    import serve.loader as loader
    assert loader.select_dtype() == "bfloat16"


def test_dtype_falls_back_to_fp16(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", _make_torch(bf16_supported=False))
    monkeypatch.setitem(sys.modules, "transformers", _make_transformers())
    monkeypatch.setitem(sys.modules, "bitsandbytes", MagicMock())
    monkeypatch.setitem(sys.modules, "accelerate", MagicMock())
    sys.modules.pop("serve.loader", None)
    import serve.loader as loader
    assert loader.select_dtype() == "float16"


def test_load_model_returns_pair_and_uses_quant(loader):
    model, tokenizer = loader.load_model("some/model", quant="4bit")
    assert model is not None and tokenizer is not None
    # from_pretrained was called with a quantization_config for the 4bit path.
    import transformers
    _, kwargs = transformers.AutoModelForCausalLM.from_pretrained.call_args
    assert "quantization_config" in kwargs
    assert kwargs["quantization_config"].kw.get("load_in_4bit") is True
