# repo path: tests/test_memory.py
# Memory-manager + oom_guard tests. torch and the loader are stubbed, so we verify
# behavior (unload frees the cache, oom_guard rejects big prompts) without a GPU.
import sys
import types
from unittest.mock import MagicMock

import pytest


def _make_torch():
    t = types.ModuleType("torch")
    empty_cache = MagicMock(name="empty_cache")
    t.cuda = types.SimpleNamespace(
        is_available=lambda: True,
        empty_cache=empty_cache,
        # (free, total) bytes; enough headroom to "fit".
        mem_get_info=lambda *a, **k: (8 * 1024**3, 16 * 1024**3),
    )
    t.bfloat16 = "bfloat16"
    t.float16 = "float16"
    return t, empty_cache


class FakeTokenizer:
    # Whitespace tokenizer; ids are the words themselves.
    def __call__(self, text, add_special_tokens=True):
        return {"input_ids": text.split()}

    def decode(self, ids, skip_special_tokens=True):
        return " ".join(ids)


# --- oom_guard (module under my control, no stubs needed) ---------------------
def test_oom_guard_allows_small_prompt():
    from serve.oom_guard import guard_prompt
    out = guard_prompt(FakeTokenizer(), "a b c", max_tokens=4, context_window=32)
    assert out == "a b c"


def test_oom_guard_rejects_oversized_prompt():
    from serve.oom_guard import guard_prompt, PromptTooLarge
    prompt = " ".join(str(i) for i in range(100))
    with pytest.raises(PromptTooLarge):
        guard_prompt(FakeTokenizer(), prompt, max_tokens=8, context_window=32)


def test_oom_guard_clips_when_asked():
    from serve.oom_guard import guard_prompt
    prompt = " ".join(str(i) for i in range(100))
    out = guard_prompt(
        FakeTokenizer(), prompt, max_tokens=8, context_window=32, clip=True
    )
    # budget = 32 - 8 = 24 tokens, kept from the tail.
    assert len(out.split()) == 24
    assert out.split()[-1] == "99"


# --- memory manager (loader + torch stubbed) ---------------------------------
@pytest.fixture
def memory(monkeypatch):
    torch_stub, empty_cache = _make_torch()
    monkeypatch.setitem(sys.modules, "torch", torch_stub)
    monkeypatch.setitem(sys.modules, "transformers", MagicMock())
    monkeypatch.setitem(sys.modules, "bitsandbytes", MagicMock())
    monkeypatch.setitem(sys.modules, "accelerate", MagicMock())

    import serve.loader as loader
    monkeypatch.setattr(
        loader,
        "load_model",
        lambda model_id, quant=None: (MagicMock(name="model"), MagicMock(name="tok")),
    )

    sys.modules.pop("serve.memory", None)
    import serve.memory as memory
    return memory, empty_cache


def test_load_then_unload_frees_cache(memory):
    mem, empty_cache = memory
    mgr = mem.MemoryManager()
    mgr.load("some/model", quant="4bit")
    assert mgr.active is not None

    mgr.unload()
    assert mgr.active is None
    empty_cache.assert_called()
