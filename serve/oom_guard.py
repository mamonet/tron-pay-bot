# repo path: serve/oom_guard.py
# Reject or clip prompts that would blow past the context window before they reach
# the model and trigger a CUDA OOM. Cheap token-count check up front.
from __future__ import annotations


class PromptTooLarge(Exception):
    def __init__(self, n_tokens: int, limit: int) -> None:
        super().__init__(f"prompt has {n_tokens} tokens, limit is {limit}")
        self.n_tokens = n_tokens
        self.limit = limit


def count_tokens(tokenizer, prompt: str) -> int:
    # add_special_tokens=False keeps the count to the prompt itself.
    return len(tokenizer(prompt, add_special_tokens=False)["input_ids"])


def guard_prompt(
    tokenizer,
    prompt: str,
    max_tokens: int,
    context_window: int,
    clip: bool = False,
) -> str:
    """Ensure prompt + requested generation fits the context window.

    Reserve max_tokens for the completion; the prompt gets the rest. If clip is
    False, raise PromptTooLarge. If clip is True, truncate the prompt to fit
    (drop from the front, keep the most recent tokens).
    """
    budget = context_window - max_tokens
    if budget <= 0:
        raise PromptTooLarge(0, budget)

    ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    if len(ids) <= budget:
        return prompt

    if not clip:
        raise PromptTooLarge(len(ids), budget)

    # Keep the tail: usually the most relevant context for continuation.
    kept = ids[-budget:]
    return tokenizer.decode(kept, skip_special_tokens=True)
