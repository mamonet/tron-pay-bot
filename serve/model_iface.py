# local-ai-stack/serve/model_iface.py
"""ModelBackend interface: the stable seam between serving and the rest.

The API, registry, and agent depend only on this. How a model is loaded
(quant, device_map, dtype) stays behind it, so those can change without
touching callers. HFBackend is the transformers implementation.
"""

from abc import ABC, abstractmethod

import torch

from .loader import load_model
from .memory import generate_capped, unload as _unload
from .placement import assert_on_cuda


class ModelBackend(ABC):
    @abstractmethod
    def generate(self, prompt, max_new_tokens=256, **params):
        """str -> str."""

    @abstractmethod
    def embed(self, text):
        """str -> list[float]."""

    @abstractmethod
    def unload(self):
        """Release all VRAM/handles."""


class HFBackend(ModelBackend):
    def __init__(self, model_id, quant="4bit", enforce_cuda=True):
        self.model_id = model_id
        self.model, self.tokenizer = load_model(model_id, quant=quant)
        if enforce_cuda:
            assert_on_cuda(self.model)
        self.model.eval()

    def generate(self, prompt, max_new_tokens=256, **params):
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        out = generate_capped(
            self.model, self.tokenizer, inputs,
            max_new_tokens=max_new_tokens, **params,
        )
        text = self.tokenizer.decode(out[0], skip_special_tokens=True)
        return text[len(prompt):] if text.startswith(prompt) else text

    def embed(self, text):
        inputs = self.tokenizer(text, return_tensors="pt").to(self.model.device)
        with torch.no_grad():
            hs = self.model(**inputs, output_hidden_states=True).hidden_states[-1]
        # mean-pool last layer over tokens
        vec = hs[0].mean(dim=0)
        return vec.float().cpu().tolist()

    def unload(self):
        _unload(self.model)
        self.model = None
        self.tokenizer = None
