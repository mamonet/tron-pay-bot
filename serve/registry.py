# local-ai-stack/serve/registry.py
"""Name -> loaded backend registry with hot-swap and unload.

Keeps the API layer independent of load details: routes look up a name, the
registry owns lifecycle and VRAM reclaim.
"""

import threading


class ModelRegistry:
    def __init__(self):
        self._models = {}          # name -> backend
        self._lock = threading.Lock()

    def register(self, name, backend):
        """Add or hot-swap. Swapping frees the old backend first."""
        with self._lock:
            old = self._models.get(name)
            self._models[name] = backend
        if old is not None and old is not backend:
            old.unload()
        return backend

    def get(self, name):
        with self._lock:
            if name not in self._models:
                raise KeyError(f"no model named {name!r} is loaded")
            return self._models[name]

    def names(self):
        with self._lock:
            return list(self._models)

    def unload(self, name):
        with self._lock:
            backend = self._models.pop(name, None)
        if backend is None:
            return False
        backend.unload()
        return True

    def unload_all(self):
        with self._lock:
            items = list(self._models.values())
            self._models.clear()
        for b in items:
            b.unload()  # each backend reclaims its own VRAM


registry = ModelRegistry()
