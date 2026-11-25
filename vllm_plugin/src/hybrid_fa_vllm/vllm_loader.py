"""Weight loader for `--load-format hybrid_fa`: vLLM builds the model class and loads nothing itself.  The model
class brings its own weights (flashnext.loader keeps the experts NVFP4-packed and reads the n-gram table from disk;
the stock loaders would read ~120 GB of safetensors that the class then ignores)."""
from __future__ import annotations

from vllm.model_executor.model_loader.base_loader import BaseModelLoader


class HybridLoader(BaseModelLoader):
    def download_model(self, model_config) -> None:
        return None

    def load_weights(self, model, model_config) -> None:
        return None
