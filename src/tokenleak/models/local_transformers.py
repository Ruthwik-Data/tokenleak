"""Local Hugging Face Transformers (+ optional PEFT adapter) runtime.

For running a base model directly, or a `tokenleak train run` checkpoint
(base model + LoRA adapter), without needing Ollama. Heavy imports
(torch/transformers/peft) are lazy — touched only inside `check()` and
`_generate()` — so importing this module never requires the `[train]`
extras until inference actually runs.

Entirely local: `AutoModelForCausalLM.from_pretrained`/`AutoTokenizer.
from_pretrained` load from a local directory here, never push to a hub, and
this runner never calls anything network-related — a Hugging Face repo id
is only accepted as `--model` if it's already cached locally by a prior
manual `huggingface-cli download` (see docs/MODELS.md); TokenLeak does not
trigger a download itself.
"""

from __future__ import annotations

import json
import os

from tokenleak.models.base import BaseModelRunner, RuntimeUnavailableError
from tokenleak.models.schemas import RuntimeStatus

_ENDPOINT_LABEL = "local-process"
DEFAULT_MAX_NEW_TOKENS = 200


class TransformersRunner(BaseModelRunner):
    """Runs inference by loading a model directly into the local process
    via Transformers, optionally with a PEFT LoRA adapter on top (detected
    from ``<model_path>/metadata.json`` + ``<model_path>/adapter/`` — the
    exact layout ``tokenleak train run`` produces)."""

    runtime = "transformers"

    def __init__(self, model_path: str, *, system_name: str = "base_local_model", max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS):
        super().__init__(model_path, system_name=system_name)
        self.model_path = model_path
        self.max_new_tokens = max_new_tokens
        self._loaded = None  # (model, tokenizer), populated lazily on first use

    def _adapter_dir(self) -> str | None:
        metadata_path = os.path.join(self.model_path, "metadata.json")
        if os.path.isdir(self.model_path) and os.path.exists(metadata_path):
            candidate = os.path.join(self.model_path, "adapter")
            if os.path.isdir(candidate):
                return candidate
        return None

    def _base_model_id(self) -> str:
        metadata_path = os.path.join(self.model_path, "metadata.json")
        if os.path.isdir(self.model_path) and os.path.exists(metadata_path):
            with open(metadata_path) as f:
                metadata = json.load(f)
            base_model = metadata.get("base_model")
            if base_model:
                return base_model
        return self.model_path

    def check(self) -> RuntimeStatus:
        from tokenleak.training.environment import check_environment

        env = check_environment()
        if not env.training_extras_available:
            return RuntimeStatus(
                runtime=self.runtime,
                endpoint=_ENDPOINT_LABEL,
                model=self.model,
                available=False,
                model_available=None,
                detail=(
                    "Transformers/torch/peft not installed. "
                    'Install with: pip install -e ".[train]"'
                ),
            )

        model_exists_locally = os.path.isdir(self.model_path) or os.path.isfile(self.model_path)
        detail = "" if model_exists_locally else f"Model path {self.model_path!r} not found locally."
        return RuntimeStatus(
            runtime=self.runtime,
            endpoint=_ENDPOINT_LABEL,
            model=self.model,
            available=True,
            model_available=model_exists_locally,
            detail=detail,
        )

    def _load(self):
        if self._loaded is not None:
            return self._loaded
        from transformers import AutoModelForCausalLM, AutoTokenizer

        adapter_dir = self._adapter_dir()
        base_model_id = self._base_model_id()

        tokenizer = AutoTokenizer.from_pretrained(adapter_dir or base_model_id)
        model = AutoModelForCausalLM.from_pretrained(base_model_id)
        if adapter_dir:
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, adapter_dir)
        model.eval()
        self._loaded = (model, tokenizer)
        return self._loaded

    def _generate(self, system_prompt: str, user_prompt: str) -> str:
        try:
            model, tokenizer = self._load()
        except ImportError as e:
            raise RuntimeUnavailableError(
                f'Transformers/torch/peft not installed. Install with: pip install -e ".[train]" ({e})'
            ) from e
        except OSError as e:
            raise RuntimeUnavailableError(f"Could not load model from {self.model_path!r}: {e}") from e

        import torch

        prompt = f"{system_prompt}\n\n{user_prompt}\n\n"
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=2048)
        with torch.no_grad():
            output_ids = model.generate(**inputs, max_new_tokens=self.max_new_tokens, do_sample=False)
        generated = output_ids[0][inputs["input_ids"].shape[-1] :]
        return tokenizer.decode(generated, skip_special_tokens=True)
