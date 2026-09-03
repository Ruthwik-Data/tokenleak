"""Optional: merge a trained LoRA adapter into its base model.

Never called automatically by `tokenleak train run` — the adapter alone
(much smaller on disk, and everything `tokenleak.models.local_transformers.
TransformersRunner` needs) is the default, complete artifact. Merging is
useful only if you want a single standalone checkpoint for a tool that
can't load a base model + adapter separately.
"""

from __future__ import annotations

import json
import os


def merge_adapter(model_dir: str, output_dir: str) -> str:
    """Load ``model_dir``'s base model + adapter (per its ``metadata.json``),
    merge the LoRA weights in, and save a standalone checkpoint to
    ``output_dir``. Requires the ``[train]`` extras."""
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    metadata_path = os.path.join(model_dir, "metadata.json")
    if not os.path.exists(metadata_path):
        raise ValueError(f"{metadata_path} not found — {model_dir!r} doesn't look like a TokenLeak checkpoint.")
    with open(metadata_path) as f:
        metadata = json.load(f)

    base_model_id = metadata["base_model"]
    adapter_dir = os.path.join(model_dir, "adapter")
    if not os.path.isdir(adapter_dir):
        raise ValueError(f"{adapter_dir} not found.")

    base_model = AutoModelForCausalLM.from_pretrained(base_model_id)
    model = PeftModel.from_pretrained(base_model, adapter_dir)
    merged = model.merge_and_unload()

    os.makedirs(output_dir, exist_ok=True)
    merged.save_pretrained(output_dir)
    AutoTokenizer.from_pretrained(adapter_dir).save_pretrained(output_dir)
    return output_dir
