"""Qwen3 support (requires transformers 4.51.x, see requirements-qwen3.txt).

Since transformers 4.48, rotary position embeddings (cos, sin) are computed once per model and passed to every decoder
layer as `position_embeddings`. Quantization and evaluation here call the decoder layers one at a time with only
attention_mask / position_ids, so Qwen3 layers would receive no rotary embeddings. `patch_qwen3_layers` wraps
Qwen3DecoderLayer.forward to build (cos, sin) from position_ids with the model's own Qwen3RotaryEmbedding (one copy per
device, so multi-GPU replicas never share a module) -- exactly what Qwen3Model.forward would pass.

transformers >= 4.54 returns a tensor (not a tuple) from decoder layers; this code indexes layer(...)[0] and would then
silently take the first batch row, hence the version check.
"""
import threading

import torch
import transformers

_ROT = {}
_ROT_LOCK = threading.Lock()
_PATCHED = False


def patch_qwen3_layers():
    global _PATCHED
    if _PATCHED:
        return
    assert transformers.__version__.startswith("4.51"), (
        f"Qwen3 needs transformers 4.51.x (found {transformers.__version__}); see requirements-qwen3.txt"
    )
    from transformers.models.qwen3 import modeling_qwen3 as mq

    orig_forward = mq.Qwen3DecoderLayer.forward

    def rotary_for(config, device):
        with _ROT_LOCK:
            if device not in _ROT:
                _ROT[device] = mq.Qwen3RotaryEmbedding(config=config).to(device)
            return _ROT[device]

    def layer_forward(self, hidden_states, *args, position_embeddings=None, position_ids=None, **kwargs):
        if position_embeddings is None:
            if position_ids is None:
                position_ids = torch.arange(hidden_states.shape[1], device=hidden_states.device).unsqueeze(0)
            rot = rotary_for(self.self_attn.config, hidden_states.device)
            position_embeddings = rot(hidden_states, position_ids.to(hidden_states.device))
        return orig_forward(
            self, hidden_states, *args, position_embeddings=position_embeddings, position_ids=position_ids, **kwargs
        )

    mq.Qwen3DecoderLayer.forward = layer_forward
    _PATCHED = True
