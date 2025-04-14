# local-ai-stack/serve/loader.py
"""Load a HF causal LM + tokenizer with sensible dtype and optional
8-bit / 4-bit quantization.

dtype fix: quantized models keep a compute dtype for the non-quantized ops
(layernorm, attention softmax, the lm_head, dequant matmuls). If that is left
at the default fp32 the model still allocates fp32 activation buffers and the
VRAM win from 4-bit weights is partly lost, and on Ampere+ it also runs
slower. Set bnb_4bit_compute_dtype and torch_dtype to bf16 when the card
supports it, else fp16. Never force fp32 for a quantized load.
"""

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)


def pick_compute_dtype():
    """bf16 on Ampere+ (sm_80) or anything advertising bf16 support, else fp16."""
    if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


def _quant_config(quant, compute_dtype):
    if quant == "8bit":
        return BitsAndBytesConfig(
            load_in_8bit=True,
            bnb_8bit_compute_dtype=compute_dtype,
        )
    if quant == "4bit":
        return BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        )
    return None


def load_model(model_id, quant=None):
    compute_dtype = pick_compute_dtype()
    tok = AutoTokenizer.from_pretrained(model_id)
    kwargs = {"device_map": "auto", "torch_dtype": compute_dtype}
    qc = _quant_config(quant, compute_dtype)
    if qc is not None:
        kwargs["quantization_config"] = qc
        # torch_dtype governs the non-quantized layers; keep it at compute_dtype.
    model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
    return model, tok
