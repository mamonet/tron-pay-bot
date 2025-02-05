# local-ai-stack/serve/loader.py
"""Load a Hugging Face causal LM + tokenizer."""

from transformers import AutoModelForCausalLM, AutoTokenizer


def load_model(model_id):
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, device_map="auto")
    return model, tok
