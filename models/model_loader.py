"""Load a small Hugging Face causal language model."""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def load_model(name: str = "distilgpt2"):
    """Return (model, tokenizer, device). Uses the GPU when one is available."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name)
    model.eval()
    model.to(device)
    return model, tokenizer, device
