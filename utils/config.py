"""Shared constants for LLM MemoryLab."""

DEFAULT_MODEL = "distilgpt2"
AVAILABLE_MODELS = ["distilgpt2", "gpt2"]
DEFAULT_PROMPT = "The cat is sitting on the"

# Soft pastel colours used to tell requests apart in the memory block grid.
REQUEST_COLORS = [
    "#F08CAE",  # rose
    "#B9A5E6",  # lilac
    "#8FD3C1",  # mint
    "#FFB98F",  # peach
    "#8EC5F0",  # sky
    "#F2D06B",  # butter
    "#D7A3E0",  # orchid
    "#A8D98A",  # sprout
]

DEFAULT_REQUESTS = [
    {"request": "A", "arrival_step": 0, "prompt_len": 6, "gen_len": 20},
    {"request": "B", "arrival_step": 1, "prompt_len": 10, "gen_len": 12},
    {"request": "C", "arrival_step": 2, "prompt_len": 5, "gen_len": 24},
    {"request": "D", "arrival_step": 6, "prompt_len": 14, "gen_len": 10},
    {"request": "E", "arrival_step": 8, "prompt_len": 4, "gen_len": 16},
]
