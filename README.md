# LLM MemoryLab

Interactive KV Cache and Paged Attention optimization simulator, built with Python, PyTorch,
Hugging Face Transformers, Streamlit and Plotly.

## How it works

1. KV Cache tab. Runs real greedy generation with DistilGPT-2 twice. With the cache on, only the
   newest token is fed to the model and earlier Key and Value tensors come from `past_key_values`.
   With it off, the whole sequence is recomputed at every step. The tab shows which tokens were reused
   or computed, the stored tensor shapes, per-step latency and total tokens processed.
2. Paged Attention tab. A separate educational simulator. A pool of fixed-size blocks is shared by many
   requests. Each request owns a block table (logical position to physical page). Blocks are allocated only
   when the last block is full and are released the moment a request finishes. A numerical check proves
   that attention over scattered blocks equals attention over contiguous memory.
3. Memory Monitor tab. Total, used and free memory, utilization, wasted slots, and a comparison with
   a contiguous allocator that reserves the maximum sequence length per request.
4. Benchmark tab. Cache on vs off across several output lengths: latency, tokens per second, tokens processed.

This is a simplified simulator. It is not the GPU Paged Attention kernel used by vLLM.

## Run in VS Code

```bash
python -m venv .venv
# Windows:  .venv\Scripts\activate        macOS/Linux:  source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Open the folder in VS Code, choose the `.venv` interpreter (Ctrl+Shift+P, "Python: Select Interpreter"),
then either use the terminal commands above or press F5 to launch the "Run LLM MemoryLab" debug profile.
Run tests with `pytest`. The first run downloads DistilGPT-2 (about 350 MB).

## Folder structure

```
app.py                     dashboard
models/model_loader.py     load model + tokenizer
kv_cache/                  cache info, tracker, generation with cache on/off
paged_attention/           block pool, block table, block manager, simulator
benchmarking/              latency, memory sizes, cache on/off comparison
visualization/             charts, token chips, block grid
utils/                     config and the pink theme
tests/                     pytest tests for the block manager
.streamlit/config.toml     theme colours
```

## Next steps

Add prefix sharing with reference counts, copy-on-write blocks, and validate the numbers against vLLM.
