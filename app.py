"""LLM MemoryLab: interactive KV Cache and Paged Attention simulator."""
import html

import pandas as pd
import streamlit as st
from transformers import AutoConfig

from benchmarking.comparison import run_benchmark
from benchmarking.latency import summarize_latency
from benchmarking.memory_usage import format_bytes, kv_bytes_per_token, kv_cache_bytes
from kv_cache.cache import cache_info_from_config
from kv_cache.generation import generate
from models.model_loader import load_model
from paged_attention.attention_simulator import SimRequest, simulate, verify_paged_attention
from utils.config import AVAILABLE_MODELS, DEFAULT_MODEL, DEFAULT_PROMPT, DEFAULT_REQUESTS, REQUEST_COLORS
from utils.theme import apply_theme, card, hero, section_title
from visualization import charts
from visualization.cache_visualizer import cache_shapes_df, legend_html, token_chips_html
from visualization.memory_visualizer import block_grid_html, request_legend_html

st.set_page_config(page_title="LLM MemoryLab", layout="wide")
apply_theme()


@st.cache_resource(show_spinner="Loading the language model (first run downloads it)...")
def get_model(name):
    return load_model(name)


@st.cache_resource
def get_config(name):
    return AutoConfig.from_pretrained(name)


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.markdown('<div class="sec-title">Settings</div><div class="sec-sub">Tune the experiment</div>',
                unsafe_allow_html=True)
    model_name = st.selectbox("Model", AVAILABLE_MODELS, index=AVAILABLE_MODELS.index(DEFAULT_MODEL))
    max_new = st.slider("New tokens to generate", 4, 128, 40)
    st.markdown("---")
    st.markdown("**Paged memory**")
    block_size = st.select_slider("Tokens per block", options=[2, 4, 8, 16], value=4)
    num_blocks = st.slider("Blocks in memory pool", 8, 128, 32)
    max_seq_len = st.slider("Max sequence length (contiguous baseline)", 32, 256, 64, step=8)

info = cache_info_from_config(get_config(model_name))
bytes_per_token = kv_bytes_per_token(info)
bytes_per_block = bytes_per_token * block_size

hero(
    "LLM MemoryLab",
    "See how a language model remembers what it has already read, and how that memory is split into small pages.",
    ["KV Cache", "Paged Attention", "Benchmarking"],
)

tab_how, tab_gen, tab_paged, tab_mem, tab_bench = st.tabs(
    ["How it works", "KV Cache", "Paged Attention", "Memory Monitor", "Benchmark"]
)

# ------------------------------------------------------------------ how it works
with tab_how:
    section_title("The idea in four steps")
    c1, c2 = st.columns(2)
    with c1:
        card("1. Generation is one token at a time",
             "The model reads the prompt, picks the next token, adds it to the text, then repeats. "
             "Every new token must look back at all earlier tokens through attention.")
        card("3. Paged Attention splits memory into pages",
             "Instead of reserving one long strip of memory per user, memory is cut into small blocks. "
             "A block table maps each token position to a block, so blocks can sit anywhere and are "
             "handed back the moment a request finishes.")
    with c2:
        card("2. The KV cache stops repeated work",
             "Attention needs a Key and a Value vector for every earlier token. Without a cache they are "
             "recomputed at each step. With a cache they are stored once and reused, so only the newest "
             "token is processed.")
        card("4. This app lets you measure both",
             "The KV Cache tab runs real model generation with the cache on and off. The Paged Attention tab "
             "is a simplified educational simulator of block allocation, not the GPU kernel used by vLLM.",
             alt=True)

# ------------------------------------------------------------------ KV cache
with tab_gen:
    section_title("KV Cache simulator", "Generate text twice, with and without the cache, and compare.")
    prompt = st.text_area("Prompt", DEFAULT_PROMPT, height=80)
    if st.button("Generate", type="primary"):
        if not prompt.strip():
            st.warning("Type a prompt first.")
        else:
            model, tok, _ = get_model(model_name)
            with st.spinner("Generating with the cache on and off..."):
                generate(model, tok, prompt, 2, True)  # warm-up
                on = generate(model, tok, prompt, max_new, True)
                off = generate(model, tok, prompt, max_new, False)
            st.session_state["gen"] = {"on": on, "off": off, "prompt": prompt}

    gen = st.session_state.get("gen")
    if not gen:
        st.info("Press Generate to run the model.")
    else:
        on, off = gen["on"], gen["off"]
        st.markdown(
            f'<div class="card"><h4>Generated text</h4><p>{html.escape(gen["prompt"])}'
            f'<b style="color:#C2517B">{html.escape(on.text)}</b></p></div>',
            unsafe_allow_html=True,
        )
        if on.new_tokens == off.new_tokens:
            st.caption("Both runs produced identical tokens, so the cache changes speed and not the answer.")
        else:
            st.caption("The two runs differ slightly. This can happen from tiny floating point differences.")

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Time with cache", f"{on.total_seconds:.2f} s")
        m2.metric("Time without cache", f"{off.total_seconds:.2f} s")
        m3.metric("Tokens per second (cache)", f"{on.tokens_per_second:.1f}")
        m4.metric("Speedup", f"{off.total_seconds / on.total_seconds:.2f}x")

        n = len(on.new_tokens)
        step = st.slider("Generation step", 1, n, min(n, 6), help="Pick which generated token to inspect.") - 1
        rec_on, rec_off = on.steps[step], off.steps[step]
        context = on.prompt_tokens + on.new_tokens[:step]
        st.markdown(legend_html(), unsafe_allow_html=True)
        ca, cb = st.columns(2)
        with ca:
            st.markdown(f"**With cache** &nbsp; reused {rec_on.reused}, computed {rec_on.computed}")
            statuses = ["reused"] * rec_on.reused + ["new"] * rec_on.computed
            st.markdown(f'<div class="card">{token_chips_html(context, statuses)}</div>', unsafe_allow_html=True)
        with cb:
            st.markdown(f"**Without cache** &nbsp; reused {rec_off.reused}, computed {rec_off.computed}")
            st.markdown(f'<div class="card">{token_chips_html(context, ["new"] * len(context))}</div>',
                        unsafe_allow_html=True)

        st.markdown("**Stored Key and Value tensors (real cache after generation)**")
        if on.cache_shapes:
            st.dataframe(cache_shapes_df(on.cache_shapes), use_container_width=True, hide_index=True)
        else:
            st.caption("This transformers version hides the cache layout, so only the size estimate is shown.")
        total_tokens = len(on.prompt_tokens) + n
        st.caption(f"Estimated cache size for {total_tokens} tokens: "
                   f"{format_bytes(kv_cache_bytes(info, total_tokens))} "
                   f"({format_bytes(bytes_per_token)} per token).")

        g1, g2 = st.columns(2)
        g1.plotly_chart(charts.step_latency_fig(on, off), use_container_width=True)
        g2.plotly_chart(charts.tokens_processed_fig(on, off), use_container_width=True)
        lat_on, lat_off = summarize_latency(on.step_ms), summarize_latency(off.step_ms)
        st.dataframe(pd.DataFrame({"With cache (ms)": lat_on, "Without cache (ms)": lat_off}).round(2),
                     use_container_width=True)

# ------------------------------------------------------------------ paged attention
with tab_paged:
    section_title("Paged Attention simulator",
                  "Several requests share one pool of small blocks. Edit the table and run the simulation.")
    edited = st.data_editor(pd.DataFrame(DEFAULT_REQUESTS), num_rows="dynamic", use_container_width=True,
                            key="requests_editor")
    if st.button("Run simulation", type="primary"):
        clean = edited.dropna()
        reqs = [SimRequest(str(r.request), int(r.arrival_step), int(r.prompt_len), int(r.gen_len))
                for r in clean.itertuples()]
        if not reqs:
            st.warning("Add at least one request.")
        elif len({r.rid for r in reqs}) != len(reqs):
            st.warning("Request names must be unique.")
        else:
            st.session_state["sim"] = {
                "snaps": simulate(reqs, num_blocks, block_size, max_seq_len),
                "colors": {r.rid: REQUEST_COLORS[i % len(REQUEST_COLORS)] for i, r in enumerate(sorted(reqs, key=lambda x: x.rid))},
                "block_size": block_size, "num_blocks": num_blocks, "max_seq_len": max_seq_len,
            }

    sim = st.session_state.get("sim")
    if not sim:
        st.info("Press Run simulation to watch blocks being allocated.")
    else:
        snaps, colors = sim["snaps"], sim["colors"]
        last = len(snaps) - 1
        idx = st.slider("Simulation step", 0, last, min(8, last), key="paged_step") if last > 0 else 0
        snap = snaps[idx]
        st.markdown(request_legend_html(colors), unsafe_allow_html=True)
        st.markdown(f'<div class="card">{block_grid_html(snap.grid, colors, sim["block_size"])}</div>',
                    unsafe_allow_html=True)
        left, right = st.columns([3, 2])
        with left:
            st.markdown("**Block tables** (logical order to physical page)")
            if snap.tables:
                st.dataframe(pd.DataFrame([
                    {"Request": rid, "Tokens": snap.tokens[rid], "Blocks": len(ids),
                     "Physical pages": ", ".join(map(str, ids))} for rid, ids in snap.tables.items()
                ]), use_container_width=True, hide_index=True)
            else:
                st.caption("No active requests at this step.")
            if snap.waiting:
                st.caption("Waiting for memory: " + ", ".join(snap.waiting))
        with right:
            st.markdown("**What happened this step**")
            for e in snap.events or ["Nothing changed."]:
                st.markdown(f"- {e}")

        with st.expander("Check that paged attention gives the same answer"):
            if st.button("Run numerical check"):
                res = verify_paged_attention(block_size=sim["block_size"])
                st.write(f"Attention over {res['seq_len']} tokens stored in scattered blocks "
                         f"{res['block_table']} differs from contiguous attention by "
                         f"{res['max_abs_diff']:.2e}, which is floating point noise.")

# ------------------------------------------------------------------ memory monitor
with tab_mem:
    section_title("Memory monitor", "Total, used and free memory for the simulated pool.")
    if not sim:
        st.info("Run the Paged Attention simulation first.")
    else:
        snaps = sim["snaps"]
        bpb = bytes_per_token * sim["block_size"]
        last = len(snaps) - 1
        idx = st.slider("Simulation step", 0, last, min(8, last), key="mem_step") if last > 0 else 0
        s = snaps[idx].stats
        total_b = s["total_blocks"] * bpb
        used_b = s["used_blocks"] * bpb
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Total memory", format_bytes(total_b))
        m2.metric("Used memory", format_bytes(used_b))
        m3.metric("Free memory", format_bytes(total_b - used_b))
        m4.metric("Cache utilization", f"{s['pool_usage'] * 100:.0f}%")

        m5, m6, m7 = st.columns(3)
        m5.metric("Tokens stored", s["tokens"])
        m6.metric("Wasted slots in last blocks", s["wasted_slots"])
        contiguous_b = snaps[idx].contiguous_reserved * bytes_per_token
        m7.metric("Contiguous would reserve", format_bytes(contiguous_b),
                  delta=f"{format_bytes(contiguous_b - used_b)} more than paged", delta_color="inverse")

        c1, c2 = st.columns(2)
        c1.plotly_chart(charts.memory_timeline_fig(snaps, sim["block_size"]), use_container_width=True)
        c2.plotly_chart(charts.utilization_fig(snaps), use_container_width=True)
        st.caption(f"Sizes use {model_name}: {format_bytes(bytes_per_token)} of Key and Value data per token, "
                   f"{format_bytes(bpb)} per block.")

# ------------------------------------------------------------------ benchmark
with tab_bench:
    section_title("Performance benchmark", "Cache on versus off at several output lengths.")
    lengths = st.multiselect("Output lengths to test", [16, 32, 48, 64, 96, 128], default=[16, 32, 64])
    bench_prompt = st.text_input("Prompt", st.session_state.get("gen", {}).get("prompt", DEFAULT_PROMPT))
    if st.button("Run benchmark", type="primary"):
        if not lengths:
            st.warning("Choose at least one length.")
        else:
            model, tok, _ = get_model(model_name)
            with st.spinner("Benchmarking. Longer lengths without the cache take a while..."):
                st.session_state["bench"] = run_benchmark(model, tok, bench_prompt, sorted(lengths))

    bench = st.session_state.get("bench")
    if bench is None:
        st.info("Press Run benchmark to compare both modes.")
    else:
        longest = bench["new_tokens"].max()
        row = bench[bench["new_tokens"] == longest].set_index("mode")
        speed = row.loc["KV Cache OFF", "seconds"] / row.loc["KV Cache ON", "seconds"]
        work = row.loc["KV Cache OFF", "tokens_processed"] / row.loc["KV Cache ON", "tokens_processed"]
        b1, b2, b3 = st.columns(3)
        b1.metric(f"Speedup at {longest} tokens", f"{speed:.2f}x")
        b2.metric("Cache throughput", f"{row.loc['KV Cache ON', 'tokens_per_second']:.1f} tok/s")
        b3.metric("Less work done", f"{work:.1f}x fewer tokens processed")
        g1, g2 = st.columns(2)
        g1.plotly_chart(charts.benchmark_latency_fig(bench), use_container_width=True)
        g2.plotly_chart(charts.throughput_fig(bench), use_container_width=True)
        st.plotly_chart(charts.work_fig(bench), use_container_width=True)
        st.dataframe(bench.round(3), use_container_width=True, hide_index=True)
