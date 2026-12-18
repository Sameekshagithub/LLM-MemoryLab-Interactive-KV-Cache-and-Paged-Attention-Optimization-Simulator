"""Plotly charts in the pink palette."""
import plotly.express as px
import plotly.graph_objects as go

ROSE, DEEP, LILAC, MINT = "#F08CAE", "#C2517B", "#B9A5E6", "#8FD3C1"
MODE_COLORS = {"KV Cache ON": ROSE, "KV Cache OFF": LILAC}


def _style(fig, title: str, x: str = "", y: str = ""):
    fig.update_layout(
        title=dict(text=title, font=dict(size=16, color=DEEP)),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#FFFFFF",
        font=dict(family="Quicksand, sans-serif", color="#5B3A47"),
        margin=dict(l=10, r=10, t=50, b=10), height=330,
        legend=dict(orientation="h", y=-0.25, title_text=""),
        xaxis_title=x, yaxis_title=y,
    )
    fig.update_xaxes(gridcolor="#FCE4EC", zerolinecolor="#FCE4EC")
    fig.update_yaxes(gridcolor="#FCE4EC", zerolinecolor="#FCE4EC")
    return fig


def step_latency_fig(on, off):
    fig = go.Figure()
    fig.add_scatter(y=on.step_ms, mode="lines+markers", name="KV Cache ON", line=dict(color=ROSE, width=3))
    fig.add_scatter(y=off.step_ms, mode="lines+markers", name="KV Cache OFF", line=dict(color=LILAC, width=3))
    return _style(fig, "Time to produce each token", "Generated token number", "Milliseconds")


def tokens_processed_fig(on, off):
    fig = go.Figure()
    fig.add_scatter(y=[s.computed for s in on.steps], mode="lines+markers", name="KV Cache ON",
                    line=dict(color=ROSE, width=3))
    fig.add_scatter(y=[s.computed for s in off.steps], mode="lines+markers", name="KV Cache OFF",
                    line=dict(color=LILAC, width=3))
    return _style(fig, "Tokens whose Key and Value were computed", "Generated token number", "Tokens computed")


def benchmark_latency_fig(df):
    fig = px.line(df, x="new_tokens", y="seconds", color="mode", markers=True, color_discrete_map=MODE_COLORS)
    fig.update_traces(line=dict(width=3))
    return _style(fig, "Total generation time", "New tokens generated", "Seconds")


def throughput_fig(df):
    fig = px.bar(df, x="new_tokens", y="tokens_per_second", color="mode", barmode="group",
                 color_discrete_map=MODE_COLORS)
    return _style(fig, "Throughput", "New tokens generated", "Tokens per second")


def work_fig(df):
    fig = px.bar(df, x="new_tokens", y="tokens_processed", color="mode", barmode="group",
                 color_discrete_map=MODE_COLORS)
    return _style(fig, "Total tokens pushed through the model", "New tokens generated", "Tokens processed")


def memory_timeline_fig(snaps, block_size: int):
    steps = [s.step for s in snaps]
    fig = go.Figure()
    fig.add_scatter(x=steps, y=[s.stats["tokens"] for s in snaps], name="Tokens stored",
                    line=dict(color=DEEP, width=3))
    fig.add_scatter(x=steps, y=[s.stats["allocated_slots"] for s in snaps], name="Paged: slots allocated",
                    line=dict(color=ROSE, width=3))
    fig.add_scatter(x=steps, y=[s.contiguous_reserved for s in snaps], name="Contiguous: slots reserved",
                    line=dict(color=LILAC, width=3, dash="dot"))
    return _style(fig, "Memory reserved over time (in token slots)", "Simulation step", "Token slots")


def utilization_fig(snaps):
    steps = [s.step for s in snaps]
    fig = go.Figure()
    fig.add_scatter(x=steps, y=[s.stats["pool_usage"] * 100 for s in snaps], name="Pool in use",
                    line=dict(color=ROSE, width=3), fill="tozeroy", fillcolor="rgba(240,140,174,0.18)")
    fig.add_scatter(x=steps, y=[s.stats["slot_efficiency"] * 100 for s in snaps], name="Slots actually filled",
                    line=dict(color=MINT, width=3))
    fig = _style(fig, "Utilization", "Simulation step", "Percent")
    fig.update_yaxes(range=[0, 105])
    return fig
