"""Token chips and Key/Value shape tables."""
import html

import pandas as pd


def token_chips_html(tokens: list, statuses: list) -> str:
    """statuses: 'reused' or 'new', one per token."""
    parts = []
    for tok, status in zip(tokens, statuses):
        label = html.escape(tok.replace("\n", "\\n")) or "(empty)"
        parts.append(f'<span class="chip chip-{status}">{label}</span>')
    return "<div>" + "".join(parts) + "</div>"


def legend_html() -> str:
    return (
        '<span class="legend-dot" style="background:#FFFFFF;border:2px solid #F6B8CC"></span>'
        "reused from cache"
        '<span class="legend-dot" style="background:#F08CAE"></span>computed now'
    )


def cache_shapes_df(shapes: list) -> pd.DataFrame:
    return pd.DataFrame(
        [{"Layer": i, "Key shape (batch, heads, tokens, head_dim)": str(k),
          "Value shape": str(v)} for i, (k, v) in enumerate(shapes)]
    )
