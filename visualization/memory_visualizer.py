"""Render the physical block pool as a grid of soft rounded pages."""
import html


def block_grid_html(grid: list, colors: dict, block_size: int) -> str:
    parts = ['<div class="block-grid">']
    for cell in grid:
        owner = cell["owner"]
        slots = []
        for s in range(block_size):
            if owner and s < cell["filled"]:
                c = colors[owner]
                slots.append(f'<span class="slot" style="background:{c};border-color:{c}"></span>')
            else:
                slots.append('<span class="slot"></span>')
        label = html.escape(str(owner)) if owner else "free"
        cls = "block" if owner else "block block-free"
        parts.append(
            f'<div class="{cls}"><div class="block-id">Page {cell["id"]}</div>'
            f'<div class="slots">{"".join(slots)}</div><div class="block-owner">{label}</div></div>'
        )
    parts.append("</div>")
    return "".join(parts)


def request_legend_html(colors: dict) -> str:
    return "".join(
        f'<span class="legend-dot" style="background:{c}"></span>Request {html.escape(r)}'
        for r, c in colors.items()
    )
