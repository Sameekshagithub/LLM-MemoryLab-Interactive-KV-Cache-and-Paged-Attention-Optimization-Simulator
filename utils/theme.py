"""Light pink theme for the Streamlit dashboard. No emojis, just soft shapes."""
import streamlit as st

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Quicksand:wght@400;500;600;700&display=swap');

.stApp { background: linear-gradient(180deg, #FFF5F8 0%, #FFEAF1 100%); }
.stApp, .stMarkdown, .stMarkdown p, label, .stTabs button, .stButton button,
input, textarea, h1, h2, h3, h4, [data-testid="stMetric"] {
    font-family: 'Quicksand', 'Trebuchet MS', sans-serif;
}
.block-container { padding-top: 2rem; max-width: 1200px; }

/* sidebar */
section[data-testid="stSidebar"] { background: #FFE3EC; border-right: 3px dotted #F6B8CC; }

/* hero */
.hero {
    position: relative; overflow: hidden; padding: 34px 38px; margin-bottom: 22px;
    border-radius: 36px 36px 36px 8px;
    background: linear-gradient(120deg, #FFD3E2 0%, #FFE8F0 60%, #FFF5F8 100%);
    border: 3px solid #FFFFFF; box-shadow: 0 10px 28px rgba(240, 140, 174, 0.28);
}
.hero::before, .hero::after { content: ""; position: absolute; border-radius: 50%; }
.hero::before { width: 190px; height: 190px; right: -50px; top: -60px; background: rgba(255,255,255,0.55); }
.hero::after  { width: 90px; height: 90px; right: 150px; bottom: -35px; background: rgba(240,140,174,0.30); }
.hero-title { font-size: 2.5rem; font-weight: 700; color: #B33F69; letter-spacing: 0.5px; }
.hero-sub { font-size: 1.05rem; color: #7A5566; margin-top: 4px; max-width: 640px; }
.tag {
    display: inline-block; margin: 14px 8px 0 0; padding: 5px 16px; border-radius: 999px;
    background: #FFFFFF; color: #C2517B; font-weight: 600; font-size: 0.85rem; border: 2px solid #F8C3D4;
}

/* section headers */
.sec-title { font-size: 1.5rem; font-weight: 700; color: #B33F69; margin: 6px 0 0 0; }
.sec-sub { color: #8A6676; margin-bottom: 14px; }

/* cards */
.card {
    background: #FFFFFF; border: 2px solid #FAD1DF; border-radius: 26px;
    padding: 18px 22px; margin-bottom: 14px; box-shadow: 0 6px 16px rgba(240,140,174,0.15);
}
.card h4 { margin: 0 0 6px 0; color: #C2517B; }
.card p { margin: 0; color: #6B4857; line-height: 1.55; }
.card-alt { background: #FFF0F6; border-style: dashed; }

/* metrics */
[data-testid="stMetric"] {
    background: #FFFFFF; border: 2px solid #FAD1DF; border-radius: 22px; padding: 12px 16px;
    box-shadow: 0 4px 12px rgba(240,140,174,0.12);
}
[data-testid="stMetricLabel"] { color: #8A6676; }
[data-testid="stMetricValue"] { color: #B33F69; }

/* tabs */
.stTabs [data-baseweb="tab-list"] { gap: 8px; border-bottom: none; }
.stTabs [data-baseweb="tab"] {
    background: #FFE3EC; border-radius: 999px; padding: 8px 20px; color: #A04768; font-weight: 600;
}
.stTabs [aria-selected="true"] { background: #F08CAE; color: #FFFFFF; }
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] { display: none; }

/* buttons */
.stButton button[kind="primary"], .stButton button {
    border-radius: 999px; padding: 8px 28px; font-weight: 700; border: 2px solid #E8749A;
}
.stButton button[kind="primary"] { background: #F08CAE; color: #FFFFFF; }
.stButton button[kind="primary"]:hover { background: #E8749A; border-color: #D6537F; }

/* token chips */
.chip {
    display: inline-block; padding: 4px 12px; margin: 3px; border-radius: 999px;
    font-size: 0.88rem; border: 2px solid; white-space: pre;
}
.chip-reused { background: #FFFFFF; border-color: #F6B8CC; color: #A57A8B; }
.chip-new { background: #F08CAE; border-color: #E8749A; color: #FFFFFF; font-weight: 600; }
.legend-dot { display: inline-block; width: 13px; height: 13px; border-radius: 50%; margin: 0 6px 0 14px; vertical-align: middle; }

/* paged memory grid */
.block-grid { display: flex; flex-wrap: wrap; gap: 10px; }
.block {
    width: 98px; padding: 8px 6px; text-align: center; background: #FFFFFF;
    border: 2px solid #F8C3D4; border-radius: 18px;
}
.block-free { background: #FFF8FA; border: 2px dashed #F3D5DF; opacity: 0.85; }
.block-id { font-size: 0.72rem; color: #A57A8B; font-weight: 600; }
.slots { display: flex; flex-wrap: wrap; gap: 3px; justify-content: center; margin: 6px auto; max-width: 76px; }
.slot { width: 14px; height: 14px; border-radius: 5px; background: #FFF0F5; border: 1.5px solid #F3D5DF; }
.block-owner { font-size: 0.78rem; color: #7A5566; font-weight: 700; }
</style>
"""


def apply_theme() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def hero(title: str, subtitle: str, tags: list[str]) -> None:
    chips = "".join(f'<span class="tag">{t}</span>' for t in tags)
    st.markdown(
        f'<div class="hero"><div class="hero-title">{title}</div>'
        f'<div class="hero-sub">{subtitle}</div>{chips}</div>',
        unsafe_allow_html=True,
    )


def section_title(title: str, subtitle: str = "") -> None:
    st.markdown(
        f'<div class="sec-title">{title}</div><div class="sec-sub">{subtitle}</div>',
        unsafe_allow_html=True,
    )


def card(title: str, body: str, alt: bool = False) -> None:
    cls = "card card-alt" if alt else "card"
    st.markdown(f'<div class="{cls}"><h4>{title}</h4><p>{body}</p></div>', unsafe_allow_html=True)
