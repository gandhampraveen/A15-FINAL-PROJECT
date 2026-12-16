"""Custom CSS styling, theme management (Light/Dark), and reusable UI cards."""

import html
import streamlit as st

from config import APP_NAME, APP_TAGLINE


def get_theme_palette(theme: str = "light") -> dict:
    if theme == "dark":
        return {
            "bg": "#0B1120",
            "bg_secondary": "#111827",
            "card_bg": "#1E293B",
            "border": "#334155",
            "text": "#F8FAFC",
            "muted": "#94A3B8",
            "accent": "#38BDF8",
            "accent_2": "#818CF8",
            "hero_grad": "linear-gradient(135deg, #0F172A 0%, #1E1B4B 55%, #0C4A6E 100%)",
            "plotly_template": "plotly_dark",
        }
    return {
        "bg": "#F8FAFC",
        "bg_secondary": "#FFFFFF",
        "card_bg": "#FFFFFF",
        "border": "#E2E8F0",
        "text": "#0F172A",
        "muted": "#475569",
        "accent": "#2563EB",
        "accent_2": "#7C3AED",
        "hero_grad": "linear-gradient(135deg, #1E3A8A 0%, #312E81 55%, #0F766E 100%)",
        "plotly_template": "plotly_white",
    }


def apply_theme(theme: str = "light") -> dict:
    p = get_theme_palette(theme)
    st.markdown(
        f"""
        <style>
        .stApp {{
            background-color: {p['bg']};
            color: {p['text']};
        }}
        section[data-testid="stSidebar"] {{
            background-color: {p['bg_secondary']};
            border-right: 1px solid {p['border']};
        }}
        .tracker-hero {{
            background: {p['hero_grad']};
            color: #FFFFFF;
            padding: 1.6rem 2rem;
            border-radius: 16px;
            margin-bottom: 1.25rem;
            box-shadow: 0 10px 25px rgba(15, 23, 42, 0.16);
        }}
        .tracker-hero h1 {{
            margin: 0;
            font-size: 1.85rem;
            font-weight: 700;
            color: #FFFFFF;
        }}
        .tracker-hero p {{
            margin: 0.45rem 0 0 0;
            opacity: 0.92;
            font-size: 1rem;
            color: #E2E8F0;
        }}
        .kpi-card {{
            background: {p['card_bg']};
            border: 1px solid {p['border']};
            border-radius: 14px;
            padding: 1rem 1.15rem;
            box-shadow: 0 2px 10px rgba(15, 23, 42, 0.05);
            margin-bottom: 0.75rem;
        }}
        .kpi-label {{
            font-size: 0.8rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: {p['muted']};
        }}
        .kpi-value {{
            font-size: 1.6rem;
            font-weight: 700;
            color: {p['accent']};
            margin-top: 0.25rem;
            word-break: break-word;
        }}
        .kpi-sub {{
            font-size: 0.78rem;
            color: {p['muted']};
            margin-top: 0.2rem;
        }}
        .paper-card {{
            background: {p['card_bg']};
            border: 1px solid {p['border']};
            border-radius: 14px;
            padding: 1.1rem 1.25rem;
            margin-bottom: 0.85rem;
        }}
        .badge {{
            display: inline-block;
            padding: 0.18rem 0.6rem;
            border-radius: 999px;
            font-size: 0.75rem;
            font-weight: 600;
            background: rgba(37, 99, 235, 0.12);
            color: {p['accent']};
            margin-right: 0.35rem;
            margin-bottom: 0.25rem;
        }}
        .auth-banner {{
            background: radial-gradient(circle at top right, rgba(56, 189, 248, 0.25), transparent 55%),
                        {p['hero_grad']};
            color: #FFFFFF;
            padding: 2rem;
            border-radius: 18px;
            margin-bottom: 1.5rem;
        }}
        @media (max-width: 768px) {{
            .tracker-hero {{ padding: 1.1rem 1.2rem; }}
            .tracker-hero h1 {{ font-size: 1.35rem; }}
            .kpi-value {{ font-size: 1.25rem; }}
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )
    return p


def render_hero(title: str = APP_NAME, subtitle: str = APP_TAGLINE) -> None:
    st.markdown(
        f"""
        <div class="tracker-hero">
            <h1>{html.escape(title)}</h1>
            <p>{html.escape(subtitle)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str, subtext: str = "") -> None:
    sub_html = f'<div class="kpi-sub">{html.escape(subtext)}</div>' if subtext else ""
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{html.escape(label)}</div>
            <div class="kpi-value">{html.escape(str(value))}</div>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )
