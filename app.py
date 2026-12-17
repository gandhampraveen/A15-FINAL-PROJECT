"""Main Streamlit entrypoint for AI Scientific Literature Evolution Tracker."""

import streamlit as st

from config import APP_NAME, APP_TAGLINE
from database.db import init_db
from modules.admin_ui import render_admin_dashboard
from modules.auth_ui import (
    handle_logout,
    render_login_register_page,
    render_profile_page,
    render_settings_page,
)
from modules.chatbot_ui import render_chatbot_page
from modules.dashboard_ui import (
    render_author_analytics_page,
    render_home_page,
    render_main_dashboard,
    render_research_trends_page,
    render_trending_topics_page,
)
from modules.explorer_ui import render_explorer_page
from modules.gaps_ui import render_gap_analysis_page
from modules.history_ui import render_history_page, render_saved_research_page
from modules.kg_ui import render_knowledge_graph_page
from modules.papers_ui import (
    render_analysis_page,
    render_comparison_page,
    render_library_page,
    render_summary_page,
    render_upload_page,
)
from modules.styles import apply_theme
from services.auth_service import get_user_by_id, verify_remember_token
from services.history_service import get_user_papers

# Re-export preserved core helpers for backward compatibility
from services.pdf_service import (  # noqa: F401
    GAP_CATEGORIES,
    build_comparison_table,
    calculate_trends,
    create_summary,
    detect_research_gaps,
    find_sentences,
    split_sentences,
    suggest_direction,
)

NAV_MODULES = [
    "Home",
    "Login / Registration",
    "Main Dashboard",
    "Research Paper Explorer",
    "Upload Research Papers",
    "My Research Library",
    "Paper Summary",
    "Research Analysis",
    "Research Trends",
    "Trending Topics",
    "Research Gap Analysis",
    "ResearchMate AI Chatbot",
    "Paper Comparison",
    "Author Analytics",
    "Knowledge Graph",
    "Research History",
    "Saved Research",
    "User Profile",
    "Settings",
    "Admin Activity Dashboard",
    "Logout",
]


@st.cache_resource
def _init_database_once():
    init_db()
    return True


def _restore_user():
    uid = st.session_state.get("user_id")
    if uid:
        user = get_user_by_id(uid)
        if user:
            return user

    token = None
    try:
        token = st.query_params.get("session_token")
    except Exception:
        token = None

    if not token:
        token = st.session_state.get("remember_token")

    if token:
        user = verify_remember_token(token)
        if user:
            st.session_state["user_id"] = user.id
            st.session_state["user_name"] = user.full_name
            st.session_state["username"] = user.username
            st.session_state["user_email"] = user.email
            st.session_state["theme"] = user.theme_preference or "light"
            st.session_state["preferred_model"] = user.preferred_model
            return user
    return None


def main():
    st.set_page_config(
        page_title=APP_NAME,
        page_icon="🔬",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    _init_database_once()
    user = _restore_user()

    if "theme" not in st.session_state:
        st.session_state["theme"] = user.theme_preference if user else "light"

    apply_theme(st.session_state["theme"])

    if user and "papers" not in st.session_state:
        st.session_state["papers"] = get_user_papers(user.id)
    elif not user and "papers" not in st.session_state:
        st.session_state["papers"] = {}

    if "nav_page" not in st.session_state:
        st.session_state["nav_page"] = "Home"

    # Sidebar
    st.sidebar.title(f"🔬 {APP_NAME}")
    st.sidebar.caption(APP_TAGLINE)

    if user:
        st.sidebar.success(f"Signed in as **{user.full_name}** (`@{user.username}`)")
    else:
        st.sidebar.info("Not signed in (Guest view)")

    theme_choice = st.sidebar.toggle(
        "Dark Theme",
        value=(st.session_state.get("theme", "light") == "dark"),
    )
    new_theme = "dark" if theme_choice else "light"
    if new_theme != st.session_state.get("theme"):
        st.session_state["theme"] = new_theme
        st.rerun()

    default_idx = NAV_MODULES.index(st.session_state["nav_page"]) if st.session_state["nav_page"] in NAV_MODULES else 0
    visible_modules = [
        m for m in NAV_MODULES
        if m != "Admin Activity Dashboard" or (user and user.role == "Admin")
    ]
    if st.session_state["nav_page"] not in visible_modules:
        st.session_state["nav_page"] = "Home"
    default_idx = visible_modules.index(st.session_state["nav_page"])
    selected_page = st.sidebar.radio(
        "Navigation",
        visible_modules,
        index=default_idx,
    )
    st.session_state["nav_page"] = selected_page

    st.sidebar.divider()
    st.sidebar.caption("Python • Streamlit • SQLAlchemy • ChromaDB • Ollama • NetworkX")

    # Route pages (protect private modules)
    public_pages = {"Home", "Login / Registration"}
    if selected_page not in public_pages and not user:
        st.warning("Authentication required: Please sign in or register to access this module.")
        render_login_register_page()
        return

    if selected_page == "Home":
        render_home_page(user)
    elif selected_page == "Login / Registration":
        if user:
            st.info(f"You are already signed in as **{user.full_name}** (`@{user.username}`).")
            if st.button("Go to Main Dashboard", type="primary"):
                st.session_state["nav_page"] = "Main Dashboard"
                st.rerun()
        else:
            render_login_register_page()
    elif selected_page == "Main Dashboard":
        render_main_dashboard(user)
    elif selected_page == "Research Paper Explorer":
        render_explorer_page(user)
    elif selected_page == "Upload Research Papers":
        render_upload_page(user)
    elif selected_page == "My Research Library":
        render_library_page(user)
    elif selected_page == "Paper Summary":
        render_summary_page(user)
    elif selected_page == "Research Analysis":
        render_analysis_page(user)
    elif selected_page == "Research Trends":
        render_research_trends_page(user)
    elif selected_page == "Trending Topics":
        render_trending_topics_page(user)
    elif selected_page == "Research Gap Analysis":
        render_gap_analysis_page(user)
    elif selected_page == "ResearchMate AI Chatbot":
        render_chatbot_page(user)
    elif selected_page == "Paper Comparison":
        render_comparison_page(user)
    elif selected_page == "Author Analytics":
        render_author_analytics_page(user)
    elif selected_page == "Knowledge Graph":
        render_knowledge_graph_page(user)
    elif selected_page == "Research History":
        render_history_page(user)
    elif selected_page == "Saved Research":
        render_saved_research_page(user)
    elif selected_page == "User Profile":
        render_profile_page(user)
    elif selected_page == "Settings":
        render_settings_page(user)
    elif selected_page == "Admin Activity Dashboard":
        render_admin_dashboard(user)
    elif selected_page == "Logout":
        handle_logout(user)


if __name__ == "__main__":
    main()
