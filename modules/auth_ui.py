"""Authentication (Login, Registration, Forgot Password), Profile, Settings, and Logout UI."""

import streamlit as st

from config import APP_NAME, APP_TAGLINE, DATABASE_URL, DEFAULT_OLLAMA_MODEL
from database.db import check_db_health
from services.auth_service import (
    authenticate_user,
    change_user_password,
    create_password_reset_token,
    logout_user,
    register_user,
    reset_password_with_token,
    update_user_profile,
    update_user_settings,
)
from services.rag_service import check_ollama_status, get_embedding_backend_name


def _set_logged_in_user(user, session_token=None):
    st.session_state["user_id"] = user.id
    st.session_state["user_name"] = user.full_name
    st.session_state["username"] = user.username
    st.session_state["user_email"] = user.email
    st.session_state["user_role"] = user.role
    st.session_state["theme"] = user.theme_preference or "light"
    st.session_state["preferred_model"] = user.preferred_model or DEFAULT_OLLAMA_MODEL
    if session_token:
        st.session_state["remember_token"] = session_token
        try:
            st.query_params["session_token"] = session_token
        except Exception:
            pass


def render_login_register_page() -> None:
    st.markdown(
        f"""
        <div class="auth-banner">
            <h2 style="margin:0; color:#FFFFFF;">🔬 {APP_NAME}</h2>
            <p style="margin:0.45rem 0 0 0; color:#E2E8F0; font-size:1.05rem;">
                {APP_TAGLINE} — Secure Researcher Portal
            </p>
            <p style="margin:0.65rem 0 0 0; color:#CBD5E1; font-size:0.9rem;">
                Sign in to access your persistent research library, PDF analyzer, ResearchMate AI RAG assistant,
                live academic paper explorer, and analytics history.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if "auth_mode" not in st.session_state:
        st.session_state["auth_mode"] = "Login"

    col_a, col_b, col_c = st.columns(3)
    if col_a.button("🔐 Existing User Login", width="stretch", type="primary" if st.session_state["auth_mode"] == "Login" else "secondary"):
        st.session_state["auth_mode"] = "Login"
        st.rerun()
    if col_b.button("📝 New User Registration", width="stretch", type="primary" if st.session_state["auth_mode"] == "Register" else "secondary"):
        st.session_state["auth_mode"] = "Register"
        st.rerun()
    if col_c.button("🔑 Forgot / Recover Password", width="stretch", type="primary" if st.session_state["auth_mode"] == "Forgot" else "secondary"):
        st.session_state["auth_mode"] = "Forgot"
        st.rerun()

    mode = st.session_state["auth_mode"]

    if mode == "Login":
        with st.form("login_form"):
            st.subheader("Sign In to Your Research Workspace")
            identifier = st.text_input("Email or Username", placeholder="researcher@university.edu or username")
            password = st.text_input("Password", type="password", placeholder="Enter your password")
            remember_me = st.checkbox("Keep me signed in across browser refreshes", value=True)
            submitted = st.form_submit_button("Login", type="primary", width="stretch")

        if submitted:
            ok, msg, user, session_token = authenticate_user(identifier, password, remember_me=remember_me)
            if ok and user:
                _set_logged_in_user(user, session_token)
                st.success(msg)
                st.session_state["nav_page"] = "Main Dashboard"
                st.rerun()
            else:
                st.error(msg)
                st.caption("If you registered earlier before a password change or forgot your credentials, use **Forgot / Recover Password** below.")

        c1, c2 = st.columns(2)
        if c1.button("Need an account? Register here"):
            st.session_state["auth_mode"] = "Register"
            st.rerun()
        if c2.button("Forgot password / Recover existing account"):
            st.session_state["auth_mode"] = "Forgot"
            st.rerun()

    elif mode == "Register":
        with st.form("register_form"):
            st.subheader("Create Researcher Account")
            full_name = st.text_input("Full Name *", placeholder="e.g., G. Praveen")
            email = st.text_input("Email Address *", placeholder="name@domain.com")
            username = st.text_input("Username *", placeholder="3-40 chars (letters, numbers, . _ -)")
            affiliation = st.text_input("Institution / Department (Optional)", placeholder="B.Tech IT / Research Lab")
            interests = st.text_input("Research Interests (Optional)", placeholder="LLMs, Knowledge Graphs, NLP")
            p1, p2 = st.columns(2)
            password = p1.text_input("Password *", type="password", help="Minimum 8 characters with letters and numbers")
            confirm_password = p2.text_input("Confirm Password *", type="password")
            reg_submitted = st.form_submit_button("Register", type="primary", width="stretch")

        if reg_submitted:
            ok, msg, _ = register_user(
                full_name=full_name,
                email=email,
                username=username,
                password=password,
                confirm_password=confirm_password,
                affiliation=affiliation,
                research_interests=interests,
            )
            if ok:
                st.success(msg)
                st.session_state["auth_mode"] = "Login"
            else:
                st.error(msg)
                if "already exists" in msg.lower():
                    c_l, c_r = st.columns(2)
                    if c_l.button("Go to Login"):
                        st.session_state["auth_mode"] = "Login"
                        st.rerun()
                    if c_r.button("Reset Password for This Email"):
                        st.session_state["auth_mode"] = "Forgot"
                        st.rerun()

        if st.button("Already registered? Go to Login"):
            st.session_state["auth_mode"] = "Login"
            st.rerun()

    else:
        st.subheader("Recover or Reset Account Password")
        st.caption("Generates a 30-minute one-time verification code to securely reset your password without exposing existing credentials.")
        with st.form("forgot_request_form"):
            reset_ident = st.text_input("Registered Email or Username")
            req_btn = st.form_submit_button("Generate Reset Code")
        if req_btn:
            ok, msg, code = create_password_reset_token(reset_ident)
            if ok and code:
                st.success(msg)
                st.info(f"Verification Code: **{code}** (enter below within 30 minutes)")
            else:
                st.error(msg)

        with st.form("forgot_confirm_form"):
            ident2 = st.text_input("Confirm Email or Username")
            code_in = st.text_input("Verification Code")
            np1 = st.text_input("New Password", type="password")
            np2 = st.text_input("Confirm New Password", type="password")
            confirm_btn = st.form_submit_button("Update Password", type="primary")
        if confirm_btn:
            ok, msg = reset_password_with_token(ident2, code_in, np1, np2)
            if ok:
                st.success(msg)
                st.session_state["auth_mode"] = "Login"
            else:
                st.error(msg)


def render_profile_page(user) -> None:
    st.subheader("👤 Researcher Profile")
    c1, c2 = st.columns([2, 1])
    with c1:
        with st.form("profile_form"):
            full_name = st.text_input("Full Name", value=user.full_name)
            affiliation = st.text_input("Affiliation / Institution", value=user.affiliation or "")
            interests = st.text_area("Research Interests", value=user.research_interests or "")
            save_btn = st.form_submit_button("Save Profile", type="primary")
        if save_btn:
            ok, msg, updated = update_user_profile(user.id, full_name, affiliation, interests)
            if ok and updated:
                st.session_state["user_name"] = updated.full_name
                st.success(msg)
            else:
                st.error(msg)

    with c2:
        st.markdown(
            f"""
            <div class="paper-card">
                <div><strong>Username:</strong> {user.username}</div>
                <div><strong>Email:</strong> {user.email}</div>
                <div><strong>Role:</strong> {user.role}</div>
                <div><strong>Member Since:</strong> {user.created_at.strftime('%Y-%m-%d') if user.created_at else 'N/A'}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.divider()
    st.write("### Change Password")
    with st.form("change_pw_form"):
        cur_pw = st.text_input("Current Password", type="password")
        new_pw = st.text_input("New Password", type="password")
        conf_pw = st.text_input("Confirm New Password", type="password")
        pw_btn = st.form_submit_button("Update Password")
    if pw_btn:
        ok, msg = change_user_password(user.id, cur_pw, new_pw, conf_pw)
        if ok:
            st.success(msg)
        else:
            st.error(msg)


def render_settings_page(user) -> None:
    st.subheader("⚙️ Platform Settings & System Diagnostics")
    with st.form("settings_form"):
        theme = st.selectbox(
            "UI Theme",
            options=["light", "dark"],
            index=0 if st.session_state.get("theme", user.theme_preference) == "light" else 1,
        )
        preferred_model = st.text_input(
            "Default AI / Ollama Model",
            value=st.session_state.get("preferred_model", user.preferred_model or DEFAULT_OLLAMA_MODEL),
        )
        save_settings = st.form_submit_button("Save Settings", type="primary")

    if save_settings:
        ok, msg, updated = update_user_settings(user.id, theme, preferred_model)
        if ok and updated:
            st.session_state["theme"] = updated.theme_preference
            st.session_state["preferred_model"] = updated.preferred_model
            st.success(msg)
            st.rerun()
        else:
            st.error(msg)

    st.divider()
    st.write("### Production Health & AI Status")
    db_ok, db_msg = check_db_health()
    if db_ok:
        st.success(f"Database: {db_msg}")
    else:
        st.error(db_msg)

    online, status_msg, models = check_ollama_status(st.session_state.get("preferred_model", DEFAULT_OLLAMA_MODEL))
    if online:
        st.success(f"AI Backend: {status_msg}")
        if models:
            st.caption(f"Available models: {', '.join(models)}")
    else:
        st.warning(f"AI Backend: {status_msg} (Extractive PDF & RAG retrieval fallback remains active.)")

    st.info(f"**RAG Embedding Backend:** {get_embedding_backend_name()}")
    if DATABASE_URL.startswith("sqlite"):
        st.warning("Running on local SQLite. Set `DATABASE_URL` to PostgreSQL in Render Environment for persistent production storage.")
    else:
        st.success("PostgreSQL persistent database active.")


def handle_logout(user) -> None:
    if user:
        logout_user(user.id, signed_token=st.session_state.get("remember_token"))
    for key in [
        "user_id",
        "user_name",
        "username",
        "user_email",
        "user_role",
        "remember_token",
        "papers",
        "active_conversation_id",
        "discovered_papers",
        "ai_gap_report",
    ]:
        st.session_state.pop(key, None)
    try:
        if "session_token" in st.query_params:
            del st.query_params["session_token"]
    except Exception:
        pass
    st.session_state["nav_page"] = "Login / Registration"
    st.success("You have been logged out securely.")
    st.rerun()
