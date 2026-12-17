"""Admin Activity Dashboard (restricted to authorized Admin accounts)."""

import pandas as pd
import streamlit as st

from config import ADMIN_NOTIFICATION_EMAIL
from database.db import check_db_health
from services.auth_service import get_all_users_summary
from services.export_service import dataframe_to_csv_bytes
from services.notification_service import get_admin_activity_logs, get_admin_notifications


def render_admin_dashboard(user) -> None:
    if not user or user.role != "Admin":
        st.error("Access Denied: Only authorized administrators can view the Admin Activity Dashboard.")
        return

    st.subheader("🛡️ Admin Activity & Security Dashboard")
    st.caption(f"Security email notifications target: `{ADMIN_NOTIFICATION_EMAIL}`")

    db_ok, db_msg = check_db_health()
    if db_ok:
        st.success(f"Database Health: {db_msg}")
    else:
        st.error(db_msg)

    users = get_all_users_summary()
    logs = get_admin_activity_logs(limit=250)
    notifications = get_admin_notifications(limit=150)

    total_users = len(users)
    active_users = sum(1 for u in users if u["online_session"])
    login_logs = [l for l in logs if l["event_type"] == "Login"]
    logout_logs = [l for l in logs if l["event_type"] == "Logout"]
    failed_logs = [l for l in logs if l["event_type"] == "Failed Login"]

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Total Registered Users", total_users)
    k2.metric("Active Sessions", active_users)
    k3.metric("Successful Logins", len(login_logs))
    k4.metric("Logouts Recorded", len(logout_logs))
    k5.metric("Failed Login Attempts", len(failed_logs))

    tab1, tab2, tab3, tab4 = st.tabs([
        "👥 Registered Users",
        "📜 Login / Logout / Activity Logs",
        "⚠️ Failed Login Attempts",
        "📧 Email Notification Logs",
    ])

    with tab1:
        if users:
            udf = pd.DataFrame(users)
            st.dataframe(udf, width="stretch", hide_index=True)
            st.download_button(
                "Export Users CSV",
                data=dataframe_to_csv_bytes(udf),
                file_name="admin_users.csv",
                mime="text/csv",
            )
        else:
            st.info("No registered users yet.")

    with tab2:
        event_filter = st.multiselect(
            "Filter by Event Type",
            options=sorted({l["event_type"] for l in logs}),
            default=[],
        )
        filtered_logs = [l for l in logs if (not event_filter or l["event_type"] in event_filter)]
        if filtered_logs:
            ldf = pd.DataFrame(filtered_logs)
            st.dataframe(ldf, width="stretch", hide_index=True)
            st.download_button(
                "Export Activity Logs CSV",
                data=dataframe_to_csv_bytes(ldf),
                file_name="admin_activity_logs.csv",
                mime="text/csv",
            )
        else:
            st.info("No activity logs matching filter.")

    with tab3:
        if failed_logs:
            fdf = pd.DataFrame(failed_logs)
            st.dataframe(fdf, width="stretch", hide_index=True)
        else:
            st.success("No failed login attempts recorded.")

    with tab4:
        if notifications:
            ndf = pd.DataFrame(notifications)
            st.dataframe(ndf, width="stretch", hide_index=True)
        else:
            st.info("No email notifications logged yet.")
