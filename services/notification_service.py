"""Activity logging and SMTP email notification service with retries and safe logging."""

import logging
import smtplib
import time
from datetime import datetime, timedelta, timezone
from email.message import EmailMessage
from typing import Any, Dict, List, Optional

from config import (
    ADMIN_NOTIFICATION_EMAIL,
    APP_NAME,
    SMTP_FROM_EMAIL,
    SMTP_HOST,
    SMTP_MAX_RETRIES,
    SMTP_PASSWORD,
    SMTP_PORT,
    SMTP_USE_TLS,
    SMTP_USER,
)
from database.db import get_session
from database.models import Notification, UserActivityLog

logger = logging.getLogger("literature_tracker.notifications")


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def log_user_activity(
    event_type: str,
    user_email: str = "",
    user_id: Optional[int] = None,
    status: str = "success",
    details: str = "",
    session_ref: str = "",
) -> None:
    """Persist a user/security activity record without storing sensitive credentials."""
    try:
        with get_session() as session:
            row = UserActivityLog(
                user_id=user_id,
                user_email=(user_email or "").strip().lower()[:255],
                event_type=event_type[:80],
                status=status[:40],
                details=(details or "")[:1000],
                session_ref=(session_ref or "")[:64],
            )
            session.add(row)
    except Exception as exc:
        logger.warning("Failed to persist activity log (%s): %s", event_type, exc)


def _format_security_email(
    event_label: str,
    user_email: str,
    session_ref: str,
    security_info: str,
    timestamp_str: str,
) -> tuple[str, str]:
    subject_map = {
        "Registration": "New User Registration - Literature Evolution Tracker",
        "Login": "User Login - Literature Evolution Tracker",
        "Logout": "User Logout - Literature Evolution Tracker",
        "Failed Login": "Failed Login Attempt Alert - Literature Evolution Tracker",
        "Password Reset Request": "Password Reset Request - Literature Evolution Tracker",
        "Password Reset Complete": "Account Password Reset - Literature Evolution Tracker",
        "Password Change": "Account Password Changed - Literature Evolution Tracker",
    }
    subject = subject_map.get(event_label, f"{event_label} - Literature Evolution Tracker")

    intro_map = {
        "Registration": "A new user has registered on AI Scientific Literature Evolution Tracker.",
        "Login": "A user has successfully logged in.",
        "Logout": "A user has logged out.",
        "Failed Login": "A failed login attempt was recorded.",
        "Password Reset Request": "A password reset request was initiated.",
        "Password Reset Complete": "A user password reset was completed.",
        "Password Change": "A user changed their account password.",
    }
    intro = intro_map.get(event_label, f"Account security event recorded: {event_label}.")

    body = (
        f"{intro}\n\n"
        f"Application: {APP_NAME}\n"
        f"Event: {event_label}\n"
        f"User Email: {user_email or 'Unknown'}\n"
        f"Date and Time (UTC): {timestamp_str}\n"
        f"Session / Activity Reference: {session_ref or 'N/A'}\n"
        f"Security Details: {security_info or 'Standard account event'}\n"
    )
    return subject, body


def _should_throttle_failed_login_email(user_email: str, cooldown_minutes: int = 5) -> bool:
    """Rate-limit failed login alert emails per user email to avoid SMTP flooding."""
    if not user_email:
        return False
    try:
        cutoff = _utcnow() - timedelta(minutes=cooldown_minutes)
        with get_session() as session:
            recent = (
                session.query(Notification)
                .filter(
                    Notification.event_type == "Failed Login",
                    Notification.user_email == user_email.lower(),
                    Notification.created_at >= cutoff,
                )
                .first()
            )
            return recent is not None
    except Exception:
        return False


def send_activity_notification(
    event_label: str,
    user_email: str,
    user_id: Optional[int] = None,
    session_ref: str = "",
    security_info: str = "",
) -> Dict[str, Any]:
    """
    Send an SMTP activity notification to ADMIN_NOTIFICATION_EMAIL with retries.
    Never raises or blocks authentication if SMTP is unconfigured or unavailable.
    """
    clean_email = (user_email or "").strip().lower()
    now_str = _utcnow().strftime("%Y-%m-%d %H:%M:%S UTC")
    subject, body = _format_security_email(
        event_label=event_label,
        user_email=clean_email,
        session_ref=session_ref,
        security_info=security_info,
        timestamp_str=now_str,
    )

    if event_label == "Failed Login" and _should_throttle_failed_login_email(clean_email):
        _record_notification(
            user_id=user_id,
            user_email=clean_email,
            event_type=event_label,
            subject=subject,
            body_preview=body[:400],
            status="rate_limited",
            attempts=0,
            error_message="Throttled repeated failed-login alert within cooldown window.",
            session_ref=session_ref,
        )
        return {"status": "rate_limited", "attempts": 0}

    if not SMTP_HOST or not SMTP_USER or not SMTP_PASSWORD:
        _record_notification(
            user_id=user_id,
            user_email=clean_email,
            event_type=event_label,
            subject=subject,
            body_preview=body[:400],
            status="skipped_no_smtp",
            attempts=0,
            error_message="SMTP credentials not configured in environment.",
            session_ref=session_ref,
        )
        return {"status": "skipped_no_smtp", "attempts": 0}

    msg = EmailMessage()
    msg["Subject"] = subject
    msg["From"] = SMTP_FROM_EMAIL or SMTP_USER
    msg["To"] = ADMIN_NOTIFICATION_EMAIL
    msg.set_content(body)

    last_err = ""
    attempts = 0
    for attempt in range(1, max(1, SMTP_MAX_RETRIES) + 1):
        attempts = attempt
        try:
            with smtplib.SMTP(SMTP_HOST, SMTP_PORT, timeout=10) as server:
                if SMTP_USE_TLS:
                    server.starttls()
                server.login(SMTP_USER, SMTP_PASSWORD)
                server.send_message(msg)
            _record_notification(
                user_id=user_id,
                user_email=clean_email,
                event_type=event_label,
                subject=subject,
                body_preview=body[:400],
                status="sent",
                attempts=attempts,
                error_message="",
                session_ref=session_ref,
            )
            return {"status": "sent", "attempts": attempts}
        except Exception as exc:
            last_err = str(exc)[:300]
            logger.warning("SMTP send attempt %s/%s failed for %s: %s", attempt, SMTP_MAX_RETRIES, event_label, last_err)
            if attempt < SMTP_MAX_RETRIES:
                time.sleep(0.4 * attempt)

    _record_notification(
        user_id=user_id,
        user_email=clean_email,
        event_type=event_label,
        subject=subject,
        body_preview=body[:400],
        status="failed",
        attempts=attempts,
        error_message=last_err,
        session_ref=session_ref,
    )
    return {"status": "failed", "attempts": attempts, "error": last_err}


def _record_notification(
    user_id: Optional[int],
    user_email: str,
    event_type: str,
    subject: str,
    body_preview: str,
    status: str,
    attempts: int,
    error_message: str,
    session_ref: str,
) -> None:
    try:
        with get_session() as session:
            row = Notification(
                user_id=user_id,
                recipient_email=ADMIN_NOTIFICATION_EMAIL,
                user_email=user_email[:255],
                event_type=event_type[:80],
                subject=subject[:300],
                body_preview=body_preview,
                status=status[:40],
                attempts=attempts,
                error_message=error_message[:500],
                session_ref=(session_ref or "")[:64],
            )
            session.add(row)
    except Exception as exc:
        logger.warning("Failed to persist notification log: %s", exc)


def get_admin_activity_logs(limit: int = 200) -> List[Dict[str, Any]]:
    with get_session() as session:
        rows = (
            session.query(UserActivityLog)
            .order_by(UserActivityLog.created_at.desc(), UserActivityLog.id.desc())
            .limit(limit)
            .all()
        )
        return [
            {
                "id": r.id,
                "user_id": r.user_id,
                "user_email": r.user_email,
                "event_type": r.event_type,
                "status": r.status,
                "details": r.details,
                "session_ref": r.session_ref,
                "created_at": r.created_at,
            }
            for r in rows
        ]


def get_admin_notifications(limit: int = 100) -> List[Dict[str, Any]]:
    with get_session() as session:
        rows = (
            session.query(Notification)
            .order_by(Notification.created_at.desc(), Notification.id.desc())
            .limit(limit)
            .all()
        )
        return [
            {
                "id": r.id,
                "recipient_email": r.recipient_email,
                "user_email": r.user_email,
                "event_type": r.event_type,
                "subject": r.subject,
                "status": r.status,
                "attempts": r.attempts,
                "error_message": r.error_message,
                "session_ref": r.session_ref,
                "created_at": r.created_at,
            }
            for r in rows
        ]
