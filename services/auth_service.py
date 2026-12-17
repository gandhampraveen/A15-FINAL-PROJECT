"""Authentication, password hashing, persistent User_Sessions, activity tracking, and user profile service."""

import hashlib
import hmac
import re
import secrets
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple

import bcrypt
from sqlalchemy import func

from config import (
    ADMIN_EMAILS,
    FAILED_LOGIN_MAX_ATTEMPTS,
    FAILED_LOGIN_WINDOW_MINUTES,
    SECRET_KEY,
    SESSION_TTL_DAYS,
)
from database.db import get_session
from database.models import User, UserSession
from services.notification_service import log_user_activity, send_activity_notification

EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}$")
USERNAME_RE = re.compile(r"^[A-Za-z0-9_.-]{3,40}$")


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _as_aware_utc(dt: Optional[datetime]) -> Optional[datetime]:
    if dt is None:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt


def normalize_email(email: str) -> str:
    return (email or "").strip().lower()


def hash_password(password: str) -> str:
    salt = bcrypt.gensalt(rounds=12)
    return bcrypt.hashpw(password.encode("utf-8"), salt).decode("utf-8")


def verify_password(password: str, password_hash: str) -> bool:
    if not password or not password_hash:
        return False
    try:
        return bcrypt.checkpw(password.encode("utf-8"), password_hash.encode("utf-8"))
    except Exception:
        return False


def _hash_token(raw_token: str) -> str:
    return hashlib.sha256(raw_token.encode("utf-8")).hexdigest()


def _sign_session_payload(user_id: int, raw_token: str) -> str:
    payload = f"{user_id}:{raw_token}"
    sig = hmac.new(SECRET_KEY.encode("utf-8"), payload.encode("utf-8"), hashlib.sha256).hexdigest()
    return f"{payload}:{sig}"


def validate_registration_inputs(
    full_name: str,
    email: str,
    username: str,
    password: str,
    confirm_password: str,
) -> Optional[str]:
    if not full_name or len(full_name.strip()) < 2:
        return "Full name must be at least 2 characters."
    if not email or not EMAIL_RE.match(email.strip()):
        return "Please enter a valid email address."
    if not username or not USERNAME_RE.match(username.strip()):
        return "Username must be 3-40 characters (letters, numbers, '.', '_', '-')."
    if not password or len(password) < 8:
        return "Password must be at least 8 characters long."
    if not re.search(r"[A-Za-z]", password) or not re.search(r"\d", password):
        return "Password must include at least one letter and one number."
    if password != confirm_password:
        return "Password and confirm password do not match."
    return None


def register_user(
    full_name: str,
    email: str,
    username: str,
    password: str,
    confirm_password: str,
    affiliation: str = "",
    research_interests: str = "",
) -> Tuple[bool, str, Optional[User]]:
    err = validate_registration_inputs(full_name, email, username, password, confirm_password)
    if err:
        return False, err, None

    clean_name = full_name.strip()
    clean_email = normalize_email(email)
    clean_username = username.strip()

    with get_session() as session:
        existing_email = session.query(User).filter(func.lower(User.email) == clean_email).first()
        if existing_email:
            return (
                False,
                "An account with this email address already exists. Please log in or reset your password.",
                None,
            )

        existing_username = (
            session.query(User).filter(func.lower(User.username) == clean_username.lower()).first()
        )
        if existing_username:
            return False, "This username is already taken. Please choose another.", None

        assigned_role = "Admin" if clean_email in ADMIN_EMAILS else "Researcher"
        user = User(
            full_name=clean_name,
            email=clean_email,
            username=clean_username,
            password_hash=hash_password(password),
            role=assigned_role,
            affiliation=(affiliation or "").strip(),
            research_interests=(research_interests or "").strip(),
        )
        session.add(user)
        session.flush()
        session.refresh(user)
        session.expunge(user)

    act_ref = f"reg-{secrets.token_hex(4)}"
    log_user_activity(
        event_type="Registration",
        user_email=clean_email,
        user_id=user.id,
        status="success",
        details=f"Registered account @{clean_username} (role={user.role})",
        session_ref=act_ref,
    )
    send_activity_notification(
        event_label="Registration",
        user_email=clean_email,
        user_id=user.id,
        session_ref=act_ref,
        security_info=f"New account registered with username @{clean_username}",
    )
    return True, "Registration successful! You can now sign in.", user


def authenticate_user(
    identifier: str,
    password: str,
    remember_me: bool = False,
) -> Tuple[bool, str, Optional[User], Optional[str]]:
    if not identifier or not identifier.strip() or not password:
        return False, "Please enter your email/username and password.", None, None

    ident = identifier.strip().lower()
    now = _utcnow()
    failed_unknown = False
    failed_bad_pw = False
    failed_user_id = None
    failed_user_email = ""
    failed_attempts = 0
    failed_lock_note = ""

    with get_session() as session:
        user = (
            session.query(User)
            .filter((func.lower(User.email) == ident) | (func.lower(User.username) == ident))
            .first()
        )
        if not user:
            failed_unknown = True
        else:
            locked_until = _as_aware_utc(user.locked_until)
            if locked_until and locked_until > now:
                mins_left = max(1, int((locked_until - now).total_seconds() // 60) + 1)
                return (
                    False,
                    f"Too many failed login attempts. Try again in {mins_left} minute(s) or reset your password.",
                    None,
                    None,
                )

            if not verify_password(password, user.password_hash):
                user.failed_login_attempts = (user.failed_login_attempts or 0) + 1
                if user.failed_login_attempts >= FAILED_LOGIN_MAX_ATTEMPTS:
                    user.locked_until = now + timedelta(minutes=FAILED_LOGIN_WINDOW_MINUTES)
                    failed_lock_note = f" Account temporarily locked for {FAILED_LOGIN_WINDOW_MINUTES} minutes."
                failed_bad_pw = True
                failed_user_id = user.id
                failed_user_email = user.email
                failed_attempts = user.failed_login_attempts
                session.flush()

    if failed_unknown:
        act_ref = f"fail-{secrets.token_hex(4)}"
        log_user_activity(
            event_type="Failed Login",
            user_email=ident if "@" in ident else "",
            user_id=None,
            status="failed",
            details=f"Unknown identifier '{ident[:60]}'",
            session_ref=act_ref,
        )
        send_activity_notification(
            event_label="Failed Login",
            user_email=ident if "@" in ident else f"unknown:{ident[:40]}",
            session_ref=act_ref,
            security_info="Login attempted with unregistered email or username.",
        )
        return False, "Invalid email/username or password.", None, None

    if failed_bad_pw:
        act_ref = f"fail-{secrets.token_hex(4)}"
        log_user_activity(
            event_type="Failed Login",
            user_email=failed_user_email,
            user_id=failed_user_id,
            status="failed",
            details=f"Invalid password (attempt #{failed_attempts}).{failed_lock_note}",
            session_ref=act_ref,
        )
        send_activity_notification(
            event_label="Failed Login",
            user_email=failed_user_email,
            user_id=failed_user_id,
            session_ref=act_ref,
            security_info=f"Failed password verification (attempt #{failed_attempts}).{failed_lock_note}",
        )
        return False, f"Invalid email/username or password.{failed_lock_note}", None, None

    with get_session() as session:
        user = (
            session.query(User)
            .filter((func.lower(User.email) == ident) | (func.lower(User.username) == ident))
            .first()
        )
        if not user:
            return False, "Invalid email/username or password.", None, None

        if not user.is_active:
            return False, "This account is deactivated.", None, None

        # Successful login: reset lockouts, create persistent User_Sessions row
        user.failed_login_attempts = 0
        user.locked_until = None
        user.last_login_at = now
        if normalize_email(user.email) in ADMIN_EMAILS and user.role != "Admin":
            user.role = "Admin"

        raw_token = secrets.token_urlsafe(32)
        token_hash = _hash_token(raw_token)
        session_ref = f"sess-{secrets.token_hex(6)}"
        ttl = timedelta(days=SESSION_TTL_DAYS if remember_me else 1)
        expires_at = now + ttl

        user.remember_token_hash = token_hash if remember_me else None
        user.remember_expires_at = expires_at if remember_me else None

        db_sess = UserSession(
            user_id=user.id,
            session_ref=session_ref,
            token_hash=token_hash,
            is_active=True,
            created_at=now,
            last_seen_at=now,
            expires_at=expires_at,
        )
        session.add(db_sess)
        session.flush()
        session.refresh(user)
        session.expunge(user)
        signed_token = _sign_session_payload(user.id, raw_token)

    log_user_activity(
        event_type="Login",
        user_email=user.email,
        user_id=user.id,
        status="success",
        details=f"Logged in (remember_me={remember_me})",
        session_ref=session_ref,
    )
    send_activity_notification(
        event_label="Login",
        user_email=user.email,
        user_id=user.id,
        session_ref=session_ref,
        security_info=f"Successful login for @{user.username} (remember_me={remember_me})",
    )
    return True, f"Welcome back, {user.full_name}!", user, signed_token


def verify_remember_token(signed_token: str) -> Optional[User]:
    """Verify signed session/remember token against persistent User_Sessions or Users."""
    if not signed_token or signed_token.count(":") != 2:
        return None
    user_id_str, raw_token, sig = signed_token.split(":", 2)
    try:
        user_id = int(user_id_str)
    except ValueError:
        return None

    expected_sig = hmac.new(
        SECRET_KEY.encode("utf-8"),
        f"{user_id}:{raw_token}".encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()
    if not hmac.compare_digest(sig, expected_sig):
        return None

    token_hash = _hash_token(raw_token)
    now = _utcnow()

    with get_session() as session:
        user = session.query(User).filter(User.id == user_id, User.is_active.is_(True)).first()
        if not user:
            return None

        sess_row = (
            session.query(UserSession)
            .filter(
                UserSession.user_id == user_id,
                UserSession.token_hash == token_hash,
                UserSession.is_active.is_(True),
            )
            .first()
        )
        if sess_row:
            exp = _as_aware_utc(sess_row.expires_at)
            if exp and exp >= now:
                sess_row.last_seen_at = now
                session.flush()
                session.expunge(user)
                return user
            sess_row.is_active = False
            return None

        # Backwards compatibility check on User.remember_token_hash
        if user.remember_token_hash and hmac.compare_digest(token_hash, user.remember_token_hash):
            exp = _as_aware_utc(user.remember_expires_at)
            if exp and exp >= now:
                session.expunge(user)
                return user
        return None


def logout_user(user_id: int, signed_token: Optional[str] = None) -> None:
    """Deactivate persistent session(s), record Logout activity, and send notification."""
    now = _utcnow()
    user_email = ""
    session_ref = f"logout-{secrets.token_hex(4)}"

    with get_session() as session:
        user = session.query(User).filter(User.id == user_id).first()
        if user:
            user_email = user.email
            user.last_logout_at = now
            user.remember_token_hash = None
            user.remember_expires_at = None

        query = session.query(UserSession).filter(
            UserSession.user_id == user_id,
            UserSession.is_active.is_(True),
        )
        if signed_token and signed_token.count(":") == 2:
            raw_token = signed_token.split(":", 2)[1]
            token_hash = _hash_token(raw_token)
            specific = query.filter(UserSession.token_hash == token_hash).first()
            if specific:
                session_ref = specific.session_ref
                specific.is_active = False
                specific.logged_out_at = now
            else:
                for row in query.all():
                    row.is_active = False
                    row.logged_out_at = now
        else:
            for row in query.all():
                row.is_active = False
                row.logged_out_at = now

    if user_email:
        log_user_activity(
            event_type="Logout",
            user_email=user_email,
            user_id=user_id,
            status="success",
            details="User logged out securely",
            session_ref=session_ref,
        )
        send_activity_notification(
            event_label="Logout",
            user_email=user_email,
            user_id=user_id,
            session_ref=session_ref,
            security_info="User session terminated via logout.",
        )


def clear_remember_token(user_id: int) -> None:
    logout_user(user_id)


def get_user_by_id(user_id: int) -> Optional[User]:
    with get_session() as session:
        user = session.query(User).filter(User.id == user_id).first()
        if user:
            session.expunge(user)
        return user


def create_password_reset_token(email_or_username: str) -> Tuple[bool, str, Optional[str]]:
    if not email_or_username or not email_or_username.strip():
        return False, "Enter your registered email or username.", None
    ident = email_or_username.strip().lower()
    with get_session() as session:
        user = (
            session.query(User)
            .filter((func.lower(User.email) == ident) | (func.lower(User.username) == ident))
            .first()
        )
        if not user:
            return False, "No account found matching that email or username.", None

        raw_code = secrets.token_hex(4).upper()
        user.reset_token_hash = _hash_token(raw_code)
        user.reset_expires_at = _utcnow() + timedelta(minutes=30)
        uid, uemail = user.id, user.email

    act_ref = f"rst-{secrets.token_hex(4)}"
    log_user_activity(
        event_type="Password Reset Request",
        user_email=uemail,
        user_id=uid,
        status="success",
        details="Generated 30-minute password reset verification code",
        session_ref=act_ref,
    )
    send_activity_notification(
        event_label="Password Reset Request",
        user_email=uemail,
        user_id=uid,
        session_ref=act_ref,
        security_info="Password reset requested (verification code never emailed to admin).",
    )
    return True, "One-time reset code generated (valid for 30 minutes).", raw_code


def reset_password_with_token(
    email_or_username: str,
    reset_code: str,
    new_password: str,
    confirm_password: str,
) -> Tuple[bool, str]:
    if not new_password or len(new_password) < 8:
        return False, "New password must be at least 8 characters long."
    if not re.search(r"[A-Za-z]", new_password) or not re.search(r"\d", new_password):
        return False, "New password must include at least one letter and one number."
    if new_password != confirm_password:
        return False, "Passwords do not match."
    if not reset_code or not reset_code.strip():
        return False, "Reset code is required."

    ident = email_or_username.strip().lower()
    with get_session() as session:
        user = (
            session.query(User)
            .filter((func.lower(User.email) == ident) | (func.lower(User.username) == ident))
            .first()
        )
        if not user or not user.reset_token_hash:
            return False, "Invalid reset request or expired code."
        expires_at = _as_aware_utc(user.reset_expires_at)
        if not expires_at or expires_at < _utcnow():
            return False, "Reset code has expired. Please request a new one."
        if not hmac.compare_digest(_hash_token(reset_code.strip().upper()), user.reset_token_hash):
            return False, "Invalid reset code."

        user.password_hash = hash_password(new_password)
        user.reset_token_hash = None
        user.reset_expires_at = None
        user.remember_token_hash = None
        user.remember_expires_at = None
        user.failed_login_attempts = 0
        user.locked_until = None
        for s_row in session.query(UserSession).filter(UserSession.user_id == user.id, UserSession.is_active.is_(True)).all():
            s_row.is_active = False
        uid, uemail = user.id, user.email

    act_ref = f"rstok-{secrets.token_hex(4)}"
    log_user_activity(
        event_type="Password Reset Complete",
        user_email=uemail,
        user_id=uid,
        status="success",
        details="Account password reset and existing sessions invalidated",
        session_ref=act_ref,
    )
    send_activity_notification(
        event_label="Password Reset Complete",
        user_email=uemail,
        user_id=uid,
        session_ref=act_ref,
        security_info="Password was reset; all prior sessions were invalidated.",
    )
    return True, "Password updated successfully. Please sign in with your new password."


def update_user_profile(
    user_id: int,
    full_name: str,
    affiliation: str,
    research_interests: str,
) -> Tuple[bool, str, Optional[User]]:
    if not full_name or len(full_name.strip()) < 2:
        return False, "Full name must be at least 2 characters.", None
    with get_session() as session:
        user = session.query(User).filter(User.id == user_id).first()
        if not user:
            return False, "User not found.", None
        user.full_name = full_name.strip()
        user.affiliation = (affiliation or "").strip()
        user.research_interests = (research_interests or "").strip()
        session.flush()
        session.refresh(user)
        session.expunge(user)
        return True, "Profile updated successfully.", user


def update_user_settings(
    user_id: int,
    theme_preference: str,
    preferred_model: str,
) -> Tuple[bool, str, Optional[User]]:
    theme = theme_preference if theme_preference in ("light", "dark") else "light"
    model = (preferred_model or "llama3.2").strip()
    with get_session() as session:
        user = session.query(User).filter(User.id == user_id).first()
        if not user:
            return False, "User not found.", None
        user.theme_preference = theme
        user.preferred_model = model
        session.flush()
        session.refresh(user)
        session.expunge(user)
        return True, "Settings saved.", user


def change_user_password(
    user_id: int,
    current_password: str,
    new_password: str,
    confirm_password: str,
) -> Tuple[bool, str]:
    existing = get_user_by_id(user_id)
    if not existing or not verify_password(current_password, existing.password_hash):
        return False, "Current password is incorrect."
    if len(new_password) < 8 or not re.search(r"[A-Za-z]", new_password) or not re.search(r"\d", new_password):
        return False, "New password must be 8+ characters with at least one letter and one number."
    if new_password != confirm_password:
        return False, "New passwords do not match."
    with get_session() as session:
        user = session.query(User).filter(User.id == user_id).first()
        if not user:
            return False, "User not found."
        user.password_hash = hash_password(new_password)
        uemail = user.email

    act_ref = f"pwchg-{secrets.token_hex(4)}"
    log_user_activity(
        event_type="Password Change",
        user_email=uemail,
        user_id=user_id,
        status="success",
        details="Password changed from user profile",
        session_ref=act_ref,
    )
    send_activity_notification(
        event_label="Password Change",
        user_email=uemail,
        user_id=user_id,
        session_ref=act_ref,
        security_info="User updated password via profile security settings.",
    )
    return True, "Password changed successfully."


def get_all_users_summary() -> List[Dict[str, Any]]:
    """Admin helper returning user summaries without password hashes or tokens."""
    with get_session() as session:
        users = session.query(User).order_by(User.created_at.desc()).all()
        active_sessions = (
            session.query(UserSession.user_id)
            .filter(UserSession.is_active.is_(True), UserSession.expires_at >= _utcnow())
            .all()
        )
        active_user_ids = {row[0] for row in active_sessions}
        return [
            {
                "id": u.id,
                "full_name": u.full_name,
                "email": u.email,
                "username": u.username,
                "role": u.role,
                "is_active": u.is_active,
                "online_session": u.id in active_user_ids,
                "failed_attempts": u.failed_login_attempts,
                "created_at": u.created_at,
                "last_login_at": u.last_login_at,
                "last_logout_at": u.last_logout_at,
            }
            for u in users
        ]
