"""Authentication, password hashing, session token, and user profile service."""

import hashlib
import hmac
import re
import secrets
from datetime import datetime, timedelta, timezone
from typing import Optional, Tuple

import bcrypt
from sqlalchemy import func

from config import SECRET_KEY, SESSION_TTL_DAYS
from database.db import get_session
from database.models import User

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


def _sign_remember_payload(user_id: int, raw_token: str) -> str:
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
    clean_email = email.strip().lower()
    clean_username = username.strip()

    with get_session() as session:
        existing_email = session.query(User).filter(func.lower(User.email) == clean_email).first()
        if existing_email:
            return False, "An account with this email address already exists.", None

        existing_username = (
            session.query(User).filter(func.lower(User.username) == clean_username.lower()).first()
        )
        if existing_username:
            return False, "This username is already taken. Please choose another.", None

        user = User(
            full_name=clean_name,
            email=clean_email,
            username=clean_username,
            password_hash=hash_password(password),
            affiliation=affiliation.strip(),
            research_interests=research_interests.strip(),
        )
        session.add(user)
        session.flush()
        session.refresh(user)
        return True, "Registration successful! You can now sign in.", user


def authenticate_user(
    identifier: str,
    password: str,
    remember_me: bool = False,
) -> Tuple[bool, str, Optional[User], Optional[str]]:
    if not identifier or not identifier.strip() or not password:
        return False, "Please enter your email/username and password.", None, None

    ident = identifier.strip().lower()

    with get_session() as session:
        user = (
            session.query(User)
            .filter((func.lower(User.email) == ident) | (func.lower(User.username) == ident))
            .first()
        )
        if not user or not verify_password(password, user.password_hash):
            return False, "Invalid email/username or password.", None, None
        if not user.is_active:
            return False, "This account is deactivated.", None, None

        user.last_login_at = _utcnow()
        remember_token = None
        if remember_me:
            raw_token = secrets.token_urlsafe(32)
            user.remember_token_hash = _hash_token(raw_token)
            user.remember_expires_at = _utcnow() + timedelta(days=SESSION_TTL_DAYS)
            remember_token = _sign_remember_payload(user.id, raw_token)
        else:
            user.remember_token_hash = None
            user.remember_expires_at = None

        session.flush()
        session.refresh(user)
        return True, f"Welcome back, {user.full_name}!", user, remember_token


def verify_remember_token(signed_token: str) -> Optional[User]:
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

    with get_session() as session:
        user = session.query(User).filter(User.id == user_id, User.is_active.is_(True)).first()
        if not user or not user.remember_token_hash:
            return None
        expires_at = _as_aware_utc(user.remember_expires_at)
        if not expires_at or expires_at < _utcnow():
            return None
        if not hmac.compare_digest(_hash_token(raw_token), user.remember_token_hash):
            return None
        session.expunge(user)
        return user


def clear_remember_token(user_id: int) -> None:
    with get_session() as session:
        user = session.query(User).filter(User.id == user_id).first()
        if user:
            user.remember_token_hash = None
            user.remember_expires_at = None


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
        return True, "Password updated successfully. Please sign in."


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
        user.affiliation = affiliation.strip()
        user.research_interests = research_interests.strip()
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
    if not verify_password(current_password, (get_user_by_id(user_id).password_hash if get_user_by_id(user_id) else "")):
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
        return True, "Password changed successfully."
