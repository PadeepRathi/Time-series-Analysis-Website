"""Authentication, salted PBKDF2 password verification, and HMAC session cookies."""

from __future__ import annotations

import hashlib
import hmac
import http.cookies
import secrets
import threading
import time

AUTH_USERNAME = "pradeeprathi"
_SALT = bytes.fromhex("48aabdd20e73480625871980bdc15566")
_PWD_HASH = bytes.fromhex("4fcd48ef3fb2a40bcf34991a8870cf2000c7e41c41bf73be08be338bdb149b69")
_PBKDF2_ITERS = 200_000

COOKIE_NAME = "ts_auth"
SESSION_TTL_SECONDS = 12 * 3600

# Fresh signing secret per server startup (invalidates stale cookies on restart)
_SIGNING_SECRET = secrets.token_bytes(32)

_RATE_LOCK = threading.Lock()
_FAILED_ATTEMPTS: dict[str, list[float]] = {}
_MAX_FAILS = 8
_WINDOW_SEC = 60.0


def is_rate_limited(client_ip: str) -> bool:
    now = time.time()
    with _RATE_LOCK:
        hist = [t for t in _FAILED_ATTEMPTS.get(client_ip, []) if now - t < _WINDOW_SEC]
        _FAILED_ATTEMPTS[client_ip] = hist
        return len(hist) >= _MAX_FAILS


def record_login_attempt(client_ip: str, ok: bool) -> None:
    now = time.time()
    with _RATE_LOCK:
        if ok:
            _FAILED_ATTEMPTS.pop(client_ip, None)
        else:
            hist = [t for t in _FAILED_ATTEMPTS.get(client_ip, []) if now - t < _WINDOW_SEC]
            hist.append(now)
            _FAILED_ATTEMPTS[client_ip] = hist


def verify_credentials(username: str, password: str) -> bool:
    u_ok = hmac.compare_digest(username.strip().encode("utf-8"), AUTH_USERNAME.encode("utf-8"))
    cand = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), _SALT, _PBKDF2_ITERS)
    p_ok = hmac.compare_digest(cand, _PWD_HASH)
    return bool(u_ok and p_ok)


def create_session_token(username: str) -> str:
    exp = int(time.time()) + SESSION_TTL_SECONDS
    nonce = secrets.token_hex(8)
    payload = f"{username}|{exp}|{nonce}"
    sig = hmac.new(_SIGNING_SECRET, payload.encode("utf-8"), hashlib.sha256).hexdigest()
    return f"{payload}|{sig}"


def verify_session_token(token: str | None) -> str | None:
    if not token or token.count("|") != 3:
        return None
    username, exp_str, nonce, sig = token.split("|", 3)
    try:
        exp = int(exp_str)
    except ValueError:
        return None
    if exp < int(time.time()):
        return None
    payload = f"{username}|{exp}|{nonce}"
    expected = hmac.new(_SIGNING_SECRET, payload.encode("utf-8"), hashlib.sha256).hexdigest()
    if not hmac.compare_digest(sig, expected):
        return None
    return username


def get_authenticated_user(cookie_header: str | None) -> str | None:
    if not cookie_header:
        return None
    jar = http.cookies.SimpleCookie()
    try:
        jar.load(cookie_header)
    except Exception:
        return None
    morsel = jar.get(COOKIE_NAME)
    if not morsel:
        return None
    return verify_session_token(morsel.value)
