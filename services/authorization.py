"""Authorization helpers and decorators."""

from functools import wraps

from flask import abort, g, redirect, session, url_for

from services.auth_service import get_active_user


def get_current_user():
    """Return the current active administrator or doctor."""

    user_id = session.get("user_id")

    if user_id is None:
        return None

    user = get_active_user(user_id)

    if user is None:
        session.clear()

    return user


def login_required(view):
    """Require an authenticated and active user."""

    @wraps(view)
    def wrapped(*args, **kwargs):
        user = get_current_user()

        if user is None:
            return redirect(url_for("auth.login"))

        g.user = user

        return view(*args, **kwargs)

    return wrapped


def role_required(*allowed_roles):
    """Require authentication and one of the specified roles."""

    if not allowed_roles:
        raise ValueError("At least one allowed role must be specified.")

    if not set(allowed_roles).issubset({"admin", "doctor"}):
        raise ValueError("Unsupported role specified.")

    def decorator(view):

        @wraps(view)
        def wrapped(*args, **kwargs):
            user = get_current_user()

            if user is None:
                return redirect(url_for("auth.login"))

            if user["role"] not in allowed_roles:
                abort(403)

            g.user = user

            return view(*args, **kwargs)

        return wrapped

    return decorator
