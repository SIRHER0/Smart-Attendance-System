"""Authentication services for administrators and doctors."""

from werkzeug.security import check_password_hash

import database as db


ALLOWED_ROLES = {"admin", "doctor"}


def authenticate_user(username, password):
    """
    Authenticate an active administrator or doctor.

    Returns public user information on success.
    Returns None on failure.
    """

    if not isinstance(username, str) or not isinstance(password, str):
        return None

    username = username.strip()

    if not username or not password:
        return None

    user = db.get_user_by_username(username)

    if user is None:
        return None

    if not user["is_active"] or user["role"] not in ALLOWED_ROLES:
        return None

    try:
        password_valid = check_password_hash(
            user["password_hash"],
            password
        )
    except (TypeError, ValueError):
        return None

    if not password_valid:
        return None

    # Never expose or return the password hash.
    return {
        "id": user["id"],
        "username": user["username"],
        "full_name": user["full_name"],
        "role": user["role"],
    }


def get_active_user(user_id):
    """
    Retrieve an active administrator or doctor by ID.
    """

    if not isinstance(user_id, int) or isinstance(user_id, bool):
        return None

    user = db.get_user_by_id(user_id)

    if user is None:
        return None

    if not user["is_active"] or user["role"] not in ALLOWED_ROLES:
        return None

    return {
        "id": user["id"],
        "username": user["username"],
        "full_name": user["full_name"],
        "role": user["role"],
    }
