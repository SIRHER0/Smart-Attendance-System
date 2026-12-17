"""Authentication routes for administrators and doctors."""

from flask import (
    Blueprint,
    flash,
    redirect,
    render_template,
    request,
    session,
)

from services.auth_service import authenticate_user, get_active_user


auth_bp = Blueprint("auth", __name__)


@auth_bp.route("/login", methods=["GET", "POST"])
def login():

    # Redirect already authenticated users.
    user_id = session.get("user_id")

    if user_id is not None:
        user = get_active_user(user_id)

        if user:
            return redirect("/dashboard")

        session.clear()

    error = None

    if request.method == "POST":
        username = request.form.get("username", "")
        password = request.form.get("password", "")

        user = authenticate_user(username, password)

        if user is None:
            error = "Invalid username or password."
        else:
            # Prevent session fixation.
            session.clear()
            session["user_id"] = user["id"]

            flash("Login successful.", "success")
            return redirect("/dashboard")

    return render_template("login.html", error=error)


@auth_bp.post("/logout")
def logout():

    session.clear()

    flash("You have been logged out.", "success")

    return redirect("/login")
