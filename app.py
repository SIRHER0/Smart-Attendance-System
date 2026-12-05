import os
import sqlite3
from functools import wraps

from flask import (
    Flask, render_template, request,
    redirect, url_for, session, flash, g
)

from werkzeug.security import (
    check_password_hash,
    generate_password_hash
)

import database as db


# =========================
# Application Configuration
# =========================

app = Flask(__name__)

app.config["SECRET_KEY"] = os.environ.get(
    "SECRET_KEY",
    "development-secret-change-before-deployment"
)

app.config["SESSION_COOKIE_HTTPONLY"] = True
app.config["SESSION_COOKIE_SAMESITE"] = "Lax"

db.init_db()


# =========================
# Authentication Helpers
# =========================

def get_current_user():
    """Returns the currently logged-in active user."""

    user_id = session.get("user_id")

    if not user_id:
        return None

    user = db.get_user_by_id(user_id)

    if user is None or not user["is_active"]:
        session.clear()
        return None

    return user


def login_required(view):
    """Requires an authenticated user."""

    @wraps(view)
    def wrapped(*args, **kwargs):

        user = get_current_user()

        if user is None:
            return redirect(url_for("login"))

        g.user = user

        return view(*args, **kwargs)

    return wrapped


def role_required(*allowed_roles):
    """Restricts access to specific user roles."""

    def decorator(view):

        @wraps(view)
        def wrapped(*args, **kwargs):

            user = get_current_user()

            if user is None:
                return redirect(url_for("login"))

            if user["role"] not in allowed_roles:
                return "403 - Access Denied", 403

            g.user = user

            return view(*args, **kwargs)

        return wrapped

    return decorator


# =========================
# Authentication Routes
# =========================

@app.route("/login", methods=["GET", "POST"])
def login():

    if get_current_user():
        return redirect(url_for("dashboard"))

    error = None

    if request.method == "POST":

        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")

        user = db.get_user_by_username(username)

        if (
            user
            and user["is_active"]
            and check_password_hash(user["password_hash"], password)
        ):

            session.clear()

            session["user_id"] = user["id"]
            session["role"] = user["role"]

            return redirect(url_for("dashboard"))

        error = "Invalid username or password."

    return render_template("login.html", error=error)


@app.route("/logout", methods=["GET", "POST"])
def logout():

    session.clear()

    return redirect(url_for("login"))


# =========================
# Main Dashboard
# =========================

@app.route("/")
@login_required
def index():

    return redirect(url_for("dashboard"))


@app.route("/dashboard")
@login_required
def dashboard():

    if g.user["role"] == "admin":
        return redirect(url_for("admin_dashboard"))

    if g.user["role"] == "doctor":
        return redirect(url_for("doctor_dashboard"))

    session.clear()

    return redirect(url_for("login"))


# =========================
# Admin Dashboard
# =========================

@app.route("/admin")
@role_required("admin")
def admin_dashboard():

    stats = db.get_admin_dashboard_stats(g.user["id"])

    return render_template(
        "dashboard.html",
        user=g.user,
        dashboard_title="Administrator Dashboard",
        stats=stats
    )


# =========================
# Doctors Management
# =========================

@app.route("/admin/doctors", methods=["GET", "POST"])
@role_required("admin")
def manage_doctors():

    admin_id = g.user["id"]

    if request.method == "POST":

        username = request.form.get("username", "").strip()
        full_name = request.form.get("full_name", "").strip()
        password = request.form.get("password", "")

        if not username or not full_name or not password:

            flash("All fields are required.", "error")

        elif len(username) < 3 or len(username) > 30:

            flash(
                "Username must contain between 3 and 30 characters.",
                "error"
            )

        elif len(full_name) > 100:

            flash("Full name is too long.", "error")

        elif len(password) < 8:

            flash(
                "Password must contain at least 8 characters.",
                "error"
            )

        else:

            password_hash = generate_password_hash(password)

            try:

                db.add_user(
                    admin_id,
                    username,
                    password_hash,
                    full_name,
                    "doctor"
                )

                flash("Doctor account created successfully.", "success")

            except sqlite3.IntegrityError:

                flash(
                    "This username already exists. Please choose another.",
                    "error"
                )

            except (ValueError, PermissionError) as error:

                flash(str(error), "error")

        return redirect(url_for("manage_doctors"))

    doctors = db.get_all_doctors(admin_id)

    return render_template(
        "doctors.html",
        user=g.user,
        doctors=doctors,
        dashboard_title="Doctors Management"
    )


@app.route(
    "/admin/doctors/<int:doctor_id>/status",
    methods=["POST"]
)
@role_required("admin")
def change_doctor_status(doctor_id):

    status_value = request.form.get("is_active")

    if status_value not in ("0", "1"):

        flash("Invalid account status.", "error")

        return redirect(url_for("manage_doctors"))

    try:

        result = db.update_user_status(
            g.user["id"],
            doctor_id,
            int(status_value)
        )

        if result is False:

            flash("Doctor account was not found.", "error")

        else:

            if status_value == "1":
                flash("Doctor account activated successfully.", "success")
            else:
                flash("Doctor account deactivated successfully.", "success")

    except (ValueError, PermissionError) as error:

        flash(str(error), "error")

    return redirect(url_for("manage_doctors"))


# =========================
# Students Management
# =========================

@app.route("/admin/students", methods=["GET", "POST"])
@role_required("admin")
def manage_students():

    admin_id = g.user["id"]

    if request.method == "POST":

        roll_no = request.form.get("roll_no", "").strip()
        name = request.form.get("name", "").strip()

        if not roll_no or not name:

            flash("Student ID and full name are required.", "error")

        elif len(roll_no) > 30:

            flash("Student ID must not exceed 30 characters.", "error")

        elif len(name) > 100:

            flash("Student name must not exceed 100 characters.", "error")

        else:

            try:

                db.add_student(admin_id, roll_no, name)

                flash("Student added successfully.", "success")

            except sqlite3.IntegrityError:

                flash(
                    "This Student ID already exists. Please use another.",
                    "error"
                )

            except (ValueError, PermissionError) as error:

                flash(str(error), "error")

        return redirect(url_for("manage_students"))

    students = db.get_all_students(admin_id)

    return render_template(
        "students.html",
        user=g.user,
        students=students,
        dashboard_title="Students Management"
    )


@app.route(
    "/admin/students/<int:student_id>/edit",
    methods=["POST"]
)
@role_required("admin")
def edit_student(student_id):

    roll_no = request.form.get("roll_no", "").strip()
    name = request.form.get("name", "").strip()

    if not roll_no or not name:

        flash("Student ID and full name are required.", "error")

    elif len(roll_no) > 30:

        flash("Student ID must not exceed 30 characters.", "error")

    elif len(name) > 100:

        flash("Student name must not exceed 100 characters.", "error")

    else:

        try:

            result = db.update_student(
                g.user["id"],
                student_id,
                roll_no,
                name
            )

            if result:
                flash("Student information updated successfully.", "success")
            else:
                flash("Student was not found.", "error")

        except sqlite3.IntegrityError:

            flash(
                "This Student ID already belongs to another student.",
                "error"
            )

        except (ValueError, PermissionError) as error:

            flash(str(error), "error")

    return redirect(url_for("manage_students"))


@app.route(
    "/admin/students/<int:student_id>/status",
    methods=["POST"]
)
@role_required("admin")
def change_student_status(student_id):

    status_value = request.form.get("is_active")

    if status_value not in ("0", "1"):

        flash("Invalid student status.", "error")

        return redirect(url_for("manage_students"))

    try:

        result = db.update_student_status(
            g.user["id"],
            student_id,
            int(status_value)
        )

        if result is False:

            flash("Student was not found.", "error")

        elif status_value == "1":

            flash("Student activated successfully.", "success")

        else:

            flash("Student deactivated successfully.", "success")

    except (ValueError, PermissionError) as error:

        flash(str(error), "error")

    return redirect(url_for("manage_students"))


# =========================
# Doctor Dashboard
# =========================

@app.route("/doctor")
@role_required("doctor")
def doctor_dashboard():

    return render_template(
        "dashboard.html",
        user=g.user,
        dashboard_title="Doctor Dashboard"
    )


# =========================
# Run Application
# =========================

if __name__ == "__main__":

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=True
    )
