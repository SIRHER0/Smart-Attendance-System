"""Dashboard routes for administrators and doctors."""

from flask import Blueprint, g, redirect, render_template, url_for

import database as db
from services.authorization import login_required, role_required


dashboard_bp = Blueprint("dashboard", __name__)


@dashboard_bp.get("/dashboard")
@login_required
def dashboard():
    """Redirect the user to the dashboard matching their role."""

    if g.user["role"] == "admin":
        return redirect(url_for("dashboard.admin_dashboard"))

    if g.user["role"] == "doctor":
        return redirect(url_for("dashboard.doctor_dashboard"))

    return redirect(url_for("auth.login"))


@dashboard_bp.get("/admin")
@role_required("admin")
def admin_dashboard():
    """Display the administrator dashboard."""

    stats = db.get_admin_dashboard_stats(g.user["id"])

    return render_template(
        "dashboard.html",
        user=g.user,
        dashboard_title="Administrator Dashboard",
        stats=stats,
    )


@dashboard_bp.get("/doctor")
@role_required("doctor")
def doctor_dashboard():
    """Display the doctor's assigned courses."""

    courses = db.get_courses_for_doctor(g.user["id"])

    return render_template(
        "dashboard.html",
        user=g.user,
        dashboard_title="Doctor Dashboard",
        courses=courses,
    )
