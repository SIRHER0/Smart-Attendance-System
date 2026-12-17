"""مسارات إدارة النظام بواسطة المسؤول."""

import sqlite3

import cv2
import numpy as np

from flask import (
    Blueprint,
    flash,
    g,
    jsonify,
    redirect,
    render_template,
    request,
    url_for,
)

from werkzeug.security import generate_password_hash

import database as db

from services.authorization import role_required

from services.enrollment_service import (
    start_enrollment,
    process_enrollment_frame,
    cancel_enrollment,
    EnrollmentServiceError,
    StudentNotFoundError,
    StudentInactiveError,
    InvalidEnrollmentFrameError,
)

from services.enrollment_context_manager import (
    EnrollmentContextNotFoundError,
    EnrollmentContextAccessError,
    EnrollmentContextFinalizingError,
    StudentEnrollmentConflictError,
)


admin_bp = Blueprint("admin", __name__, url_prefix="/admin")


# ==========================================
# إدارة حسابات الدكاترة
# ==========================================

@admin_bp.route("/doctors", methods=["GET", "POST"])
@role_required("admin")
def manage_doctors():
    """عرض الدكاترة وإضافة حساب دكتور جديد."""

    admin_id = g.user["id"]

    if request.method == "POST":
        username = request.form.get("username", "").strip()
        full_name = request.form.get("full_name", "").strip()
        password = request.form.get("password", "")

        if not username or not full_name or not password:
            flash("جميع الحقول مطلوبة.", "error")

        elif len(username) < 3 or len(username) > 30:
            flash("اسم المستخدم يجب أن يكون بين 3 و30 حرفًا.", "error")

        elif len(full_name) > 100:
            flash("الاسم الكامل طويل جدًا.", "error")

        elif len(password) < 8:
            flash("كلمة المرور يجب ألا تقل عن 8 أحرف.", "error")

        else:
            password_hash = generate_password_hash(password)

            try:
                db.add_user(
                    admin_id,
                    username,
                    password_hash,
                    full_name,
                    "doctor",
                )

                flash("تم إنشاء حساب الدكتور بنجاح.", "success")

            except sqlite3.IntegrityError:
                flash("اسم المستخدم مستخدم بالفعل.", "error")

            except (ValueError, PermissionError) as error:
                flash(str(error), "error")

        return redirect(url_for("admin.manage_doctors"))

    doctors = db.get_all_doctors(admin_id)

    return render_template(
        "doctors.html",
        user=g.user,
        doctors=doctors,
        dashboard_title="إدارة الدكاترة",
    )


@admin_bp.post("/doctors/<int:doctor_id>/status")
@role_required("admin")
def change_doctor_status(doctor_id):
    """تفعيل حساب دكتور أو تعطيله."""

    status_value = request.form.get("is_active")

    if status_value not in ("0", "1"):
        flash("حالة الحساب غير صحيحة.", "error")
        return redirect(url_for("admin.manage_doctors"))

    try:
        result = db.update_user_status(
            g.user["id"],
            doctor_id,
            int(status_value),
        )

        if result is False:
            flash("لم يتم العثور على حساب الدكتور.", "error")

        elif status_value == "1":
            flash("تم تفعيل حساب الدكتور بنجاح.", "success")

        else:
            flash("تم تعطيل حساب الدكتور بنجاح.", "success")

    except (ValueError, PermissionError) as error:
        flash(str(error), "error")

    return redirect(url_for("admin.manage_doctors"))


# ==========================================
# إدارة الطلاب
# ==========================================

@admin_bp.route("/students", methods=["GET", "POST"])
@role_required("admin")
def manage_students():
    """عرض الطلاب وإضافة طالب جديد."""

    admin_id = g.user["id"]

    if request.method == "POST":
        roll_no = request.form.get("roll_no", "").strip()
        name = request.form.get("name", "").strip()

        if not roll_no or not name:
            flash("الرقم الجامعي واسم الطالب مطلوبان.", "error")

        elif len(roll_no) > 30:
            flash("الرقم الجامعي يجب ألا يتجاوز 30 حرفًا.", "error")

        elif len(name) > 100:
            flash("اسم الطالب يجب ألا يتجاوز 100 حرف.", "error")

        else:
            try:
                db.add_student(admin_id, roll_no, name)

                flash("تمت إضافة الطالب بنجاح.", "success")

            except sqlite3.IntegrityError:
                flash("الرقم الجامعي مسجل لطالب آخر بالفعل.", "error")

            except (ValueError, PermissionError) as error:
                flash(str(error), "error")

        return redirect(url_for("admin.manage_students"))

    students = db.get_all_students(admin_id)

    return render_template(
        "students.html",
        user=g.user,
        students=students,
        dashboard_title="إدارة الطلاب",
    )


@admin_bp.post("/students/<int:student_id>/edit")
@role_required("admin")
def edit_student(student_id):
    """تعديل الرقم الجامعي واسم الطالب."""

    roll_no = request.form.get("roll_no", "").strip()
    name = request.form.get("name", "").strip()

    if not roll_no or not name:
        flash("الرقم الجامعي واسم الطالب مطلوبان.", "error")

    elif len(roll_no) > 30:
        flash("الرقم الجامعي يجب ألا يتجاوز 30 حرفًا.", "error")

    elif len(name) > 100:
        flash("اسم الطالب يجب ألا يتجاوز 100 حرف.", "error")

    else:
        try:
            result = db.update_student(
                g.user["id"],
                student_id,
                roll_no,
                name,
            )

            if result:
                flash("تم تحديث بيانات الطالب بنجاح.", "success")
            else:
                flash("لم يتم العثور على الطالب.", "error")

        except sqlite3.IntegrityError:
            flash("الرقم الجامعي مستخدم لطالب آخر.", "error")

        except (ValueError, PermissionError) as error:
            flash(str(error), "error")

    return redirect(url_for("admin.manage_students"))


@admin_bp.post("/students/<int:student_id>/status")
@role_required("admin")
def change_student_status(student_id):
    """تفعيل حساب طالب أو تعطيله."""

    status_value = request.form.get("is_active")

    if status_value not in ("0", "1"):
        flash("حالة الطالب غير صحيحة.", "error")
        return redirect(url_for("admin.manage_students"))

    try:
        result = db.update_student_status(
            g.user["id"],
            student_id,
            int(status_value),
        )

        if result is False:
            flash("لم يتم العثور على الطالب.", "error")

        elif status_value == "1":
            flash("تم تفعيل الطالب بنجاح.", "success")

        else:
            flash("تم تعطيل الطالب بنجاح.", "success")

    except (ValueError, PermissionError) as error:
        flash(str(error), "error")

    return redirect(url_for("admin.manage_students"))


# ==========================================
# تسجيل بصمة وجه الطالب
# ==========================================

@admin_bp.post(
    "/students/<int:student_id>/face-enrollment/start"
)
@role_required("admin")
def start_student_face_enrollment(student_id):
    """بدء عملية تسجيل بصمة وجه طالب."""

    admin_id = g.user["id"]

    try:
        result = start_enrollment(
            admin_id,
            student_id,
        )

        return jsonify({
            "success": True,
            "enrollment": result,
            "message": "تم بدء تسجيل بصمة الطالب بنجاح.",
        }), 201

    except StudentNotFoundError:
        return jsonify({
            "success": False,
            "message": "الطالب غير موجود.",
        }), 404

    except StudentInactiveError:
        return jsonify({
            "success": False,
            "message": "لا يمكن تسجيل بصمة طالب غير نشط.",
        }), 409

    except StudentEnrollmentConflictError:
        return jsonify({
            "success": False,
            "message": "توجد عملية تسجيل بصمة نشطة لهذا الطالب بالفعل.",
        }), 409

    except EnrollmentContextAccessError:
        return jsonify({
            "success": False,
            "message": "ليس لديك صلاحية بدء عملية التسجيل.",
        }), 403

    except EnrollmentServiceError:
        return jsonify({
            "success": False,
            "message": "حدث خطأ أثناء بدء تسجيل البصمة.",
        }), 500


@admin_bp.post(
    "/students/<int:student_id>/face-enrollment/frame"
)
@role_required("admin")
def process_student_face_enrollment_frame(student_id):
    """استقبال إطار من الكاميرا ومعالجته أثناء تسجيل البصمة."""

    admin_id = g.user["id"]

    context_token = request.headers.get(
        "X-Context-Token",
        "",
    ).strip()

    if not context_token:
        return jsonify({
            "success": False,
            "message": "رمز عملية التسجيل غير موجود.",
        }), 400

    image_file = request.files.get("frame")

    if image_file is None:
        return jsonify({
            "success": False,
            "message": "لم يتم إرسال صورة الكاميرا.",
        }), 400

    image_bytes = image_file.read()

    if not image_bytes:
        return jsonify({
            "success": False,
            "message": "الصورة المرسلة فارغة.",
        }), 400

    # تحويل الصورة إلى مصفوفة داخل الذاكرة دون حفظها.
    try:
        image_array = np.frombuffer(
            image_bytes,
            dtype=np.uint8,
        )

        frame = cv2.imdecode(
            image_array,
            cv2.IMREAD_COLOR,
        )

    except cv2.error:
        frame = None

    if frame is None or frame.size == 0:
        return jsonify({
            "success": False,
            "message": "الصورة المرسلة غير صالحة.",
        }), 400

    try:
        result = process_enrollment_frame(
            context_token,
            admin_id,
            student_id,
            frame,
        )

        return jsonify({
            "success": True,
            "result": result,
        }), 200

    except EnrollmentContextFinalizingError:
        return jsonify({
            "success": False,
            "message": "عملية تسجيل البصمة قيد الإنهاء.",
        }), 409

    except EnrollmentContextNotFoundError as error:
        # توافق مع حالة السباق القديمة التي قد تظهر أثناء انتظار القفل.
        error_message = str(error).lower()

        if (
            "finalizing" in error_message
            or "not accepting frames" in error_message
        ):
            return jsonify({
                "success": False,
                "message": "عملية تسجيل البصمة قيد الإنهاء.",
            }), 409

        return jsonify({
            "success": False,
            "message": "انتهت صلاحية عملية تسجيل البصمة.",
        }), 404

    except EnrollmentContextAccessError:
        return jsonify({
            "success": False,
            "message": "ليس لديك صلاحية الوصول إلى عملية التسجيل.",
        }), 403

    except InvalidEnrollmentFrameError:
        return jsonify({
            "success": False,
            "message": "الإطار المرسل غير صالح.",
        }), 400

    except EnrollmentServiceError:
        return jsonify({
            "success": False,
            "message": "حدث خطأ أثناء معالجة بصمة الوجه.",
        }), 500

    except cv2.error:
        return jsonify({
            "success": False,
            "message": "حدث خطأ في محرك معالجة الصور.",
        }), 500


@admin_bp.post(
    "/students/<int:student_id>/face-enrollment/cancel"
)
@role_required("admin")
def cancel_student_face_enrollment(student_id):
    """إلغاء عملية تسجيل بصمة طالب."""

    admin_id = g.user["id"]

    context_token = request.headers.get(
        "X-Context-Token",
        "",
    ).strip()

    if not context_token:
        return jsonify({
            "success": False,
            "message": "رمز عملية التسجيل غير موجود.",
        }), 400

    try:
        result = cancel_enrollment(
            context_token,
            admin_id,
            student_id,
        )

        if result:
            return jsonify({
                "success": True,
                "message": "تم إلغاء عملية تسجيل البصمة بنجاح.",
            }), 200

        return jsonify({
            "success": False,
            "message": "عملية التسجيل غير موجودة أو لا يمكن إلغاؤها حاليًا.",
        }), 409

    except EnrollmentContextNotFoundError:
        return jsonify({
            "success": False,
            "message": "عملية تسجيل البصمة غير موجودة أو انتهت صلاحيتها.",
        }), 404

    except EnrollmentContextFinalizingError:
        return jsonify({
            "success": False,
            "message": "لا يمكن إلغاء التسجيل؛ عملية حفظ البصمة قيد الإنهاء.",
        }), 409

    except EnrollmentContextAccessError:
        return jsonify({
            "success": False,
            "message": "ليس لديك صلاحية إلغاء عملية التسجيل.",
        }), 403

    except EnrollmentServiceError:
        return jsonify({
            "success": False,
            "message": "حدث خطأ أثناء إلغاء عملية التسجيل.",
        }), 500


# ==========================================
# إدارة المواد
# ==========================================

@admin_bp.route("/courses", methods=["GET", "POST"])
@role_required("admin")
def manage_courses():
    """عرض المواد وإضافة مادة جديدة."""

    admin_id = g.user["id"]

    if request.method == "POST":
        course_code = request.form.get("course_code", "").strip()
        course_name = request.form.get("course_name", "").strip()
        description = request.form.get("description", "").strip()

        if not course_code or not course_name:
            flash("كود المادة واسم المادة مطلوبان.", "error")

        elif len(course_code) > 30:
            flash("كود المادة يجب ألا يتجاوز 30 حرفًا.", "error")

        elif len(course_name) > 100:
            flash("اسم المادة يجب ألا يتجاوز 100 حرف.", "error")

        elif len(description) > 500:
            flash("وصف المادة يجب ألا يتجاوز 500 حرف.", "error")

        else:
            try:
                db.add_course(
                    admin_id,
                    course_code,
                    course_name,
                    description or None,
                )

                flash("تمت إضافة المادة بنجاح.", "success")

            except sqlite3.IntegrityError:
                flash("كود المادة مستخدم بالفعل.", "error")

            except (ValueError, PermissionError) as error:
                flash(str(error), "error")

        return redirect(url_for("admin.manage_courses"))

    courses = db.get_all_courses(admin_id)
    doctors = db.get_all_doctors(admin_id)

    assignments_by_doctor = {
        doctor["id"]: db.get_doctor_course_assignments(
            admin_id,
            doctor["id"],
        )
        for doctor in doctors
    }

    return render_template(
        "courses.html",
        user=g.user,
        courses=courses,
        doctors=doctors,
        assignments_by_doctor=assignments_by_doctor,
        dashboard_title="إدارة المواد",
    )


@admin_bp.post("/courses/<int:course_id>/edit")
@role_required("admin")
def edit_course(course_id):
    """تعديل بيانات مادة."""

    course_code = request.form.get("course_code", "").strip()
    course_name = request.form.get("course_name", "").strip()
    description = request.form.get("description", "").strip()

    if not course_code or not course_name:
        flash("كود المادة واسم المادة مطلوبان.", "error")

    elif len(course_code) > 30:
        flash("كود المادة يجب ألا يتجاوز 30 حرفًا.", "error")

    elif len(course_name) > 100:
        flash("اسم المادة يجب ألا يتجاوز 100 حرف.", "error")

    elif len(description) > 500:
        flash("وصف المادة يجب ألا يتجاوز 500 حرف.", "error")

    else:
        try:
            result = db.update_course(
                g.user["id"],
                course_id,
                course_code,
                course_name,
                description or None,
            )

            if result:
                flash("تم تحديث بيانات المادة بنجاح.", "success")
            else:
                flash("لم يتم العثور على المادة.", "error")

        except sqlite3.IntegrityError:
            flash("كود المادة مستخدم بالفعل.", "error")

        except (ValueError, PermissionError) as error:
            flash(str(error), "error")

    return redirect(url_for("admin.manage_courses"))


@admin_bp.post("/courses/<int:course_id>/status")
@role_required("admin")
def change_course_status(course_id):
    """تفعيل مادة أو تعطيلها."""

    status_value = request.form.get("is_active")

    if status_value not in ("0", "1"):
        flash("حالة المادة غير صحيحة.", "error")
        return redirect(url_for("admin.manage_courses"))

    try:
        result = db.update_course_status(
            g.user["id"],
            course_id,
            int(status_value),
        )

        if result is False:
            flash("لم يتم العثور على المادة.", "error")

        elif status_value == "1":
            flash("تم تفعيل المادة بنجاح.", "success")

        else:
            flash("تم تعطيل المادة بنجاح.", "success")

    except (ValueError, PermissionError) as error:
        flash(str(error), "error")

    return redirect(url_for("admin.manage_courses"))


# ==========================================
# إسناد المواد للدكاترة
# ==========================================

@admin_bp.post("/assignments")
@role_required("admin")
def assign_course():
    """إسناد مادة إلى دكتور."""

    doctor_id = request.form.get("doctor_id", type=int)
    course_id = request.form.get("course_id", type=int)

    if not doctor_id or not course_id:
        flash("يجب اختيار الدكتور والمادة.", "error")
        return redirect(url_for("admin.manage_courses"))

    try:
        db.assign_course_to_doctor(
            g.user["id"],
            doctor_id,
            course_id,
        )

        flash("تم إسناد المادة إلى الدكتور بنجاح.", "success")

    except (ValueError, PermissionError) as error:
        flash(str(error), "error")

    return redirect(url_for("admin.manage_courses"))


@admin_bp.post(
    "/assignments/<int:doctor_id>/<int:course_id>/remove"
)
@role_required("admin")
def remove_course_assignment(doctor_id, course_id):
    """سحب إسناد مادة من دكتور مع الاحتفاظ بالتاريخ."""

    try:
        result = db.remove_course_from_doctor(
            g.user["id"],
            doctor_id,
            course_id,
        )

        if result:
            flash("تم سحب إسناد المادة بنجاح.", "success")
        else:
            flash("لا يوجد إسناد حالي لهذه المادة لدى الدكتور.", "error")

    except (ValueError, PermissionError) as error:
        flash(str(error), "error")

    return redirect(url_for("admin.manage_courses"))


# ==========================================
# إدارة تسجيل الطلاب في المواد
# ==========================================

@admin_bp.get("/enrollments")
@role_required("admin")
def manage_enrollments():
    """عرض وإدارة تسجيل الطلاب في المواد."""

    admin_id = g.user["id"]

    courses = db.get_all_courses(admin_id)
    students = db.get_all_students(admin_id)

    course_id = request.args.get("course_id", type=int)
    student_id = request.args.get("student_id", type=int)

    selected_course = next(
        (course for course in courses if course["id"] == course_id),
        None
    )

    if course_id and not selected_course:
        flash("المادة المطلوبة غير موجودة.", "error")
        course_id = None

    enrolled_students = []
    enrolled_ids = set()

    if selected_course:
        enrolled_students = db.get_enrolled_students(course_id)
        enrolled_ids = {
            student["id"] for student in enrolled_students
        }

    available_students = [
        student for student in students
        if student["is_active"]
        and student["id"] not in enrolled_ids
    ]

    selected_student = next(
        (student for student in students if student["id"] == student_id),
        None
    )

    enrollment_history = []

    if selected_student:
        enrollment_history = db.get_enrollment_history(
            admin_id,
            student_id
        )

    return render_template(
        "enrollments.html",
        courses=courses,
        students=students,
        selected_course=selected_course,
        selected_course_id=course_id,
        selected_student=selected_student,
        selected_student_id=student_id,
        enrolled_students=enrolled_students,
        available_students=available_students,
        enrollment_history=enrollment_history,
    )


@admin_bp.post("/enrollments/add")
@role_required("admin")
def add_student_enrollment():
    """تسجيل طالب في مادة."""

    student_id = request.form.get("student_id", type=int)
    course_id = request.form.get("course_id", type=int)

    if not student_id or not course_id:
        flash("يجب اختيار الطالب والمادة.", "error")
        return redirect(url_for("admin.manage_enrollments"))

    try:
        db.enroll_student(
            g.user["id"],
            student_id,
            course_id,
        )

        flash("تم تسجيل الطالب في المادة بنجاح.", "success")

    except (ValueError, PermissionError) as error:
        flash(str(error), "error")

    return redirect(
        url_for(
            "admin.manage_enrollments",
            course_id=course_id,
            student_id=student_id,
        )
    )


@admin_bp.post(
    "/enrollments/<int:student_id>/<int:course_id>/remove"
)
@role_required("admin")
def remove_student_enrollment(student_id, course_id):
    """إلغاء تسجيل طالب مع الاحتفاظ بالسجل التاريخي."""

    try:
        result = db.remove_student_from_course(
            g.user["id"],
            student_id,
            course_id,
        )

        if result:
            flash("تم إلغاء تسجيل الطالب مع الاحتفاظ بسجله التاريخي.", "success")
        else:
            flash("لا يوجد تسجيل نشط لهذا الطالب في المادة.", "error")

    except (ValueError, PermissionError) as error:
        flash(str(error), "error")

    return redirect(
        url_for(
            "admin.manage_enrollments",
            course_id=course_id,
            student_id=student_id,
        )
    )