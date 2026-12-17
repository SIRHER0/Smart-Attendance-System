"""مسارات الدكتور وإدارة جلسات الحضور."""

import sqlite3
import cv2
import numpy as np

from flask import (
    Blueprint,
    abort,
    flash,
    g,
    redirect,
    render_template,
    url_for,
    jsonify,
    request,
)

from services.face_recognition_service import (
    FaceRecognitionServiceError,
    NoRecognitionCandidatesError,
    SessionAccessError,
    SessionClosedError,
    SessionNotFoundError,
    load_session_candidates,
    InvalidFrameError,
    process_frame,
)

from services.session_context_manager import (
    session_context_manager,
    ContextAccessError,
    ContextNotFoundError,
)

import database as db
from services.authorization import role_required


doctor_bp = Blueprint("doctor", __name__, url_prefix="/doctor")


@doctor_bp.get("/courses/<int:course_id>")
@role_required("doctor")
def doctor_course(course_id):
    """عرض تفاصيل المادة والجلسات التابعة لها."""

    courses = db.get_courses_for_doctor(g.user["id"])

    course = next(
        (item for item in courses if item["id"] == course_id),
        None,
    )

    if course is None:
        abort(404)

    sessions = db.get_course_sessions(
        course_id,
        doctor_id=g.user["id"],
    )

    open_session = next(
        (item for item in sessions if item["status"] == "open"),
        None,
    )

    return render_template(
        "doctor_course.html",
        user=g.user,
        course=course,
        sessions=sessions,
        open_session=open_session,
    )


@doctor_bp.post("/courses/<int:course_id>/sessions/create")
@role_required("doctor")
def create_attendance_session(course_id):
    """إنشاء جلسة حضور جديدة للمادة."""

    try:
        session_id = db.create_session(
            course_id,
            g.user["id"],
        )

    except ValueError as error:
        flash(str(error), "error")

        return redirect(
            url_for(
                "doctor.doctor_course",
                course_id=course_id,
            )
        )

    except sqlite3.IntegrityError:
        flash(
            "توجد جلسة حضور مفتوحة بالفعل لهذه المادة.",
            "error",
        )

        return redirect(
            url_for(
                "doctor.doctor_course",
                course_id=course_id,
            )
        )

    flash("تم إنشاء جلسة الحضور بنجاح.", "success")

    return redirect(
        url_for(
            "doctor.doctor_session",
            session_id=session_id,
        )
    )


@doctor_bp.get("/sessions/<int:session_id>")
@role_required("doctor")
def doctor_session(session_id):
    """عرض تفاصيل الجلسة وقائمة الطلاب وحالات حضورهم."""

    attendance_session = db.get_session_by_id(session_id)

    if attendance_session is None:
        abort(404)

    course_sessions = db.get_course_sessions(
        attendance_session["course_id"],
        doctor_id=g.user["id"],
    )

    accessible_session = next(
        (
            item
            for item in course_sessions
            if item["id"] == session_id
        ),
        None,
    )

    if accessible_session is None:
        abort(404)

    roster = db.get_session_roster(session_id)
    summary = db.get_attendance_summary(session_id)

    return render_template(
        "doctor_session.html",
        user=g.user,
        session=attendance_session,
        roster=roster,
        summary=summary,
    )


@doctor_bp.post("/sessions/<int:session_id>/close")
@role_required("doctor")
def close_attendance_session(session_id):
    """إغلاق جلسة حضور يملكها الدكتور."""

    attendance_session = db.get_session_by_id(session_id)

    if attendance_session is None:
        abort(404)

    course_sessions = db.get_course_sessions(
        attendance_session["course_id"],
        doctor_id=g.user["id"],
    )

    accessible_session = next(
        (
            item
            for item in course_sessions
            if item["id"] == session_id
        ),
        None,
    )

    if accessible_session is None:
        abort(404)

    closed = db.close_session(
        session_id,
        g.user["id"],
    )

    if closed:
        flash("تم إغلاق جلسة الحضور بنجاح.", "success")
    else:
        flash(
            "تعذر إغلاق الجلسة. ربما أُغلقت بالفعل أو لا تملك صلاحية إغلاقها.",
            "error",
        )

    return redirect(
        url_for(
            "doctor.doctor_session",
            session_id=session_id,
        )
    )

@doctor_bp.post("/sessions/<int:session_id>/camera/start")
@role_required("doctor")
def start_attendance_camera(session_id):
    doctor_id = g.user["id"]

    try:
        context = load_session_candidates(
            session_id,
            doctor_id,
        )

        context_token = session_context_manager.create_context(
            context=context,
            doctor_id=doctor_id,
            session_id=session_id,
        )

        return jsonify({
            "success": True,
            "message": "تم تجهيز الكاميرا بنجاح.",
            "context_token": context_token,
        }), 200

    except SessionNotFoundError:
        return jsonify({
            "success": False,
            "message": "جلسة الحضور غير موجودة.",
        }), 404

    except SessionAccessError:
        return jsonify({
            "success": False,
            "message": "ليس لديك صلاحية الوصول إلى هذه الجلسة.",
        }), 403

    except SessionClosedError:
        return jsonify({
            "success": False,
            "message": "لا يمكن تشغيل الكاميرا لجلسة مغلقة.",
        }), 409

    except NoRecognitionCandidatesError:
        return jsonify({
            "success": False,
            "message": "لا يوجد طلاب لديهم تسجيل وجه صالح في هذه الجلسة.",
        }), 409

    except FaceRecognitionServiceError:
        return jsonify({
            "success": False,
            "message": "حدث خطأ أثناء تجهيز نظام التعرف على الوجوه.",
        }), 500

@doctor_bp.post("/sessions/<int:session_id>/camera/frame")
@role_required("doctor")
def process_attendance_frame(session_id):
    doctor_id = g.user["id"]

    # استقبال رمز السياق المؤقت.
    context_token = request.headers.get(
        "X-Context-Token",
        "",
    ).strip()

    if not context_token:
        return jsonify({
            "success": False,
            "message": "رمز جلسة الكاميرا غير موجود.",
        }), 400

    # استقبال صورة الكاميرا.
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

    # تحويل الصورة إلى مصفوفة داخل الذاكرة.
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

    # استخدام سياق الجلسة والتحقق من ملكيته.
    try:
        with session_context_manager.use_context(
            context_token,
            doctor_id,
            session_id=session_id,
        ) as context:

            result = process_frame(
                context,
                frame,
            )

        return jsonify({
            "success": True,
            "result": result,
        }), 200

    except ContextNotFoundError:
        return jsonify({
            "success": False,
            "message": "انتهت صلاحية جلسة الكاميرا.",
        }), 404

    except (ContextAccessError, SessionAccessError):
        return jsonify({
            "success": False,
            "message": "ليس لديك صلاحية الوصول إلى جلسة الكاميرا.",
        }), 403

    except SessionNotFoundError:
        return jsonify({
            "success": False,
            "message": "جلسة الحضور غير موجودة.",
        }), 404

    except (SessionClosedError,):
        return jsonify({
            "success": False,
            "message": "جلسة الحضور مغلقة.",
        }), 409

    except InvalidFrameError:
        return jsonify({
            "success": False,
            "message": "تعذر معالجة صورة الكاميرا.",
        }), 400

    except FaceRecognitionServiceError:
        return jsonify({
            "success": False,
            "message": "حدث خطأ أثناء التعرف على الوجوه.",
        }), 500

    except cv2.error:
        return jsonify({
            "success": False,
            "message": "حدث خطأ في محرك معالجة الصور.",
        }), 500

@doctor_bp.post("/sessions/<int:session_id>/camera/stop")
@role_required("doctor")
def stop_attendance_camera(session_id):
    doctor_id = g.user["id"]

    context_token = request.headers.get(
        "X-Context-Token",
        "",
    ).strip()

    if not context_token:
        return jsonify({
            "success": False,
            "message": "رمز جلسة الكاميرا غير موجود.",
        }), 400

    try:
        stopped = session_context_manager.stop_context(
            context_token,
            doctor_id,
        )

        if not stopped:
            return jsonify({
                "success": False,
                "message": "جلسة الكاميرا غير موجودة أو انتهت صلاحيتها.",
            }), 404

        return jsonify({
            "success": True,
            "message": "تم إيقاف جلسة الكاميرا بنجاح.",
        }), 200

    except ContextAccessError:
        return jsonify({
            "success": False,
            "message": "ليس لديك صلاحية إيقاف جلسة الكاميرا.",
        }), 403