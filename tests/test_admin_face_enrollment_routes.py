import io
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

import routes.admin as admin_routes
from application import create_app


ADMIN_USER = {
    "id": 10,
    "username": "admin",
    "full_name": "Test Admin",
    "role": "admin",
}

DOCTOR_USER = {
    "id": 20,
    "username": "doctor",
    "full_name": "Test Doctor",
    "role": "doctor",
}

STUDENT_ID = 5
CONTEXT_TOKEN = "test-enrollment-token"


@pytest.fixture
def app():
    from unittest.mock import patch

    with patch("application.db.init_db"):
        flask_app = create_app()

    flask_app.config.update(
        TESTING=True,
        SECRET_KEY="test-secret",
        WTF_CSRF_ENABLED=False,
    )

    return flask_app


@pytest.fixture
def client(app, monkeypatch):
    test_client = app.test_client()

    with test_client.session_transaction() as flask_session:
        flask_session["user_id"] = ADMIN_USER["id"]

    monkeypatch.setattr(
        "services.authorization.get_active_user",
        lambda user_id: ADMIN_USER if user_id == ADMIN_USER["id"] else None,
    )

    return test_client


@pytest.fixture
def jpeg_bytes():
    frame = np.zeros((100, 100, 3), dtype=np.uint8)

    success, encoded = cv2.imencode(".jpg", frame)

    assert success

    return encoded.tobytes()


def make_frame_request(
    client,
    student_id=STUDENT_ID,
    token=CONTEXT_TOKEN,
    image_bytes=None,
):
    if image_bytes is None:
        image_bytes = b""

    headers = {}

    if token is not None:
        headers["X-Context-Token"] = token

    data = {
        "frame": (
            io.BytesIO(image_bytes),
            "frame.jpg",
        )
    }

    return client.post(
        f"/admin/students/{student_id}/face-enrollment/frame",
        data=data,
        headers=headers,
        content_type="multipart/form-data",
    )


def make_cancel_request(
    client,
    student_id=STUDENT_ID,
    token=CONTEXT_TOKEN,
):
    headers = {}

    if token is not None:
        headers["X-Context-Token"] = token

    return client.post(
        f"/admin/students/{student_id}/face-enrollment/cancel",
        headers=headers,
    )


# ============================================================
# Authentication and Authorization
# ============================================================

def test_enrollment_route_redirects_unauthenticated_user(
    app,
    monkeypatch,
):
    test_client = app.test_client()

    monkeypatch.setattr(
        "services.authorization.get_active_user",
        lambda user_id: None,
    )

    response = test_client.post(
        f"/admin/students/{STUDENT_ID}/face-enrollment/start"
    )

    assert response.status_code == 302


def test_enrollment_route_rejects_doctor(
    app,
    monkeypatch,
):
    test_client = app.test_client()

    with test_client.session_transaction() as flask_session:
        flask_session["user_id"] = DOCTOR_USER["id"]

    monkeypatch.setattr(
        "services.authorization.get_active_user",
        lambda user_id: DOCTOR_USER,
    )

    response = test_client.post(
        f"/admin/students/{STUDENT_ID}/face-enrollment/start"
    )

    assert response.status_code == 403


# ============================================================
# Start Enrollment
# ============================================================

def test_start_enrollment_success(client, monkeypatch):
    expected_result = {
        "token": CONTEXT_TOKEN,
        "student_id": STUDENT_ID,
        "samples_collected": 0,
        "samples_required": 15,
        "status": "capturing",
    }

    start_mock = Mock(return_value=expected_result)

    monkeypatch.setattr(
        admin_routes,
        "start_enrollment",
        start_mock,
    )

    response = client.post(
        f"/admin/students/{STUDENT_ID}/face-enrollment/start"
    )

    assert response.status_code == 201

    assert response.get_json() == {
        "success": True,
        "enrollment": expected_result,
        "message": "تم بدء تسجيل بصمة الطالب بنجاح.",
    }

    start_mock.assert_called_once_with(
        ADMIN_USER["id"],
        STUDENT_ID,
    )


@pytest.mark.parametrize(
    ("exception_name", "expected_status", "expected_message"),
    [
        (
            "StudentNotFoundError",
            404,
            "الطالب غير موجود.",
        ),
        (
            "StudentInactiveError",
            409,
            "لا يمكن تسجيل بصمة طالب غير نشط.",
        ),
        (
            "StudentEnrollmentConflictError",
            409,
            "توجد عملية تسجيل بصمة نشطة لهذا الطالب بالفعل.",
        ),
        (
            "EnrollmentContextAccessError",
            403,
            "ليس لديك صلاحية بدء عملية التسجيل.",
        ),
        (
            "EnrollmentServiceError",
            500,
            "حدث خطأ أثناء بدء تسجيل البصمة.",
        ),
    ],
)
def test_start_enrollment_handles_service_errors(
    client,
    monkeypatch,
    exception_name,
    expected_status,
    expected_message,
):
    exception_class = getattr(
        admin_routes,
        exception_name,
    )

    monkeypatch.setattr(
        admin_routes,
        "start_enrollment",
        Mock(side_effect=exception_class()),
    )

    response = client.post(
        f"/admin/students/{STUDENT_ID}/face-enrollment/start"
    )

    assert response.status_code == expected_status

    assert response.get_json() == {
        "success": False,
        "message": expected_message,
    }


# ============================================================
# Process Enrollment Frame
# ============================================================

def test_process_enrollment_frame_success(
    client,
    monkeypatch,
    jpeg_bytes,
):
    expected_result = {
        "samples_collected": 1,
        "samples_required": 15,
        "status": "capturing",
        "message": "تم التقاط العينة بنجاح.",
    }

    process_mock = Mock(return_value=expected_result)

    monkeypatch.setattr(
        admin_routes,
        "process_enrollment_frame",
        process_mock,
    )

    response = make_frame_request(
        client,
        image_bytes=jpeg_bytes,
    )

    assert response.status_code == 200

    assert response.get_json() == {
        "success": True,
        "result": expected_result,
    }

    process_mock.assert_called_once()

    args = process_mock.call_args.args

    assert args[0] == CONTEXT_TOKEN
    assert args[1] == ADMIN_USER["id"]
    assert args[2] == STUDENT_ID

    assert isinstance(args[3], np.ndarray)
    assert args[3].shape == (100, 100, 3)


def test_process_frame_rejects_missing_context_token(
    client,
    monkeypatch,
):
    process_mock = Mock()

    monkeypatch.setattr(
        admin_routes,
        "process_enrollment_frame",
        process_mock,
    )

    response = make_frame_request(
        client,
        token=None,
        image_bytes=b"fake-image",
    )

    assert response.status_code == 400

    assert response.get_json() == {
        "success": False,
        "message": "رمز عملية التسجيل غير موجود.",
    }

    process_mock.assert_not_called()


def test_process_frame_rejects_missing_file(client, monkeypatch):
    process_mock = Mock()

    monkeypatch.setattr(
        admin_routes,
        "process_enrollment_frame",
        process_mock,
    )

    response = client.post(
        f"/admin/students/{STUDENT_ID}/face-enrollment/frame",
        headers={
            "X-Context-Token": CONTEXT_TOKEN,
        },
    )

    assert response.status_code == 400

    assert response.get_json() == {
        "success": False,
        "message": "لم يتم إرسال صورة الكاميرا.",
    }

    process_mock.assert_not_called()


def test_process_frame_rejects_empty_file(
    client,
    monkeypatch,
):
    process_mock = Mock()

    monkeypatch.setattr(
        admin_routes,
        "process_enrollment_frame",
        process_mock,
    )

    response = make_frame_request(
        client,
        image_bytes=b"",
    )

    assert response.status_code == 400

    assert response.get_json() == {
        "success": False,
        "message": "الصورة المرسلة فارغة.",
    }

    process_mock.assert_not_called()


def test_process_frame_rejects_invalid_image(
    client,
    monkeypatch,
):
    process_mock = Mock()

    monkeypatch.setattr(
        admin_routes,
        "process_enrollment_frame",
        process_mock,
    )

    response = make_frame_request(
        client,
        image_bytes=b"this-is-not-an-image",
    )

    assert response.status_code == 400

    assert response.get_json() == {
        "success": False,
        "message": "الصورة المرسلة غير صالحة.",
    }

    process_mock.assert_not_called()


@pytest.mark.parametrize(
    ("exception_message", "expected_status", "expected_message"),
    [
        (
            "expired context",
            404,
            "انتهت صلاحية عملية تسجيل البصمة.",
        ),
        (
            "context is finalizing",
            409,
            "عملية تسجيل البصمة قيد الإنهاء.",
        ),
        (
            "not accepting frames",
            409,
            "عملية تسجيل البصمة قيد الإنهاء.",
        ),
    ],
)
def test_process_frame_handles_context_errors(
    client,
    monkeypatch,
    jpeg_bytes,
    exception_message,
    expected_status,
    expected_message,
):
    monkeypatch.setattr(
        admin_routes,
        "process_enrollment_frame",
        Mock(
            side_effect=admin_routes.EnrollmentContextNotFoundError(
                exception_message
            )
        ),
    )

    response = make_frame_request(
        client,
        image_bytes=jpeg_bytes,
    )

    assert response.status_code == expected_status

    assert response.get_json() == {
        "success": False,
        "message": expected_message,
    }


@pytest.mark.parametrize(
    ("exception_name", "expected_status", "expected_message"),
    [
        (
            "EnrollmentContextAccessError",
            403,
            "ليس لديك صلاحية الوصول إلى عملية التسجيل.",
        ),
        (
            "InvalidEnrollmentFrameError",
            400,
            "الإطار المرسل غير صالح.",
        ),
        (
            "EnrollmentServiceError",
            500,
            "حدث خطأ أثناء معالجة بصمة الوجه.",
        ),
    ],
)
def test_process_frame_handles_service_errors(
    client,
    monkeypatch,
    jpeg_bytes,
    exception_name,
    expected_status,
    expected_message,
):
    exception_class = getattr(
        admin_routes,
        exception_name,
    )

    monkeypatch.setattr(
        admin_routes,
        "process_enrollment_frame",
        Mock(side_effect=exception_class()),
    )

    response = make_frame_request(
        client,
        image_bytes=jpeg_bytes,
    )

    assert response.status_code == expected_status

    assert response.get_json() == {
        "success": False,
        "message": expected_message,
    }


def test_process_frame_handles_opencv_error(
    client,
    monkeypatch,
    jpeg_bytes,
):
    monkeypatch.setattr(
        admin_routes,
        "process_enrollment_frame",
        Mock(side_effect=cv2.error("simulated OpenCV error")),
    )

    response = make_frame_request(
        client,
        image_bytes=jpeg_bytes,
    )

    assert response.status_code == 500

    assert response.get_json() == {
        "success": False,
        "message": "حدث خطأ في محرك معالجة الصور.",
    }


# ============================================================
# Cancel Enrollment
# ============================================================

def test_cancel_enrollment_success(client, monkeypatch):
    cancel_mock = Mock(return_value=True)

    monkeypatch.setattr(
        admin_routes,
        "cancel_enrollment",
        cancel_mock,
    )

    response = make_cancel_request(client)

    assert response.status_code == 200

    assert response.get_json() == {
        "success": True,
        "message": "تم إلغاء عملية تسجيل البصمة بنجاح.",
    }

    cancel_mock.assert_called_once_with(
        CONTEXT_TOKEN,
        ADMIN_USER["id"],
        STUDENT_ID,
    )


def test_cancel_enrollment_rejects_missing_token(
    client,
    monkeypatch,
):
    cancel_mock = Mock()

    monkeypatch.setattr(
        admin_routes,
        "cancel_enrollment",
        cancel_mock,
    )

    response = make_cancel_request(
        client,
        token=None,
    )

    assert response.status_code == 400

    assert response.get_json() == {
        "success": False,
        "message": "رمز عملية التسجيل غير موجود.",
    }

    cancel_mock.assert_not_called()


def test_cancel_enrollment_returns_conflict_when_false(
    client,
    monkeypatch,
):
    monkeypatch.setattr(
        admin_routes,
        "cancel_enrollment",
        Mock(return_value=False),
    )

    response = make_cancel_request(client)

    assert response.status_code == 409

    assert response.get_json() == {
        "success": False,
        "message": "عملية التسجيل غير موجودة أو لا يمكن إلغاؤها حاليًا.",
    }


def test_cancel_enrollment_handles_access_error(
    client,
    monkeypatch,
):
    monkeypatch.setattr(
        admin_routes,
        "cancel_enrollment",
        Mock(
            side_effect=admin_routes.EnrollmentContextAccessError(
                "Access denied"
            )
        ),
    )

    response = make_cancel_request(client)

    assert response.status_code == 403

    assert response.get_json() == {
        "success": False,
        "message": "ليس لديك صلاحية إلغاء عملية التسجيل.",
    }


def test_cancel_enrollment_handles_service_error(
    client,
    monkeypatch,
):
    monkeypatch.setattr(
        admin_routes,
        "cancel_enrollment",
        Mock(
            side_effect=admin_routes.EnrollmentServiceError(
                "Service failed"
            )
        ),
    )

    response = make_cancel_request(client)

    assert response.status_code == 500

    assert response.get_json() == {
        "success": False,
        "message": "حدث خطأ أثناء إلغاء عملية التسجيل.",
    }