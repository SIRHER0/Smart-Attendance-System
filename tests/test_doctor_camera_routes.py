import io
import unittest
from contextlib import nullcontext
from unittest.mock import patch

import cv2
import numpy as np

from application import create_app
from services.session_context_manager import ContextAccessError
from services.face_recognition_service import (
    FaceRecognitionServiceError,
    NoRecognitionCandidatesError,
    SessionAccessError,
    SessionClosedError,
    SessionNotFoundError,
)

class TestDoctorCameraRoutes(unittest.TestCase):

    def setUp(self):
        with patch("application.db.init_db"):
            self.app = create_app()

        self.app.config.update(
            TESTING=True,
            SECRET_KEY="test-secret",
            WTF_CSRF_ENABLED=False,
        )

        self.client = self.app.test_client()

        with self.client.session_transaction() as flask_session:
            flask_session["user_id"] = 10

        self.user_patch = patch(
            "services.authorization.get_active_user",
            return_value={
                "id": 10,
                "username": "doctor",
                "full_name": "Test Doctor",
                "role": "doctor",
            },
        )
        self.user_patch.start()

    def tearDown(self):
        self.user_patch.stop()

    @staticmethod
    def create_test_image():
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        success, encoded_image = cv2.imencode(".jpg", frame)

        if not success:
            raise RuntimeError("Could not create test image.")

        return encoded_image.tobytes()

    def test_start_camera_success(self):
        context = {
            "session_id": 20,
            "doctor_id": 10,
            "candidates": [],
            "recorded_student_ids": set(),
        }

        with patch(
            "routes.doctor.load_session_candidates",
            return_value=context,
        ) as load_candidates:

            with patch(
                "routes.doctor.session_context_manager.create_context",
                return_value="test-context-token",
            ) as create_context:

                response = self.client.post(
                    "/doctor/sessions/20/camera/start"
                )

        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.json["success"])
        self.assertEqual(
            response.json["context_token"],
            "test-context-token",
        )

        load_candidates.assert_called_once_with(20, 10)

        create_context.assert_called_once_with(
            context=context,
            doctor_id=10,
            session_id=20,
        )

    def test_start_camera_error_responses(self):

        cases = [
            (SessionNotFoundError, 404),
            (SessionAccessError, 403),
            (SessionClosedError, 409),
            (NoRecognitionCandidatesError, 409),
            (FaceRecognitionServiceError, 500),
        ]

        for error_class, expected_status in cases:
            with self.subTest(error=error_class.__name__):

                with patch(
                    "routes.doctor.load_session_candidates",
                    side_effect=error_class("Test error"),
                ):

                    with patch(
                        "routes.doctor.session_context_manager.create_context"
                    ) as create_context:

                        response = self.client.post(
                            "/doctor/sessions/20/camera/start"
                        )

                self.assertEqual(
                    response.status_code,
                    expected_status,
                )

                self.assertFalse(response.json["success"])
                create_context.assert_not_called()

    def test_process_frame_success(self):
        context = {
            "session_id": 20,
            "doctor_id": 10,
            "candidates": [],
            "recorded_student_ids": set(),
        }

        expected_result = {
            "session_status": "open",
            "faces_detected": 1,
            "recognized_faces": [],
            "new_attendance": 0,
            "already_present": 0,
            "unknown_faces": 1,
        }

        image_bytes = self.create_test_image()

        with patch(
            "routes.doctor.session_context_manager.use_context",
            return_value=nullcontext(context),
        ) as use_context:

            with patch(
                "routes.doctor.process_frame",
                return_value=expected_result,
            ) as process_frame:

                response = self.client.post(
                    "/doctor/sessions/20/camera/frame",
                    headers={
                        "X-Context-Token": "test-context-token",
                    },
                    data={
                        "frame": (
                            io.BytesIO(image_bytes),
                            "frame.jpg",
                        ),
                    },
                    content_type="multipart/form-data",
                )

        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.json["success"])
        self.assertEqual(
            response.json["result"],
            expected_result,
        )

        use_context.assert_called_once_with(
            "test-context-token",
            10,
            session_id=20,
        )

        process_frame.assert_called_once()

        actual_context = process_frame.call_args.args[0]
        actual_frame = process_frame.call_args.args[1]

        self.assertIs(actual_context, context)
        self.assertIsInstance(actual_frame, np.ndarray)
        self.assertEqual(actual_frame.shape, (100, 100, 3))

    def test_process_frame_without_token(self):
        response = self.client.post(
            "/doctor/sessions/20/camera/frame",
        )

        self.assertEqual(response.status_code, 400)
        self.assertFalse(response.json["success"])

    def test_process_frame_without_image(self):
        response = self.client.post(
            "/doctor/sessions/20/camera/frame",
            headers={
                "X-Context-Token": "test-context-token",
            },
        )

        self.assertEqual(response.status_code, 400)
        self.assertFalse(response.json["success"])

    def test_process_frame_with_invalid_image(self):
        response = self.client.post(
            "/doctor/sessions/20/camera/frame",
            headers={
                "X-Context-Token": "test-context-token",
            },
            data={
                "frame": (
                    io.BytesIO(b"this is not an image"),
                    "invalid.jpg",
                ),
            },
            content_type="multipart/form-data",
        )

        self.assertEqual(response.status_code, 400)
        self.assertFalse(response.json["success"])

    def test_stop_camera_success(self):
        with patch(
            "routes.doctor.session_context_manager.stop_context",
            return_value=True,
        ) as stop_context:

            response = self.client.post(
                "/doctor/sessions/20/camera/stop",
                headers={
                    "X-Context-Token": "test-context-token",
                },
            )

        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.json["success"])

        stop_context.assert_called_once_with(
            "test-context-token",
            10,
        )

    def test_stop_camera_without_token(self):
        with patch(
            "routes.doctor.session_context_manager.stop_context",
        ) as stop_context:

            response = self.client.post(
                "/doctor/sessions/20/camera/stop",
            )

        self.assertEqual(response.status_code, 400)
        stop_context.assert_not_called()

    def test_stop_camera_unknown_token(self):
        with patch(
            "routes.doctor.session_context_manager.stop_context",
            return_value=False,
        ):

            response = self.client.post(
                "/doctor/sessions/20/camera/stop",
                headers={
                    "X-Context-Token": "unknown-token",
                },
            )

        self.assertEqual(response.status_code, 404)

    def test_stop_camera_wrong_owner(self):
        with patch(
            "routes.doctor.session_context_manager.stop_context",
            side_effect=ContextAccessError("Access denied"),
        ):

            response = self.client.post(
                "/doctor/sessions/20/camera/stop",
                headers={
                    "X-Context-Token": "another-doctor-token",
                },
            )

        self.assertEqual(response.status_code, 403)
if __name__ == "__main__":
    unittest.main()