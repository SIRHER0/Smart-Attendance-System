import unittest
from unittest.mock import patch

from application import create_app


class TestDoctorSessionPage(unittest.TestCase):

    def setUp(self):
        # Prevent database initialization during app creation.
        with patch("application.db.init_db"):
            self.app = create_app()

        self.app.config.update(
            TESTING=True,
            SECRET_KEY="test-secret",
            WTF_CSRF_ENABLED=False,
        )

        self.client = self.app.test_client()

        # Simulate an authenticated doctor.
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

    def test_open_doctor_session_page_renders_successfully(self):

        session = {
            "id": 20,
            "course_id": 5,
            "created_by": 10,
            "session_date": "2026-12-08",
            "start_time": "09:00",
            "end_time": None,
            "status": "open",
            "roster_snapshot_source": "course_enrollments",
        }

        roster = [
            {
                "id": 31,
                "roll_no": "S-31",
                "name": "Test Student",
                "attendance_status": "absent",
                "attendance_recorded_at": None,
                "match_score": None,
            }
        ]

        summary = {
            "total_students": 1,
            "present_students": 0,
            "absent_students": 1,
        }

        with patch(
            "routes.doctor.db.get_session_by_id",
            return_value=session,
        ) as mock_get_session, patch(
            "routes.doctor.db.get_course_sessions",
            return_value=[session],
        ) as mock_get_course_sessions, patch(
            "routes.doctor.db.get_session_roster",
            return_value=roster,
        ) as mock_get_roster, patch(
            "routes.doctor.db.get_attendance_summary",
            return_value=summary,
        ) as mock_get_summary:

            response = self.client.get("/doctor/sessions/20")

        html = response.get_data(as_text=True)

        # HTTP response.
        self.assertEqual(response.status_code, 200)

        # Session and student information.
        self.assertIn("Test Student", html)
        self.assertIn("S-31", html)

        # Camera interface.
        self.assertIn('id="attendance-camera"', html)
        self.assertIn('id="attendance-canvas"', html)
        self.assertIn('id="start-camera-btn"', html)
        self.assertIn('id="stop-camera-btn"', html)

        # Database methods must receive the expected session.
        mock_get_session.assert_called_once_with(20)
        mock_get_course_sessions.assert_called_once_with(
            5,
            doctor_id=10,
        )
        mock_get_roster.assert_called_once_with(20)
        mock_get_summary.assert_called_once_with(20)


if __name__ == "__main__":
    unittest.main()