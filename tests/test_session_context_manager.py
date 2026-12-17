"""اختبارات مدير سياقات التعرف على الوجوه."""

import unittest
import threading
from unittest.mock import patch

from services.session_context_manager import (
    ContextAccessError,
    ContextNotFoundError,
    SessionContextManager,
)


class TestSessionContextManager(unittest.TestCase):

    def setUp(self):
        self.manager = SessionContextManager(ttl_seconds=300)

        self.context = {
            "candidates": [],
            "recorded_student_ids": set(),
        }

        self.doctor_id = 10
        self.session_id = 20

    def create_context(self):
        return self.manager.create_context(
            context=self.context,
            doctor_id=self.doctor_id,
            session_id=self.session_id,
        )

    def test_create_context_returns_token(self):
        token = self.create_context()

        self.assertIsInstance(token, str)
        self.assertGreater(len(token), 20)
        self.assertEqual(
            self.manager.get_active_context_count(),
            1,
        )

    def test_use_context_returns_original_context(self):
        token = self.create_context()

        with self.manager.use_context(
            token,
            self.doctor_id,
            self.session_id,
        ) as context:
            self.assertIs(context, self.context)

    def test_rejects_wrong_doctor(self):
        token = self.create_context()

        with self.assertRaises(ContextAccessError):
            with self.manager.use_context(
                token,
                doctor_id=99,
                session_id=self.session_id,
            ):
                pass

    def test_rejects_wrong_session(self):
        token = self.create_context()

        with self.assertRaises(ContextAccessError):
            with self.manager.use_context(
                token,
                doctor_id=self.doctor_id,
                session_id=99,
            ):
                pass

    def test_stop_context_removes_context(self):
        token = self.create_context()

        result = self.manager.stop_context(
            token,
            self.doctor_id,
        )

        self.assertTrue(result)
        self.assertEqual(
            self.manager.get_active_context_count(),
            0,
        )

    def test_stopping_unknown_context_returns_false(self):
        result = self.manager.stop_context(
            "unknown-token",
            self.doctor_id,
        )

        self.assertFalse(result)

    def test_expired_context_is_removed(self):
        current_time = [100.0]

        with patch(
            "services.session_context_manager.time.monotonic",
            side_effect=lambda: current_time[0],
        ):
            token = self.create_context()

            current_time[0] = 401.0

            removed = self.manager.cleanup_expired()

            self.assertEqual(removed, 1)
            self.assertEqual(
                self.manager.get_active_context_count(),
                0,
            )

            with self.assertRaises(ContextNotFoundError):
                with self.manager.use_context(
                    token,
                    self.doctor_id,
                    self.session_id,
                ):
                    pass

    def test_active_context_is_not_removed_during_cleanup(self):
        current_time = [100.0]

        with patch(
            "services.session_context_manager.time.monotonic",
            side_effect=lambda: current_time[0],
        ):
            token = self.create_context()

            active_context = self.manager.use_context(
                token,
                self.doctor_id,
                self.session_id,
            )

            active_context.__enter__()

            try:
                current_time[0] = 401.0

                removed = self.manager.cleanup_expired()

                self.assertEqual(removed, 0)
                self.assertEqual(
                    self.manager.get_active_context_count(),
                    1,
                )

            finally:
                active_context.__exit__(None, None, None)

            removed = self.manager.cleanup_expired()

            self.assertEqual(removed, 1)

    def test_stop_waits_for_active_request(self):
        token = self.create_context()

        request_started = threading.Event()
        release_request = threading.Event()
        stop_completed = threading.Event()

        def active_request():
            with self.manager.use_context(
                token,
                self.doctor_id,
                self.session_id,
            ):
                request_started.set()
                release_request.wait(timeout=3)

        def stop_request():
            self.manager.stop_context(token, self.doctor_id)
            stop_completed.set()

        request_thread = threading.Thread(target=active_request)
        request_thread.start()

        self.assertTrue(request_started.wait(timeout=2))

        stop_thread = threading.Thread(target=stop_request)
        stop_thread.start()

        try:
            self.assertFalse(stop_completed.wait(timeout=0.1))
        finally:
            release_request.set()

        request_thread.join(timeout=2)
        stop_thread.join(timeout=2)

        self.assertFalse(request_thread.is_alive())
        self.assertFalse(stop_thread.is_alive())
        self.assertTrue(stop_completed.is_set())

        with self.assertRaises(ContextNotFoundError):
            with self.manager.use_context(
                token,
                self.doctor_id,
                self.session_id,
            ):
                pass


if __name__ == "__main__":
    unittest.main()