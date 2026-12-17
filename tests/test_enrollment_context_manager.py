"""اختبارات مدير سياقات تسجيل بصمة الطلاب."""

import threading
import unittest

from unittest.mock import patch

from services.enrollment_context_manager import (
    EnrollmentContextAccessError,
    EnrollmentContextFinalizingError,
    EnrollmentContextNotFoundError,
    EnrollmentContextManager,
    StudentEnrollmentConflictError,
)


class TestEnrollmentContextManager(unittest.TestCase):

    def setUp(self):
        # لا نشغل عامل التنظيف التلقائي أثناء الاختبارات.
        self.manager = EnrollmentContextManager(
            ttl_seconds=300,
            cleanup_interval=30,
            auto_start_cleanup_worker=False,
        )

        self.admin_id = 10
        self.student_id = 20

    def create_context(self):
        return self.manager.create_context(
            admin_id=self.admin_id,
            student_id=self.student_id,
        )

    def test_create_context_returns_token(self):
        token = self.create_context()

        self.assertIsInstance(token, str)
        self.assertGreater(len(token), 20)

        self.assertEqual(
            self.manager.get_active_context_count(),
            1,
        )

    def test_use_context_returns_original_entry(self):
        token = self.create_context()

        with self.manager.use_context(
            token,
            admin_id=self.admin_id,
            student_id=self.student_id,
        ) as entry:

            self.assertEqual(entry.admin_id, self.admin_id)
            self.assertEqual(entry.student_id, self.student_id)
            self.assertEqual(entry.status, "capturing")
            self.assertEqual(entry.embeddings, [])

    def test_rejects_wrong_admin(self):
        token = self.create_context()

        with self.assertRaises(EnrollmentContextAccessError):
            with self.manager.use_context(
                token,
                admin_id=99,
                student_id=self.student_id,
            ):
                pass

    def test_rejects_wrong_student(self):
        token = self.create_context()

        with self.assertRaises(EnrollmentContextAccessError):
            with self.manager.use_context(
                token,
                admin_id=self.admin_id,
                student_id=99,
            ):
                pass

    def test_rejects_invalid_ids(self):
        invalid_values = [0, -1, True, 1.5, "10"]

        for invalid_value in invalid_values:
            with self.subTest(value=invalid_value):
                with self.assertRaises(ValueError):
                    self.manager.create_context(
                        admin_id=invalid_value,
                        student_id=self.student_id,
                    )

                with self.assertRaises(ValueError):
                    self.manager.create_context(
                        admin_id=self.admin_id,
                        student_id=invalid_value,
                    )

    def test_rejects_duplicate_student_enrollment(self):
        self.create_context()

        with self.assertRaises(StudentEnrollmentConflictError):
            self.manager.create_context(
                admin_id=self.admin_id,
                student_id=self.student_id,
            )

    def test_different_students_can_have_separate_contexts(self):
        first_token = self.create_context()

        second_token = self.manager.create_context(
            admin_id=self.admin_id,
            student_id=30,
        )

        self.assertNotEqual(first_token, second_token)

        self.assertEqual(
            self.manager.get_active_context_count(),
            2,
        )

    def test_finish_context_removes_context_and_releases_student(self):
        token = self.create_context()

        result = self.manager.finish_context(
            token,
            self.admin_id,
            status="completed",
        )

        self.assertTrue(result)

        self.assertEqual(
            self.manager.get_active_context_count(),
            0,
        )

        new_token = self.manager.create_context(
            admin_id=self.admin_id,
            student_id=self.student_id,
        )

        self.assertIsInstance(new_token, str)

    def test_cancel_context_removes_context_and_releases_student(self):
        token = self.create_context()

        result = self.manager.cancel_context(
            token,
            self.admin_id,
            self.student_id,
        )

        self.assertTrue(result)

        self.assertEqual(
            self.manager.get_active_context_count(),
            0,
        )

        new_token = self.manager.create_context(
            admin_id=self.admin_id,
            student_id=self.student_id,
        )

        self.assertIsInstance(new_token, str)

    def test_cancel_context_rejects_wrong_student(self):
        token = self.create_context()

        with self.assertRaises(EnrollmentContextAccessError):
            self.manager.cancel_context(
                token,
                self.admin_id,
                student_id=99,
            )

        # يجب أن يظل السياق الأصلي سليمًا.
        self.assertEqual(
            self.manager.get_active_context_count(),
            1,
        )

        with self.manager.use_context(
            token,
            self.admin_id,
            self.student_id,
        ):
            pass

    def test_finishing_unknown_context_returns_false(self):
        result = self.manager.finish_context(
            "unknown-token",
            self.admin_id,
        )

        self.assertFalse(result)

    def test_rejects_invalid_finish_status(self):
        token = self.create_context()

        with self.assertRaises(ValueError):
            self.manager.finish_context(
                token,
                self.admin_id,
                status="invalid",
            )

        self.assertEqual(
            self.manager.get_active_context_count(),
            1,
        )

    def test_expired_context_is_removed(self):
        current_time = [100.0]

        with patch(
            "services.enrollment_context_manager.time.monotonic",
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

            with self.assertRaises(EnrollmentContextNotFoundError):
                with self.manager.use_context(
                    token,
                    self.admin_id,
                    self.student_id,
                ):
                    pass

            new_token = self.manager.create_context(
                admin_id=self.admin_id,
                student_id=self.student_id,
            )

            self.assertIsInstance(new_token, str)

    def test_active_context_is_not_removed_during_cleanup(self):
        current_time = [100.0]

        with patch(
            "services.enrollment_context_manager.time.monotonic",
            side_effect=lambda: current_time[0],
        ):
            token = self.create_context()

            active_context = self.manager.use_context(
                token,
                self.admin_id,
                self.student_id,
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

            current_time[0] = 702.0

            removed = self.manager.cleanup_expired()

            self.assertEqual(removed, 1)

    def test_cancel_waits_for_active_request(self):
        token = self.create_context()

        request_started = threading.Event()
        release_request = threading.Event()
        cancel_started = threading.Event()
        cancel_completed = threading.Event()

        thread_errors = []

        def active_request():
            try:
                with self.manager.use_context(
                    token,
                    self.admin_id,
                    self.student_id,
                ):
                    request_started.set()

                    if not release_request.wait(timeout=5):
                        raise TimeoutError(
                            "Active request was not released."
                        )

            except Exception as exc:
                thread_errors.append(exc)

        def cancel_request():
            try:
                cancel_started.set()

                self.manager.cancel_context(
                    token,
                    self.admin_id,
                    self.student_id,
                )

            except Exception as exc:
                thread_errors.append(exc)

            finally:
                cancel_completed.set()

        request_thread = threading.Thread(target=active_request)
        request_thread.start()

        self.assertTrue(request_started.wait(timeout=2))

        cancel_thread = threading.Thread(target=cancel_request)
        cancel_thread.start()

        self.assertTrue(cancel_started.wait(timeout=2))

        try:
            removal_detected = False

            for _ in range(100):
                if self.manager.get_active_context_count() == 0:
                    removal_detected = True
                    break

                threading.Event().wait(0.01)

            self.assertTrue(removal_detected)

            with self.assertRaises(StudentEnrollmentConflictError):
                self.manager.create_context(
                    admin_id=self.admin_id,
                    student_id=self.student_id,
                )

            self.assertFalse(cancel_completed.is_set())

        finally:
            release_request.set()

        request_thread.join(timeout=3)
        cancel_thread.join(timeout=3)

        self.assertFalse(request_thread.is_alive())
        self.assertFalse(cancel_thread.is_alive())

        self.assertTrue(cancel_completed.is_set())
        self.assertEqual(thread_errors, [])

        new_token = self.manager.create_context(
            admin_id=self.admin_id,
            student_id=self.student_id,
        )

        self.assertIsInstance(new_token, str)

    def test_requests_in_same_context_are_serialized(self):
        token = self.create_context()

        first_started = threading.Event()
        release_first = threading.Event()
        second_started = threading.Event()

        thread_errors = []

        def first_request():
            try:
                with self.manager.use_context(
                    token,
                    self.admin_id,
                    self.student_id,
                ):
                    first_started.set()

                    if not release_first.wait(timeout=5):
                        raise TimeoutError(
                            "First request was not released."
                        )

            except Exception as exc:
                thread_errors.append(exc)

        def second_request():
            try:
                with self.manager.use_context(
                    token,
                    self.admin_id,
                    self.student_id,
                ):
                    second_started.set()

            except Exception as exc:
                thread_errors.append(exc)

        first_thread = threading.Thread(target=first_request)
        first_thread.start()

        self.assertTrue(first_started.wait(timeout=2))

        second_thread = threading.Thread(target=second_request)
        second_thread.start()

        try:
            self.assertFalse(second_started.wait(timeout=0.2))

        finally:
            release_first.set()

        first_thread.join(timeout=3)
        second_thread.join(timeout=3)

        self.assertFalse(first_thread.is_alive())
        self.assertFalse(second_thread.is_alive())

        self.assertTrue(second_started.is_set())
        self.assertEqual(thread_errors, [])

    def test_begin_finalization_changes_status(self):
        token = self.create_context()

        with self.manager.use_context(
            token,
            self.admin_id,
            self.student_id,
        ) as entry:

            result = self.manager.begin_finalization(
                token,
                self.admin_id,
                self.student_id,
            )

            self.assertTrue(result)
            self.assertEqual(entry.status, "finalizing")

        result = self.manager.finish_context(
            token,
            self.admin_id,
            status="completed",
        )

        self.assertTrue(result)
        self.assertEqual(
            self.manager.get_active_context_count(),
            0,
        )

    def test_finalizing_context_rejects_new_frames(self):
        token = self.create_context()

        with self.manager.use_context(
            token,
            self.admin_id,
            self.student_id,
        ):
            self.manager.begin_finalization(
                token,
                self.admin_id,
                self.student_id,
            )

        with self.assertRaises(EnrollmentContextNotFoundError):
            with self.manager.use_context(
                token,
                self.admin_id,
                self.student_id,
            ):
                pass

        self.manager.finish_context(
            token,
            self.admin_id,
            status="completed",
        )

    def test_finalizing_context_cannot_be_cancelled(self):
        token = self.create_context()

        with self.manager.use_context(
            token,
            self.admin_id,
            self.student_id,
        ):
            self.manager.begin_finalization(
                token,
                self.admin_id,
                self.student_id,
            )

        with self.assertRaises(EnrollmentContextFinalizingError):
            self.manager.cancel_context(
                token,
                self.admin_id,
                self.student_id,
            )

        self.assertEqual(
            self.manager.get_active_context_count(),
            1,
        )

        with self.assertRaises(StudentEnrollmentConflictError):
            self.manager.create_context(
                admin_id=self.admin_id,
                student_id=self.student_id,
            )

        result = self.manager.finish_context(
            token,
            self.admin_id,
            status="completed",
        )

        self.assertTrue(result)

        new_token = self.manager.create_context(
            admin_id=self.admin_id,
            student_id=self.student_id,
        )

        self.assertIsInstance(new_token, str)

    def test_finalizing_context_can_finish_as_failed(self):
        token = self.create_context()

        with self.manager.use_context(
            token,
            self.admin_id,
            self.student_id,
        ):
            self.manager.begin_finalization(
                token,
                self.admin_id,
                self.student_id,
            )

        result = self.manager.finish_context(
            token,
            self.admin_id,
            status="failed",
        )

        self.assertTrue(result)

        self.assertEqual(
            self.manager.get_active_context_count(),
            0,
        )

    def test_begin_finalization_rejects_wrong_admin(self):
        token = self.create_context()

        with self.manager.use_context(
            token,
            self.admin_id,
            self.student_id,
        ):
            with self.assertRaises(EnrollmentContextAccessError):
                self.manager.begin_finalization(
                    token,
                    admin_id=99,
                    student_id=self.student_id,
                )

    def test_begin_finalization_rejects_wrong_student(self):
        token = self.create_context()

        with self.manager.use_context(
            token,
            self.admin_id,
            self.student_id,
        ):
            with self.assertRaises(EnrollmentContextAccessError):
                self.manager.begin_finalization(
                    token,
                    admin_id=self.admin_id,
                    student_id=99,
                )

    def test_begin_finalization_requires_active_request(self):
        token = self.create_context()

        with self.assertRaises(RuntimeError):
            self.manager.begin_finalization(
                token,
                self.admin_id,
                self.student_id,
            )

    def test_begin_finalization_is_idempotent(self):
        token = self.create_context()

        with self.manager.use_context(
            token,
            self.admin_id,
            self.student_id,
        ):
            first_result = self.manager.begin_finalization(
                token,
                self.admin_id,
                self.student_id,
            )

            second_result = self.manager.begin_finalization(
                token,
                self.admin_id,
                self.student_id,
            )

            self.assertTrue(first_result)
            self.assertFalse(second_result)

        self.manager.finish_context(
            token,
            self.admin_id,
            status="completed",
        )


if __name__ == "__main__":
    unittest.main()