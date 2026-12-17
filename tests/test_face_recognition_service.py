"""اختبارات خدمة التعرف باستخدام mocks فقط، دون كاميرا أو قاعدة حقيقية."""

import unittest
from contextlib import contextmanager
from unittest.mock import Mock, patch

import numpy as np

import database
from services import face_recognition_service as service


def _embedding(value):
    return np.full((1, 128), value, dtype=np.float32)


def _candidate(student_id, value):
    return {
        "student_id": student_id,
        "student_name": f"Student {student_id}",
        "roll_no": f"R{student_id}",
        "embedding": _embedding(value),
    }


def _context(*candidates, recorded=None):
    return {
        "session_id": 11,
        "doctor_id": 5,
        "course_id": 3,
        "candidates": list(candidates),
        "recorded_student_ids": set(recorded or ()),
    }


class LoadSessionCandidatesTests(unittest.TestCase):
    def setUp(self):
        self.session = {
            "id": 11,
            "course_id": 3,
            "created_by": 5,
            "status": "open",
        }
        self.session_patcher = patch.object(
            service.db, "get_session_by_id", return_value=self.session
        )
        self.sessions_patcher = patch.object(
            service.db,
            "get_course_sessions",
            return_value=[{"id": 11, "status": "open"}],
        )
        self.candidates_patcher = patch.object(
            service.db, "get_session_students_with_embeddings", return_value=[]
        )
        self.roster_patcher = patch.object(
            service.db, "get_session_roster", return_value=[]
        )
        self.get_session = self.session_patcher.start()
        self.get_course_sessions = self.sessions_patcher.start()
        self.get_candidates = self.candidates_patcher.start()
        self.get_roster = self.roster_patcher.start()
        self.addCleanup(patch.stopall)

    def test_loads_candidates_for_accessible_session(self):
        blob = _embedding(1).tobytes()
        self.get_candidates.return_value = [
            {"id": 21, "name": "A", "roll_no": "R21", "embedding": blob}
        ]
        context = service.load_session_candidates(11, 5)
        self.assertEqual(context["session_id"], 11)
        self.assertEqual(context["doctor_id"], 5)
        self.assertEqual(context["course_id"], 3)
        self.assertEqual(context["candidates"][0]["embedding"].shape, (1, 128))
        self.assertEqual(context["candidates"][0]["embedding"].dtype, np.float32)
        self.get_course_sessions.assert_called_with(3, doctor_id=5)

    def test_rejects_missing_session(self):
        self.get_session.return_value = None
        with self.assertRaises(service.SessionNotFoundError):
            service.load_session_candidates(11, 5)

    def test_rejects_closed_session(self):
        self.session["status"] = "closed"
        with self.assertRaises(service.SessionClosedError):
            service.load_session_candidates(11, 5)

    def test_rejects_doctor_without_access(self):
        self.get_course_sessions.return_value = []
        with self.assertRaises(service.SessionAccessError):
            service.load_session_candidates(11, 5)

    def test_requires_doctor_id(self):
        with self.assertRaises(service.SessionAccessError):
            service.load_session_candidates(11, None)
        self.get_course_sessions.assert_not_called()

    def test_excludes_students_without_embeddings(self):
        self.get_candidates.return_value = [
            {"id": 20, "name": "No face", "roll_no": "R20", "embedding": None},
            {"id": 21, "name": "Has face", "roll_no": "R21", "embedding": _embedding(1).tobytes()},
        ]
        context = service.load_session_candidates(11, 5)
        self.assertEqual([item["student_id"] for item in context["candidates"]], [21])

    def test_rejects_corrupt_embedding_blob(self):
        self.get_candidates.return_value = [
            {"id": 21, "name": "A", "roll_no": "R21", "embedding": b"bad"}
        ]
        with self.assertRaisesRegex(service.InvalidEmbeddingError, "student 21"):
            service.load_session_candidates(11, 5)

    def test_rejects_non_finite_embedding_values(self):
        blob = _embedding(np.nan).tobytes()
        self.get_candidates.return_value = [
            {"id": 21, "name": "A", "roll_no": "R21", "embedding": blob}
        ]
        with self.assertRaisesRegex(service.InvalidEmbeddingError, "finite"):
            service.load_session_candidates(11, 5)

    def test_rejects_empty_candidate_list(self):
        with self.assertRaises(service.NoRecognitionCandidatesError):
            service.load_session_candidates(11, 5)

    def test_loads_recorded_students_from_roster_status(self):
        self.get_candidates.return_value = [
            {"id": 21, "name": "A", "roll_no": "R21", "embedding": _embedding(1).tobytes()}
        ]
        self.get_roster.return_value = [
            {"id": 21, "attendance_status": "present"},
            {"id": 22, "attendance_status": "absent"},
        ]
        context = service.load_session_candidates(11, 5)
        self.assertEqual(context["recorded_student_ids"], {21})


class ProcessFrameTests(unittest.TestCase):
    def setUp(self):
        self.context = _context(_candidate(21, 1))
        self.frame = np.ones((16, 16, 3), dtype=np.uint8)
        self.open_session = {
            "id": 11,
            "course_id": 3,
            "created_by": 5,
            "status": "open",
        }
        self.session_patcher = patch.object(
            service.db, "get_session_by_id", return_value=self.open_session
        )
        self.access_patcher = patch.object(
            service.db,
            "get_course_sessions",
            return_value=[{"id": 11, "status": "open"}],
        )
        self.mark_patcher = patch.object(service.db, "mark_attendance", return_value=True)
        self.engine = Mock()
        self.engine.detect_faces.return_value = [1]
        self.engine.embed.side_effect = lambda _frame, face: _embedding(face)
        self.engine.cosine_score.side_effect = lambda query, candidate: (
            0.9 if query[0, 0] == candidate[0, 0] else 0.1
        )
        self.engine_patcher = patch.object(service, "get_engine", return_value=self.engine)
        self.get_session = self.session_patcher.start()
        self.get_course_sessions = self.access_patcher.start()
        self.mark_attendance = self.mark_patcher.start()
        self.engine_patcher.start()
        self.addCleanup(patch.stopall)

    def test_rejects_invalid_frame(self):
        with self.assertRaises(service.InvalidFrameError):
            service.process_frame(self.context, np.array([]))

    def test_recognizes_and_records_matching_face(self):
        result = service.process_frame(self.context, self.frame)
        self.mark_attendance.assert_called_once_with(11, 21, 0.9)
        self.assertEqual(result["new_attendance"], 1)
        self.assertEqual(result["recognized_faces"][0]["attendance_status"], "recorded")

    def test_does_not_record_student_already_present(self):
        self.context["recorded_student_ids"].add(21)
        result = service.process_frame(self.context, self.frame)
        self.mark_attendance.assert_not_called()
        self.assertEqual(result["already_present"], 1)
        self.assertEqual(result["recognized_faces"][0]["attendance_status"], "already_present")

    def test_handles_false_attendance_write_when_student_is_already_present(self):
        self.mark_attendance.return_value = False

        with patch.object(
            service.db,
            "get_session_roster",
            return_value=[
                {"id": 21, "attendance_status": "present"},
            ],
        ) as get_roster:
            result = service.process_frame(self.context, self.frame)

        get_roster.assert_called_once_with(11)
        self.assertEqual(result["already_present"], 1)
        self.assertEqual(result["new_attendance"], 0)
        self.assertIn(21, self.context["recorded_student_ids"])
        self.assertEqual(
            result["recognized_faces"][0]["attendance_status"],
            "already_present",
        )

    def test_raises_error_when_attendance_write_fails_without_existing_record(self):
        self.mark_attendance.return_value = False

        with patch.object(
            service.db,
            "get_session_roster",
            return_value=[
                {"id": 21, "attendance_status": "absent"},
            ],
        ):
            with self.assertRaises(service.FaceRecognitionServiceError):
                service.process_frame(self.context, self.frame)

        self.assertNotIn(21, self.context["recorded_student_ids"])

    def test_counts_unknown_face(self):
        self.engine.cosine_score.side_effect = None
        self.engine.cosine_score.return_value = 0.2
        result = service.process_frame(self.context, self.frame)
        self.assertEqual(result["unknown_faces"], 1)
        self.assertEqual(result["recognized_faces"], [])
        self.mark_attendance.assert_not_called()

    def test_processes_multiple_faces(self):
        self.context["candidates"] = [_candidate(21, 1), _candidate(22, 2)]
        self.engine.detect_faces.return_value = [1, 2]
        result = service.process_frame(self.context, self.frame)
        self.assertEqual(result["faces_detected"], 2)
        self.assertEqual([item["student_id"] for item in result["recognized_faces"]], [21, 22])
        self.assertEqual(self.mark_attendance.call_count, 2)

    def test_does_not_record_same_student_twice_in_one_frame(self):
        self.engine.detect_faces.return_value = [1, 1]
        result = service.process_frame(self.context, self.frame)
        self.assertEqual(self.mark_attendance.call_count, 1)
        self.assertEqual(result["new_attendance"], 1)
        self.assertEqual(result["already_present"], 1)

    def test_rejects_closed_session_before_processing(self):
        self.open_session["status"] = "closed"
        with self.assertRaises(service.SessionClosedError):
            service.process_frame(self.context, self.frame)
        self.engine.detect_faces.assert_not_called()

    def test_stops_when_session_closes_during_attendance_write(self):
        closed_session = dict(self.open_session, status="closed")
        self.get_session.side_effect = [self.open_session, closed_session]
        self.mark_attendance.return_value = False
        result = service.process_frame(self.context, self.frame)
        self.assertEqual(result["session_status"], "closed")
        self.assertEqual(result["recognized_faces"][0]["attendance_status"], "session_closed")


class MarkAttendanceTransactionTests(unittest.TestCase):
    def test_begin_immediate_precedes_session_status_query(self):
        statements = []

        class Cursor:
            def __init__(self, row=None, rowcount=0):
                self.row = row
                self.rowcount = rowcount

            def fetchone(self):
                return self.row

        class Connection:
            def execute(self, statement, _params=()):
                normalized = " ".join(statement.split())
                statements.append(normalized)
                if normalized == "SELECT id, status FROM sessions WHERE id = ?":
                    return Cursor({"id": 11, "status": "open"})
                if normalized.startswith("SELECT 1 FROM session_enrollments"):
                    return Cursor({"1": 1})
                if normalized.startswith("INSERT INTO attendance"):
                    return Cursor(rowcount=1)
                return Cursor()

        connection = Connection()

        @contextmanager
        def fake_connection():
            yield connection

        with patch.object(database, "get_connection", fake_connection):
            inserted = database.mark_attendance(11, 21, 0.9)

        self.assertTrue(inserted)
        self.assertEqual(statements[0], "BEGIN IMMEDIATE")
        status_query_index = next(
            index for index, statement in enumerate(statements)
            if statement == "SELECT id, status FROM sessions WHERE id = ?"
        )
        self.assertLess(statements.index("BEGIN IMMEDIATE"), status_query_index)


if __name__ == "__main__":
    unittest.main()
