"""Tests for the student face enrollment service."""

from contextlib import contextmanager
from types import SimpleNamespace

import numpy as np
import pytest

from services import enrollment_service as service


class FakeEnrollmentManager:
    """Isolated enrollment context manager for service tests."""

    def __init__(self):
        self.entry = SimpleNamespace(
            embeddings=[],
            last_sample_at=None,
        )
        self.status = "capturing"
        self.finished_status = None
        self.token = "test-token"

    def create_context(self, admin_id, student_id):
        return self.token

    @contextmanager
    def use_context(self, token, admin_id, student_id):
        if token != self.token:
            raise ValueError("Invalid token")

        if self.status != "capturing":
            raise RuntimeError("Context is not capturing")

        yield self.entry

    def begin_finalization(self, token, admin_id, student_id):
        if self.status == "finalizing":
            return False

        self.status = "finalizing"
        return True

    def finish_context(self, token, admin_id, status="completed"):
        self.finished_status = status
        self.status = status
        return True

    def cancel_context(self, token, admin_id, student_id):
        if token != self.token:
            raise ValueError("Invalid token")

        if student_id != 10:
            raise PermissionError("Wrong student")

        if self.status == "finalizing":
            return False

        self.status = "cancelled"
        self.finished_status = "cancelled"
        return True


class FakeFaceEngine:
    """Fake YuNet/SFace engine."""

    def __init__(self, embedding=None, faces=None):
        self.embedding = (
            np.ones((1, 128), dtype=np.float32)
            if embedding is None
            else embedding
        )

        self.faces = (
            np.array(
                [
                    [10, 10, 20, 20] + [0] * 10 + [0.99],
                ],
                dtype=np.float32,
            )
            if faces is None
            else faces
        )

        self.detect_calls = 0
        self.embed_calls = 0
        self.last_face = None

    def detect_faces(self, frame):
        self.detect_calls += 1
        return self.faces

    def embed(self, frame, face):
        self.embed_calls += 1
        self.last_face = face
        return self.embedding

    @staticmethod
    def largest_face(faces):
        if faces is None or len(faces) == 0:
            return None

        return max(faces, key=lambda face: face[2] * face[3])


@pytest.fixture
def manager(monkeypatch):
    fake = FakeEnrollmentManager()
    monkeypatch.setattr(service, "enrollment_context_manager", fake)
    return fake


@pytest.fixture
def active_student(monkeypatch):
    student = {
        "id": 10,
        "roll_no": "TEST010",
        "name": "Test Student",
        "is_active": 1,
    }

    monkeypatch.setattr(
        service.db,
        "get_student_by_id",
        lambda student_id: student,
    )

    return student


@pytest.fixture
def fake_engine(monkeypatch):
    engine = FakeFaceEngine()

    monkeypatch.setattr(
        service,
        "get_engine",
        lambda: engine,
    )

    return engine


@pytest.fixture
def valid_frame():
    return np.zeros((480, 640, 3), dtype=np.uint8)


def test_start_enrollment_success(manager, active_student):
    result = service.start_enrollment(1, 10)

    assert result["token"] == "test-token"
    assert result["student_id"] == 10
    assert result["samples_collected"] == 0
    assert result["samples_required"] == 15
    assert result["status"] == "capturing"


def test_start_enrollment_student_not_found(monkeypatch, manager):
    monkeypatch.setattr(
        service.db,
        "get_student_by_id",
        lambda student_id: None,
    )

    with pytest.raises(service.StudentNotFoundError):
        service.start_enrollment(1, 10)


def test_start_enrollment_rejects_inactive_student(
    monkeypatch,
    manager,
):
    monkeypatch.setattr(
        service.db,
        "get_student_by_id",
        lambda student_id: {
            "id": 10,
            "is_active": 0,
        },
    )

    with pytest.raises(service.StudentInactiveError):
        service.start_enrollment(1, 10)


def test_start_enrollment_preserves_context_conflict(
    monkeypatch,
    active_student,
):
    class ConflictError(Exception):
        pass

    def create_context(admin_id, student_id):
        raise ConflictError()

    fake_manager = FakeEnrollmentManager()
    fake_manager.create_context = create_context

    monkeypatch.setattr(
        service,
        "enrollment_context_manager",
        fake_manager,
    )

    with pytest.raises(ConflictError):
        service.start_enrollment(1, 10)


@pytest.mark.parametrize(
    "frame",
    [
        None,
        np.array([], dtype=np.uint8),
        np.zeros((480, 640), dtype=np.uint8),
        np.zeros((480, 640, 4), dtype=np.uint8),
    ],
)
def test_invalid_frames_are_rejected(
    manager,
    frame,
):
    with pytest.raises(service.InvalidEnrollmentFrameError):
        service.process_enrollment_frame(
            "test-token",
            1,
            10,
            frame,
        )


def test_no_face_does_not_accept_sample(
    manager,
    fake_engine,
    valid_frame,
):
    fake_engine.faces = np.empty((0, 15), dtype=np.float32)

    result = service.process_enrollment_frame(
        "test-token",
        1,
        10,
        valid_frame,
    )

    assert result["sample_accepted"] is False
    assert result["face_detected"] is False
    assert result["samples_collected"] == 0
    assert manager.entry.embeddings == []


def test_largest_face_is_selected(
    manager,
    fake_engine,
    valid_frame,
):
    faces = np.array(
        [
            [10, 10, 20, 20] + [0] * 10 + [0.99],
            [30, 30, 80, 80] + [0] * 10 + [0.99],
        ],
        dtype=np.float32,
    )

    fake_engine.faces = faces

    result = service.process_enrollment_frame(
        "test-token",
        1,
        10,
        valid_frame,
    )

    assert result["sample_accepted"] is True
    assert np.array_equal(fake_engine.last_face, faces[1])


def test_invalid_embedding_shape_is_rejected(
    manager,
    monkeypatch,
    valid_frame,
):
    engine = FakeFaceEngine(
        embedding=np.ones((1, 64), dtype=np.float32)
    )

    monkeypatch.setattr(
        service,
        "get_engine",
        lambda: engine,
    )

    with pytest.raises(service.InvalidEmbeddingError):
        service.process_enrollment_frame(
            "test-token",
            1,
            10,
            valid_frame,
        )


def test_non_finite_embedding_is_rejected(
    manager,
    monkeypatch,
    valid_frame,
):
    embedding = np.ones((1, 128), dtype=np.float32)
    embedding[0, 0] = np.nan

    engine = FakeFaceEngine(embedding=embedding)

    monkeypatch.setattr(
        service,
        "get_engine",
        lambda: engine,
    )

    with pytest.raises(service.InvalidEmbeddingError):
        service.process_enrollment_frame(
            "test-token",
            1,
            10,
            valid_frame,
        )


def test_cooldown_prevents_early_sample(
    manager,
    fake_engine,
    valid_frame,
    monkeypatch,
):
    times = iter([10.0, 10.2])

    monkeypatch.setattr(
        service.time,
        "monotonic",
        lambda: next(times),
    )

    first = service.process_enrollment_frame(
        "test-token",
        1,
        10,
        valid_frame,
    )

    second = service.process_enrollment_frame(
        "test-token",
        1,
        10,
        valid_frame,
    )

    assert first["sample_accepted"] is True
    assert second["sample_accepted"] is False
    assert second["samples_collected"] == 1
    assert fake_engine.embed_calls == 1


def test_fifteen_samples_complete_enrollment(
    manager,
    fake_engine,
    valid_frame,
    monkeypatch,
):
    times = iter(
        [10.0 + index * 0.31 for index in range(15)]
    )

    monkeypatch.setattr(
        service.time,
        "monotonic",
        lambda: next(times),
    )

    saved = {}

    def fake_save(admin_id, student_id, embedding_bytes):
        saved["admin_id"] = admin_id
        saved["student_id"] = student_id
        saved["embedding"] = embedding_bytes

    monkeypatch.setattr(
        service.db,
        "update_face_embedding",
        fake_save,
    )

    results = []

    for _ in range(15):
        results.append(
            service.process_enrollment_frame(
                "test-token",
                1,
                10,
                valid_frame,
            )
        )

    assert results[-1]["status"] == "completed"
    assert results[-1]["samples_collected"] == 15

    assert saved["admin_id"] == 1
    assert saved["student_id"] == 10

    saved_embedding = np.frombuffer(
        saved["embedding"],
        dtype=np.float32,
    )

    assert saved_embedding.shape == (128,)
    assert np.allclose(saved_embedding, np.ones(128))

    assert manager.finished_status == "completed"


def test_database_failure_marks_enrollment_failed(
    manager,
    fake_engine,
    valid_frame,
    monkeypatch,
):
    times = iter(
        [10.0 + index * 0.31 for index in range(15)]
    )

    monkeypatch.setattr(
        service.time,
        "monotonic",
        lambda: next(times),
    )

    def fail_save(*args, **kwargs):
        raise RuntimeError("Database failure")

    monkeypatch.setattr(
        service.db,
        "update_face_embedding",
        fail_save,
    )

    for _ in range(14):
        service.process_enrollment_frame(
            "test-token",
            1,
            10,
            valid_frame,
        )

    with pytest.raises(RuntimeError, match="Database failure"):
        service.process_enrollment_frame(
            "test-token",
            1,
            10,
            valid_frame,
        )

    assert manager.finished_status == "failed"


def test_final_embedding_failure_marks_enrollment_failed(
    manager,
    fake_engine,
    valid_frame,
    monkeypatch,
):
    times = iter(
        [10.0 + index * 0.31 for index in range(15)]
    )

    monkeypatch.setattr(
        service.time,
        "monotonic",
        lambda: next(times),
    )

    def fail_build(embeddings):
        raise service.InvalidEmbeddingError(
            "Invalid final embedding"
        )

    monkeypatch.setattr(
        service,
        "_build_final_embedding",
        fail_build,
    )

    for _ in range(14):
        service.process_enrollment_frame(
            "test-token",
            1,
            10,
            valid_frame,
        )

    with pytest.raises(service.InvalidEmbeddingError):
        service.process_enrollment_frame(
            "test-token",
            1,
            10,
            valid_frame,
        )

    assert manager.finished_status == "failed"


def test_cancel_enrollment(manager):
    result = service.cancel_enrollment(
        "test-token",
        1,
        10,
    )

    assert result is True
    assert manager.finished_status == "cancelled"


def test_cancel_enrollment_rejects_wrong_student(manager):
    with pytest.raises(PermissionError):
        service.cancel_enrollment(
            "test-token",
            1,
            99,
        )

    assert manager.finished_status is None
    assert manager.status == "capturing"


def test_cancel_is_rejected_during_finalization(manager):
    manager.status = "finalizing"

    result = service.cancel_enrollment(
        "test-token",
        1,
        10,
    )

    assert result is False