"""Student face enrollment service.

Handles temporary face capture, embedding extraction,
and saving the final face embedding without storing images.
"""

import time

import numpy as np

import database as db

from face_engine import (
    FACE_ENGINE_LOCK,
    get_engine,
)

from services.enrollment_context_manager import (
    enrollment_context_manager,
)


SAMPLES_PER_STUDENT = 15
CAPTURE_COOLDOWN = 0.3
EMBEDDING_SHAPE = (1, 128)


class EnrollmentServiceError(Exception):
    """Base exception for face enrollment service errors."""


class StudentNotFoundError(EnrollmentServiceError):
    """Raised when the requested student does not exist."""


class StudentInactiveError(EnrollmentServiceError):
    """Raised when the requested student is inactive."""


class InvalidEnrollmentFrameError(EnrollmentServiceError):
    """Raised when the supplied camera frame is invalid."""


class InvalidEmbeddingError(EnrollmentServiceError):
    """Raised when the extracted embedding is invalid."""


def start_enrollment(admin_id, student_id):
    """Start a new face enrollment process for a student."""

    student = db.get_student_by_id(student_id)

    if student is None:
        raise StudentNotFoundError("لم يتم العثور على الطالب.")

    if not student["is_active"]:
        raise StudentInactiveError("لا يمكن تسجيل بصمة طالب غير نشط.")

    token = enrollment_context_manager.create_context(
        admin_id,
        student_id,
    )

    return {
        "token": token,
        "student_id": student_id,
        "samples_collected": 0,
        "samples_required": SAMPLES_PER_STUDENT,
        "status": "capturing",
    }


def _extract_embedding(frame):
    """Detect the largest face and extract its embedding."""

    with FACE_ENGINE_LOCK:
        engine = get_engine()

        faces = engine.detect_faces(frame)

        if faces is None or len(faces) == 0:
            return None

        face = engine.largest_face(faces)

        if face is None:
            return None

        embedding = engine.embed(frame, face)

    try:
        embedding = np.asarray(embedding, dtype=np.float32)
    except (TypeError, ValueError) as error:
        raise InvalidEmbeddingError(
            "تعذر تحويل البصمة المستخرجة إلى صيغة رقمية صحيحة."
        ) from error

    if embedding.shape != EMBEDDING_SHAPE:
        raise InvalidEmbeddingError(
            "شكل البصمة المستخرجة غير صحيح."
        )

    if not np.isfinite(embedding).all():
        raise InvalidEmbeddingError(
            "البصمة المستخرجة تحتوي على قيم غير صالحة."
        )

    return embedding.copy()


def _build_final_embedding(embeddings):
    """Calculate and validate the average face embedding."""

    if len(embeddings) != SAMPLES_PER_STUDENT:
        raise InvalidEmbeddingError(
            "عدد عينات البصمة غير مكتمل."
        )

    try:
        samples = np.vstack(embeddings)
    except (TypeError, ValueError) as error:
        raise InvalidEmbeddingError(
            "تعذر تجميع عينات البصمة."
        ) from error

    expected_shape = (SAMPLES_PER_STUDENT, EMBEDDING_SHAPE[1])

    if samples.shape != expected_shape:
        raise InvalidEmbeddingError(
            "أبعاد عينات البصمة غير صحيحة."
        )

    if not np.isfinite(samples).all():
        raise InvalidEmbeddingError(
            "عينات البصمة تحتوي على قيم غير صالحة."
        )

    average_embedding = np.mean(
        samples,
        axis=0,
        keepdims=True,
    ).astype(np.float32)

    if average_embedding.shape != EMBEDDING_SHAPE:
        raise InvalidEmbeddingError(
            "أبعاد متوسط البصمة غير صحيحة."
        )

    if not np.isfinite(average_embedding).all():
        raise InvalidEmbeddingError(
            "متوسط البصمة يحتوي على قيم غير صالحة."
        )

    return average_embedding.tobytes()


def _validate_frame(frame):
    """Validate a decoded camera frame."""

    if not isinstance(frame, np.ndarray) or frame.size == 0:
        raise InvalidEnrollmentFrameError(
            "إطار الكاميرا غير صالح."
        )

    if frame.ndim != 3 or frame.shape[2] != 3:
        raise InvalidEnrollmentFrameError(
            "صيغة إطار الكاميرا غير مدعومة."
        )


def _finish_failed_enrollment(token, admin_id):
    """Close a failed finalization without masking the original error."""

    try:
        enrollment_context_manager.finish_context(
            token,
            admin_id,
            status="failed",
        )
    except Exception:
        pass


def process_enrollment_frame(
    token,
    admin_id,
    student_id,
    frame,
):
    """Process one camera frame during student enrollment."""

    _validate_frame(frame)

    finalization_started = False
    final_embedding_bytes = None
    response = None

    try:
        with enrollment_context_manager.use_context(
            token,
            admin_id,
            student_id,
        ) as entry:

            samples_collected = len(entry.embeddings)

            # Collect a new sample only while fewer than 15 exist.
            if samples_collected < SAMPLES_PER_STUDENT:

                current_time = time.monotonic()

                if entry.last_sample_at is not None:
                    elapsed = current_time - entry.last_sample_at

                    if elapsed <= CAPTURE_COOLDOWN:
                        return {
                            "status": "capturing",
                            "sample_accepted": False,
                            "face_detected": None,
                            "samples_collected": samples_collected,
                            "samples_required": SAMPLES_PER_STUDENT,
                        }

                embedding = _extract_embedding(frame)

                if embedding is None:
                    return {
                        "status": "capturing",
                        "sample_accepted": False,
                        "face_detected": False,
                        "samples_collected": samples_collected,
                        "samples_required": SAMPLES_PER_STUDENT,
                    }

                entry.embeddings.append(embedding)
                entry.last_sample_at = current_time

                samples_collected = len(entry.embeddings)

                if samples_collected < SAMPLES_PER_STUDENT:
                    return {
                        "status": "capturing",
                        "sample_accepted": True,
                        "face_detected": True,
                        "samples_collected": samples_collected,
                        "samples_required": SAMPLES_PER_STUDENT,
                    }

            # Whether the 15th sample was collected now or already exists,
            # use the same finalization path.
            should_finalize = enrollment_context_manager.begin_finalization(
                token,
                admin_id,
                student_id,
            )

            if not should_finalize:
                response = {
                    "status": "finalizing",
                    "sample_accepted": False,
                    "samples_collected": samples_collected,
                    "samples_required": SAMPLES_PER_STUDENT,
                }
            else:
                finalization_started = True

                final_embedding_bytes = _build_final_embedding(
                    entry.embeddings
                )

        # Database operations happen outside the Face Engine lock
        # and outside the enrollment context processing lock.
        if final_embedding_bytes is not None:

            db.update_face_embedding(
                admin_id,
                student_id,
                final_embedding_bytes,
            )

            enrollment_context_manager.finish_context(
                token,
                admin_id,
                status="completed",
            )

            return {
                "status": "completed",
                "sample_accepted": True,
                "face_detected": True,
                "samples_collected": SAMPLES_PER_STUDENT,
                "samples_required": SAMPLES_PER_STUDENT,
            }

        return response

    except Exception:
        if finalization_started:
            _finish_failed_enrollment(token, admin_id)

        raise


def cancel_enrollment(token, admin_id, student_id):
    """Cancel an active enrollment process."""

    return enrollment_context_manager.cancel_context(
        token,
        admin_id,
        student_id,
    )