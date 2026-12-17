"""خدمة مطابقة الوجوه وتسجيل الحضور ضمن جلسة محددة."""

import numpy as np

import database as db
from face_engine import (
    COSINE_MATCH_THRESHOLD,
    FACE_ENGINE_LOCK,
    get_engine,
)


# Kept as an alias for compatibility with existing tests or internal references.
_FACE_ENGINE_LOCK = FACE_ENGINE_LOCK

_EMBEDDING_SHAPE = (1, 128)
_EMBEDDING_BYTES = 128 * np.dtype(np.float32).itemsize


class FaceRecognitionServiceError(RuntimeError):
    """خطأ أساسي في معالجة التعرّف على الوجوه للجلسة."""


class SessionNotFoundError(FaceRecognitionServiceError):
    """الجلسة المطلوبة غير موجودة."""


class SessionAccessError(FaceRecognitionServiceError):
    """الطبيب لا يملك صلاحية الوصول إلى الجلسة."""


class SessionClosedError(FaceRecognitionServiceError):
    """الجلسة مغلقة ولا تقبل معالجة حضور جديدة."""


class InvalidEmbeddingError(FaceRecognitionServiceError):
    """بيانات بصمة طالب غير صالحة أو لا تطابق صيغة SFace."""


class NoRecognitionCandidatesError(FaceRecognitionServiceError):
    """لا يوجد في قائمة الجلسة طالب لديه بصمة وجه صالحة."""


class InvalidFrameError(FaceRecognitionServiceError):
    """الإطار المرسل ليس مصفوفة NumPy صالحة وغير فارغة."""


def _get_accessible_open_session(session_id, doctor_id):
    """يتحقق من وجود الجلسة وصلاحية الطبيب وأن الجلسة مفتوحة."""

    if doctor_id is None:
        raise SessionAccessError("A doctor ID is required to access a session.")

    session = db.get_session_by_id(session_id)

    if session is None:
        raise SessionNotFoundError(
            f"Session {session_id} does not exist."
        )

    try:
        accessible_sessions = db.get_course_sessions(
            session["course_id"],
            doctor_id=doctor_id,
        )

    except PermissionError as error:
        raise SessionAccessError(
            f"Doctor {doctor_id} cannot access session {session_id}."
        ) from error

    if not any(
        item["id"] == session_id
        for item in accessible_sessions
    ):
        raise SessionAccessError(
            f"Doctor {doctor_id} cannot access session {session_id}."
        )

    if session["status"] != "open":
        raise SessionClosedError(
            f"Session {session_id} is closed."
        )

    return session


def _decode_embedding(embedding_blob, student_id):
    """يفك BLOB بصمة SFace ويتحقق من حجمه وشكله وقيمه."""

    if not isinstance(
        embedding_blob,
        (bytes, bytearray, memoryview),
    ):
        raise InvalidEmbeddingError(
            f"Invalid embedding data for student {student_id}: expected bytes."
        )

    if len(embedding_blob) != _EMBEDDING_BYTES:
        raise InvalidEmbeddingError(
            f"Invalid embedding data for student {student_id}: "
            f"expected {_EMBEDDING_BYTES} bytes, got {len(embedding_blob)}."
        )

    try:
        embedding = np.frombuffer(
            embedding_blob,
            dtype=np.float32,
        ).reshape(_EMBEDDING_SHAPE).copy()

    except (TypeError, ValueError) as error:
        raise InvalidEmbeddingError(
            f"Invalid embedding data for student {student_id}: "
            "cannot decode float32 values."
        ) from error

    if not np.isfinite(embedding).all():
        raise InvalidEmbeddingError(
            f"Invalid embedding data for student {student_id}: "
            "values must all be finite."
        )

    return embedding


def load_session_candidates(session_id, doctor_id):
    """يحمل بصمات الطلاب المسجلين في جلسة يحق للطبيب الوصول إليها."""

    session = _get_accessible_open_session(
        session_id,
        doctor_id,
    )

    candidate_rows = db.get_session_students_with_embeddings(
        session_id
    )

    roster_rows = db.get_session_roster(
        session_id
    )

    candidates = []

    for row in candidate_rows:
        embedding_blob = row["embedding"]

        if embedding_blob is None:
            continue

        student_id = row["id"]

        candidates.append({
            "student_id": student_id,
            "student_name": row["name"],
            "roll_no": row["roll_no"],
            "embedding": _decode_embedding(
                embedding_blob,
                student_id,
            ),
        })

    if not candidates:
        raise NoRecognitionCandidatesError(
            f"Session {session_id} has no students with face embeddings."
        )

    recorded_student_ids = {
        row["id"]
        for row in roster_rows
        if row["attendance_status"] == "present"
    }

    # إعادة التحقق بعد تحميل المرشحين لتفادي إنشاء سياق لجلسة أغلقت أثناء التحميل.
    session = _get_accessible_open_session(
        session_id,
        doctor_id,
    )

    return {
        "session_id": session_id,
        "doctor_id": doctor_id,
        "course_id": session["course_id"],
        "candidates": candidates,
        "recorded_student_ids": recorded_student_ids,
    }


def _validate_live_embedding(embedding):
    """يتحقق من صيغة البصمة المستخرجة من إطار الكاميرا."""

    try:
        array = np.asarray(
            embedding,
            dtype=np.float32,
        )

    except (TypeError, ValueError) as error:
        raise FaceRecognitionServiceError(
            "Face engine returned an invalid embedding."
        ) from error

    if (
        array.shape != _EMBEDDING_SHAPE
        or not np.isfinite(array).all()
    ):
        raise FaceRecognitionServiceError(
            "Face engine returned an invalid embedding shape or values."
        )

    return np.ascontiguousarray(
        array,
        dtype=np.float32,
    )


def _empty_result(session_status):
    """ينشئ نتيجة معالجة إطار دون وجوه معروفة."""

    return {
        "session_status": session_status,
        "faces_detected": 0,
        "recognized_faces": [],
        "new_attendance": 0,
        "already_present": 0,
        "unknown_faces": 0,
    }


def _recognize_faces(frame, candidates):
    """
    ينفذ عمليات FaceEngine فقط.

    يجب استدعاء هذه الدالة داخل FACE_ENGINE_LOCK.
    لا تنفذ أي عمليات قاعدة بيانات.
    """

    engine = get_engine()
    detected_faces = engine.detect_faces(frame)

    faces = (
        []
        if detected_faces is None
        else list(detected_faces)
    )

    matches = []

    for face_row in faces:
        face_embedding = _validate_live_embedding(
            engine.embed(frame, face_row)
        )

        best_candidate = None
        best_score = float("-inf")

        for candidate in candidates:
            score = float(
                engine.cosine_score(
                    face_embedding,
                    candidate["embedding"],
                )
            )

            if np.isfinite(score) and score > best_score:
                best_score = score
                best_candidate = candidate

        if (
            best_candidate is None
            or best_score < COSINE_MATCH_THRESHOLD
        ):
            matches.append(None)
            continue

        matches.append({
            "candidate": best_candidate,
            "match_score": best_score,
        })

    return len(faces), matches


def process_frame(context, frame):
    """يعالج جميع وجوه الإطار ويطابقها بطلاب الجلسة المحددة فقط."""

    if not isinstance(frame, np.ndarray) or frame.size == 0:
        raise InvalidFrameError(
            "Frame must be a non-empty NumPy array."
        )

    # عمليات التحقق من صلاحية الجلسة لا تحتاج إلى قفل FaceEngine.
    session = _get_accessible_open_session(
        context["session_id"],
        context["doctor_id"],
    )

    # القفل يحمي المحرك وعمليات الكشف والتضمين والمقارنة فقط.
    with FACE_ENGINE_LOCK:
        faces_count, matches = _recognize_faces(
            frame,
            context["candidates"],
        )

    # انتهى استخدام FaceEngine؛ عمليات قاعدة البيانات خارج القفل.
    result = _empty_result(session["status"])
    result["faces_detected"] = faces_count

    seen_student_ids = set()

    for match in matches:

        if match is None:
            result["unknown_faces"] += 1
            continue

        best_candidate = match["candidate"]
        best_score = match["match_score"]

        student_id = best_candidate["student_id"]

        if (
            student_id in seen_student_ids
            or student_id in context["recorded_student_ids"]
        ):
            attendance_status = "already_present"
            result["already_present"] += 1

        else:
            inserted = db.mark_attendance(
                context["session_id"],
                student_id,
                best_score,
            )

            if inserted:
                context["recorded_student_ids"].add(student_id)
                result["new_attendance"] += 1
                attendance_status = "recorded"

            else:
                try:
                    _get_accessible_open_session(
                        context["session_id"],
                        context["doctor_id"],
                    )

                except SessionClosedError:
                    result["session_status"] = "closed"

                    seen_student_ids.add(student_id)

                    result["recognized_faces"].append({
                        "student_id": student_id,
                        "student_name": best_candidate["student_name"],
                        "roll_no": best_candidate["roll_no"],
                        "match_score": best_score,
                        "attendance_status": "session_closed",
                    })

                    break

                # التحقق من وجود سجل حضور فعلي قبل اعتبار الطالب حاضرًا.
                roster_rows = db.get_session_roster(
                    context["session_id"]
                )

                student_roster_entry = next(
                    (
                        row
                        for row in roster_rows
                        if row["id"] == student_id
                    ),
                    None,
                )

                if (
                    student_roster_entry is None
                    or student_roster_entry["attendance_status"] != "present"
                ):
                    raise FaceRecognitionServiceError(
                        f"Attendance was not recorded for student {student_id}."
                    )

                context["recorded_student_ids"].add(student_id)
                result["already_present"] += 1
                attendance_status = "already_present"

        seen_student_ids.add(student_id)

        result["recognized_faces"].append({
            "student_id": student_id,
            "student_name": best_candidate["student_name"],
            "roll_no": best_candidate["roll_no"],
            "match_score": best_score,
            "attendance_status": attendance_status,
        })

    return result