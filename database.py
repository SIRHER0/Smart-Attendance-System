"""Database layer for the Smart Attendance System."""

import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
import math


DB_PATH = Path(__file__).parent / "attendance.db"
DEFAULT_MODEL_VERSION = "sface_2021dec"


# =========================================================
# Database Connection
# =========================================================

@contextmanager
def get_connection():
    """Creates a database connection and manages transactions."""

    conn = sqlite3.connect(DB_PATH)
    conn.execute("PRAGMA foreign_keys = ON")
    conn.row_factory = sqlite3.Row

    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


# =========================================================
# Internal Validation Helpers
# =========================================================

def _require_admin(conn, admin_id):
    """Ensures the requesting user is an active administrator."""

    user = conn.execute("""
        SELECT role, is_active
        FROM users
        WHERE id = ?
    """, (admin_id,)).fetchone()

    if user is None or user["role"] != "admin" or not user["is_active"]:
        raise PermissionError("Administrator permission required.")


def _require_doctor(conn, doctor_id):
    """Ensures the requesting user is an active doctor."""

    user = conn.execute("""
        SELECT role, is_active
        FROM users
        WHERE id = ?
    """, (doctor_id,)).fetchone()

    if user is None or user["role"] != "doctor" or not user["is_active"]:
        raise PermissionError("Active doctor account required.")


def _require_assigned_course(conn, doctor_id, course_id):
    """Checks whether a course is assigned to the doctor."""

    _require_doctor(conn, doctor_id)

    assignment = conn.execute("""
        SELECT 1
        FROM doctor_courses
        WHERE doctor_id = ? AND course_id = ?
    """, (doctor_id, course_id)).fetchone()

    if assignment is None:
        raise PermissionError("This course is not assigned to this doctor.")


# =========================================================
# Database Initialization
# =========================================================

def init_db():
    """Creates all database tables and indexes."""

    with get_connection() as conn:

        conn.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE NOT NULL,
                password_hash TEXT NOT NULL,
                full_name TEXT NOT NULL,
                role TEXT NOT NULL
                    CHECK(role IN ('admin', 'doctor')),
                is_active INTEGER NOT NULL DEFAULT 1
                    CHECK(is_active IN (0, 1)),
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            )
        """)

        conn.execute("""
            CREATE TABLE IF NOT EXISTS students (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                roll_no TEXT UNIQUE NOT NULL,
                name TEXT NOT NULL,
                is_active INTEGER NOT NULL DEFAULT 1
                    CHECK(is_active IN (0, 1)),
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            )
        """)

        conn.execute("""
            CREATE TABLE IF NOT EXISTS face_embeddings (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                student_id INTEGER NOT NULL,
                embedding BLOB NOT NULL,
                model_version TEXT NOT NULL,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP,

                FOREIGN KEY (student_id)
                    REFERENCES students(id),

                UNIQUE(student_id, model_version)
            )
        """)

        conn.execute("""
            CREATE TABLE IF NOT EXISTS courses (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                course_code TEXT UNIQUE NOT NULL,
                course_name TEXT NOT NULL,
                description TEXT,
                is_active INTEGER NOT NULL DEFAULT 1
                    CHECK(is_active IN (0, 1)),
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            )
        """)

        conn.execute("""
            CREATE TABLE IF NOT EXISTS doctor_courses (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                doctor_id INTEGER NOT NULL,
                course_id INTEGER NOT NULL,

                FOREIGN KEY (doctor_id)
                    REFERENCES users(id),

                FOREIGN KEY (course_id)
                    REFERENCES courses(id),

                UNIQUE(doctor_id, course_id)
            )
        """)

        conn.execute("""
            CREATE TABLE IF NOT EXISTS enrollments (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                student_id INTEGER NOT NULL,
                course_id INTEGER NOT NULL,
                enrolled_at TEXT DEFAULT CURRENT_TIMESTAMP,

                FOREIGN KEY (student_id)
                    REFERENCES students(id),

                FOREIGN KEY (course_id)
                    REFERENCES courses(id),

                UNIQUE(student_id, course_id)
            )
        """)

        conn.execute("""
            CREATE TABLE IF NOT EXISTS sessions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                course_id INTEGER NOT NULL,
                created_by INTEGER NOT NULL,
                session_date TEXT NOT NULL,
                start_time TEXT NOT NULL,
                end_time TEXT,
                status TEXT NOT NULL DEFAULT 'open'
                    CHECK(status IN ('open', 'closed')),
                created_at TEXT DEFAULT CURRENT_TIMESTAMP,

                FOREIGN KEY (course_id)
                    REFERENCES courses(id),

                FOREIGN KEY (created_by)
                    REFERENCES users(id)
            )
        """)

        conn.execute("""
            CREATE TABLE IF NOT EXISTS attendance (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id INTEGER NOT NULL,
                student_id INTEGER NOT NULL,
                recorded_at TEXT DEFAULT CURRENT_TIMESTAMP,
                match_score REAL,

                FOREIGN KEY (session_id)
                    REFERENCES sessions(id),

                FOREIGN KEY (student_id)
                    REFERENCES students(id),

                UNIQUE(session_id, student_id)
            )
        """)

        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_attendance_session
            ON attendance(session_id)
        """)

        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_sessions_course
            ON sessions(course_id)
        """)

        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_enrollments_course
            ON enrollments(course_id)
        """)

        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_doctor_courses_doctor
            ON doctor_courses(doctor_id)
        """)


# =========================================================
# Initial Administrator
# =========================================================

def create_initial_admin(username, password_hash, full_name):
    """
    Creates the first administrator.
    This function only works when no administrator exists.
    """

    with get_connection() as conn:

        existing = conn.execute("""
            SELECT id FROM users
            WHERE role = 'admin'
        """).fetchone()

        if existing:
            raise ValueError("An administrator already exists.")

        cur = conn.execute("""
            INSERT INTO users (
                username, password_hash, full_name, role
            )
            VALUES (?, ?, ?, 'admin')
        """, (username, password_hash, full_name))

        return cur.lastrowid


# =========================================================
# User Management
# =========================================================

def add_user(admin_id, username, password_hash, full_name, role):
    """Allows an administrator to create doctor accounts."""

    if role != "doctor":
        raise ValueError("Only doctor accounts can be created here.")

    with get_connection() as conn:

        _require_admin(conn, admin_id)

        cur = conn.execute("""
            INSERT INTO users (
                username, password_hash, full_name, role
            )
            VALUES (?, ?, ?, ?)
        """, (username, password_hash, full_name, role))

        return cur.lastrowid


def get_user_by_username(username):
    """Finds a user by username."""

    with get_connection() as conn:
        return conn.execute("""
            SELECT
                id, username, password_hash,
                full_name, role, is_active
            FROM users
            WHERE username = ?
        """, (username,)).fetchone()


def get_user_by_id(user_id):
    """Returns public user information."""

    with get_connection() as conn:
        return conn.execute("""
            SELECT id, username, full_name, role, is_active
            FROM users
            WHERE id = ?
        """, (user_id,)).fetchone()


def get_all_doctors(admin_id):
    """Returns all doctors to an administrator."""

    with get_connection() as conn:

        _require_admin(conn, admin_id)

        return conn.execute("""
            SELECT id, username, full_name, is_active
            FROM users
            WHERE role = 'doctor'
            ORDER BY full_name
        """).fetchall()


def update_user_status(admin_id, user_id, is_active):
    """Activates or deactivates a user account."""

    if is_active not in (True, False, 0, 1):
        raise ValueError("Invalid account status.")

    with get_connection() as conn:

        _require_admin(conn, admin_id)

        cur = conn.execute("""
            UPDATE users
            SET is_active = ?
            WHERE id = ?
            AND role = 'doctor'
        """, (int(is_active), user_id))

        return cur.rowcount > 0


# =========================================================
# Student Management
# =========================================================

def add_student(admin_id, roll_no, name):
    """Creates a student account."""

    roll_no = roll_no.strip()
    name = name.strip()

    if not roll_no or not name:
        raise ValueError("Student ID and name are required.")

    with get_connection() as conn:

        _require_admin(conn, admin_id)

        cur = conn.execute("""
            INSERT INTO students (roll_no, name)
            VALUES (?, ?)
        """, (roll_no, name))

        return cur.lastrowid


def get_student_by_id(student_id):
    """Returns student information."""

    with get_connection() as conn:
        return conn.execute("""
            SELECT id, roll_no, name, is_active
            FROM students
            WHERE id = ?
        """, (student_id,)).fetchone()


def get_all_students(admin_id):
    """Returns all students to an administrator."""

    with get_connection() as conn:

        _require_admin(conn, admin_id)

        return conn.execute("""
            SELECT id, roll_no, name, is_active
            FROM students
            ORDER BY name
        """).fetchall()


def update_student(admin_id, student_id, roll_no, name):
    """Updates student information."""

    roll_no = roll_no.strip()
    name = name.strip()

    if not roll_no or not name:
        raise ValueError("Student ID and name are required.")

    with get_connection() as conn:

        _require_admin(conn, admin_id)

        cur = conn.execute("""
            UPDATE students
            SET roll_no = ?, name = ?
            WHERE id = ?
        """, (roll_no, name, student_id))

        return cur.rowcount > 0


def update_student_status(admin_id, student_id, is_active):
    """Deactivates or reactivates a student without deleting records."""

    if is_active not in (True, False, 0, 1):
        raise ValueError("Invalid student status.")

    with get_connection() as conn:

        _require_admin(conn, admin_id)

        cur = conn.execute("""
            UPDATE students
            SET is_active = ?
            WHERE id = ?
        """, (int(is_active), student_id))

        return cur.rowcount > 0


# =========================================================
# Face Embedding Management
# =========================================================

def update_face_embedding(
    admin_id,
    student_id,
    embedding_bytes,
    model_version=DEFAULT_MODEL_VERSION
):
    """Adds or replaces a student's face embedding."""

    if not embedding_bytes:
        raise ValueError("Face embedding cannot be empty.")

    with get_connection() as conn:

        _require_admin(conn, admin_id)

        student = conn.execute("""
            SELECT id, is_active
            FROM students
            WHERE id = ?
        """, (student_id,)).fetchone()

        if student is None or not student["is_active"]:
            raise ValueError("Student does not exist or is inactive.")

        conn.execute("""
            INSERT INTO face_embeddings (
                student_id, embedding, model_version
            )
            VALUES (?, ?, ?)

            ON CONFLICT(student_id, model_version)
            DO UPDATE SET
                embedding = excluded.embedding,
                created_at = CURRENT_TIMESTAMP
        """, (student_id, embedding_bytes, model_version))


def get_all_students_with_embeddings(model_version=DEFAULT_MODEL_VERSION):
    """Returns active students and their face embeddings."""

    with get_connection() as conn:

        return conn.execute("""
            SELECT
                students.id,
                students.roll_no,
                students.name,
                face_embeddings.embedding
            FROM students

            JOIN face_embeddings
                ON students.id = face_embeddings.student_id

            WHERE students.is_active = 1
            AND face_embeddings.model_version = ?

            ORDER BY students.id
        """, (model_version,)).fetchall()


# =========================================================
# Course Management
# =========================================================

def add_course(admin_id, course_code, course_name, description=None):
    """Creates a course."""

    course_code = course_code.strip()
    course_name = course_name.strip()

    if not course_code or not course_name:
        raise ValueError("Course code and name are required.")

    with get_connection() as conn:

        _require_admin(conn, admin_id)

        cur = conn.execute("""
            INSERT INTO courses (
                course_code, course_name, description
            )
            VALUES (?, ?, ?)
        """, (course_code, course_name, description))

        return cur.lastrowid


def get_all_courses(admin_id):
    """Returns all courses to an administrator."""

    with get_connection() as conn:

        _require_admin(conn, admin_id)

        return conn.execute("""
            SELECT id, course_code, course_name, description, is_active
            FROM courses
            ORDER BY course_name
        """).fetchall()


def get_course_by_id(course_id):
    """Returns course information."""

    with get_connection() as conn:

        return conn.execute("""
            SELECT id, course_code, course_name, description, is_active
            FROM courses
            WHERE id = ?
        """, (course_id,)).fetchone()


def update_course(admin_id, course_id, course_code, course_name, description=None):
    """Updates course information."""

    course_code = course_code.strip()
    course_name = course_name.strip()

    if not course_code or not course_name:
        raise ValueError("Course code and name are required.")

    with get_connection() as conn:

        _require_admin(conn, admin_id)

        cur = conn.execute("""
            UPDATE courses
            SET course_code = ?,
                course_name = ?,
                description = ?
            WHERE id = ?
        """, (course_code, course_name, description, course_id))

        return cur.rowcount > 0


def update_course_status(admin_id, course_id, is_active):
    """Activates or deactivates a course."""

    if is_active not in (True, False, 0, 1):
        raise ValueError("Invalid course status.")

    with get_connection() as conn:

        _require_admin(conn, admin_id)

        cur = conn.execute("""
            UPDATE courses
            SET is_active = ?
            WHERE id = ?
        """, (int(is_active), course_id))

        return cur.rowcount > 0


# =========================================================
# Doctor Course Assignment
# =========================================================

def assign_course_to_doctor(admin_id, doctor_id, course_id):
    """Assigns a course to an active doctor."""

    with get_connection() as conn:

        _require_admin(conn, admin_id)
        _require_doctor(conn, doctor_id)

        course = conn.execute("""
            SELECT id, is_active
            FROM courses
            WHERE id = ?
        """, (course_id,)).fetchone()

        if course is None or not course["is_active"]:
            raise ValueError("Course does not exist or is inactive.")

        conn.execute("""
            INSERT INTO doctor_courses (doctor_id, course_id)
            VALUES (?, ?)
        """, (doctor_id, course_id))


def remove_course_from_doctor(admin_id, doctor_id, course_id):
    """Removes a course assignment."""

    with get_connection() as conn:

        _require_admin(conn, admin_id)

        cur = conn.execute("""
            DELETE FROM doctor_courses
            WHERE doctor_id = ? AND course_id = ?
        """, (doctor_id, course_id))

        return cur.rowcount > 0


def get_courses_for_doctor(doctor_id):
    """Returns active courses assigned to a doctor."""

    with get_connection() as conn:

        _require_doctor(conn, doctor_id)

        return conn.execute("""
            SELECT
                courses.id,
                courses.course_code,
                courses.course_name
            FROM courses

            JOIN doctor_courses
                ON courses.id = doctor_courses.course_id

            WHERE doctor_courses.doctor_id = ?
            AND courses.is_active = 1

            ORDER BY courses.course_name
        """, (doctor_id,)).fetchall()


# =========================================================
# Student Enrollment in Courses
# =========================================================

def enroll_student(admin_id, student_id, course_id):
    """Registers an active student in an active course."""

    with get_connection() as conn:

        _require_admin(conn, admin_id)

        student = conn.execute("""
            SELECT id, is_active
            FROM students
            WHERE id = ?
        """, (student_id,)).fetchone()

        if student is None or not student["is_active"]:
            raise ValueError("Student does not exist or is inactive.")

        course = conn.execute("""
            SELECT id, is_active
            FROM courses
            WHERE id = ?
        """, (course_id,)).fetchone()

        if course is None or not course["is_active"]:
            raise ValueError("Course does not exist or is inactive.")

        conn.execute("""
            INSERT INTO enrollments (student_id, course_id)
            VALUES (?, ?)
        """, (student_id, course_id))


def remove_student_from_course(admin_id, student_id, course_id):
    """Removes a student from a course without deleting attendance history."""

    with get_connection() as conn:

        _require_admin(conn, admin_id)

        cur = conn.execute("""
            DELETE FROM enrollments
            WHERE student_id = ? AND course_id = ?
        """, (student_id, course_id))

        return cur.rowcount > 0


def get_enrolled_students(course_id, doctor_id=None):
    """Returns students enrolled in a course."""

    with get_connection() as conn:

        if doctor_id is not None:
            _require_assigned_course(conn, doctor_id, course_id)

        return conn.execute("""
            SELECT
                students.id,
                students.roll_no,
                students.name
            FROM students

            JOIN enrollments
                ON students.id = enrollments.student_id

            WHERE enrollments.course_id = ?
            AND students.is_active = 1

            ORDER BY students.name
        """, (course_id,)).fetchall()


def get_student_courses(student_id):
    """Returns all courses registered to a student."""

    with get_connection() as conn:

        return conn.execute("""
            SELECT
                courses.id,
                courses.course_code,
                courses.course_name
            FROM courses

            JOIN enrollments
                ON courses.id = enrollments.course_id

            WHERE enrollments.student_id = ?
            AND courses.is_active = 1

            ORDER BY courses.course_name
        """, (student_id,)).fetchall()


# =========================================================
# Attendance Sessions
# =========================================================

def create_session(course_id, doctor_id):
    """Creates an attendance session for an assigned course."""

    now = datetime.now()

    with get_connection() as conn:

        _require_assigned_course(conn, doctor_id, course_id)

        course = conn.execute("""
            SELECT is_active
            FROM courses
            WHERE id = ?
        """, (course_id,)).fetchone()

        if course is None or not course["is_active"]:
            raise ValueError("Course is inactive.")

        existing = conn.execute("""
            SELECT id
            FROM sessions
            WHERE course_id = ?
            AND status = 'open'
        """, (course_id,)).fetchone()

        if existing:
            raise ValueError("An attendance session is already open for this course.")

        cur = conn.execute("""
            INSERT INTO sessions (
                course_id,
                created_by,
                session_date,
                start_time
            )
            VALUES (?, ?, ?, ?)
        """, (
            course_id,
            doctor_id,
            now.strftime("%Y-%m-%d"),
            now.strftime("%H:%M:%S")
        ))

        return cur.lastrowid


def close_session(session_id, doctor_id):
    """Closes an open session owned by the requesting doctor."""

    with get_connection() as conn:

        cur = conn.execute("""
            UPDATE sessions
            SET status = 'closed',
                end_time = ?
            WHERE id = ?
            AND created_by = ?
            AND status = 'open'
        """, (
            datetime.now().strftime("%H:%M:%S"),
            session_id,
            doctor_id
        ))

        return cur.rowcount > 0


def get_session_by_id(session_id):
    """Returns session information."""

    with get_connection() as conn:

        return conn.execute("""
            SELECT
                id,
                course_id,
                created_by,
                session_date,
                start_time,
                end_time,
                status
            FROM sessions
            WHERE id = ?
        """, (session_id,)).fetchone()


def get_course_sessions(course_id, doctor_id=None):
    """Returns sessions belonging to a course."""

    with get_connection() as conn:

        if doctor_id is not None:
            _require_assigned_course(conn, doctor_id, course_id)

        return conn.execute("""
            SELECT
                id,
                session_date,
                start_time,
                end_time,
                status
            FROM sessions
            WHERE course_id = ?
            ORDER BY session_date DESC, start_time DESC
        """, (course_id,)).fetchall()


# =========================================================
# Attendance Management
# =========================================================

def mark_attendance(session_id, student_id, match_score=None):
    """
    Records attendance once per session.

    Returns:
        True  -> Attendance successfully recorded.
        False -> Already recorded or session is unavailable.
    """

    if match_score is not None:
        if not isinstance(match_score, (int, float)):
            raise ValueError("Invalid match score.")

        if not math.isfinite(match_score) or not -1 <= match_score <= 1:
            raise ValueError("Match score must be between -1 and 1.")

    with get_connection() as conn:

        session = conn.execute("""
            SELECT course_id, status
            FROM sessions
            WHERE id = ?
        """, (session_id,)).fetchone()

        if session is None or session["status"] != "open":
            return False

        student = conn.execute("""
            SELECT id
            FROM students
            WHERE id = ? AND is_active = 1
        """, (student_id,)).fetchone()

        if student is None:
            return False

        enrollment = conn.execute("""
            SELECT 1
            FROM enrollments
            WHERE student_id = ?
            AND course_id = ?
        """, (student_id, session["course_id"])).fetchone()

        if enrollment is None:
            return False

        cur = conn.execute("""
            INSERT INTO attendance (
                session_id,
                student_id,
                match_score
            )
            VALUES (?, ?, ?)
            ON CONFLICT(session_id, student_id) DO NOTHING
        """, (session_id, student_id, match_score))

        return cur.rowcount == 1


def get_attendance(date_str=None, session_id=None):
    """Returns attendance records."""

    query = """
        SELECT
            students.roll_no,
            students.name,
            sessions.session_date,
            attendance.recorded_at
        FROM attendance

        JOIN students
            ON attendance.student_id = students.id

        JOIN sessions
            ON attendance.session_id = sessions.id

        WHERE 1 = 1
    """

    params = []

    if date_str:
        query += " AND sessions.session_date = ?"
        params.append(date_str)

    if session_id is not None:
        query += " AND attendance.session_id = ?"
        params.append(session_id)

    query += """
        ORDER BY
            sessions.session_date DESC,
            attendance.recorded_at DESC
    """

    with get_connection() as conn:
        return conn.execute(query, params).fetchall()


def get_absent_students(session_id):
    """Returns enrolled students who did not attend a session."""

    with get_connection() as conn:

        return conn.execute("""
            SELECT
                students.id,
                students.roll_no,
                students.name
            FROM sessions

            JOIN enrollments
                ON sessions.course_id = enrollments.course_id

            JOIN students
                ON enrollments.student_id = students.id

            WHERE sessions.id = ?
            AND students.is_active = 1

            AND NOT EXISTS (
                SELECT 1
                FROM attendance

                WHERE attendance.session_id = sessions.id
                AND attendance.student_id = students.id
            )

            ORDER BY students.name
        """, (session_id,)).fetchall()


def get_attendance_summary(session_id):
    """Returns total, present and absent active student counts."""

    with get_connection() as conn:

        return conn.execute("""
            SELECT
                COUNT(students.id) AS total_students,

                COUNT(attendance.student_id) AS present_students,

                COUNT(students.id)
                - COUNT(attendance.student_id) AS absent_students

            FROM sessions

            LEFT JOIN enrollments
                ON sessions.course_id = enrollments.course_id

            LEFT JOIN students
                ON enrollments.student_id = students.id
                AND students.is_active = 1

            LEFT JOIN attendance
                ON attendance.session_id = sessions.id
                AND attendance.student_id = students.id

            WHERE sessions.id = ?

            GROUP BY sessions.id
        """, (session_id,)).fetchone()

# =========================================================
# Admin Dashboard Statistics
# =========================================================

def get_admin_dashboard_stats(admin_id):
    """Returns dashboard statistics for an administrator."""

    with get_connection() as conn:

        _require_admin(conn, admin_id)

        stats = {}

        stats["total_students"] = conn.execute("""
            SELECT COUNT(*)
            FROM students
            WHERE is_active = 1
        """).fetchone()[0]

        stats["total_doctors"] = conn.execute("""
            SELECT COUNT(*)
            FROM users
            WHERE role = 'doctor'
            AND is_active = 1
        """).fetchone()[0]

        stats["total_courses"] = conn.execute("""
            SELECT COUNT(*)
            FROM courses
            WHERE is_active = 1
        """).fetchone()[0]

        stats["total_sessions"] = conn.execute("""
            SELECT COUNT(*)
            FROM sessions
        """).fetchone()[0]

        stats["open_sessions"] = conn.execute("""
            SELECT COUNT(*)
            FROM sessions
            WHERE status = 'open'
        """).fetchone()[0]

        return stats
