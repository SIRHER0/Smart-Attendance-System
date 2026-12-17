"""Database layer for the Smart Attendance System - Schema V2."""

import sqlite3
import math

from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo


CAIRO_TIMEZONE = ZoneInfo("Africa/Cairo")


def utc_now():
    """Returns the current timezone-aware UTC datetime."""
    return datetime.now(timezone.utc)


def utc_timestamp():
    """Returns a consistent UTC timestamp for database storage."""
    return utc_now().strftime("%Y-%m-%d %H:%M:%S")


DB_PATH = Path(__file__).parent / "attendance.db"
DEFAULT_MODEL_VERSION = "sface_2021dec"
SCHEMA_VERSION = 2


# =========================================================
# Database Connection
# =========================================================

@contextmanager
def get_connection():
    """Creates a database connection and manages transactions."""

    conn = sqlite3.connect(DB_PATH, timeout=10.0)
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA busy_timeout = 10000")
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
# Internal Helpers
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
    """Checks whether a course is actively assigned to a doctor."""

    _require_doctor(conn, doctor_id)

    assignment = conn.execute("""
        SELECT 1
        FROM doctor_courses
        WHERE doctor_id = ?
          AND course_id = ?
          AND unassigned_at IS NULL
    """, (doctor_id, course_id)).fetchone()

    if assignment is None:
        raise PermissionError("This course is not assigned to this doctor.")


def _table_exists(conn, table_name):
    """Checks whether a database table exists."""

    return conn.execute("""
        SELECT 1
        FROM sqlite_master
        WHERE type = 'table'
          AND name = ?
    """, (table_name,)).fetchone() is not None


def _validate_schema(conn):
    """Validates the required structure and constraints of V2."""

    import re

    version = conn.execute("PRAGMA user_version").fetchone()[0]

    if version != SCHEMA_VERSION:
        raise RuntimeError(
            f"Unsupported database schema version: {version}. "
            f"Expected version {SCHEMA_VERSION}."
        )

    # -----------------------------------------------------
    # 1. Required tables and columns
    # -----------------------------------------------------

    required_columns = {
        "users": {
            "id", "username", "password_hash", "full_name",
            "role", "is_active", "created_at"
        },
        "students": {
            "id", "roll_no", "name", "is_active", "created_at"
        },
        "face_embeddings": {
            "id", "student_id", "embedding",
            "model_version", "created_at"
        },
        "courses": {
            "id", "course_code", "course_name",
            "description", "is_active", "created_at"
        },
        "doctor_courses": {
            "id", "doctor_id", "course_id",
            "assigned_at", "unassigned_at"
        },
        "enrollments": {
            "id", "student_id", "course_id",
            "enrolled_at", "withdrawn_at"
        },
        "sessions": {
            "id", "course_id", "created_by", "session_date",
            "start_time", "end_time", "status", "created_at",
            "roster_snapshot_source"
        },
        "session_enrollments": {
            "id", "session_id", "student_id",
            "student_name_snapshot", "roll_no_snapshot",
            "captured_at", "enrollment_id"
        },
        "attendance": {
            "id", "session_id", "student_id",
            "recorded_at", "match_score"
        },
    }

    for table, expected_columns in required_columns.items():

        if not _table_exists(conn, table):
            raise RuntimeError(
                f"Database schema is incomplete: missing table '{table}'."
            )

        actual_columns = {
            row["name"]
            for row in conn.execute(
                f"PRAGMA table_info({table})"
            ).fetchall()
        }

        missing_columns = expected_columns - actual_columns

        if missing_columns:
            raise RuntimeError(
                f"Table '{table}' is missing columns: "
                f"{sorted(missing_columns)}"
            )

    # -----------------------------------------------------
    # 2. Required foreign-key relationships
    # -----------------------------------------------------

    required_foreign_keys = {
        "face_embeddings": {
            ("student_id", "students", "id")
        },
        "doctor_courses": {
            ("doctor_id", "users", "id"),
            ("course_id", "courses", "id")
        },
        "enrollments": {
            ("student_id", "students", "id"),
            ("course_id", "courses", "id")
        },
        "sessions": {
            ("course_id", "courses", "id"),
            ("created_by", "users", "id")
        },
        "session_enrollments": {
            ("session_id", "sessions", "id"),
            ("student_id", "students", "id"),
            ("enrollment_id", "enrollments", "id")
        },
        "attendance": {
            ("session_id", "sessions", "id"),
            ("student_id", "students", "id")
        },
    }

    for table, expected_keys in required_foreign_keys.items():

        actual_keys = {
            (row["from"], row["table"], row["to"])
            for row in conn.execute(
                f"PRAGMA foreign_key_list({table})"
            ).fetchall()
        }

        missing_keys = expected_keys - actual_keys

        if missing_keys:
            raise RuntimeError(
                f"Table '{table}' is missing foreign keys: "
                f"{sorted(missing_keys)}"
            )

    # -----------------------------------------------------
    # 3. Required UNIQUE constraints
    # -----------------------------------------------------

    required_unique_constraints = {
        "users": {
            ("username",)
        },
        "students": {
            ("roll_no",)
        },
        "face_embeddings": {
            ("student_id", "model_version")
        },
        "courses": {
            ("course_code",)
        },
        "session_enrollments": {
            ("session_id", "student_id")
        },
        "attendance": {
            ("session_id", "student_id")
        },
    }

    for table, expected_constraints in required_unique_constraints.items():

        actual_constraints = set()

        for index in conn.execute(
            f"PRAGMA index_list({table})"
        ).fetchall():

            if not index["unique"] or index["partial"]:
                continue

            columns = tuple(
                row["name"]
                for row in conn.execute(
                    f"PRAGMA index_info({index['name']})"
                ).fetchall()
            )

            actual_constraints.add(columns)

        missing_constraints = (
            expected_constraints - actual_constraints
        )

        if missing_constraints:
            raise RuntimeError(
                f"Table '{table}' is missing UNIQUE constraints: "
                f"{sorted(missing_constraints)}"
            )

    # -----------------------------------------------------
    # 4. Required indexes
    # -----------------------------------------------------

    required_indexes = {
        "idx_attendance_session": (
            "attendance", ("session_id",), False, None
        ),
        "idx_sessions_course": (
            "sessions", ("course_id",), False, None
        ),
        "idx_enrollments_course": (
            "enrollments", ("course_id",), False, None
        ),
        "idx_doctor_courses_doctor": (
            "doctor_courses", ("doctor_id",), False, None
        ),
        "idx_session_enrollments_session": (
            "session_enrollments", ("session_id",), False, None
        ),
        "idx_session_enrollments_student": (
            "session_enrollments", ("student_id",), False, None
        ),
        "uq_active_doctor_course": (
            "doctor_courses",
            ("doctor_id", "course_id"),
            True,
            "where unassigned_at is null"
        ),
        "uq_active_enrollment": (
            "enrollments",
            ("student_id", "course_id"),
            True,
            "where withdrawn_at is null"
        ),
        "uq_one_open_session_per_course": (
            "sessions",
            ("course_id",),
            True,
            "where status = 'open'"
        ),
    }

    for index_name, expected in required_indexes.items():

        table, expected_columns, expected_unique, expected_where = expected

        index = conn.execute("""
            SELECT name, tbl_name, sql
            FROM sqlite_master
            WHERE type = 'index' AND name = ?
        """, (index_name,)).fetchone()

        if index is None:
            raise RuntimeError(
                f"Database schema is missing index '{index_name}'."
            )

        if index["tbl_name"] != table:
            raise RuntimeError(
                f"Index '{index_name}' belongs to an unexpected table."
            )

        index_info = conn.execute(
            f"PRAGMA index_list({table})"
        ).fetchall()

        index_metadata = next(
            (row for row in index_info if row["name"] == index_name),
            None
        )

        if index_metadata is None:
            raise RuntimeError(
                f"Could not inspect index '{index_name}'."
            )

        actual_columns = tuple(
            row["name"]
            for row in conn.execute(
                f"PRAGMA index_info({index_name})"
            ).fetchall()
        )

        if actual_columns != expected_columns:
            raise RuntimeError(
                f"Index '{index_name}' has unexpected columns."
            )

        if bool(index_metadata["unique"]) != expected_unique:
            raise RuntimeError(
                f"Index '{index_name}' has an unexpected UNIQUE setting."
            )

        if expected_where is not None:

            if not index_metadata["partial"]:
                raise RuntimeError(
                    f"Index '{index_name}' must be a partial index."
                )

            sql = re.sub(
                r"\s+", " ",
                (index["sql"] or "").lower()
            )

            if expected_where not in sql:
                raise RuntimeError(
                    f"Index '{index_name}' has an unexpected WHERE condition."
                )

        elif index_metadata["partial"]:
            raise RuntimeError(
                f"Index '{index_name}' must not be a partial index."
            )



def _create_v2_indexes(conn):
    """Creates all indexes required by the V2 schema."""

    indexes = (
        """
        CREATE INDEX IF NOT EXISTS idx_attendance_session
        ON attendance(session_id)
        """,
        """
        CREATE INDEX IF NOT EXISTS idx_sessions_course
        ON sessions(course_id)
        """,
        """
        CREATE INDEX IF NOT EXISTS idx_enrollments_course
        ON enrollments(course_id)
        """,
        """
        CREATE INDEX IF NOT EXISTS idx_doctor_courses_doctor
        ON doctor_courses(doctor_id)
        """,
        """
        CREATE INDEX IF NOT EXISTS idx_session_enrollments_session
        ON session_enrollments(session_id)
        """,
        """
        CREATE INDEX IF NOT EXISTS idx_session_enrollments_student
        ON session_enrollments(student_id)
        """,
        """
        CREATE UNIQUE INDEX IF NOT EXISTS uq_active_doctor_course
        ON doctor_courses(doctor_id, course_id)
        WHERE unassigned_at IS NULL
        """,
        """
        CREATE UNIQUE INDEX IF NOT EXISTS uq_active_enrollment
        ON enrollments(student_id, course_id)
        WHERE withdrawn_at IS NULL
        """,
        """
        CREATE UNIQUE INDEX IF NOT EXISTS uq_one_open_session_per_course
        ON sessions(course_id)
        WHERE status = 'open'
        """,
    )

    for statement in indexes:
        conn.execute(statement)


# =========================================================
# Database Initialization
# =========================================================

def init_db():
    """
    Initializes a new V2 database or validates an existing V2 database.

    IMPORTANT:
    Existing databases with an older schema are never migrated here.
    """

    with get_connection() as conn:

        # Start an immediate transaction to make initialization atomic.
        # Any failure will roll back all schema and index changes.
        conn.execute("BEGIN IMMEDIATE")

        version = conn.execute("PRAGMA user_version").fetchone()[0]

        existing_tables = conn.execute("""
            SELECT name
            FROM sqlite_master
            WHERE type = 'table'
              AND name NOT LIKE 'sqlite_%'
        """).fetchall()

        # -------------------------------------------------
        # Existing V2 database
        # -------------------------------------------------

        if version == SCHEMA_VERSION:
            _validate_schema(conn)

        # -------------------------------------------------
        # Empty database
        # -------------------------------------------------

        elif version == 0 and not existing_tables:

            conn.execute("""
                CREATE TABLE users (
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
                CREATE TABLE students (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    roll_no TEXT UNIQUE NOT NULL,
                    name TEXT NOT NULL,
                    is_active INTEGER NOT NULL DEFAULT 1
                        CHECK(is_active IN (0, 1)),
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP
                )
            """)

            conn.execute("""
                CREATE TABLE face_embeddings (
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
                CREATE TABLE courses (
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
                CREATE TABLE doctor_courses (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    doctor_id INTEGER NOT NULL,
                    course_id INTEGER NOT NULL,
                    assigned_at TEXT DEFAULT CURRENT_TIMESTAMP,
                    unassigned_at TEXT,

                    FOREIGN KEY (doctor_id)
                        REFERENCES users(id),

                    FOREIGN KEY (course_id)
                        REFERENCES courses(id)
                )
            """)

            conn.execute("""
                CREATE TABLE enrollments (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    student_id INTEGER NOT NULL,
                    course_id INTEGER NOT NULL,
                    enrolled_at TEXT DEFAULT CURRENT_TIMESTAMP,
                    withdrawn_at TEXT,

                    FOREIGN KEY (student_id)
                        REFERENCES students(id),

                    FOREIGN KEY (course_id)
                        REFERENCES courses(id)
                )
            """)

            conn.execute("""
                CREATE TABLE sessions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    course_id INTEGER NOT NULL,
                    created_by INTEGER NOT NULL,
                    session_date TEXT NOT NULL,
                    start_time TEXT NOT NULL,
                    end_time TEXT,
                    status TEXT NOT NULL DEFAULT 'open'
                        CHECK(status IN ('open', 'closed')),
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP,
                    roster_snapshot_source TEXT NOT NULL
                        DEFAULT 'live',

                    FOREIGN KEY (course_id)
                        REFERENCES courses(id),

                    FOREIGN KEY (created_by)
                        REFERENCES users(id)
                )
            """)

            conn.execute("""
                CREATE TABLE session_enrollments (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id INTEGER NOT NULL,
                    student_id INTEGER NOT NULL,
                    student_name_snapshot TEXT NOT NULL,
                    roll_no_snapshot TEXT NOT NULL,
                    captured_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    enrollment_id INTEGER,

                    FOREIGN KEY (session_id)
                        REFERENCES sessions(id),

                    FOREIGN KEY (student_id)
                        REFERENCES students(id),

                    FOREIGN KEY (enrollment_id)
                        REFERENCES enrollments(id),

                    UNIQUE(session_id, student_id)
                )
            """)

            conn.execute("""
                CREATE TABLE attendance (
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

            conn.execute("PRAGMA user_version = 2")

            _create_v2_indexes(conn)
            _validate_schema(conn)

        else:
            raise RuntimeError(
                "Database is not empty and does not have schema version 2. "
                "Automatic initialization or migration is not allowed."
            )
# =========================================================
# Initial Administrator
# =========================================================

def create_initial_admin(username, password_hash, full_name):
    """
    Creates the first administrator.
    This function only works when no administrator exists.
    """

    with get_connection() as conn:

        # Prevent concurrent requests from creating multiple initial admins.
        conn.execute("BEGIN IMMEDIATE")

        existing = conn.execute("""
            SELECT id
            FROM users
            WHERE role = 'admin'
        """).fetchone()

        if existing:
            raise ValueError("An administrator already exists.")

        cur = conn.execute("""
            INSERT INTO users (
                username,
                password_hash,
                full_name,
                role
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
                username,
                password_hash,
                full_name,
                role
            )
            VALUES (?, ?, ?, ?)
        """, (username, password_hash, full_name, role))

        return cur.lastrowid


def get_user_by_username(username):
    """Finds a user by username."""

    with get_connection() as conn:

        return conn.execute("""
            SELECT
                id,
                username,
                password_hash,
                full_name,
                role,
                is_active
            FROM users
            WHERE username = ?
        """, (username,)).fetchone()


def get_user_by_id(user_id):
    """Returns public user information."""

    with get_connection() as conn:

        return conn.execute("""
            SELECT
                id,
                username,
                full_name,
                role,
                is_active
            FROM users
            WHERE id = ?
        """, (user_id,)).fetchone()


def get_all_doctors(admin_id):
    """Returns all doctors to an administrator."""

    with get_connection() as conn:

        _require_admin(conn, admin_id)

        return conn.execute("""
            SELECT
                id,
                username,
                full_name,
                is_active
            FROM users
            WHERE role = 'doctor'
            ORDER BY full_name
        """).fetchall()


def update_user_status(admin_id, user_id, is_active):
    """Activates or deactivates a doctor account."""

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
            INSERT INTO students (
                roll_no,
                name
            )
            VALUES (?, ?)
        """, (roll_no, name))

        return cur.lastrowid


def get_student_by_id(student_id):
    """Returns student information."""

    with get_connection() as conn:

        return conn.execute("""
            SELECT
                id,
                roll_no,
                name,
                is_active
            FROM students
            WHERE id = ?
        """, (student_id,)).fetchone()


def get_all_students(admin_id):
    """Returns all students with face embedding status to an administrator."""

    with get_connection() as conn:

        _require_admin(conn, admin_id)

        return conn.execute("""
            SELECT
                students.id,
                students.roll_no,
                students.name,
                students.is_active,

                EXISTS (
                    SELECT 1
                    FROM face_embeddings
                    WHERE face_embeddings.student_id = students.id
                      AND face_embeddings.model_version = ?
                ) AS has_face_embedding

            FROM students

            ORDER BY students.name
        """, (DEFAULT_MODEL_VERSION,)).fetchall()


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
            SET
                roll_no = ?,
                name = ?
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

    if not isinstance(model_version, str) or not model_version.strip():
        raise ValueError("Model version is required.")

    with get_connection() as conn:

        _require_admin(conn, admin_id)

        student = conn.execute("""
            SELECT
                id,
                is_active
            FROM students
            WHERE id = ?
        """, (student_id,)).fetchone()

        if student is None or not student["is_active"]:
            raise ValueError(
                "Student does not exist or is inactive."
            )

        conn.execute("""
            INSERT INTO face_embeddings (
                student_id,
                embedding,
                model_version
            )
            VALUES (?, ?, ?)

            ON CONFLICT(student_id, model_version)
            DO UPDATE SET
                embedding = excluded.embedding,
                created_at = CURRENT_TIMESTAMP
        """, (
            student_id,
            embedding_bytes,
            model_version.strip()
        ))


def get_all_students_with_embeddings(
    model_version=DEFAULT_MODEL_VERSION
):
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

def get_session_students_with_embeddings(
    session_id,
    model_version=DEFAULT_MODEL_VERSION
):
    """
    Returns the historical students in a session with their face embeddings.

    Students without a registered embedding are included with embedding=None.
    The session snapshot is used instead of the current student status.
    """

    with get_connection() as conn:

        return conn.execute("""
            SELECT
                session_enrollments.student_id AS id,
                session_enrollments.roll_no_snapshot AS roll_no,
                session_enrollments.student_name_snapshot AS name,
                face_embeddings.embedding

            FROM session_enrollments

            LEFT JOIN face_embeddings
                ON face_embeddings.student_id =
                   session_enrollments.student_id

               AND face_embeddings.model_version = ?

            WHERE session_enrollments.session_id = ?

            ORDER BY
                session_enrollments.student_name_snapshot
        """, (
            model_version,
            session_id
        )).fetchall()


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
                course_code,
                course_name,
                description
            )
            VALUES (?, ?, ?)
        """, (course_code, course_name, description))

        return cur.lastrowid


def get_all_courses(admin_id):
    """Returns all courses to an administrator."""

    with get_connection() as conn:

        _require_admin(conn, admin_id)

        return conn.execute("""
            SELECT
                id,
                course_code,
                course_name,
                description,
                is_active
            FROM courses
            ORDER BY course_name
        """).fetchall()


def get_course_by_id(course_id):
    """Returns course information."""

    with get_connection() as conn:

        return conn.execute("""
            SELECT
                id,
                course_code,
                course_name,
                description,
                is_active
            FROM courses
            WHERE id = ?
        """, (course_id,)).fetchone()


def update_course(
    admin_id,
    course_id,
    course_code,
    course_name,
    description=None
):
    """Updates course information."""

    course_code = course_code.strip()
    course_name = course_name.strip()

    if not course_code or not course_name:
        raise ValueError("Course code and name are required.")

    with get_connection() as conn:

        _require_admin(conn, admin_id)

        cur = conn.execute("""
            UPDATE courses
            SET
                course_code = ?,
                course_name = ?,
                description = ?
            WHERE id = ?
        """, (
            course_code,
            course_name,
            description,
            course_id
        ))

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
            SELECT
                id,
                is_active
            FROM courses
            WHERE id = ?
        """, (course_id,)).fetchone()

        if course is None or not course["is_active"]:
            raise ValueError(
                "Course does not exist or is inactive."
            )

        existing = conn.execute("""
            SELECT id
            FROM doctor_courses
            WHERE doctor_id = ?
              AND course_id = ?
              AND unassigned_at IS NULL
        """, (doctor_id, course_id)).fetchone()

        if existing:
            raise ValueError(
                "This course is already assigned to this doctor."
            )

        conn.execute("""
            INSERT INTO doctor_courses (
                doctor_id,
                course_id,
                assigned_at,
                unassigned_at
            )
            VALUES (?, ?, ?, NULL)
        """, (
            doctor_id,
            course_id,
            utc_timestamp()
        ))


def remove_course_from_doctor(admin_id, doctor_id, course_id):
    """Ends an assignment without deleting its history."""

    with get_connection() as conn:

        _require_admin(conn, admin_id)

        cur = conn.execute("""
            UPDATE doctor_courses
            SET unassigned_at = ?
            WHERE doctor_id = ?
              AND course_id = ?
              AND unassigned_at IS NULL
        """, (
            utc_timestamp(),
            doctor_id,
            course_id
        ))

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
              AND doctor_courses.unassigned_at IS NULL
              AND courses.is_active = 1

            ORDER BY courses.course_name
        """, (doctor_id,)).fetchall()


def get_doctor_course_assignments(admin_id, doctor_id):
    """Returns the complete assignment history of a doctor."""

    with get_connection() as conn:

        _require_admin(conn, admin_id)

        return conn.execute("""
            SELECT
                doctor_courses.id,
                doctor_courses.doctor_id,
                doctor_courses.course_id,
                courses.course_code,
                courses.course_name,
                doctor_courses.assigned_at,
                doctor_courses.unassigned_at
            FROM doctor_courses

            JOIN courses
                ON courses.id = doctor_courses.course_id

            WHERE doctor_courses.doctor_id = ?

            ORDER BY
                doctor_courses.assigned_at DESC,
                doctor_courses.id DESC
        """, (doctor_id,)).fetchall()


# =========================================================
# Student Enrollment in Courses
# =========================================================

def enroll_student(admin_id, student_id, course_id):
    """Registers an active student in an active course."""

    with get_connection() as conn:

        _require_admin(conn, admin_id)

        student = conn.execute("""
            SELECT
                id,
                is_active
            FROM students
            WHERE id = ?
        """, (student_id,)).fetchone()

        if student is None or not student["is_active"]:
            raise ValueError(
                "Student does not exist or is inactive."
            )

        course = conn.execute("""
            SELECT
                id,
                is_active
            FROM courses
            WHERE id = ?
        """, (course_id,)).fetchone()

        if course is None or not course["is_active"]:
            raise ValueError(
                "Course does not exist or is inactive."
            )

        existing = conn.execute("""
            SELECT id
            FROM enrollments
            WHERE student_id = ?
              AND course_id = ?
              AND withdrawn_at IS NULL
        """, (student_id, course_id)).fetchone()

        if existing:
            raise ValueError(
                "Student is already enrolled in this course."
            )

        conn.execute("""
            INSERT INTO enrollments (
                student_id,
                course_id,
                enrolled_at,
                withdrawn_at
            )
            VALUES (?, ?, ?, NULL)
        """, (
            student_id,
            course_id,
            utc_timestamp()
        ))


def remove_student_from_course(admin_id, student_id, course_id):
    """Withdraws a student without deleting enrollment history."""

    with get_connection() as conn:

        _require_admin(conn, admin_id)

        cur = conn.execute("""
            UPDATE enrollments
            SET withdrawn_at = ?
            WHERE student_id = ?
              AND course_id = ?
              AND withdrawn_at IS NULL
        """, (
            utc_timestamp(),
            student_id,
            course_id
        ))

        return cur.rowcount > 0


def get_enrolled_students(course_id, doctor_id=None):
    """Returns currently enrolled active students in a course."""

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
              AND enrollments.withdrawn_at IS NULL
              AND students.is_active = 1

            ORDER BY students.name
        """, (course_id,)).fetchall()


def get_student_courses(student_id):
    """Returns courses currently registered to a student."""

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
              AND enrollments.withdrawn_at IS NULL
              AND courses.is_active = 1

            ORDER BY courses.course_name
        """, (student_id,)).fetchall()


def get_enrollment_history(admin_id, student_id):
    """Returns the complete course enrollment history of a student."""

    with get_connection() as conn:

        _require_admin(conn, admin_id)

        return conn.execute("""
            SELECT
                enrollments.id,
                enrollments.student_id,
                enrollments.course_id,
                courses.course_code,
                courses.course_name,
                enrollments.enrolled_at,
                enrollments.withdrawn_at
            FROM enrollments

            JOIN courses
                ON courses.id = enrollments.course_id

            WHERE enrollments.student_id = ?

            ORDER BY
                enrollments.enrolled_at DESC,
                enrollments.id DESC
        """, (student_id,)).fetchall()
# =========================================================
# Attendance Sessions
# =========================================================

def create_session(course_id, doctor_id):
    """
    Creates an attendance session and captures its roster
    in the same database transaction.
    """

    now = datetime.now(CAIRO_TIMEZONE)

    with get_connection() as conn:

        # Lock database writes before checking permissions and creating
        # the session, preventing concurrent assignment or roster changes.
        conn.execute("BEGIN IMMEDIATE")

        _require_assigned_course(conn, doctor_id, course_id)

        course = conn.execute("""
            SELECT id, is_active
            FROM courses
            WHERE id = ?
        """, (course_id,)).fetchone()

        if course is None or not course["is_active"]:
            raise ValueError("Course does not exist or is inactive.")

        existing = conn.execute("""
            SELECT id
            FROM sessions
            WHERE course_id = ?
              AND status = 'open'
        """, (course_id,)).fetchone()

        if existing:
            raise ValueError(
                "An attendance session is already open for this course."
            )

        cur = conn.execute("""
            INSERT INTO sessions (
                course_id,
                created_by,
                session_date,
                start_time,
                status,
                roster_snapshot_source
            )
            VALUES (?, ?, ?, ?, 'open', 'live')
        """, (
            course_id,
            doctor_id,
            now.strftime("%Y-%m-%d"),
            now.strftime("%H:%M:%S")
        ))

        session_id = cur.lastrowid

        # Capture the active course roster at session creation time.
        conn.execute("""
            INSERT INTO session_enrollments (
                session_id,
                student_id,
                student_name_snapshot,
                roll_no_snapshot,
                captured_at,
                enrollment_id
            )
            SELECT
                ?,
                students.id,
                students.name,
                students.roll_no,
                ?,
                enrollments.id
            FROM enrollments

            JOIN students
                ON students.id = enrollments.student_id

            WHERE enrollments.course_id = ?
              AND enrollments.withdrawn_at IS NULL
              AND students.is_active = 1

            ORDER BY students.name
        """, (
            session_id,
            utc_timestamp(),
            course_id
        ))

        return session_id


def close_session(session_id, doctor_id):
    """Closes an open session owned by the active requesting doctor."""

    with get_connection() as conn:

        _require_doctor(conn, doctor_id)

        cur = conn.execute("""
            UPDATE sessions
            SET
                status = 'closed',
                end_time = ?
            WHERE id = ?
              AND created_by = ?
              AND status = 'open'
        """, (
            datetime.now(CAIRO_TIMEZONE).strftime("%H:%M:%S"),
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
                status,
                roster_snapshot_source
            FROM sessions
            WHERE id = ?
        """, (session_id,)).fetchone()


def get_course_sessions(course_id, doctor_id=None):
    """
    Returns sessions belonging to a course.

    Administrators can retrieve all sessions.
    An active assigned doctor can retrieve all course sessions.
    A doctor whose assignment was withdrawn can retrieve
    only sessions created by that doctor.
    """

    with get_connection() as conn:

        if doctor_id is None:

            return conn.execute("""
                SELECT
                    id,
                    session_date,
                    start_time,
                    end_time,
                    status
                FROM sessions
                WHERE course_id = ?
                ORDER BY
                    session_date DESC,
                    start_time DESC
            """, (course_id,)).fetchall()

        _require_doctor(conn, doctor_id)

        assignment = conn.execute("""
            SELECT 1
            FROM doctor_courses
            WHERE doctor_id = ?
              AND course_id = ?
              AND unassigned_at IS NULL
        """, (doctor_id, course_id)).fetchone()

        if assignment is not None:

            return conn.execute("""
                SELECT
                    id,
                    session_date,
                    start_time,
                    end_time,
                    status
                FROM sessions
                WHERE course_id = ?
                ORDER BY
                    session_date DESC,
                    start_time DESC
            """, (course_id,)).fetchall()

        return conn.execute("""
            SELECT
                id,
                session_date,
                start_time,
                end_time,
                status
            FROM sessions
            WHERE course_id = ?
              AND created_by = ?
            ORDER BY
                session_date DESC,
                start_time DESC
        """, (course_id, doctor_id)).fetchall()


def get_session_roster(session_id):
    """إرجاع قائمة طلاب الجلسة مع حالة حضور كل طالب."""

    with get_connection() as conn:

        return conn.execute("""
            SELECT
                session_enrollments.student_id AS id,
                session_enrollments.roll_no_snapshot AS roll_no,
                session_enrollments.student_name_snapshot AS name,
                session_enrollments.captured_at,
                session_enrollments.enrollment_id,

                attendance.recorded_at AS attendance_recorded_at,
                attendance.match_score,

                CASE
                    WHEN attendance.student_id IS NOT NULL
                    THEN 'present'
                    ELSE 'absent'
                END AS attendance_status

            FROM session_enrollments

            LEFT JOIN attendance
                ON attendance.session_id =
                   session_enrollments.session_id

               AND attendance.student_id =
                   session_enrollments.student_id

            WHERE session_enrollments.session_id = ?

            ORDER BY
                session_enrollments.student_name_snapshot

        """, (session_id,)).fetchall()


# =========================================================
# Attendance Management
# =========================================================

def mark_attendance(session_id, student_id, match_score=None):
    """
    Records attendance once per session.

    Attendance eligibility is based on the session snapshot,
    not the student's current enrollment or active status.

    Returns:
        True  -> Attendance successfully recorded.
        False -> Already recorded or session is unavailable.
    """

    if match_score is not None:

        if isinstance(match_score, bool) or not isinstance(
            match_score, (int, float)
        ):
            raise ValueError("Invalid match score.")

        if not math.isfinite(match_score):
            raise ValueError("Match score must be finite.")

        if not -1 <= match_score <= 1:
            raise ValueError("Match score must be between -1 and 1.")

    with get_connection() as conn:

        # قفل الكتابة قبل فحص الجلسة لمنع إغلاقها قبل إدراج الحضور.
        conn.execute("BEGIN IMMEDIATE")

        session = conn.execute("""
            SELECT id, status
            FROM sessions
            WHERE id = ?
        """, (session_id,)).fetchone()

        if session is None or session["status"] != "open":
            return False

        roster_entry = conn.execute("""
            SELECT 1
            FROM session_enrollments
            WHERE session_id = ?
              AND student_id = ?
        """, (session_id, student_id)).fetchone()

        if roster_entry is None:
            return False

        cur = conn.execute("""
            INSERT INTO attendance (
                session_id,
                student_id,
                match_score
            )
            VALUES (?, ?, ?)

            ON CONFLICT(session_id, student_id)
            DO NOTHING
        """, (
            session_id,
            student_id,
            match_score
        ))

        return cur.rowcount == 1


def get_attendance(date_str=None, session_id=None):
    """
    Returns attendance records using historical student names
    and roll numbers captured in the session snapshot.

    Preserves the original four-column result structure:
    roll_no, name, session_date, recorded_at.
    """

    query = """
        SELECT
            session_enrollments.roll_no_snapshot AS roll_no,
            session_enrollments.student_name_snapshot AS name,
            sessions.session_date,
            attendance.recorded_at

        FROM attendance

        JOIN sessions
            ON attendance.session_id = sessions.id

        JOIN session_enrollments
            ON session_enrollments.session_id = attendance.session_id
           AND session_enrollments.student_id = attendance.student_id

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
    """
    Returns students who were in the session snapshot
    but have no attendance record.
    """

    with get_connection() as conn:

        return conn.execute("""
            SELECT
                session_enrollments.student_id AS id,
                session_enrollments.roll_no_snapshot AS roll_no,
                session_enrollments.student_name_snapshot AS name

            FROM session_enrollments

            WHERE session_enrollments.session_id = ?

              AND NOT EXISTS (
                  SELECT 1
                  FROM attendance

                  WHERE attendance.session_id =
                        session_enrollments.session_id

                    AND attendance.student_id =
                        session_enrollments.student_id
              )

            ORDER BY
                session_enrollments.student_name_snapshot
        """, (session_id,)).fetchall()


def get_attendance_summary(session_id):
    """
    Returns total, present and absent student counts.

    Returns None if the session does not exist.
    An existing session with an empty roster returns 0/0/0.
    """

    with get_connection() as conn:

        session = conn.execute("""
            SELECT id
            FROM sessions
            WHERE id = ?
        """, (session_id,)).fetchone()

        if session is None:
            return None

        return conn.execute("""
            SELECT
                COUNT(session_enrollments.student_id)
                    AS total_students,

                COUNT(attendance.student_id)
                    AS present_students,

                COUNT(session_enrollments.student_id)
                - COUNT(attendance.student_id)
                    AS absent_students

            FROM session_enrollments

            LEFT JOIN attendance
                ON attendance.session_id =
                   session_enrollments.session_id

               AND attendance.student_id =
                   session_enrollments.student_id

            WHERE session_enrollments.session_id = ?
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