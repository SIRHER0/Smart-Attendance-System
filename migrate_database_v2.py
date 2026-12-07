#!/usr/bin/env python3
"""Safely migrate Smart Attendance SQLite database from schema v0 to v2."""

import sqlite3
import sys
from pathlib import Path

DB_PATH = Path(__file__).resolve().parent / "attendance.db"
BACKUP_PATH = DB_PATH.parent.parent / "attendance_pre_v2_backup.db"
TARGET_VERSION = 2


def table_exists(conn, name):
    return conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (name,)
    ).fetchone() is not None


def columns(conn, table):
    return {row[1] for row in conn.execute(f"PRAGMA table_info({table})")}


def migrate():
    if not DB_PATH.exists():
        raise RuntimeError(f"Database not found: {DB_PATH}")
    if not BACKUP_PATH.exists():
        raise RuntimeError(
            f"Required backup not found: {BACKUP_PATH}. Refusing to migrate."
        )

    backup = sqlite3.connect(BACKUP_PATH)
    try:
        backup_check = backup.execute("PRAGMA integrity_check").fetchone()[0]
        if backup_check != "ok":
            raise RuntimeError(f"Backup integrity check failed: {backup_check}")
    finally:
        backup.close()

    conn = sqlite3.connect(DB_PATH, timeout=30)
    conn.row_factory = sqlite3.Row
    try:
        # Must be set before BEGIN for the controlled table rebuild.
        conn.execute("PRAGMA foreign_keys = OFF")
        current_version = conn.execute("PRAGMA user_version").fetchone()[0]
        if current_version == TARGET_VERSION:
            print("Database is already at schema version 2. No changes made.")
            return
        if current_version != 0:
            raise RuntimeError(
                f"Unsupported schema version {current_version}; expected 0 or 2."
            )

        required = {
            "users", "students", "face_embeddings", "courses",
            "doctor_courses", "enrollments", "sessions", "attendance",
        }
        missing = sorted(name for name in required if not table_exists(conn, name))
        if missing:
            raise RuntimeError(f"Missing required tables: {', '.join(missing)}")
        if "withdrawn_at" in columns(conn, "enrollments"):
            raise RuntimeError("V2-like enrollments schema with user_version 0; stopping.")
        if "unassigned_at" in columns(conn, "doctor_courses"):
            raise RuntimeError("V2-like doctor_courses schema with user_version 0; stopping.")

        conn.execute("BEGIN IMMEDIATE")

        conn.execute("""
            CREATE TABLE enrollments_v2 (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                student_id INTEGER NOT NULL,
                course_id INTEGER NOT NULL,
                enrolled_at TEXT DEFAULT CURRENT_TIMESTAMP,
                withdrawn_at TEXT,
                FOREIGN KEY (student_id) REFERENCES students(id),
                FOREIGN KEY (course_id) REFERENCES courses(id)
            )
        """)
        conn.execute("""
            INSERT INTO enrollments_v2
                (id, student_id, course_id, enrolled_at, withdrawn_at)
            SELECT id, student_id, course_id, enrolled_at, NULL FROM enrollments
        """)

        # V1 did not store assignment dates; leave them NULL instead of fabricating history.
        conn.execute("""
            CREATE TABLE doctor_courses_v2 (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                doctor_id INTEGER NOT NULL,
                course_id INTEGER NOT NULL,
                assigned_at TEXT,
                unassigned_at TEXT,
                FOREIGN KEY (doctor_id) REFERENCES users(id),
                FOREIGN KEY (course_id) REFERENCES courses(id)
            )
        """)
        conn.execute("""
            INSERT INTO doctor_courses_v2
                (id, doctor_id, course_id, assigned_at, unassigned_at)
            SELECT id, doctor_id, course_id, NULL, NULL FROM doctor_courses
        """)

        conn.execute("DROP TABLE enrollments")
        conn.execute("ALTER TABLE enrollments_v2 RENAME TO enrollments")
        conn.execute("DROP TABLE doctor_courses")
        conn.execute("ALTER TABLE doctor_courses_v2 RENAME TO doctor_courses")

        conn.execute("""
            ALTER TABLE sessions
            ADD COLUMN roster_snapshot_source TEXT NOT NULL
            DEFAULT 'migration_reconstructed'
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
                FOREIGN KEY (session_id) REFERENCES sessions(id),
                FOREIGN KEY (student_id) REFERENCES students(id),
                FOREIGN KEY (enrollment_id) REFERENCES enrollments(id),
                UNIQUE (session_id, student_id)
            )
        """)

        # Reconstruct the best available roster. Include historical attendees too,
        # even if no matching current enrollment survives.
        conn.execute("""
            INSERT INTO session_enrollments (
                session_id, student_id, student_name_snapshot,
                roll_no_snapshot, captured_at, enrollment_id
            )
            SELECT s.id, st.id, st.name, st.roll_no, CURRENT_TIMESTAMP, e.id
            FROM sessions AS s
            JOIN enrollments AS e
              ON e.course_id = s.course_id
             AND e.withdrawn_at IS NULL
             AND e.enrolled_at IS NOT NULL
             AND e.enrolled_at <= s.created_at
            JOIN students AS st ON st.id = e.student_id
            UNION
            SELECT s.id, st.id, st.name, st.roll_no, CURRENT_TIMESTAMP, NULL
            FROM sessions AS s
            JOIN attendance AS a ON a.session_id = s.id
            JOIN students AS st ON st.id = a.student_id
            WHERE NOT EXISTS (
                SELECT 1
                FROM enrollments AS e
                WHERE e.course_id = s.course_id
                  AND e.student_id = st.id
                  AND e.withdrawn_at IS NULL
                  AND e.enrolled_at IS NOT NULL
                  AND e.enrolled_at <= s.created_at
            )
        """)

        conn.execute("""
            CREATE UNIQUE INDEX uq_active_enrollment
            ON enrollments(student_id, course_id)
            WHERE withdrawn_at IS NULL
        """)
        conn.execute("""
            CREATE UNIQUE INDEX uq_active_doctor_course
            ON doctor_courses(doctor_id, course_id)
            WHERE unassigned_at IS NULL
        """)
        conn.execute("""
            CREATE UNIQUE INDEX uq_one_open_session_per_course
            ON sessions(course_id) WHERE status = 'open'
        """)

        conn.execute("CREATE INDEX IF NOT EXISTS idx_enrollments_course ON enrollments(course_id)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_doctor_courses_doctor ON doctor_courses(doctor_id)")
        conn.execute("CREATE INDEX idx_session_enrollments_session ON session_enrollments(session_id)")
        conn.execute("CREATE INDEX idx_session_enrollments_student ON session_enrollments(student_id)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_attendance_session ON attendance(session_id)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_sessions_course ON sessions(course_id)")

        fk_errors = conn.execute("PRAGMA foreign_key_check").fetchall()
        if fk_errors:
            raise RuntimeError(
                f"Foreign-key validation failed: {len(fk_errors)} violation(s); "
                f"first: {tuple(fk_errors[0])}"
            )
        integrity = conn.execute("PRAGMA integrity_check").fetchone()[0]
        if integrity != "ok":
            raise RuntimeError(f"Integrity check failed: {integrity}")

        conn.execute(f"PRAGMA user_version = {TARGET_VERSION}")
        conn.commit()

        print("Migration completed successfully.")
        print(f"Schema version: {TARGET_VERSION}")
        print(f"Database: {DB_PATH}")
        print(f"Backup verified: {BACKUP_PATH}")
        print("Integrity: ok")
        print("Foreign-key check: no violations")
        for table in (
            "users", "students", "face_embeddings", "courses", "doctor_courses",
            "enrollments", "sessions", "session_enrollments", "attendance",
        ):
            count = conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
            print(f"{table}: {count}")
    except Exception:
        if conn.in_transaction:
            conn.rollback()
        raise
    finally:
        conn.close()


if __name__ == "__main__":
    try:
        migrate()
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
