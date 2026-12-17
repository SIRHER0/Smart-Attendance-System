import argparse
import sqlite3
import sys
from getpass import getpass
from pathlib import Path

import database
from werkzeug.security import generate_password_hash


def parse_arguments():
    parser = argparse.ArgumentParser(
        description="Create the first administrator account."
    )

    parser.add_argument(
        "--db-path",
        required=True,
        help="Explicit path to an existing database with schema V2.",
    )

    return parser.parse_args()


def validate_database(db_path):
    if not db_path.exists():
        raise FileNotFoundError(
            f"Database file does not exist: {db_path}"
        )

    if not db_path.is_file():
        raise ValueError("The database path must point to a file.")

    connection = sqlite3.connect(
        db_path.as_uri() + "?mode=ro",
        uri=True,
    )

    try:
        version = connection.execute(
            "PRAGMA user_version"
        ).fetchone()[0]

        if version != 2:
            raise ValueError(
                f"Expected database schema V2, found version {version}."
            )

        users_table = connection.execute("""
            SELECT name
            FROM sqlite_master
            WHERE type = 'table' AND name = 'users'
        """).fetchone()

        if users_table is None:
            raise ValueError(
                "The database does not contain the users table."
            )

    finally:
        connection.close()


def request_admin_details():
    print("\n=== Create Initial Administrator ===\n")

    username = input("Username: ").strip()

    if not username:
        raise ValueError("Username cannot be empty.")

    if len(username) > 100:
        raise ValueError("Username is too long.")

    full_name = input("Full name: ").strip()

    if not full_name:
        raise ValueError("Full name cannot be empty.")

    if len(full_name) > 200:
        raise ValueError("Full name is too long.")

    password = getpass("Password (minimum 12 characters): ")

    if len(password) < 12:
        raise ValueError(
            "Password must contain at least 12 characters."
        )

    confirmation = getpass("Confirm password: ")

    if password != confirmation:
        raise ValueError("Passwords do not match.")

    return username, full_name, password


def main():
    args = parse_arguments()
    db_path = Path(args.db_path).expanduser().resolve()

    try:
        validate_database(db_path)

        # Explicitly select the database supplied by the user.
        database.DB_PATH = db_path

        username, full_name, password = request_admin_details()

        password_hash = generate_password_hash(password)

        admin_id = database.create_initial_admin(
            username=username,
            password_hash=password_hash,
            full_name=full_name,
        )

        print("\nAdministrator created successfully.")
        print(f"Admin ID: {admin_id}")
        print(f"Username: {username}")

    except ValueError as error:
        print(f"\nError: {error}", file=sys.stderr)
        return 1

    except sqlite3.IntegrityError:
        print(
            "\nError: The username may already exist, "
            "or a database constraint was violated.",
            file=sys.stderr,
        )
        return 1

    except sqlite3.Error as error:
        print(f"\nDatabase error: {error}", file=sys.stderr)
        return 1

    except (OSError, RuntimeError) as error:
        print(f"\nError: {error}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())