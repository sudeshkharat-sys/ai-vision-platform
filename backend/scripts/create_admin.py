"""
create_admin.py
~~~~~~~~~~~~~~~
Create the first admin account (or make an existing account an admin).

Public sign-up always makes a normal 'user'. An admin can see and manage all
accounts (create accounts, set passwords, enable / disable) and clean up
leftover project folders from the Admin page. Use this script once to create
the first admin; after that, admins can create more from the Admin page.

Usage (run from the backend folder):

    # asks for everything
    python -m scripts.create_admin

    # all values as flags
    python -m scripts.create_admin --email admin@company.com --name "Admin" --password "Admin@1234"

If the email already exists, that account becomes an admin and its password
is changed only when --password (or the prompt) is given.
The password is stored as a hash, never as plain text.
"""
import argparse
import getpass
import re
import sys
import uuid
from datetime import datetime

from passlib.context import CryptContext
from sqlalchemy import create_engine, text

sys.path.insert(0, ".")
from app.config import settings  # noqa: E402

EMAIL_OK = re.compile(r"^[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}$")

# same schemes as app/api/auth.py, so the login check accepts this hash
pwd_ctx = CryptContext(schemes=["pbkdf2_sha256", "bcrypt"], deprecated="auto")


def main():
    parser = argparse.ArgumentParser(description="Create (or promote) an admin account")
    parser.add_argument("--email")
    parser.add_argument("--name")
    parser.add_argument("--password")
    args = parser.parse_args()

    email = (args.email or input("Admin email: ")).strip().lower()
    if not EMAIL_OK.match(email):
        sys.exit("That is not a valid email address.")

    engine = create_engine(settings.postgres_url_sync)
    with engine.begin() as conn:
        # make sure the role column exists (the app adds it on start-up too)
        conn.execute(text("ALTER TABLE users ADD COLUMN IF NOT EXISTS role VARCHAR(20) DEFAULT 'user'"))
        row = conn.execute(text("SELECT id FROM users WHERE email = :e"), {"e": email}).fetchone()

        if row:
            password = args.password
            if password is None:
                password = getpass.getpass("New password (leave empty to keep the old one): ")
            if password and len(password) < 8:
                sys.exit("Password must be at least 8 characters.")
            conn.execute(text("UPDATE users SET role = 'admin', is_active = true WHERE id = :i"), {"i": row[0]})
            if password:
                conn.execute(text("UPDATE users SET hashed_password = :h WHERE id = :i"),
                             {"h": pwd_ctx.hash(password), "i": row[0]})
            print(f"{email} is now an admin.")
            return

        name = (args.name or input("Name: ")).strip()
        password = args.password or getpass.getpass("Password (min 8 characters): ")
        if not name:
            sys.exit("Name is required.")
        if len(password) < 8:
            sys.exit("Password must be at least 8 characters.")
        conn.execute(
            text("INSERT INTO users (id, email, name, hashed_password, is_active, role, created_at) "
                 "VALUES (:id, :email, :name, :h, true, 'admin', :now)"),
            {"id": str(uuid.uuid4()), "email": email, "name": name,
             "h": pwd_ctx.hash(password), "now": datetime.utcnow()},
        )
        print(f"Admin account created: {email}")


if __name__ == "__main__":
    main()
