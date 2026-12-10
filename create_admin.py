
from getpass import getpass
from core import db
from core.db import q

db.init()

username = input("Enter admin username: ").strip()
password = getpass("Enter admin password: ")

if len(username) < 3 or len(password) < 8:
    print("Username must be 3+ characters and password 8+ characters.")
else:
    existing = q(
        "SELECT id FROM admin WHERE username=?",
        username
    )

    if existing:
        print("Admin already exists.")
    else:
        q(
            "INSERT INTO admin(username,pw) VALUES(?,?)",
            username,
            db.hash_pw(password)
        )
        print("Admin account created successfully!")
