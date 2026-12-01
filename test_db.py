
"""Test connectivity to the local MongoDB server."""

from app.database import check_database_connection, database

try:
    if check_database_connection():
        print("MongoDB connected successfully!")
        print("Database:", database.name)

except Exception as error:
    print("MongoDB connection failed:", error)
