
"""
MongoDB local database connection and API logging service.
Stores all incoming API requests and their responses.
"""

import os
from datetime import datetime, timezone

from pymongo import MongoClient
from dotenv import load_dotenv

load_dotenv()

MONGODB_URL = os.getenv(
    "MONGODB_URL",
    "mongodb://localhost:27017/"
)

DATABASE_NAME = os.getenv(
    "DATABASE_NAME",
    "railway_complaints"
)

# Create a reusable connection to the locally running MongoDB server.
client = MongoClient(
    MONGODB_URL,
    serverSelectionTimeoutMS=5000
)

database = client[DATABASE_NAME]

# Collection used for mandatory API request logging.
api_logs = database["api_logs"]


def check_database_connection():
    """Verify that the local MongoDB server is reachable."""
    client.admin.command("ping")
    return True


def log_api_request(
    endpoint,
    method,
    client_ip,
    request_payload,
    response_payload,
    status_code,
    response_time_ms
):
    """Store the complete API request and response for auditing."""

    log_document = {
        "endpoint": endpoint,
        "method": method,
        "client_ip": client_ip,
        "request_payload": request_payload,
        "response_payload": response_payload,
        "status_code": status_code,
        "response_time_ms": float(response_time_ms),
        "timestamp": datetime.now(timezone.utc).isoformat()
    }

    api_logs.insert_one(log_document)
