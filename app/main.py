


import json
import time

from typing import List
from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import Response

from app.model import classify_complaint
from app.database import log_api_request
from app.schemas import ComplaintRequest, ComplaintResponse


app = FastAPI(
    title="Railway Complaint Classification API",
    description="Automatically routes railway passenger complaints.",
    version="1.0.0"
)


@app.middleware("http")
async def request_logging_middleware(request: Request, call_next):
    """
    Log every API request and response in MongoDB.

    Middleware is used so that successful responses and validation
    errors are both captured without repeating logging code.
    """

    start_time = time.perf_counter()

    request_body = await request.body()

    # Restore the body so FastAPI can read it after middleware inspection.
    async def receive():
        """Return the previously captured request body."""
        return {
            "type": "http.request",
            "body": request_body,
            "more_body": False
        }

    request._receive = receive

    try:
        response = await call_next(request)

        # Read the response body before storing it in MongoDB.
        response_body = b"".join([
            chunk async for chunk in response.body_iterator
        ])

        status_code = response.status_code

        # Rebuild the response because the original body was consumed.
        response = Response(
            content=response_body,
            status_code=status_code,
            headers=dict(response.headers)
        )

    except Exception as error:
        print("Request processing error:", str(error))

        status_code = 500

        response_body = json.dumps({
            "detail": "Internal server error"
        }).encode("utf-8")

        response = Response(
            content=response_body,
            status_code=500,
            media_type="application/json"
        )

    response_time_ms = (
        time.perf_counter() - start_time
    ) * 1000

    client_ip = (
        request.client.host
        if request.client
        else "unknown"
    )

    # Convert incoming JSON into a MongoDB-compatible Python dictionary.
    try:
        request_payload = (
            json.loads(request_body)
            if request_body
            else {}
        )

        if not isinstance(request_payload, dict):
            request_payload = {"data": request_payload}

    except (json.JSONDecodeError, UnicodeDecodeError):
        request_payload = {
            "raw": request_body.decode("utf-8", errors="replace")
        }

    # Convert the outgoing JSON response into a Python dictionary.
    try:
        response_payload = (
            json.loads(response_body)
            if response_body
            else {}
        )

    except (json.JSONDecodeError, UnicodeDecodeError):
        response_payload = {
            "raw": response_body.decode("utf-8", errors="replace")
        }

    # Store the request audit record in MongoDB.
    try:
        log_api_request(
            endpoint=request.url.path,
            method=request.method,
            client_ip=client_ip,
            request_payload=request_payload,
            response_payload=response_payload,
            status_code=status_code,
            response_time_ms=response_time_ms
        )

    except Exception as error:
        print("MongoDB logging error:", str(error))

    return response


def validate_complaint_text(text: str):
    """Reject empty or shorter-than-ten-character complaint descriptions."""

    if not text or len(text.strip()) < 10:
        raise HTTPException(
            status_code=400,
            detail="Complaint text must contain at least 10 characters."
        )


@app.get("/")
async def home():
    """Return the API health status."""

    return {
        "message": "Railway Complaint Classification API is running",
        "status": "healthy"
    }


@app.post(
    "/api/v1/classify-complaint",
    response_model=ComplaintResponse
)
async def classify_single_complaint(data: ComplaintRequest):
    """Classify one complaint and return its predicted department."""

    start_time = time.perf_counter()

    validate_complaint_text(data.text)

    result = classify_complaint(data.text)

    processing_time = (
        time.perf_counter() - start_time
    ) * 1000

    return {
        "complaint_id": data.complaint_id,
        "assigned_department": result["assigned_department"],
        "confidence": result["confidence"],
        "all_scores": result["all_scores"],
        "processing_time_ms": round(processing_time, 2)
    }


@app.post("/api/v1/classify-complaint/batch")
async def classify_batch_complaints(
    complaints: List[ComplaintRequest]
):
    """Classify multiple complaints in one API request."""

    if not complaints:
        raise HTTPException(
            status_code=400,
            detail="At least one complaint is required."
        )

    if len(complaints) > 10:
        raise HTTPException(
            status_code=400,
            detail="Maximum 10 complaints are allowed per batch."
        )

    # Validate all complaints before processing the batch.
    for complaint in complaints:
        validate_complaint_text(complaint.text)

    start_time = time.perf_counter()

    results = []

    for complaint in complaints:
        prediction = classify_complaint(complaint.text)

        results.append({
            "complaint_id": complaint.complaint_id,
            "assigned_department": prediction["assigned_department"],
            "confidence": prediction["confidence"],
            "all_scores": prediction["all_scores"]
        })

    processing_time = (
        time.perf_counter() - start_time
    ) * 1000

    return {
        "total_complaints": len(results),
        "results": results,
        "processing_time_ms": round(processing_time, 2)
    }
