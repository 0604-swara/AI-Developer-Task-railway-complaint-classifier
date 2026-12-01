from pydantic import BaseModel, Field

class ComplaintRequest(BaseModel):
    """Validate the complaint ID and text received by the API."""

    complaint_id: str = Field(..., min_length=1)
    text: str

class ComplaintResponse(BaseModel):
    """Define the response structure for single complaint classification."""

    complaint_id: str
    assigned_department: str
    confidence: float
    all_scores: list
    processing_time_ms: float
