"""FastAPI entrypoint for MedText2KG."""

from fastapi import FastAPI
from pydantic import BaseModel


class HealthResponse(BaseModel):
    """Health check response schema."""

    status: str
    service: str


app = FastAPI(
    title="MedText2KG API",
    description="Medical Ontology-Aware Text-to-Knowledge-Graph API",
    version="0.1.0",
)


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """Service health check endpoint."""
    return HealthResponse(status="ok", service="medtext2kg")
