"""FastAPI backend for AI CV Screener & Interview Coach."""

import os
import tempfile
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse

from graph import cv_graph
from rag_service import process_cv_pdf, save_report_to_db, supabase

app = FastAPI(title="AI CV Screener & Interview Coach")
INDEX_HTML = Path(__file__).resolve().parent / "index.html"

from pathlib import Path
from fastapi.responses import FileResponse

INDEX_HTML = Path(__file__).resolve().parent / "index.html"

@app.get("/")
def serve_frontend() -> FileResponse:
    """Serve the single-page frontend."""
    return FileResponse(INDEX_HTML)


@app.post("/analyze-cv")
async def analyze_cv_endpoint(
    file: UploadFile = File(...),
    job_role: str = Form(
    ...,
    description="Yahan job ka title likhein",
    examples=["Python AI Developer"],
),
job_description: str = Form(
    ...,
    description="Yahan poori job description copy-paste karein",
    examples=[
        "Looking for a Python developer skilled in FastAPI"
    ],
),
) -> dict[str, Any]:
    """Upload a CV PDF, run the LangGraph screening workflow, and persist the report."""
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    tmp_path = ""
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(await file.read())
            tmp_path = tmp.name

        vector_store, cv_text = process_cv_pdf(tmp_path)
        result = cv_graph.invoke(
            {
                "job_role": job_role,
                "job_description": job_description,
                "cv_text": cv_text,
                "vector_store": vector_store,
            }
        )

        analysis = result["analysis"]
        full_report = {
            **analysis,
            "interview_prep": result["interview_prep"],
        }
        save_report_to_db(
            candidate_name=analysis["candidate_name"],
            job_role=job_role,
            match_score=analysis["match_score"],
            analysis_result=full_report,
        )

        return {
            "candidate_name": analysis["candidate_name"],
            "job_role": job_role,
            "match_score": analysis["match_score"],
            "analysis_result": full_report,
        }
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)


@app.get("/reports")
def get_reports() -> dict[str, Any]:
    """Fetch all saved CV screening reports from Supabase."""
    response = supabase.table("cv_reports").select("*").execute()
    return {"reports": response.data}
