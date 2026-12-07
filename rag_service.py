"""RAG and database utilities for AI CV Screener & Interview Coach."""

import os
from typing import Any

from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from supabase import Client, create_client

load_dotenv()

SUPABASE_URL = os.getenv("SUPABASE_URL", "")
SUPABASE_KEY = os.getenv("SUPABASE_KEY", "")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")

if not all([SUPABASE_URL, SUPABASE_KEY, GEMINI_API_KEY]):
    raise RuntimeError(
        "Missing required environment variables: SUPABASE_URL, SUPABASE_KEY, or GEMINI_API_KEY."
    )

supabase: Client = create_client(SUPABASE_URL, SUPABASE_KEY)
embeddings = GoogleGenerativeAIEmbeddings(
    model = "models/gemini-embedding-001",
    api_key=GEMINI_API_KEY,
    max_retries=3,
)


def process_cv_pdf(file_path: str) -> tuple[FAISS, str]:
    """Load a CV PDF, split it into chunks, and build an in-memory FAISS index."""
    documents = PyPDFLoader(file_path).load()
    full_text = "\n\n".join(doc.page_content for doc in documents if doc.page_content).strip()
    if not full_text:
        raise ValueError(f"No readable text extracted from PDF: {file_path}")

    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = splitter.split_documents(documents)
    vector_store = FAISS.from_documents(chunks, embeddings)
    return vector_store, full_text


def save_report_to_db(
    candidate_name: str,
    job_role: str,
    match_score: int,
    analysis_result: dict[str, Any],
) -> Any:
    """Insert a CV screening report into the Supabase `cv_reports` table."""
    payload = {
        "candidate_name": candidate_name,
        "job_role": job_role,
        "match_score": match_score,
        "analysis_result": analysis_result,
    }
    return supabase.table("cv_reports").insert(payload).execute()
