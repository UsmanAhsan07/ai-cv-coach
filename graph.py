"""LangGraph 2-node workflow for CV analysis and interview preparation."""

import os
from typing import Any, TypedDict

from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from rag_service import GEMINI_API_KEY


class CVAnalysis(BaseModel):
    candidate_name: str = Field(description="Full name of the candidate from the CV")
    match_score: int = Field(ge=0, le=100, description="Job match score from 0 to 100")
    strengths: list[str] = Field(description="Key strengths matching the job description")
    missing_skills: list[str] = Field(description="Required skills or experience missing from the CV")


class InterviewQuestion(BaseModel):
    question: str = Field(description="Tailored interview question")
    sample_answer: str = Field(description="Brief strong sample answer")


class InterviewPrep(BaseModel):
    questions: list[InterviewQuestion] = Field(
        description="Exactly 5 tailored interview questions with brief sample answers"
    )


class CVCoachState(TypedDict):
    job_role: str
    job_description: str
    cv_text: str
    vector_store: Any
    analysis: dict[str, Any]
    interview_prep: list[dict[str, str]]


llm = ChatGoogleGenerativeAI(
    model = "gemini-3.5-flash-lite",
    api_key=GEMINI_API_KEY or os.getenv("GEMINI_API_KEY", ""),
    temperature=0, max_retries=3,
)


def analyze_cv(state: CVCoachState) -> dict[str, Any]:
    """Retrieve relevant CV sections via FAISS and score against the job description."""
    retriever = state["vector_store"].as_retriever(search_kwargs={"k": 5})
    docs = retriever.invoke(state["job_description"])
    retrieved_context = "\n\n".join(doc.page_content for doc in docs)
    header_context = state["cv_text"][:800]

    prompt = (
        f"You are an expert technical recruiter evaluating a candidate for '{state['job_role']}'.\n\n"
        f"Job Description:\n{state['job_description']}\n\n"
        f"CV Header / Overview:\n{header_context}\n\n"
        f"Relevant Retrieved CV Sections:\n{retrieved_context}\n\n"
        "Extract the candidate_name, assign a realistic match_score (0-100), "
        "and list key strengths and missing_skills."
    )
    structured_llm = llm.with_structured_output(CVAnalysis)
    result = structured_llm.invoke(prompt)
    return {"analysis": result.model_dump()}


def generate_interview_prep(state: CVCoachState) -> dict[str, Any]:
    """Generate 5 tailored interview questions and sample answers."""
    analysis = state["analysis"]
    prompt = (
        f"You are an interview coach preparing a candidate for the '{state['job_role']}' role.\n\n"
        f"Missing Skills: {analysis.get('missing_skills', [])}\n"
        f"Candidate CV:\n{state['cv_text'][:4000]}\n\n"
        "Generate exactly 5 tailored interview questions addressing the CV and missing skills, "
        "each with a brief, practical sample answer."
    )
    structured_llm = llm.with_structured_output(InterviewPrep)
    result = structured_llm.invoke(prompt)
    return {"interview_prep": [q.model_dump() for q in result.questions[:5]]}


builder = StateGraph(CVCoachState)
builder.add_node("analyze_cv", analyze_cv)
builder.add_node("generate_interview_prep", generate_interview_prep)
builder.add_edge(START, "analyze_cv")
builder.add_edge("analyze_cv", "generate_interview_prep")
builder.add_edge("generate_interview_prep", END)

cv_graph = builder.compile()
