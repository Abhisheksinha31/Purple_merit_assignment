"""
agents/crew.py
--------------
Assembles and runs the 4-agent CrewAI pipeline:
  1. Intake Agent       — extracts/normalises student profile
  2. Retriever Agent    — fetches relevant catalog chunks from FAISS
  3. Planner Agent      — generates grounded answer or course plan
  4. Verifier Agent     — audits output for missing citations / hallucinations

Usage:
    from agents.crew import run_crew
    response = run_crew("Can I take CS 170 if I've completed CS 61B and CS 70?")
"""

import os
import re
from dotenv import load_dotenv
from crewai import Agent, Task, Crew, Process
from langchain_google_vertexai import ChatVertexAI

from pipeline.retrieve import get_retriever
from utils.prompts import (
    INTAKE_SYSTEM_PROMPT,
    RETRIEVER_SYSTEM_PROMPT,
    PLANNER_SYSTEM_PROMPT,
    VERIFIER_SYSTEM_PROMPT,
)
from utils.formatter import (
    ABSTENTION_RESPONSE,
    enforce_abstention_if_no_context,
    add_missing_headers,
    validate_output,
)

load_dotenv()


def _env_flag(name: str, default: str = "false") -> bool:
    return os.getenv(name, default).strip().lower() in {"1", "true", "yes", "on"}


HARD_UNSUPPORTED_HINTS = [
    "waitlist",
    "professor",
    "instructor",
    "teaching",
    "waive",
    "waiver",
    "instructor consent",
    "community college",
    "transfer",
    "articulation",
]

SUPPORTED_INTENT_HINTS = [
    "can i take",
    "am i eligible",
    "eligible",
    "prereq",
    "prerequisite",
    "requirement",
    "what do i need",
    "path to",
    "plan",
    "what should i take",
    "how many units",
    "pass/not pass",
    "p/np",
]


def _should_force_abstention(student_query: str) -> bool:
    """
    For assignment "not in docs" questions, abstain deterministically instead
    of relying on model behavior.
    """
    q = student_query.lower()

    if any(token in q for token in HARD_UNSUPPORTED_HINTS):
        return True

    asks_term_offering = (
        ("offered" in q or "offer" in q)
        and any(token in q for token in ["fall", "spring", "summer", "semester", "202", "next term"])
    )
    if asks_term_offering:
        return True

    asks_schedule_only = (
        "next semester" in q
        and not any(token in q for token in SUPPORTED_INTENT_HINTS)
    )
    if asks_schedule_only:
        return True

    return False

# ── LLM configuration ──────────────────────────────────────────────────────
# Using Vertex AI Gemini with Google Cloud credentials.
def get_llm():
    project_id = os.getenv("GOOGLE_CLOUD_PROJECT")
    if not project_id:
        raise ValueError(
            "Missing GOOGLE_CLOUD_PROJECT in environment. Add it to .env."
        )

    credentials_path = os.getenv("GOOGLE_APPLICATION_CREDENTIALS")
    if not credentials_path:
        raise ValueError(
            "Missing GOOGLE_APPLICATION_CREDENTIALS in environment. Set it to your service-account JSON path."
        )

    if not os.path.exists(credentials_path):
        raise ValueError(
            f"GOOGLE_APPLICATION_CREDENTIALS points to a missing file: {credentials_path}"
        )

    model_name = os.getenv("VERTEX_MODEL", "gemini-2.5-flash")
    location = os.getenv("GOOGLE_CLOUD_LOCATION", "us-central1")

    return ChatVertexAI(
        model_name=model_name,
        project=project_id,
        location=location,
        temperature=0,
    )


# ── Custom retrieval tool for the Retriever Agent ──────────────────────────
from langchain_core.tools import tool

retriever = get_retriever(k=6)


@tool("catalog_search")
def catalog_search(query: str) -> str:
    """Search Berkeley course/policy docs and return cited chunks for a query."""
    results = retriever.retrieve(query)
    if not retriever.has_relevant_results(results, threshold=0.32, query=query):
        return f"NO RELEVANT CATALOG TEXT FOUND FOR: {query}"
    return retriever.format_context(results)


def _run_local_retrieval_mode(student_query: str, reason: str) -> str:
    """
    Fallback mode that does not require an external LLM.
    Returns top retrieved catalog excerpts with citations and clear caveats.
    """
    local_retriever = get_retriever(k=6)
    results = local_retriever.retrieve(student_query)

    abstention = enforce_abstention_if_no_context(results)
    if abstention:
        return abstention

    if not local_retriever.has_relevant_results(results, threshold=0.32, query=student_query):
        return ABSTENTION_RESPONSE

    top_chunks = results[:4]
    excerpt_lines = []
    citation_lines = []
    for chunk in top_chunks:
        snippet = " ".join(str(chunk.get("text", "")).split())[:240]
        excerpt_lines.append(
            f"- {snippet}... [{chunk['chunk_id']}]"
        )
        citation_lines.append(
            f"- [{chunk['chunk_id']}] {chunk['source_title']} — {chunk['source_url']}"
        )

    excerpt_block = "\n".join(excerpt_lines)
    citation_block = "\n".join(citation_lines)

    return (
        "**Answer / Plan:**\n"
        "Running in local retrieval-only mode (no external LLM provider). "
        "Here are the most relevant official catalog excerpts for your question:\n"
        f"{excerpt_block}\n\n"
        "**Why (requirements/prereqs satisfied):**\n"
        f"Local mode was used because: {reason}. This mode surfaces grounded evidence but does not perform full multi-agent reasoning.\n\n"
        "**Citations:**\n"
        f"{citation_block}\n\n"
        "**Clarifying Questions (if needed):**\n"
        "- If you want a direct eligibility decision, share completed courses with exact Berkeley codes.\n"
        "- If you want a semester plan, include target term and max units.\n\n"
        "**Assumptions / Not in catalog:**\n"
        "No non-catalog assumptions were used."
    )


# ── Agent definitions ──────────────────────────────────────────────────────

def make_intake_agent(llm) -> Agent:
    return Agent(
        role="Student Intake Specialist",
        goal=(
            "Extract all required student profile fields from the user's message. "
            "Normalize course names to official Berkeley codes. "
            "Ask 1–5 clarifying questions if any critical field is missing. "
            "Return a complete, structured student profile before any planning occurs."
        ),
        backstory=(
            "You are a precise academic advisor intake officer at UC Berkeley. "
            "You never make assumptions about a student's background — you always "
            "ask. You normalize informal course names to official catalog codes "
            "(e.g., 'intro to CS' → 'CS 61A', 'AI class' → 'CS 188')."
        ),
        llm=llm,
        verbose=False,
        allow_delegation=False,
        system_template=INTAKE_SYSTEM_PROMPT,
    )


def make_retriever_agent(llm) -> Agent:
    return Agent(
        role="Catalog Retriever Specialist",
        goal=(
            "Retrieve the most relevant excerpts from the UC Berkeley course catalog "
            "and academic policies for the student's question. "
            "Always include chunk_id and source URL. "
            "For prerequisite chains, retrieve chunks for each course separately. "
            "Never paraphrase or summarize — return raw retrieved text."
        ),
        backstory=(
            "You are a precision search specialist who retrieves exact catalog "
            "text. You never invent or infer information. You use the catalog_search "
            "tool methodically, running separate searches for each course in a chain."
        ),
        llm=llm,
        tools=[catalog_search],
        verbose=False,
        allow_delegation=False,
        system_template=RETRIEVER_SYSTEM_PROMPT,
    )


def make_planner_agent(llm) -> Agent:
    return Agent(
        role="Course Planning Advisor",
        goal=(
            "Using ONLY the retrieved catalog excerpts, produce a grounded, "
            "fully-cited answer or course plan. Never use outside knowledge. "
            "If information is missing from the retrieved context, use safe abstention."
        ),
        backstory=(
            "You are an expert Berkeley academic advisor who strictly follows "
            "only what is written in official catalog documents. You never guess. "
            "Every single claim you make has a citation."
        ),
        llm=llm,
        verbose=False,
        allow_delegation=False,
        system_template=PLANNER_SYSTEM_PROMPT,
    )


def make_verifier_agent(llm) -> Agent:
    return Agent(
        role="Citation Auditor and Compliance Checker",
        goal=(
            "Audit the Planner's output for missing citations, unsupported claims, "
            "and format compliance. Flag any claim that is not backed by a cited chunk. "
            "Output VERIFIED or REWRITE REQUIRED with specific issues."
        ),
        backstory=(
            "You are a meticulous quality auditor who reviews every factual claim "
            "in academic advising responses. You care deeply about accuracy. "
            "A student acting on wrong advice could fail a course or waste a semester."
        ),
        llm=llm,
        verbose=False,
        allow_delegation=False,
        system_template=VERIFIER_SYSTEM_PROMPT,
    )


# ── Crew assembly ──────────────────────────────────────────────────────────

def run_crew(student_query: str) -> str:
    """
    Run the full 4-agent pipeline on a student query.
    Returns the final verified response string.
    """
    if _should_force_abstention(student_query):
        return ABSTENTION_RESPONSE

    force_local_mode = _env_flag("LOCAL_MODE", "false") or _env_flag("DISABLE_LLM", "false")
    if force_local_mode:
        return _run_local_retrieval_mode(
            student_query,
            reason="LOCAL_MODE or DISABLE_LLM is enabled",
        )

    try:
        llm = get_llm()
    except ValueError as exc:
        return _run_local_retrieval_mode(student_query, reason=str(exc))

    intake = make_intake_agent(llm)
    retriever_agent = make_retriever_agent(llm)
    planner = make_planner_agent(llm)
    verifier = make_verifier_agent(llm)

    # Task 1: Intake — extract/normalise student profile
    task_intake = Task(
        description=(
            f"Process this student query and extract all profile information:\n\n"
            f"STUDENT QUERY: {student_query}\n\n"
            "Return a best-effort student profile JSON in all cases. "
            "If required fields are missing, set them to Unknown/default values and "
            "include 1-5 clarifying questions in a `clarifying_questions` array. "
            "Do not stop the pipeline due to missing fields."
        ),
        agent=intake,
        expected_output=(
            "A JSON block with profile fields and optional clarifying_questions."
        ),
    )

    # Task 2: Retrieval — fetch relevant catalog text
    task_retrieve = Task(
        description=(
            "Using the student profile from the previous task and the student's "
            "original question, retrieve all relevant catalog excerpts needed to "
            "answer the question.\n\n"
            f"ORIGINAL QUESTION: {student_query}\n\n"
            "You MUST call the catalog_search tool at least once using the original question. "
            "If the question is a chain/program question, call catalog_search multiple times with "
            "focused sub-queries. Do not return intake text as retrieval output. "
            "For prerequisite questions, search for EACH course in the chain. "
            "For course plan questions, search for degree requirements AND each "
            "candidate course's prerequisites. "
            "Return ALL retrieved text with chunk_id and URL for every excerpt."
        ),
        agent=retriever_agent,
        expected_output=(
            "All relevant catalog excerpts with chunk_id and source URL for each, "
            "formatted clearly. Multiple search results for chain questions."
        ),
        context=[task_intake],
    )

    # Task 3: Planning — generate grounded response
    task_plan = Task(
        description=(
            "Using ONLY the retrieved catalog excerpts from the previous task, "
            "generate a complete, grounded answer to the student's question.\n\n"
            f"ORIGINAL QUESTION: {student_query}\n\n"
            "Follow the mandatory output format exactly. "
            "Cite every factual claim. "
            "If information is not in the retrieved context, use safe abstention."
        ),
        agent=planner,
        expected_output=(
            "A 5-section structured response: "
            "Answer/Plan, Why, Citations, Clarifying Questions, Assumptions."
        ),
        context=[task_intake, task_retrieve],
    )

    # Task 4: Verification — audit output quality
    task_verify = Task(
        description=(
            "Audit the Planner's response from the previous task.\n\n"
            "Check every factual claim for citations. "
            "Do NOT require catalog citations for facts explicitly provided by the student profile/input. "
            "Flag any claim not backed by a retrieved chunk. "
            "Check all 5 output format sections are present. "
            "Flag any course availability claims (schedules are NOT in catalog). "
            "Output VERIFIED or REWRITE REQUIRED with specific issues."
        ),
        agent=verifier,
        expected_output=(
            "Either 'VERIFIED ✓' with a summary, "
            "or 'REWRITE REQUIRED ✗' with a list of specific issues."
        ),
        context=[task_plan],
    )

    crew = Crew(
        agents=[intake, retriever_agent, planner, verifier],
        tasks=[task_intake, task_retrieve, task_plan, task_verify],
        process=Process.sequential,
        verbose=False,
    )

    try:
        result = crew.kickoff()
    except Exception as exc:
        msg = str(exc)
        lowered = msg.lower()
        is_quota_or_rate_issue = (
            "429" in msg
            or "resource_exhausted" in lowered
            or "quota" in lowered
            or "rate limit" in lowered
            or "too many requests" in lowered
        )
        if is_quota_or_rate_issue:
            return _run_local_retrieval_mode(
                student_query,
                reason="Vertex AI quota/rate limit was reached",
            )
        raise

    def _task_text(obj) -> str:
        for attr in ("exported_output", "raw", "output", "result"):
            value = getattr(obj, attr, None)
            if isinstance(value, str) and value.strip():
                return value.strip()
        return str(obj).strip()

    def _extract_chunk_map(text: str) -> dict[str, tuple[str, str]]:
        """
        Parse retriever output blocks and return chunk_id -> (source_title, source_url).
        """
        chunk_map: dict[str, tuple[str, str]] = {}
        if not text:
            return chunk_map

        pattern = re.compile(
            r"\[CHUNK_ID:\s*(?P<chunk>[^\]]+)\]\s*\n"
            r"\[SOURCE:\s*(?P<source>[^\]]+)\]\s*\n"
            r"\[URL:\s*(?P<url>[^\]]+)\]",
            flags=re.IGNORECASE,
        )
        for match in pattern.finditer(text):
            chunk_id = match.group("chunk").strip()
            source = match.group("source").strip()
            url = match.group("url").strip()
            if chunk_id:
                chunk_map[chunk_id] = (source, url)
        return chunk_map

    def _extract_referenced_chunk_ids(text: str) -> list[str]:
        # Accept common chunk IDs like CS61B_chunk_0001.
        ids = re.findall(r"\b[A-Za-z0-9]+_chunk_\d+\b", text)
        ordered = []
        seen = set()
        for chunk_id in ids:
            if chunk_id not in seen:
                seen.add(chunk_id)
                ordered.append(chunk_id)
        return ordered

    def _has_any_citation(text: str) -> bool:
        return bool(re.search(r"\b[A-Za-z0-9]+_chunk_\d+\b", text)) or "[source:" in text.lower()

    def _normalize_headings(text: str) -> str:
        """
        Normalize common heading variants and force key section headings to
        start on their own lines for cleaner UI rendering.
        """
        replacements = {
            "Citation Details (resolved):": "**Citation Details:**",
            "**Citation Details (resolved):**": "**Citation Details:**",
            "Why (requirements/prereqs satisfied):": "**Why (requirements/prereqs satisfied):**",
            "Clarifying Questions (if needed):": "**Clarifying Questions (if needed):**",
            "Assumptions / Not in catalog:": "**Assumptions / Not in catalog:**",
        }
        for old, new in replacements.items():
            text = text.replace(old, new)

        section_headings = [
            "**Why (requirements/prereqs satisfied):**",
            "**Clarifying Questions (if needed):**",
            "**Assumptions / Not in catalog:**",
            "**Citation Details:**",
        ]
        for heading in section_headings:
            text = re.sub(
                rf"(?<!\n){re.escape(heading)}",
                f"\n\n{heading}",
                text,
            )

        return text.lstrip("\n")

    # Post-process: ensure output format compliance
    result_str = _task_text(result)

    # Crew returns the last task output (Verifier). If verifier requests rewrite,
    # return the Planner draft (with citations) and append verifier notes so the
    # user still receives a usable grounded answer.
    plan_output_obj = getattr(task_plan, "output", None)
    plan_text = ""
    if plan_output_obj is not None:
        plan_text = _task_text(plan_output_obj)

    verifier_has_full_sections = validate_output(result_str).get("valid", False)
    if plan_text and not verifier_has_full_sections:
        result_str = (
            f"{plan_text}\n\n"
            "**Verifier Notes:**\n"
            f"{result_str.strip()}"
        )

    # Ensure users always see concrete citation details (source + URL), even
    # when the model emits only chunk IDs in citations.
    retrieve_output_obj = getattr(task_retrieve, "output", None)
    retrieve_text = _task_text(retrieve_output_obj) if retrieve_output_obj else ""
    chunk_map = _extract_chunk_map(retrieve_text)
    referenced_ids = _extract_referenced_chunk_ids(result_str)
    resolved_lines = []
    for chunk_id in referenced_ids:
        if chunk_id in chunk_map:
            source, url = chunk_map[chunk_id]
            resolved_lines.append(
                f"- Source: {source} | Chunk: {chunk_id} | URL: [Open source]({url})"
            )

    if resolved_lines and "**Citation Details:**" not in result_str:
        result_str += (
            "\n\n**Citation Details:**\n"
            + "\n".join(resolved_lines)
        )

    # If a supported query returns without any grounded citations, use a
    # deterministic retrieval-only fallback to preserve assignment grounding.
    if not _should_force_abstention(student_query) and not _has_any_citation(result_str):
        result_str = _run_local_retrieval_mode(
            student_query,
            reason="Planner output missing grounded citations",
        )

    result_str = add_missing_headers(result_str)
    result_str = _normalize_headings(result_str)
    return result_str


if __name__ == "__main__":
    # Quick test
    test_query = "I've completed CS 61A and CS 61B. Can I take CS 170 next semester?"
    print(f"\nTest query: {test_query}\n")
    print("=" * 60)
    response = run_crew(test_query)
    print("\nFINAL RESPONSE:")
    print(response)
