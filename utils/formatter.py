"""
utils/formatter.py
------------------
Validates and enforces the mandatory 5-section output format for every response.
Also handles safe abstention when no relevant context was retrieved.
"""

import re

REQUIRED_HEADERS = [
    "**Answer / Plan:**",
    "**Why (requirements/prereqs satisfied):**",
    "**Citations:**",
    "**Clarifying Questions (if needed):**",
    "**Assumptions / Not in catalog:**",
]

HEADER_VARIANTS = {
    "**Answer / Plan:**": [
        r"^\s*\*{0,2}\s*answer\s*/\s*plan\s*:\s*\*{0,2}\s*$",
        r"^\s*#{1,6}\s*\d*\.?\s*answer\s*/\s*plan\s*$",
    ],
    "**Why (requirements/prereqs satisfied):**": [
        r"^\s*\*{0,2}\s*why\s*:\s*\*{0,2}\s*$",
        r"^\s*\*{0,2}\s*why\s*\(requirements\s*/\s*prereqs\s*satisfied\)\s*:\s*\*{0,2}\s*$",
        r"^\s*#{1,6}\s*\d*\.?\s*why\s*$",
    ],
    "**Citations:**": [
        r"^\s*\*{0,2}\s*citations\s*:\s*\*{0,2}\s*$",
        r"^\s*#{1,6}\s*\d*\.?\s*citations\s*$",
    ],
    "**Clarifying Questions (if needed):**": [
        r"^\s*\*{0,2}\s*clarifying\s*questions\s*:\s*\*{0,2}\s*$",
        r"^\s*#{1,6}\s*\d*\.?\s*clarifying\s*questions\s*$",
    ],
    "**Assumptions / Not in catalog:**": [
        r"^\s*\*{0,2}\s*assumptions\s*:\s*\*{0,2}\s*$",
        r"^\s*\*{0,2}\s*assumptions\s*/\s*not\s*in\s*catalog\s*:\s*\*{0,2}\s*$",
        r"^\s*#{1,6}\s*\d*\.?\s*assumptions\s*$",
    ],
}

ABSTENTION_RESPONSE = """**Answer / Plan:**
I don't have that information in the provided catalog/policies.

**Why (requirements/prereqs satisfied):**
No relevant documents were found in the UC Berkeley catalog for this query.
The requested information (e.g., course availability by semester, specific
professor assignments, waitlist policies, or transfer equivalency decisions)
is not contained in the catalog pages that were ingested.

**Citations:**
- None (no relevant catalog text was retrieved for this query)

**Clarifying Questions (if needed):**
None

**Assumptions / Not in catalog:**
This information is not available in the provided catalog documents.
Suggested next steps:
- Contact your academic advisor
- Check the Schedule of Classes: https://classes.berkeley.edu/
- Visit the EECS department website: https://eecs.berkeley.edu/
- Contact the registrar: https://registrar.berkeley.edu/
"""


def validate_output(text: str) -> dict:
    """
    Check that all 5 required headers are present.
    Returns dict with 'valid', 'missing_headers', and 'formatted' keys.
    """
    missing = [h for h in REQUIRED_HEADERS if h not in text]
    return {
        "valid": len(missing) == 0,
        "missing_headers": missing,
        "formatted": text,
    }


def enforce_abstention_if_no_context(retrieved_chunks: list) -> str | None:
    """
    If no chunks were retrieved (or retriever flagged no relevant results),
    return the safe abstention response. Otherwise return None.
    """
    if not retrieved_chunks:
        return ABSTENTION_RESPONSE
    # Check if all chunks are below relevance threshold
    all_low_score = all(
        c.get("score", 1.0) < 0.25 for c in retrieved_chunks
    )
    if all_low_score:
        return ABSTENTION_RESPONSE
    return None


def add_missing_headers(text: str) -> str:
    """
    If some headers are missing from the response, append them with placeholder text.
    Used as a fallback to ensure format compliance.
    """
    for canonical, patterns in HEADER_VARIANTS.items():
        for pattern in patterns:
            text = re.sub(pattern, canonical, text, flags=re.IGNORECASE | re.MULTILINE)

    for header in REQUIRED_HEADERS:
        if header not in text:
            text += f"\n\n{header}\nNone"
    return text


def format_prerequisite_decision(
    decision: str,
    evidence: str,
    next_step: str,
    citations: list[str],
    clarifying_questions: list[str] = None,
    assumptions: str = "None",
) -> str:
    """
    Helper to build a properly formatted prerequisite eligibility response.

    Args:
        decision: "Eligible" | "Not Eligible" | "Need More Info"
        evidence: text explaining the evidence
        next_step: what the student should do
        citations: list of citation strings
        clarifying_questions: list of questions or None
        assumptions: any assumptions made
    """
    cq_text = "\n".join(f"- {q}" for q in (clarifying_questions or [])) or "None"
    cit_text = "\n".join(f"- {c}" for c in citations) if citations else "- None"

    return f"""**Answer / Plan:**
Decision: {decision}

{evidence}

Next Step: {next_step}

**Why (requirements/prereqs satisfied):**
{evidence}

**Citations:**
{cit_text}

**Clarifying Questions (if needed):**
{cq_text}

**Assumptions / Not in catalog:**
{assumptions}
"""
