"""
eval/run_eval.py
----------------
Runs all 25 evaluation queries through the crew pipeline and
produces a structured report.

Usage:
    python eval/run_eval.py

Output:
    eval/results/eval_results.json    - full per-query results
    eval/results/eval_summary.txt     - human-readable summary report

Metrics computed automatically:
  - Citation coverage rate (% responses with >=1 citation)
  - Format compliance rate (% responses with all mandatory sections)
  - Abstention accuracy (% of not_in_docs queries that correctly abstained)
"""

import datetime
import json
import os
import sys
import time

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from agents.crew import run_crew

os.makedirs("eval/results", exist_ok=True)

ABSTENTION_MARKERS = [
    "i don't have that information in the provided catalog/policies",
    "not available in the provided catalog documents",
    "no relevant documents were found in the uc berkeley catalog",
]
CITATION_MARKER = "[Source:"
REQUIRED_HEADERS = [
    "**Answer / Plan:**",
    "**Why (requirements/prereqs satisfied):**",
    "**Citations:**",
    "**Clarifying Questions (if needed):**",
    "**Assumptions / Not in catalog:**",
]


def has_citation(response: str) -> bool:
    return CITATION_MARKER in response or "chunk_" in response.lower()


def correctly_abstained(response: str) -> bool:
    lower = response.lower()
    return any(marker in lower for marker in ABSTENTION_MARKERS)


def has_required_structure(response: str) -> bool:
    return all(header in response for header in REQUIRED_HEADERS)


def run_evaluation(queries_path: str = "eval/queries.json", max_queries: int | None = None):
    with open(queries_path, "r", encoding="utf-8") as f:
        queries = json.load(f)

    if max_queries:
        queries = queries[:max_queries]

    results = []
    total = len(queries)

    print(f"\n{'=' * 60}")
    print(f"Running evaluation on {total} queries...")
    print(f"Started at: {datetime.datetime.now().strftime('%H:%M:%S')}")
    print(f"{'=' * 60}\n")

    for i, q in enumerate(queries, 1):
        print(f"\n[{i}/{total}] Query ID: {q['id']} ({q['category']})")
        print(f"  Query: {q['query'][:80]}...")

        start_time = time.time()
        try:
            response = run_crew(q["query"])
            elapsed = time.time() - start_time
            error = None
        except Exception as exc:
            response = f"ERROR: {str(exc)}"
            elapsed = time.time() - start_time
            error = str(exc)
            print(f"  [ERROR] {exc}")

        citation_present = has_citation(response)
        abstained = correctly_abstained(response)
        structure_ok = has_required_structure(response)
        is_nd_query = q["category"] == "not_in_docs"

        result = {
            "id": q["id"],
            "category": q["category"],
            "query": q["query"],
            "expected_decision": q["expected_decision"],
            "expected_citation": q["expected_citation_required"],
            "response": response,
            "has_citation": citation_present,
            "correctly_abstained": abstained if is_nd_query else None,
            "has_required_structure": structure_ok,
            "response_time_sec": round(elapsed, 2),
            "error": error,
            "manual_grade": {
                "eligibility_correct": None,
                "reasoning_quality": None,
                "citation_quality": None,
                "notes": "",
            },
        }
        results.append(result)

        abstain_label = "Y" if abstained else ("N" if is_nd_query else "NA")
        print(
            f"  [Citation: {'Y' if citation_present else 'N'}] "
            f"[Format: {'Y' if structure_ok else 'N'}] "
            f"[Abstained: {abstain_label}] "
            f"[Time: {elapsed:.1f}s]"
        )

        time.sleep(2)

    results_path = "eval/results/eval_results.json"
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    total_q = len(results)
    with_citations = sum(1 for r in results if r["has_citation"])
    citation_rate = 100 * with_citations / total_q if total_q else 0

    citation_required = [r for r in results if r.get("expected_citation")]
    citation_required_with_citations = sum(1 for r in citation_required if r.get("has_citation"))
    citation_required_rate = (
        100 * citation_required_with_citations / len(citation_required)
        if citation_required
        else 0
    )

    citation_expectation_matches = sum(
        1
        for r in results
        if bool(r.get("has_citation")) == bool(r.get("expected_citation"))
    )
    citation_expectation_rate = 100 * citation_expectation_matches / total_q if total_q else 0

    with_structure = sum(1 for r in results if r.get("has_required_structure"))
    structure_rate = 100 * with_structure / total_q if total_q else 0

    nd_queries = [r for r in results if r["category"] == "not_in_docs"]
    abstained_correctly = sum(1 for r in nd_queries if r["correctly_abstained"])
    abstention_rate = 100 * abstained_correctly / len(nd_queries) if nd_queries else 0

    errored = sum(1 for r in results if r["error"])

    summary = f"""
EVALUATION SUMMARY
==================
Date: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M')}
Total queries: {total_q}
Errors: {errored}

AUTOMATIC METRICS:
------------------
Citation Coverage Rate (all queries)      : {with_citations}/{total_q} ({citation_rate:.1f}%)
Citation Coverage Rate (required queries) : {citation_required_with_citations}/{len(citation_required)} ({citation_required_rate:.1f}%)
Citation Expectation Accuracy             : {citation_expectation_matches}/{total_q} ({citation_expectation_rate:.1f}%)
Format Compliance Rate : {with_structure}/{total_q} ({structure_rate:.1f}%)
Abstention Accuracy    : {abstained_correctly}/{len(nd_queries)} ({abstention_rate:.1f}%)
  (not_in_docs queries that correctly abstained)

MANUAL GRADING REQUIRED:
------------------------
  - Prereq eligibility correctness (PC-01 to PC-10)
  - Chain question correctness (CH-01 to CH-05)
  - Program requirement accuracy (PR-01 to PR-05)

  Edit eval/results/eval_results.json and fill in the
  'manual_grade' fields for each result.

RUBRIC FOR MANUAL GRADING:
---------------------------
Eligibility correctness:
  True  = Decision matches expected (Eligible/Not Eligible) AND evidence is correct
  False = Wrong decision OR correct decision but wrong evidence

Citation quality (1-5):
  5 = Every claim cited, chunk_id + URL present
  4 = Most claims cited, minor gaps
  3 = Some claims cited
  2 = Very few citations
  1 = No citations despite factual claims

Reasoning quality (1-5):
  5 = Clear step-by-step reasoning matching catalog text
  4 = Mostly correct reasoning, minor gap
  3 = Partially correct
  2 = Confused or mostly incorrect
  1 = No reasoning

Full results saved to: {results_path}
"""

    summary_path = "eval/results/eval_summary.txt"
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write(summary)

    print(summary)
    print(f"Full results -> {results_path}")
    print(f"Summary      -> {summary_path}")


if __name__ == "__main__":
    run_evaluation(max_queries=None)
