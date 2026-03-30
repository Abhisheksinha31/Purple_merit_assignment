"""
examples/sample_queries.py
---------------------------
Runs 5 representative sample interactions through the crew pipeline
and prints formatted output to console and saves to examples/outputs/.

This satisfies the assessment requirement:
  "running sample interactions"

Usage:
    python examples/sample_queries.py

Output:
    examples/outputs/sample_<id>.txt  — one file per sample
"""

import os
import sys

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from agents.crew import run_crew

os.makedirs("examples/outputs", exist_ok=True)

SAMPLES = [
    {
        "id": "SAMPLE-1",
        "label": "Simple Prerequisite Check (Eligible)",
        "query": (
            "I have completed CS 61A, CS 61B, and CS 70. "
            "Can I take CS 170 next semester? My major is CS BA."
        ),
    },
    {
        "id": "SAMPLE-2",
        "label": "Simple Prerequisite Check (Not Eligible)",
        "query": (
            "I have only completed CS 61A. Can I take CS 162? "
            "My major is CS BA, target term is Fall 2025."
        ),
    },
    {
        "id": "SAMPLE-3",
        "label": "Course Plan Generation",
        "query": (
            "Please plan my next semester. "
            "Completed: CS 61A, CS 61B, CS 61C, CS 70, MATH 1A, MATH 1B, MATH 54. "
            "Grades: all A or B+. "
            "Major: Computer Science BA. "
            "Target term: Fall 2025. "
            "Max credits: 16."
        ),
    },
    {
        "id": "SAMPLE-4",
        "label": "Multi-Hop Prerequisite Chain",
        "query": (
            "I am a new Berkeley student with no prior college courses completed. "
            "What is the full step-by-step path I need to follow to eventually "
            "enroll in CS 189 (Machine Learning)?"
        ),
    },
    {
        "id": "SAMPLE-5",
        "label": "Safe Abstention (Not in Catalog)",
        "query": (
            "Is CS 170 being offered in Fall 2025? "
            "Who is teaching it and what is the class size?"
        ),
    },
]


def run_samples():
    print("\n" + "=" * 60)
    print("Running 5 sample interactions")
    print("=" * 60)

    for sample in SAMPLES:
        print(f"\n{'─'*60}")
        print(f"[{sample['id']}] {sample['label']}")
        print(f"Query: {sample['query']}")
        print(f"{'─'*60}")

        try:
            response = run_crew(sample["query"])
        except Exception as e:
            response = f"ERROR: {e}"

        print(response)

        # Save to file
        output_path = f"examples/outputs/{sample['id']}.txt"
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(f"Sample ID : {sample['id']}\n")
            f.write(f"Label     : {sample['label']}\n")
            f.write(f"Query     : {sample['query']}\n")
            f.write(f"{'='*60}\n\n")
            f.write(response)

        print(f"\n[Saved → {output_path}]")


if __name__ == "__main__":
    run_samples()
