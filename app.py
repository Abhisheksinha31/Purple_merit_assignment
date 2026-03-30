"""
app.py
------
Gradio UI for the UC Berkeley Course Planning Assistant.

Usage:
    python app.py

Opens at: http://localhost:7860
"""

import json
import os
from collections import Counter

import gradio as gr
from agents.crew import run_crew

# ── Helper ─────────────────────────────────────────────────────────────────

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
EVAL_QUERIES_PATH = os.path.join(BASE_DIR, "eval", "queries.json")
EVAL_SUMMARY_PATH = os.path.join(BASE_DIR, "eval", "results", "eval_summary.txt")
EVAL_RESULTS_PATH = os.path.join(BASE_DIR, "eval", "results", "eval_results.json")
EXAMPLE_OUTPUTS_DIR = os.path.join(BASE_DIR, "examples", "outputs")


def _read_json_file(path: str):
    if not os.path.exists(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def _read_text_file(path: str) -> str:
    if not os.path.exists(path):
        return ""
    try:
        with open(path, "r", encoding="utf-8") as f:
            return f.read()
    except Exception:
        return ""


def _extract_summary_line(summary_text: str, startswith_text: str) -> str:
    for line in summary_text.splitlines():
        if line.strip().startswith(startswith_text):
            return line.strip()
    return f"{startswith_text}: Not available"


def _transcript_paths() -> list[str]:
    if not os.path.exists(EXAMPLE_OUTPUTS_DIR):
        return []
    files = []
    for name in sorted(os.listdir(EXAMPLE_OUTPUTS_DIR)):
        if name.lower().endswith(".txt"):
            files.append(os.path.join(EXAMPLE_OUTPUTS_DIR, name))
    return files


def _existing_path(path: str):
    return path if os.path.exists(path) else None


def build_evidence_markdown() -> str:
    queries = _read_json_file(EVAL_QUERIES_PATH) or []
    summary_text = _read_text_file(EVAL_SUMMARY_PATH)
    transcripts = _transcript_paths()

    category_counts = Counter()
    for item in queries:
        category_counts[item.get("category", "unknown")] += 1

    total_queries = len(queries)
    prereq = category_counts.get("prereq_check", 0)
    chain = category_counts.get("chain_question", 0)
    program = category_counts.get("program_requirement", 0)
    not_in_docs = category_counts.get("not_in_docs", 0)

    citation_required = _extract_summary_line(summary_text, "Citation Coverage Rate (required queries)")
    citation_expectation = _extract_summary_line(summary_text, "Citation Expectation Accuracy")
    abstention = _extract_summary_line(summary_text, "Abstention Accuracy")
    format_rate = _extract_summary_line(summary_text, "Format Compliance Rate")
    errors = _extract_summary_line(summary_text, "Errors")

    transcript_names = ", ".join(os.path.basename(path) for path in transcripts) if transcripts else "None"

    return (
        "### Evaluation Evidence\n\n"
        "This section summarizes evaluation artifacts for quick recruiter review.\n\n"
        f"- Total evaluation queries: {total_queries}\n"
        f"- Query split: prereq_check={prereq}, chain_question={chain}, "
        f"program_requirement={program}, not_in_docs={not_in_docs}\n"
        f"- {citation_required}\n"
        f"- {citation_expectation}\n"
        f"- {format_rate}\n"
        f"- {abstention}\n"
        f"- {errors}\n"
        f"- Example transcripts available: {len(transcripts)} ({transcript_names})"
    )


def refresh_evidence_panel():
    return (
        build_evidence_markdown(),
        _existing_path(EVAL_SUMMARY_PATH),
        _existing_path(EVAL_RESULTS_PATH),
        _existing_path(EVAL_QUERIES_PATH),
        _transcript_paths(),
    )


def build_full_query(
    question: str,
    completed: str,
    program: str,
    term: str,
    credits: int,
    grades: str,
) -> str:
    parts = [f"Student Question: {question.strip()}"]
    if completed.strip():
        parts.append(f"Completed Courses: {completed.strip()}")
    if grades.strip():
        parts.append(f"Grades: {grades.strip()}")
    if program:
        parts.append(f"Target Program/Major: {program}")
    if term:
        parts.append(f"Target Term: {term}")
    if credits:
        parts.append(f"Max Credits: {credits}")
    return "\n".join(parts)


def process_query(question, completed, program, term, credits, grades):
    if not question.strip():
        return "⚠️ Please enter a question."

    full_query = build_full_query(question, completed, program, term, credits, grades)

    try:
        response = run_crew(full_query)
        return response
    except Exception as e:
        return (
            f"**Answer / Plan:**\nAn error occurred while processing your query.\n\n"
            f"**Why (requirements/prereqs satisfied):**\nError: {str(e)}\n\n"
            f"**Citations:**\nNone\n\n"
            f"**Clarifying Questions (if needed):**\nNone\n\n"
            f"**Assumptions / Not in catalog:**\n"
            f"Please check your API key and vector store setup, then try again."
        )


# ── Example queries ────────────────────────────────────────────────────────

EXAMPLES = [
    [
        "Can I take CS 170 this semester?",
        "CS 61A, CS 61B, CS 70",
        "Computer Science BA",
        "Fall 2025",
        16,
        "CS 61A: A, CS 61B: B+, CS 70: A-",
    ],
    [
        "What prerequisites do I need before taking CS 162?",
        "CS 61A, CS 61B",
        "Computer Science BA",
        "Spring 2026",
        16,
        "",
    ],
    [
        "Plan my next semester. I want to make progress toward the CS BA.",
        "CS 61A, CS 61B, CS 61C, CS 70, MATH 1A, MATH 1B",
        "Computer Science BA",
        "Fall 2025",
        16,
        "CS 61A: A, CS 61B: A-, CS 61C: B+, CS 70: A, MATH 1A: A, MATH 1B: A-",
    ],
    [
        "Is CS 170 offered this fall?",
        "",
        "",
        "",
        None,
        "",
    ],
    [
        "What is the full prerequisite chain to take CS 189 from scratch?",
        "",
        "Computer Science BA",
        "Fall 2025",
        20,
        "",
    ],
]

# ── UI ─────────────────────────────────────────────────────────────────────

CSS = """
.header-box { background: #003262; border-radius: 8px; padding: 16px; margin-bottom: 8px; }
.header-box h1 { color: #FDB515 !important; margin: 0; font-size: 1.4rem; }
.header-box p { color: #ffffff; margin: 4px 0 0; font-size: 0.9rem; }
.submit-btn { background: #003262 !important; color: #FDB515 !important; font-weight: bold !important; }
.submit-btn:hover { background: #FDB515 !important; color: #003262 !important; }
"""

with gr.Blocks(
    title="UC Berkeley Course Planning Assistant",
    css=CSS,
    theme=gr.themes.Soft(),
) as demo:

    with gr.Tabs():
        with gr.Tab("Assistant"):
            gr.HTML("""
            <div class="header-box">
              <h1>🐻 UC Berkeley Course Planning Assistant</h1>
              <p>Grounded in the official UC Berkeley undergraduate catalog · Powered by CrewAI + RAG</p>
            </div>
            """)

            gr.Markdown(
                "> **How to use:** Fill in your question and profile details, then click **Plan My Courses**. "
                "All answers are cited directly from the Berkeley catalog. "
                "If information isn't in the catalog, the assistant will tell you where to check next."
            )

            with gr.Row():
                # ── Left column: inputs ────────────────────────────────────
                with gr.Column(scale=1):
                    gr.Markdown("### Your Question")
                    question = gr.Textbox(
                        label="What would you like to know?",
                        placeholder=(
                            "e.g. Can I take CS 170 this semester?\n"
                            "e.g. Plan my next semester.\n"
                            "e.g. What is the prerequisite chain for CS 189?"
                        ),
                        lines=3,
                    )

                    gr.Markdown("### Your Profile")
                    completed = gr.Textbox(
                        label="Completed Courses (comma-separated)",
                        placeholder="CS 61A, CS 61B, CS 70, MATH 1A, MATH 1B",
                    )
                    grades = gr.Textbox(
                        label="Grades (optional, helps with plan quality)",
                        placeholder="CS 61A: A, CS 61B: B+, CS 70: A-",
                    )
                    program = gr.Dropdown(
                        label="Target Program / Major",
                        choices=[
                            "Computer Science BA",
                            "EECS BS",
                            "Data Science BA",
                            "Other / Not sure",
                        ],
                        value="Computer Science BA",
                    )
                    term = gr.Dropdown(
                        label="Target Term",
                        choices=["Fall 2025", "Spring 2026", "Fall 2026", "Spring 2027"],
                        value="Fall 2025",
                    )
                    credits = gr.Slider(
                        label="Max Credits per Term",
                        minimum=8,
                        maximum=22,
                        step=1,
                        value=16,
                    )

                    submit_btn = gr.Button(
                        "🎓 Plan My Courses",
                        variant="primary",
                        elem_classes=["submit-btn"],
                    )

                # ── Right column: output ──────────────────────────────────
                with gr.Column(scale=1):
                    gr.Markdown("### Assistant Response")
                    output = gr.Markdown(
                        value=(
                            "*Your answer will appear here. "
                            "All claims will be cited from the Berkeley catalog.*"
                        ),
                        label="Response",
                    )

            gr.Markdown("### Try an example")
            gr.Examples(
                examples=EXAMPLES,
                inputs=[question, completed, program, term, credits, grades],
                label="Click any example to load it",
            )

            gr.Markdown(
                "---\n"
                "**Data sources:** UC Berkeley Undergraduate Catalog "
                "(https://undergraduate.catalog.berkeley.edu) · "
                "Accessed March 2026\n\n"
                "⚠️ This assistant is grounded in catalog documents only. "
                "Always verify with your academic advisor for final decisions."
            )

            submit_btn.click(
                fn=process_query,
                inputs=[question, completed, program, term, credits, grades],
                outputs=output,
            )

        with gr.Tab("Evaluation Evidence"):
            evidence_md = gr.Markdown(value=build_evidence_markdown())

            refresh_btn = gr.Button("Refresh Evidence", variant="secondary")

            eval_summary_file = gr.File(
                label="Evaluation Summary",
                value=_existing_path(EVAL_SUMMARY_PATH),
                interactive=False,
            )
            eval_results_file = gr.File(
                label="Evaluation Results JSON",
                value=_existing_path(EVAL_RESULTS_PATH),
                interactive=False,
            )
            eval_queries_file = gr.File(
                label="Evaluation Query Set",
                value=_existing_path(EVAL_QUERIES_PATH),
                interactive=False,
            )
            transcripts_files = gr.File(
                label="Example Transcripts",
                value=_transcript_paths(),
                file_count="multiple",
                interactive=False,
            )

            refresh_btn.click(
                fn=refresh_evidence_panel,
                inputs=[],
                outputs=[
                    evidence_md,
                    eval_summary_file,
                    eval_results_file,
                    eval_queries_file,
                    transcripts_files,
                ],
            )

if __name__ == "__main__":
    demo.launch(share=False, server_port=7860)
