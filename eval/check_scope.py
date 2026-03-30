"""
Assignment scope/objective checker.

Runs static checks for Assessment 1 requirements:
  - Data coverage minimums
  - Word-count threshold
  - Required evaluation set size
  - Multi-agent and output format scaffolding present

Usage:
  python eval/check_scope.py
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def _count_text_files(folder: Path) -> int:
	if not folder.exists():
		return 0
	return sum(1 for p in folder.glob("*.txt") if p.name != ".gitkeep")


def _word_count_from_docs_json(path: Path) -> int:
	if not path.exists():
		return 0
	try:
		docs = json.loads(path.read_text(encoding="utf-8"))
	except Exception:
		return 0

	total = 0
	for doc in docs:
		text = str(doc.get("text", ""))
		total += len(re.findall(r"\b\w+\b", text))
	return total


def _word_count_from_raw(raw_root: Path) -> int:
	total = 0
	for txt in raw_root.rglob("*.txt"):
		if txt.name == ".gitkeep":
			continue
		try:
			text = txt.read_text(encoding="utf-8", errors="ignore")
		except Exception:
			continue
		total += len(re.findall(r"\b\w+\b", text))
	return total


def _count_queries(path: Path) -> int:
	if not path.exists():
		return 0
	try:
		queries = json.loads(path.read_text(encoding="utf-8"))
		return len(queries) if isinstance(queries, list) else 0
	except Exception:
		return 0


def _count_sources(path: Path) -> int:
	if not path.exists():
		return 0
	text = path.read_text(encoding="utf-8", errors="ignore")
	return len(re.findall(r"https?://", text))


def _agent_scaffold_present(path: Path) -> bool:
	if not path.exists():
		return False
	text = path.read_text(encoding="utf-8", errors="ignore")
	required_markers = [
		"make_intake_agent",
		"make_retriever_agent",
		"make_planner_agent",
		"make_verifier_agent",
	]
	return all(marker in text for marker in required_markers)


def _output_format_present(path: Path) -> bool:
	if not path.exists():
		return False
	text = path.read_text(encoding="utf-8", errors="ignore")
	required_headers = [
		"**Answer / Plan:**",
		"**Why (requirements/prereqs satisfied):**",
		"**Citations:**",
		"**Clarifying Questions (if needed):**",
		"**Assumptions / Not in catalog:**",
	]
	return all(header in text for header in required_headers)


def _check(name: str, ok: bool, detail: str) -> tuple[bool, str]:
	status = "PASS" if ok else "FAIL"
	return ok, f"[{status}] {name}: {detail}"


def main() -> int:
	raw_courses = ROOT / "data" / "raw" / "courses"
	raw_programs = ROOT / "data" / "raw" / "programs"
	raw_policies = ROOT / "data" / "raw" / "policies"

	docs_json = ROOT / "data" / "processed" / "docs.json"
	queries_json = ROOT / "eval" / "queries.json"
	sources_md = ROOT / "SOURCES.md"
	crew_py = ROOT / "agents" / "crew.py"
	formatter_py = ROOT / "utils" / "formatter.py"

	course_count = _count_text_files(raw_courses)
	program_count = _count_text_files(raw_programs)
	policy_count = _count_text_files(raw_policies)

	docs_total = course_count + program_count + policy_count

	words = _word_count_from_docs_json(docs_json)
	if words == 0:
		words = _word_count_from_raw(ROOT / "data" / "raw")

	query_count = _count_queries(queries_json)
	source_count = _count_sources(sources_md)

	checks = []
	checks.append(_check("Course pages", course_count >= 20, f"{course_count} found (min 20)"))
	checks.append(_check("Program pages", program_count >= 2, f"{program_count} found (min 2)"))
	checks.append(_check("Policy pages", policy_count >= 1, f"{policy_count} found (min 1)"))
	checks.append(_check("Total docs", docs_total >= 25, f"{docs_total} found (min 25)"))
	checks.append(_check("Word count", words >= 30000, f"{words} words (min 30000)"))
	checks.append(_check("Sources listed", source_count >= 25, f"{source_count} URLs detected (min 25)"))
	checks.append(_check("Evaluation set", query_count == 25, f"{query_count} queries (expected 25)"))
	checks.append(_check("CrewAI agent scope", _agent_scaffold_present(crew_py), "4 required agent builders detected"))
	checks.append(_check("Output format enforcement", _output_format_present(formatter_py), "5 mandatory headers present"))

	print("\nASSIGNMENT OBJECTIVE & SCOPE CHECK")
	print("=" * 38)
	for _, message in checks:
		print(message)

	all_ok = all(ok for ok, _ in checks)
	print("\nOVERALL:", "PASS" if all_ok else "FAIL")

	if not all_ok:
		print("Action required: fix failed checks before final submission.")
		return 1

	print("All mandatory scope checks passed.")
	return 0


if __name__ == "__main__":
	raise SystemExit(main())
