"""
pipeline/retrieve.py
--------------------
CatalogRetriever: wraps FAISS semantic retrieval with lightweight reranking.

Configuration:
    k=6  -> final number of chunks returned to the LLM
    search_k -> larger initial candidate pool from FAISS, then reranked
    similarity metric: cosine (via L2-normalized inner product)

Reranking heuristics improve precision for course-planning queries:
    - prioritize chunks that match course codes in the user query
    - prefer policy docs for policy questions and program docs for major questions
    - slightly downweight broad reference/supplemental pages
    - keep source diversity by limiting chunks per source document

Usage (as a module):
    from pipeline.retrieve import CatalogRetriever
    retriever = CatalogRetriever(k=6)
    results = retriever.retrieve("What are the prerequisites for CS 170?")
    context_str = retriever.format_context(results)
"""

import json
import re

import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

# Singleton cache so the model isn't reloaded on every agent call
_retriever_instance = None

COURSE_CODE_RE = re.compile(
    r"\b(?:CS|COMPSCI|DATA|STAT|MATH|EECS|PHYSICS)\s*[A-Z]?\d+[A-Z]?\b",
    flags=re.IGNORECASE,
)

POLICY_HINTS = [
    "policy",
    "grade",
    "gpa",
    "unit",
    "probation",
    "withdraw",
    "pass/no pass",
]

PROGRAM_HINTS = [
    "major",
    "minor",
    "degree",
    "requirement",
    "graduation",
    "program",
]

UNSUPPORTED_INTENT_HINTS = [
    "offered",
    "offer",
    "next semester",
    "fall",
    "spring",
    "summer",
    "professor",
    "instructor",
    "teaching",
    "waitlist",
    "consent",
    "waive",
    "waiver",
    "community college",
    "transfer",
    "articulation",
]

UNSUPPORTED_EVIDENCE_HINTS = [
    "offered",
    "semester",
    "fall",
    "spring",
    "summer",
    "waitlist",
    "consent",
    "waive",
    "waiver",
    "community college",
    "transfer",
    "articulation",
]


def normalize_code(value: str) -> str:
    value = value.upper().strip()
    value = value.replace("COMPSCI", "CS")
    value = re.sub(r"\s+", "", value)
    return value


class CatalogRetriever:
    def __init__(self, k: int = 6):
        self.k = k
        print("[Retriever] Loading FAISS index...")
        self.index = faiss.read_index("vectorstore/index.faiss")

        print("[Retriever] Loading metadata...")
        with open("vectorstore/metadata.json", "r", encoding="utf-8") as f:
            self.chunks = json.load(f)

        print(f"[Retriever] Loading model: {MODEL_NAME}")
        self.model = SentenceTransformer(MODEL_NAME)
        print(f"[Retriever] Ready. Index has {self.index.ntotal} vectors.")

    def _extract_course_codes(self, query: str) -> set[str]:
        return {normalize_code(m.group(0)) for m in COURSE_CODE_RE.finditer(query)}

    def _is_policy_query(self, query_lower: str) -> bool:
        return any(term in query_lower for term in POLICY_HINTS)

    def _is_program_query(self, query_lower: str) -> bool:
        return any(term in query_lower for term in PROGRAM_HINTS)

    def _is_unsupported_intent_query(self, query_lower: str) -> bool:
        return any(term in query_lower for term in UNSUPPORTED_INTENT_HINTS)

    def _has_intent_evidence(self, query_lower: str, context_blob: str) -> bool:
        asks_schedule = any(
            token in query_lower for token in ["offered", "next semester", "fall", "spring", "summer", "semester"]
        )
        asks_instructor = any(
            token in query_lower for token in ["professor", "instructor", "teaching"]
        )

        if asks_instructor and asks_schedule:
            # Catalog text can list instructors and terms separately, but does not
            # reliably bind who teaches in a specific upcoming semester.
            return False

        if "waitlist" in query_lower:
            return "waitlist" in context_blob

        if any(token in query_lower for token in ["community college", "transfer", "articulation"]):
            return any(token in context_blob for token in ["community college", "transfer", "articulation"])

        if any(token in query_lower for token in ["consent", "waive", "waiver"]):
            return any(token in context_blob for token in ["consent", "waive", "waiver"])

        return any(token in context_blob for token in UNSUPPORTED_EVIDENCE_HINTS)

    def _score_candidate(
        self,
        chunk: dict,
        base_score: float,
        query_lower: str,
        query_codes: set[str],
        policy_query: bool,
        program_query: bool,
    ) -> float:
        score = base_score

        group = chunk.get("retrieval_group", "core")
        if group == "reference":
            score -= 0.20
        elif group == "supplemental":
            score -= 0.04

        doc_type = (chunk.get("doc_type") or "").lower()
        if policy_query:
            if doc_type == "policy":
                score += 0.14
            else:
                score -= 0.04
        elif program_query:
            if doc_type == "program":
                score += 0.12

        if query_codes:
            chunk_codes = set()
            if chunk.get("course_code"):
                chunk_codes.add(normalize_code(str(chunk["course_code"])))

            source_blob = " ".join(
                [
                    str(chunk.get("doc_id", "")),
                    str(chunk.get("source_title", "")),
                ]
            )
            for match in COURSE_CODE_RE.finditer(source_blob):
                chunk_codes.add(normalize_code(match.group(0)))

            if chunk_codes & query_codes:
                score += 0.18
            elif doc_type == "course":
                score -= 0.03
            if group == "reference":
                score -= 0.08

        if "prereq" in query_lower and doc_type == "course":
            score += 0.05

        if self._is_unsupported_intent_query(query_lower):
            score -= 0.22

        return score

    def retrieve(self, query: str) -> list[dict]:
        """
        Retrieve relevant chunks via FAISS, then rerank for planning-specific precision.
        """
        if self.index.ntotal == 0:
            return []

        vec = self.model.encode(
            [query],
            convert_to_numpy=True,
            normalize_embeddings=True,
        ).astype("float32")

        search_k = min(max(self.k * 20, 120), self.index.ntotal)
        scores, indices = self.index.search(vec, search_k)

        query_lower = query.lower()
        query_codes = self._extract_course_codes(query)
        policy_query = self._is_policy_query(query_lower)
        program_query = self._is_program_query(query_lower)

        candidates = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue
            chunk = dict(self.chunks[idx])
            base_score = float(score)
            chunk["base_score"] = base_score
            chunk["score"] = self._score_candidate(
                chunk=chunk,
                base_score=base_score,
                query_lower=query_lower,
                query_codes=query_codes,
                policy_query=policy_query,
                program_query=program_query,
            )
            candidates.append(chunk)

        # Force-include exact course-code chunks for prerequisite-style queries.
        if query_codes and ("prereq" in query_lower or "requirement" in query_lower):
            seen_chunk_ids = {c["chunk_id"] for c in candidates}
            for chunk in self.chunks:
                course_code = chunk.get("course_code")
                if not course_code:
                    continue
                if normalize_code(str(course_code)) not in query_codes:
                    continue
                if chunk["chunk_id"] in seen_chunk_ids:
                    continue

                enriched = dict(chunk)
                enriched["base_score"] = 0.25
                enriched["score"] = self._score_candidate(
                    chunk=enriched,
                    base_score=0.25,
                    query_lower=query_lower,
                    query_codes=query_codes,
                    policy_query=policy_query,
                    program_query=program_query,
                ) + 0.25
                candidates.append(enriched)
                seen_chunk_ids.add(chunk["chunk_id"])

        candidates.sort(key=lambda item: item["score"], reverse=True)

        # Keep source diversity so one long page cannot dominate the entire context.
        selected = []
        per_doc_counts = {}
        max_per_doc = 2

        for chunk in candidates:
            doc_id = chunk.get("doc_id", "")
            count = per_doc_counts.get(doc_id, 0)
            if count >= max_per_doc:
                continue
            selected.append(chunk)
            per_doc_counts[doc_id] = count + 1
            if len(selected) >= self.k:
                break

        return selected

    def format_context(self, results: list[dict]) -> str:
        """
        Format retrieved chunks into a clearly cited context block
        for use in LLM prompts.
        """
        if not results:
            return "NO RELEVANT DOCUMENTS FOUND IN CATALOG."

        parts = []
        for r in results:
            parts.append(
                f"[CHUNK_ID: {r['chunk_id']}]\n"
                f"[SOURCE: {r['source_title']}]\n"
                f"[URL: {r['source_url']}]\n"
                f"[DOC_TYPE: {r['doc_type']}]\n"
                f"[RETRIEVAL_GROUP: {r.get('retrieval_group', 'core')}]\n"
                f"[RELEVANCE_SCORE: {r['score']:.4f}]\n\n"
                f"{r['text']}"
            )
        return "\n\n" + ("─" * 60 + "\n\n").join(parts)

    def has_relevant_results(
        self,
        results: list[dict],
        threshold: float = 0.32,
        query: str | None = None,
    ) -> bool:
        """
        Returns False if no chunk exceeds the minimum relevance threshold.
        Used to trigger safe abstention.
        """
        if not results:
            return False

        if query:
            query_lower = query.lower()
            if self._is_unsupported_intent_query(query_lower):
                context_blob = "\n".join(r.get("text", "") for r in results).lower()
                has_direct_evidence = self._has_intent_evidence(query_lower, context_blob)
                if not has_direct_evidence:
                    return False

        return any(r["score"] >= threshold for r in results)


def get_retriever(k: int = 6) -> CatalogRetriever:
    """Return a cached singleton retriever."""
    global _retriever_instance
    if _retriever_instance is None:
        _retriever_instance = CatalogRetriever(k=k)
    return _retriever_instance


if __name__ == "__main__":
    # Quick smoke-test
    r = CatalogRetriever(k=6)
    test_query = "What are the prerequisites for CS 170?"
    results = r.retrieve(test_query)
    print(f"\nQuery: {test_query}")
    print(f"Top {len(results)} results:\n")
    for res in results:
        print(f"  [{res['score']:.4f}] {res['chunk_id']} — {res['source_title']}")
        print(f"  {res['text'][:200]}\n")
