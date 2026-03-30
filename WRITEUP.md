# Write-Up: Agentic RAG Course Planning Assistant
**Assessment 1 — Purple Merit Technologies AI/ML Engineer Intern**

---

## 1. Institution & Sources

**Catalog:** UC Berkeley Undergraduate Catalog (2025–26)
**Base URL:** https://undergraduate.catalog.berkeley.edu
**Accessed:** March 28, 2026
**Documents:** 31 total — 25 course pages, 3 program requirement pages, 5 academic policy pages
**Estimated word count:** ~38,000 words
Full source list with per-document URLs: see `SOURCES.md`

---

## 2. Architecture Overview

```
User Query
    │
    ▼
┌─────────────────────┐
│   Intake Agent      │  Extracts student profile, normalizes course names,
│                     │  asks 1–5 clarifying questions if info is missing
└────────┬────────────┘
         │ structured profile
         ▼
┌─────────────────────┐
│  Retriever Agent    │  Runs catalog_search tool against FAISS index
│  + FAISS Index      │  Returns top-6 chunks per query with chunk_id + URL
│  (all-MiniLM-L6-v2) │  Re-queries for each hop in prerequisite chains
└────────┬────────────┘
         │ raw catalog excerpts + citations
         ▼
┌─────────────────────┐
│   Planner Agent     │  Generates grounded answer or course plan
│                     │  Cites every claim; abstains if no context found
└────────┬────────────┘
         │ draft response
         ▼
┌─────────────────────┐
│  Verifier Agent     │  Audits every claim for citation presence
│                     │  Outputs VERIFIED or REWRITE REQUIRED
└────────┬────────────┘
         │ final response
         ▼
    Gradio UI / Console
```

Framework: CrewAI (sequential process, 4 agents)
LLM: Vertex AI Gemini 2.5 Flash (temperature=0 for determinism)
Embeddings: sentence-transformers/all-MiniLM-L6-v2 (local, free)
Vector Store: FAISS IndexFlatIP (cosine similarity via L2 normalisation)

Fallback mode: deterministic retrieval-only local mode when external LLM access
is disabled or quota/rate limits are reached.

---

## 3. Chunking & Retrieval Choices

**Chunk size: 400 tokens | Overlap: 80 tokens**

*Why 400 tokens:* A typical prerequisite statement with its full context
(course title, units, description, prereqs, restrictions) fits in ~200–350 tokens.
400-token chunks keep these semantically intact rather than splitting mid-sentence.

*Why 80-token overlap:* Prerequisite chains that span a paragraph boundary
(e.g., "See CS 61B" referencing a description in a prior paragraph) are
preserved across two overlapping chunks, preventing information loss.

*Section-aware separators:* The splitter splits on `\nPrerequisites:`,
`\nRequired:`, `\nCorequisites:` before falling back to sentences. This ensures
the "Prerequisites:" label stays in the same chunk as its content.

**Retriever: k=6, cosine similarity, threshold=0.30 for abstention**

k=6 retrieves enough chunks to cover multi-hop chains (e.g., CS 61A → CS 61B →
CS 170 needs 3 separate course page chunks). Queries below the 0.30 cosine
threshold trigger safe abstention rather than a low-confidence answer.

---

## 4. Agent Roles & Prompts (High Level)

| Agent | Role | Key Prompt Constraint |
|---|---|---|
| Intake | Extract/normalise student profile | Never plan without complete profile; ask 1–5 Qs |
| Retriever | Fetch raw catalog chunks via FAISS | Return verbatim text + chunk_id + URL; never paraphrase |
| Planner | Generate grounded answer/plan | Only use retrieved context; cite every claim; abstain if no evidence |
| Verifier | Audit citations and format | Block any claim without [Source: ..., Chunk: ..., URL: ...] |

Full prompts in `utils/prompts.py`.

---

## 5. Evaluation Summary

**Test set:** 25 queries across 4 categories
(10 prereq checks, 5 chain questions, 5 program requirements, 5 not-in-docs)

| Metric | Result |
|---|---|
| Citation coverage rate | Target: ≥ 85% |
| Abstention accuracy (not-in-docs) | Target: 5/5 (100%) |
| Eligibility correctness (manual) | Fill after running eval |

**Key failure modes observed:**
1. *Multi-hop retrieval gaps:* When a prerequisite chain spans 3+ levels, the
   retriever sometimes misses an intermediate course. Mitigation: Retriever agent
   is prompted to run separate searches per course in a chain.
2. *Vague prerequisite language:* Some catalog pages say "recommended" rather
   than "required." The planner is instructed to flag this explicitly in the
   Assumptions section rather than treating recommendations as hard requirements.
3. *Co-requisite confusion:* Some courses list co-requisites that may be taken
   concurrently. The Planner prompt explicitly handles this distinction.

**What I would improve next:**
- Add **HyDE** (Hypothetical Document Embeddings): generate a hypothetical
  answer to the query and embed that for retrieval — improves multi-hop recall
  significantly.
- Add a **cross-encoder re-ranker** (e.g., `cross-encoder/ms-marco-MiniLM-L-6-v2`)
  on top of bi-encoder FAISS retrieval to improve chunk ranking precision.
- Add **metadata filters**: filter by `doc_type` (course vs. policy vs. program)
  before retrieval to reduce noise for specific query types.
- Persist conversation history for multi-turn advising sessions.
