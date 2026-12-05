# Product Requirements Document (PRD) — Aarogya-RAG

## 1. Problem Statement
Patients and caregivers in India frequently search for general health information in **English**, **Hindi (Devanagari)**, and **Hinglish (Romanized Hindi-English)** across common conditions (diabetes, hypertension, dengue, tuberculosis, asthma, anaemia). Generic chatbots often hallucinate clinical claims, fail to cite authoritative Indian/global guidelines, or lack deterministic emergency red-flag screening and PII protection.

## 2. Product Objective
**Aarogya-RAG** is a safety-aware, cross-lingual healthcare information **educational prototype** (not a diagnosis, triage, or prescribing tool) that answers user questions in English, Hindi, and Hinglish, grounded strictly in curated **WHO**, **ICMR**, and **MoHFW** publications with inline citations.

## 3. Scope & Constraints
- **Target Hardware**: 8 GB RAM, 2 GB NVIDIA GPU laptop (no local LLMs, Ollama, BGE-M3, or 500 MB spaCy transformer downloads).
- **External Paid APIs**: OpenAI API only (`gpt-6-luna` / `OPENAI_MODEL`, `gpt-6.1-terra` / `OPENAI_EVAL_MODEL`, `text-embedding-3-small`).
- **Free / Open-Source Stack**: Qdrant, FastEmbed BM25 (`Qdrant/bm25`), Microsoft Presidio (`BlankSpacyNlpEngine`), LangGraph, FastAPI, Chainlit, RAGAS, Langfuse Cloud (free tier).
- **Non-Goals**: Clinical diagnosis, personalized prescribing, emergency triage replacement, or storing patient medical records.

## 4. Functional Requirements
1. **Cross-Lingual Support**: Accept English, Hindi (Devanagari), and Hinglish queries; normalize to clinical English for retrieval; respond in the user's language (`auto`, `en`, `hi`, `hinglish`).
2. **Authoritative Grounding**: Retrieve from `data/metadata/sources.csv` (23 curated WHO, ICMR, MoHFW documents) indexed in Qdrant (`aarogya_medical`).
3. **Hybrid + Agentic RAG**: Combine OpenAI dense embeddings + FastEmbed BM25 sparse search via Reciprocal Rank Fusion (RRF), OpenAI LLM reranking, and a bounded LangGraph corrective retrieval loop (`MAX_RETRIEVAL_RETRIES=2`).
4. **Safety & Privacy Guardrails**:
   - Local Presidio PII masking before any text leaves for OpenAI or Langfuse.
   - Local prompt-injection / jailbreak screening.
   - Local deterministic emergency red-flag screening before any LLM call.
   - Output verification & safe fallback when evidence is insufficient.
5. **Observability, Containerization & CI**: Langfuse Cloud trace metadata (raw I/O capture off by default), 3-container Docker Compose (`aarogya-frontend`, `aarogya-backend`, `aarogya-qdrant`), and GitHub Actions CI with automated tests and Docker image build verification.
