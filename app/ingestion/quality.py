"""Document ingestion quality evaluation: FSR, file success, page coverage, WER, latency."""

from __future__ import annotations

import re
import statistics
from collections import Counter

from pydantic import BaseModel

from app.ingestion.metadata import ProcessedChunk

REQUIRED_METADATA_FIELDS = (
    "source",
    "publisher",
    "year",
    "licence",
    "language",
    "disease",
    "doc_type",
    "section",
    "source_url",
)

GARBLED_WORD_RE = re.compile(r"[^\w\s\-.,;:!?()'\"/%+<>=₹$°]+")


class TokenStats(BaseModel):
    min_tokens: int
    mean_tokens: float
    median_tokens: float
    p95_tokens: int
    max_tokens: int


class IngestionQualityReport(BaseModel):
    """Quality metrics for an ingestion run."""

    files_attempted: int
    files_succeeded: int
    file_success_rate: float
    total_pdf_pages: int
    extracted_pdf_pages: int
    page_coverage_rate: float
    parsing_latency_seconds: float
    avg_latency_per_doc_seconds: float
    estimated_word_error_rate: float
    total_documents_loaded: int
    total_chunks_before_dedup: int
    total_chunks_after_dedup: int
    duplicate_chunks_removed: int
    duplicate_rate: float
    fsr_fragmentation_rate: float
    sentence_integrity_rate: float
    short_chunk_rate: float
    oversized_chunk_rate: float
    empty_or_noise_rate: float
    metadata_completeness_rate: float
    section_coverage_rate: float
    token_stats: TokenStats
    per_disease_counts: dict[str, int]
    per_doc_type_counts: dict[str, int]


def compute_word_error_rate(reference: str, hypothesis: str) -> float:
    """Compute exact Levenshtein Word Error Rate (WER) when a reference transcript exists."""
    ref_words = reference.split()
    hyp_words = hypothesis.split()
    if not ref_words:
        return 0.0 if not hyp_words else 1.0

    dp = list(range(len(hyp_words) + 1))
    for i, r_word in enumerate(ref_words, start=1):
        prev = dp[0]
        dp[0] = i
        for j, h_word in enumerate(hyp_words, start=1):
            cur = dp[j]
            if r_word == h_word:
                dp[j] = prev
            else:
                dp[j] = 1 + min(prev, dp[j], dp[j - 1])
            prev = cur
    return round(dp[-1] / len(ref_words), 4)


def estimate_corpus_wer(chunks: list[ProcessedChunk]) -> float:
    """Estimate extraction word-error rate via garbled/replacement-character token ratio."""
    total_words = 0
    error_words = 0
    for chunk in chunks:
        for word in chunk.text.split():
            total_words += 1
            if "\ufffd" in word or GARBLED_WORD_RE.search(word):
                error_words += 1
    if total_words == 0:
        return 0.0
    return round(error_words / total_words, 4)


def _is_fragmented_chunk(chunk: ProcessedChunk, min_tokens: int = 40) -> bool:
    """Return True if chunk starts/ends mid-sentence or is too small to stand alone."""
    text = chunk.text.strip()
    if not text or chunk.token_count < min_tokens:
        return True
    starts_mid_sentence = text[0].islower() or text[0] in ",;)]"
    ends_cleanly = text[-1] in ".!?।:\"')]}"
    return starts_mid_sentence or not ends_cleanly


def _has_complete_metadata(chunk: ProcessedChunk) -> bool:
    return all(bool(str(getattr(chunk, field, "")).strip()) for field in REQUIRED_METADATA_FIELDS)


def _is_noisy_chunk(chunk: ProcessedChunk) -> bool:
    return chunk.token_count < 10 or "\ufffd" in chunk.text


def evaluate_ingestion_quality(
    chunks: list[ProcessedChunk],
    *,
    files_attempted: int,
    files_succeeded: int,
    total_pdf_pages: int = 0,
    extracted_pdf_pages: int = 0,
    parsing_latency_seconds: float = 0.0,
    total_documents_loaded: int | None = None,
    duplicate_chunks_removed: int = 0,
    target_max_tokens: int = 550,
) -> IngestionQualityReport:
    """Compute FSR, file success, page coverage, WER proxy, latency, and token distribution."""
    docs_loaded = files_succeeded if total_documents_loaded is None else total_documents_loaded
    file_success_rate = round(files_succeeded / files_attempted, 4) if files_attempted else 0.0
    page_coverage_rate = (
        round(extracted_pdf_pages / total_pdf_pages, 4) if total_pdf_pages else 1.0
    )
    avg_latency = round(parsing_latency_seconds / files_attempted, 4) if files_attempted else 0.0

    total_after = len(chunks)
    total_before = total_after + duplicate_chunks_removed

    if total_after == 0:
        return IngestionQualityReport(
            files_attempted=files_attempted,
            files_succeeded=files_succeeded,
            file_success_rate=file_success_rate,
            total_pdf_pages=total_pdf_pages,
            extracted_pdf_pages=extracted_pdf_pages,
            page_coverage_rate=page_coverage_rate,
            parsing_latency_seconds=round(parsing_latency_seconds, 4),
            avg_latency_per_doc_seconds=avg_latency,
            estimated_word_error_rate=0.0,
            total_documents_loaded=docs_loaded,
            total_chunks_before_dedup=total_before,
            total_chunks_after_dedup=0,
            duplicate_chunks_removed=duplicate_chunks_removed,
            duplicate_rate=0.0,
            fsr_fragmentation_rate=1.0,
            sentence_integrity_rate=0.0,
            short_chunk_rate=1.0,
            oversized_chunk_rate=0.0,
            empty_or_noise_rate=1.0,
            metadata_completeness_rate=0.0,
            section_coverage_rate=0.0,
            token_stats=TokenStats(
                min_tokens=0,
                mean_tokens=0.0,
                median_tokens=0.0,
                p95_tokens=0,
                max_tokens=0,
            ),
            per_disease_counts={},
            per_doc_type_counts={},
        )

    token_counts = sorted(c.token_count for c in chunks)
    p95_idx = min(int(0.95 * len(token_counts)), len(token_counts) - 1)

    fragmented = sum(1 for c in chunks if _is_fragmented_chunk(c))
    short = sum(1 for c in chunks if c.token_count < 50)
    oversized = sum(1 for c in chunks if c.token_count > target_max_tokens)
    noisy = sum(1 for c in chunks if _is_noisy_chunk(c))
    complete_meta = sum(1 for c in chunks if _has_complete_metadata(c))
    non_general_section = sum(1 for c in chunks if c.section.strip() not in ("", "General"))

    fsr = round(fragmented / total_after, 4)
    dup_rate = round(duplicate_chunks_removed / total_before, 4) if total_before else 0.0

    return IngestionQualityReport(
        files_attempted=files_attempted,
        files_succeeded=files_succeeded,
        file_success_rate=file_success_rate,
        total_pdf_pages=total_pdf_pages,
        extracted_pdf_pages=extracted_pdf_pages,
        page_coverage_rate=page_coverage_rate,
        parsing_latency_seconds=round(parsing_latency_seconds, 4),
        avg_latency_per_doc_seconds=avg_latency,
        estimated_word_error_rate=estimate_corpus_wer(chunks),
        total_documents_loaded=docs_loaded,
        total_chunks_before_dedup=total_before,
        total_chunks_after_dedup=total_after,
        duplicate_chunks_removed=duplicate_chunks_removed,
        duplicate_rate=dup_rate,
        fsr_fragmentation_rate=fsr,
        sentence_integrity_rate=round(1.0 - fsr, 4),
        short_chunk_rate=round(short / total_after, 4),
        oversized_chunk_rate=round(oversized / total_after, 4),
        empty_or_noise_rate=round(noisy / total_after, 4),
        metadata_completeness_rate=round(complete_meta / total_after, 4),
        section_coverage_rate=round(non_general_section / total_after, 4),
        token_stats=TokenStats(
            min_tokens=token_counts[0],
            mean_tokens=round(statistics.mean(token_counts), 2),
            median_tokens=round(statistics.median(token_counts), 2),
            p95_tokens=token_counts[p95_idx],
            max_tokens=token_counts[-1],
        ),
        per_disease_counts=dict(Counter(c.disease for c in chunks)),
        per_doc_type_counts=dict(Counter(c.doc_type for c in chunks)),
    )
