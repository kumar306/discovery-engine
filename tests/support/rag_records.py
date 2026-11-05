"""Recorded answers for the tests of the evaluation: a real prompt, a chosen response."""

from datetime import UTC, datetime

from services.rag.audit import AuditRecord, AuditTimings
from services.rag.context import FetchedChunk, build_context, build_prompt
from services.rag.settings import RagSettings

QUESTION = "light running shoes"


def a_chunk(point_id: str, text: str, doc_id: str = "d") -> FetchedChunk:
    return FetchedChunk(
        point_id=point_id,
        doc_id=doc_id,
        chunk_idx=0,
        text=text,
        title="Title",
        brand="Brand",
        color="red",
        rrf=0.01,
        dense_rank=1,
        sparse_rank=None,
    )


def a_recorded_answer(
    chunks: list[FetchedChunk],
    response: str | None,
    request_id: str = "r-1",
    llm_model_id: str = "stub",
    with_prompt: bool = True,
) -> AuditRecord:
    """The record of an answer whose prompt was built by the real context builder."""
    context = build_context(chunks, QUESTION, RagSettings())
    prompt = build_prompt(context, QUESTION) if with_prompt else None
    return AuditRecord.model_validate(
        {
            "request_id": request_id,
            "at": datetime(2026, 11, 5, 12, 0, tzinfo=UTC),
            "question": QUESTION,
            "settings": {},
            "llm_model_id": llm_model_id,
            "fetched": (),
            "degraded": (),
            "rerank_skipped": (),
            "kept": tuple(
                {
                    "number": kept.number,
                    "point_id": kept.chunk.point_id,
                    "rank": kept.rank,
                    "estimated_tokens": kept.estimated_tokens,
                }
                for kept in context.kept
            ),
            "dropped": (),
            "prompt": prompt.text if prompt else None,
            "prompt_tokens_estimated": 100 if prompt else None,
            "response": response,
            "citations": (),
            "invalid_citations": 0,
            "outcome": "stop",
            "timings": AuditTimings(query_s=0.1, first_piece_s=0.2, total_s=0.5).model_dump(),
        }
    )
