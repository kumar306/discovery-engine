"""The audit record of the rag service: one json line per request, written in the background.

The record is the whole funnel of one answer: what was asked, what `query` returned, what went
into the prompt and what was left out, what the model said and how the answer ended. With it any
answer can be judged or replayed later without a new run. It holds the question of a user and
the ids of licensed products, so the files live under `data/` (never committed).

`AuditWriter` takes records without ever making the answer wait: `submit` puts a record in a
bounded queue and returns; a background task appends the line to the file of the day. When
anything goes wrong (a full queue, a full disk, a bad path) the record is lost and counted, and
the answer is not affected. Files older than the retention are deleted when a new day starts.
"""

import asyncio
import logging
from datetime import UTC, date, timedelta
from pathlib import Path
from typing import Literal, Protocol

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field

from libs.observability.metrics import RagMetrics
from services.rag.context import DropReason
from services.rag.events import DegradedPart
from services.rag.settings import RagSettings

log = logging.getLogger("rag.audit")

# how an answer ended, for the record. the first three are the finish codes of the `done` event,
# the others are ends that have no `done`: query was down (a 503), a client that left, and a
# bug (an error nobody planned, which also goes up to the caller)
type AuditOutcome = Literal[
    "stop", "no_results", "llm_unavailable", "query_unavailable", "client_left", "internal_error"
]


class AuditModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)


class AuditFetchedChunk(AuditModel):
    """A chunk `query` returned: ids, the hash of its text and its ranks. Never the text."""

    point_id: str
    doc_id: str
    chunk_idx: int
    text_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    # place in the list `query` returned, 1 is first
    rank: int = Field(ge=1)
    rrf: float
    dense_rank: int | None
    sparse_rank: int | None
    rerank_score: float | None
    rerank_rank: int | None


class AuditKept(AuditModel):
    """A chunk that went into the prompt, with its citation number."""

    number: int = Field(ge=1)
    point_id: str
    rank: int = Field(ge=1)
    estimated_tokens: int = Field(ge=0)


class AuditDropped(AuditModel):
    """A fetched chunk that did not go into the prompt, and why."""

    point_id: str
    reason: DropReason
    rank: int = Field(ge=1)
    estimated_tokens: int | None


class AuditCitation(AuditModel):
    """A valid marker found in the answer: the passage number and where the marker stood."""

    n: int = Field(ge=1)
    at: int = Field(ge=0)


class AuditTimings(AuditModel):
    """Seconds spent in each step, None for a step that never ran."""

    query_s: float | None
    first_piece_s: float | None
    total_s: float


class AuditRecord(AuditModel):
    """Everything about one answer, as one line of json."""

    schema_version: int = 1
    request_id: str = Field(min_length=1)
    at: AwareDatetime
    question: str
    # the settings in force and the model that answered, without them a record cannot be replayed
    settings: dict[str, object]
    llm_model_id: str
    fetched: tuple[AuditFetchedChunk, ...]
    degraded: tuple[DegradedPart, ...]
    rerank_skipped: tuple[str, ...]
    kept: tuple[AuditKept, ...]
    dropped: tuple[AuditDropped, ...]
    # the exact prompt after cleaning, None when no model was called
    prompt: str | None
    prompt_tokens_estimated: int | None
    # what the model said, raw, with its markers, None when no model was called
    response: str | None
    citations: tuple[AuditCitation, ...]
    invalid_citations: int = Field(ge=0)
    outcome: AuditOutcome
    timings: AuditTimings


def delete_old_audit_files(directory: Path, today: date, retention_days: int) -> int:
    """Delete the daily files older than the retention. Returns how many were deleted.

    A file is kept when its date is today or at most `retention_days` days back. Only names of
    the form YYYY-MM-DD.jsonl are looked at, anything else in the folder is left alone.
    """
    if not directory.is_dir():
        return 0
    oldest_kept = today - timedelta(days=retention_days)
    deleted = 0
    for path in directory.glob("*.jsonl"):
        try:
            day = date.fromisoformat(path.stem)
        except ValueError:
            continue
        if day < oldest_kept:
            path.unlink()
            deleted += 1
    return deleted


class AuditSink(Protocol):
    """What the answer flow needs from the writer: hand a record over, never wait."""

    def submit(self, record: AuditRecord) -> None: ...


class AuditWriter:
    def __init__(self, settings: RagSettings, metrics: RagMetrics) -> None:
        self._directory = settings.audit_dir
        self._retention_days = settings.audit_retention_days
        self._close_wait_s = settings.audit_close_wait_s
        self._metrics = metrics
        self._queue: asyncio.Queue[AuditRecord] = asyncio.Queue(settings.audit_queue_size)
        self._task: asyncio.Task[None] | None = None
        self._closed = False
        # the record the writer has taken from the queue and not finished with
        self._in_hand: AuditRecord | None = None
        # the day of the last line written, a new day triggers the retention. only the writer
        # touches it, one record at a time
        self._last_day: date | None = None

    def submit(self, record: AuditRecord) -> None:
        """Hand a record over. Never waits, never raises: a record that cannot be taken is lost."""
        if self._closed:
            self._metrics.audit_write_failures.labels(reason="shutdown").inc()
            return
        try:
            self._queue.put_nowait(record)
        except asyncio.QueueFull:
            self._metrics.audit_write_failures.labels(reason="queue_full").inc()

    async def start(self) -> None:
        self._task = asyncio.create_task(self._run())

    async def close(self) -> None:
        """Stop taking records, give the queue a moment to empty, then stop. The rest is lost."""
        self._closed = True
        try:
            async with asyncio.timeout(self._close_wait_s):
                await self._queue.join()
        except TimeoutError:
            pass
        if self._task is not None:
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)
        lost = self._queue.qsize() + (1 if self._in_hand is not None else 0)
        if lost:
            self._metrics.audit_write_failures.labels(reason="shutdown").inc(lost)

    async def _run(self) -> None:
        while True:
            record = await self._queue.get()
            self._in_hand = record
            try:
                # the file work runs in a thread, so a slow disk never stops the event loop
                await asyncio.to_thread(
                    self._append, record.at.astimezone(UTC).date(), record.model_dump_json()
                )
            except Exception as error:
                self._metrics.audit_write_failures.labels(reason="write_error").inc()
                log.warning("audit write failed", extra={"fields": {"error": type(error).__name__}})
            self._in_hand = None
            self._queue.task_done()

    def _append(self, day: date, line: str) -> None:
        self._directory.mkdir(parents=True, exist_ok=True)
        if day != self._last_day:
            self._last_day = day
            # a failure to delete old files must never stop new lines from being written
            try:
                delete_old_audit_files(self._directory, day, self._retention_days)
            except OSError as error:
                log.warning(
                    "audit retention failed", extra={"fields": {"error": type(error).__name__}}
                )
        with (self._directory / f"{day.isoformat()}.jsonl").open(
            "a", encoding="utf-8", newline="\n"
        ) as file:
            file.write(line + "\n")
