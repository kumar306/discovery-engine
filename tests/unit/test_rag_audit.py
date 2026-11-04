"""The audit record and its writer: the shape of a line, the files, the losses, the retention."""

import asyncio
import json
import threading
from datetime import UTC, date, datetime, timedelta, timezone
from pathlib import Path

import pytest
from prometheus_client import CollectorRegistry
from pydantic import ValidationError

from libs.observability.metrics import RagMetrics
from services.rag.audit import (
    AuditCitation,
    AuditDropped,
    AuditFetchedChunk,
    AuditKept,
    AuditRecord,
    AuditTimings,
    AuditWriter,
    delete_old_audit_files,
)
from services.rag.settings import RagSettings

SHA = "a" * 64


def record(
    request_id: str = "r-1", at: datetime | None = None, question: str = "red shoes"
) -> AuditRecord:
    return AuditRecord(
        request_id=request_id,
        at=at or datetime(2026, 11, 4, 12, 0, tzinfo=UTC),
        question=question,
        settings={"chunks_in_prompt": 6, "token_budget": 1500},
        llm_model_id="stub",
        fetched=(
            AuditFetchedChunk(
                point_id="p1",
                doc_id="d1",
                chunk_idx=0,
                text_sha256=SHA,
                rank=1,
                rrf=0.03,
                dense_rank=1,
                sparse_rank=None,
                rerank_score=4.5,
                rerank_rank=1,
            ),
        ),
        degraded=("rerank",),
        rerank_skipped=("p9",),
        kept=(AuditKept(number=1, point_id="p1", rank=1, estimated_tokens=120),),
        dropped=(AuditDropped(point_id="p2", reason="budget", rank=2, estimated_tokens=400),),
        prompt="the prompt",
        prompt_tokens_estimated=900,
        response="Passage 1 supports the answer [1].",
        citations=(AuditCitation(n=1, at=33),),
        invalid_citations=0,
        outcome="stop",
        timings=AuditTimings(query_s=0.4, first_piece_s=0.8, total_s=2.1),
    )


class Rig:
    def __init__(self, tmp_path: Path, **settings: object) -> None:
        self.directory = tmp_path / "audit"
        self.registry = CollectorRegistry()
        self.metrics = RagMetrics(self.registry)
        self.settings = RagSettings.model_validate({"audit_dir": self.directory, **settings})
        self.writer = AuditWriter(self.settings, self.metrics)

    def lost(self, reason: str) -> float:
        value = self.registry.get_sample_value("rag_audit_write_failures_total", {"reason": reason})
        return value or 0.0

    def lines(self, day: str) -> list[dict[str, object]]:
        text = (self.directory / f"{day}.jsonl").read_text(encoding="utf-8")
        return [json.loads(line) for line in text.splitlines()]


# ---- the record ------------------------------------------------------------------------------


def test_a_record_is_one_line_that_reads_back_the_same() -> None:
    original = record()
    line = original.model_dump_json()
    assert "\n" not in line
    assert AuditRecord.model_validate_json(line) == original


def test_a_question_with_a_newline_still_makes_one_line() -> None:
    line = record(question="red\nshoes\r\nplease").model_dump_json()
    assert "\n" not in line
    assert "\r" not in line


@pytest.mark.parametrize(
    "change",
    [
        {"outcome": "exploded"},
        {"request_id": ""},
        {"invalid_citations": -1},
        {"at": datetime(2026, 11, 4, 12, 0)},  # no time zone
        {"surprise": 1},
    ],
)
def test_a_record_that_breaks_the_shape_is_refused(change: dict[str, object]) -> None:
    fields = record().model_dump() | change
    with pytest.raises(ValidationError):
        AuditRecord.model_validate(fields)


def test_a_chunk_is_kept_by_its_hash_never_by_its_text() -> None:
    assert "text" not in AuditFetchedChunk.model_fields
    with pytest.raises(ValidationError):
        AuditFetchedChunk(
            point_id="p1",
            doc_id="d1",
            chunk_idx=0,
            text_sha256="not a hash",
            rank=1,
            rrf=0.0,
            dense_rank=None,
            sparse_rank=None,
            rerank_score=None,
            rerank_rank=None,
        )


# ---- writing ---------------------------------------------------------------------------------


async def test_records_become_lines_in_the_file_of_their_day_in_order(tmp_path: Path) -> None:
    rig = Rig(tmp_path)
    await rig.writer.start()
    rig.writer.submit(record("r-1"))
    rig.writer.submit(record("r-2"))
    rig.writer.submit(record("r-3", at=datetime(2026, 11, 5, 0, 0, 1, tzinfo=UTC)))
    await rig.writer.close()
    assert [line["request_id"] for line in rig.lines("2026-11-04")] == ["r-1", "r-2"]
    assert [line["request_id"] for line in rig.lines("2026-11-05")] == ["r-3"]
    assert rig.lost("write_error") == rig.lost("queue_full") == rig.lost("shutdown") == 0


async def test_the_day_is_the_utc_day_whatever_zone_the_record_carries(tmp_path: Path) -> None:
    rig = Rig(tmp_path)
    await rig.writer.start()
    late_evening_in_new_york = datetime(2026, 11, 4, 22, 0, tzinfo=timezone(timedelta(hours=-5)))
    rig.writer.submit(record(at=late_evening_in_new_york))
    await rig.writer.close()
    assert len(rig.lines("2026-11-05")) == 1


async def test_a_record_submitted_before_start_is_written_once_the_writer_runs(
    tmp_path: Path,
) -> None:
    rig = Rig(tmp_path)
    rig.writer.submit(record())
    await rig.writer.start()
    await rig.writer.close()
    assert len(rig.lines("2026-11-04")) == 1


async def test_a_second_run_appends_to_the_file_of_the_day(tmp_path: Path) -> None:
    for request_id in ("r-1", "r-2"):
        rig = Rig(tmp_path)
        await rig.writer.start()
        rig.writer.submit(record(request_id))
        await rig.writer.close()
    assert [line["request_id"] for line in rig.lines("2026-11-04")] == ["r-1", "r-2"]


# ---- losses: never slow or fail an answer ----------------------------------------------------


async def test_a_full_queue_loses_the_record_counts_it_and_never_raises(tmp_path: Path) -> None:
    rig = Rig(tmp_path, audit_queue_size=2)
    # the writer is not started, so nothing leaves the queue
    for number in range(5):
        rig.writer.submit(record(f"r-{number}"))
    assert rig.lost("queue_full") == 3


async def test_a_disk_that_fails_loses_records_counts_them_and_the_writer_goes_on(
    tmp_path: Path,
) -> None:
    rig = Rig(tmp_path)
    # a file where the folder should be: every write fails
    (tmp_path / "audit").write_text("in the way", encoding="utf-8")
    await rig.writer.start()
    rig.writer.submit(record("r-1"))
    rig.writer.submit(record("r-2"))
    await asyncio.wait_for(rig.writer._queue.join(), timeout=2)
    assert rig.lost("write_error") == 2
    # the problem goes away, the next record is written
    (tmp_path / "audit").unlink()
    rig.writer.submit(record("r-3"))
    await rig.writer.close()
    assert [line["request_id"] for line in rig.lines("2026-11-04")] == ["r-3"]
    assert rig.lost("write_error") == 2


async def test_a_slow_disk_does_not_hold_up_the_event_loop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rig = Rig(tmp_path)
    release = threading.Event()
    monkeypatch.setattr(rig.writer, "_append", lambda day, line: release.wait(5))
    await rig.writer.start()
    rig.writer.submit(record())
    ticks = 0
    for _ in range(10):
        await asyncio.sleep(0.005)
        ticks += 1
    assert ticks == 10
    release.set()
    await rig.writer.close()


async def test_closing_with_a_stuck_disk_returns_in_time_and_counts_what_was_lost(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rig = Rig(tmp_path, audit_close_wait_s=0.05)
    release = threading.Event()
    monkeypatch.setattr(rig.writer, "_append", lambda day, line: release.wait(5))
    await rig.writer.start()
    for number in range(3):
        rig.writer.submit(record(f"r-{number}"))
    await asyncio.sleep(0.01)
    async with asyncio.timeout(2):
        await rig.writer.close()
    release.set()
    # one in hand and two still in the queue
    assert rig.lost("shutdown") == 3


async def test_a_record_submitted_after_close_is_lost_and_counted(tmp_path: Path) -> None:
    rig = Rig(tmp_path)
    await rig.writer.start()
    await rig.writer.close()
    rig.writer.submit(record())
    assert rig.lost("shutdown") == 1


# ---- retention -------------------------------------------------------------------------------


def make_files(directory: Path, names: list[str]) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for name in names:
        (directory / name).write_text("{}\n", encoding="utf-8")


def test_files_older_than_the_retention_are_deleted_and_the_boundary_day_is_kept(
    tmp_path: Path,
) -> None:
    make_files(
        tmp_path,
        ["2026-10-20.jsonl", "2026-10-21.jsonl", "2026-10-22.jsonl", "2026-11-04.jsonl"],
    )
    # retention 14 days, today the 4th of november: the 21st of october is exactly 14 days back
    deleted = delete_old_audit_files(tmp_path, date(2026, 11, 4), 14)
    assert deleted == 1
    assert sorted(path.name for path in tmp_path.iterdir()) == [
        "2026-10-21.jsonl",
        "2026-10-22.jsonl",
        "2026-11-04.jsonl",
    ]


def test_files_that_do_not_look_like_a_daily_file_are_never_touched(tmp_path: Path) -> None:
    make_files(
        tmp_path, ["notes.jsonl", "2026-13-45.jsonl", "2020-01-01.txt", "2020-01-01.jsonl.bak"]
    )
    assert delete_old_audit_files(tmp_path, date(2026, 11, 4), 14) == 0
    assert len(list(tmp_path.iterdir())) == 4


def test_a_folder_that_does_not_exist_has_nothing_to_delete(tmp_path: Path) -> None:
    assert delete_old_audit_files(tmp_path / "missing", date(2026, 11, 4), 14) == 0


async def test_the_first_record_of_a_new_day_deletes_the_old_files(tmp_path: Path) -> None:
    rig = Rig(tmp_path, audit_retention_days=3)
    make_files(rig.directory, ["2026-10-01.jsonl", "2026-11-02.jsonl"])
    await rig.writer.start()
    rig.writer.submit(record())
    await rig.writer.close()
    assert sorted(path.name for path in rig.directory.iterdir()) == [
        "2026-11-02.jsonl",
        "2026-11-04.jsonl",
    ]


async def test_a_retention_that_fails_does_not_stop_the_lines(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(directory: Path, today: date, retention_days: int) -> int:
        raise PermissionError("not yours")

    monkeypatch.setattr("services.rag.audit.delete_old_audit_files", fail)
    rig = Rig(tmp_path)
    await rig.writer.start()
    rig.writer.submit(record())
    await rig.writer.close()
    assert len(rig.lines("2026-11-04")) == 1
    assert rig.lost("write_error") == 0


# ---- the settings ----------------------------------------------------------------------------


def test_the_defaults_are_a_local_folder_under_data_and_two_weeks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("RAG_AUDIT_RETENTION_DAYS", raising=False)
    settings = RagSettings()
    assert settings.audit_dir == Path("data/audit/rag")
    assert settings.audit_retention_days == 14
    assert settings.audit_queue_size == 1000


def test_the_retention_comes_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RAG_AUDIT_RETENTION_DAYS", "30")
    assert RagSettings().audit_retention_days == 30


@pytest.mark.parametrize("name", ["audit_retention_days", "audit_queue_size", "audit_close_wait_s"])
def test_the_audit_numbers_must_be_positive(name: str) -> None:
    with pytest.raises(ValidationError):
        RagSettings.model_validate({name: 0})
