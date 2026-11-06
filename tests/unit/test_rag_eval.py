"""The rag evaluation run: the questions, the asking, the audit files, both tiers and the result."""

import hashlib
import json
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from eval.dataset import (
    JudgementRow,
    ManifestMismatch,
    QueryRow,
    Selection,
    SelectionConfig,
    write_dataset,
)
from eval.rag_eval import (
    EvalConfig,
    EvalQuestion,
    ask_service,
    main,
    read_audit_records,
    read_questions,
    run_evaluation,
)
from eval.rag_judge import PROMPT_HASH, JudgeCache, JudgeIsAnswerer, JudgePrice, StubJudge
from services.rag import main as rag_main
from services.rag.audit import AuditRecord
from services.rag.settings import RagSettings
from tests.support.rag_records import a_chunk, a_recorded_answer
from tests.unit.test_eval_loader import REVISION, products
from tests.unit.test_rag_main import FakeQuery

NOW = datetime(2026, 11, 5, 12, 30, 0, tzinfo=UTC)
NIKE = a_chunk("a", "Nike Pegasus | Nike | blue\nweighs 8.5 oz with a 10 mm drop")


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in list(os.environ):
        if name.startswith("RAG_"):
            monkeypatch.delenv(name)


def make_dataset(directory: Path, validation: int = 6, test: int = 2) -> Path:
    """A dataset folder whose queries are `validation` validation ones and `test` test ones."""
    directory.mkdir(parents=True, exist_ok=True)
    items = products(3)
    queries = tuple(
        [QueryRow(n, f"validation question {n}", "validation") for n in range(1, validation + 1)]
        + [QueryRow(100 + n, f"test question {n}", "test") for n in range(test)]
    )
    selection = Selection(
        queries=queries,
        judgements=tuple(JudgementRow(1, item.product_id, "E") for item in items),
        product_ids=tuple(sorted(item.product_id for item in items)),
    )
    write_dataset(directory, selection, items, SelectionConfig(seed=1), REVISION)
    return directory


def write_audit_file(
    path: Path, records: list[AuditRecord], extra: list[str] | None = None
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [record.model_dump_json() for record in records] + (extra or [])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def config_for(tmp_path: Path, **overrides: Any) -> EvalConfig:
    values: dict[str, Any] = {
        "dataset_directory": make_dataset(tmp_path / "dataset"),
        "audit_directory": tmp_path / "audit",
        "results_root": tmp_path / "results",
        "question_count": 4,
        "seed": 1,
        "judge_sample_size": 3,
        "resamples": 200,
        "max_spend": 0.0,
        "wait_s": 0.3,
        "environment_kind": "local",
        "clock": lambda: NOW,
        "command": "make rag-eval",
        "replay_file": None,
    }
    values.update(overrides)
    return EvalConfig(**values)


def result_of(folder: Path) -> dict[str, Any]:
    loaded: dict[str, Any] = json.loads((folder / "result.json").read_text(encoding="utf-8"))
    return loaded


# ---- the questions --------------------------------------------------------------------------


def test_the_questions_come_from_the_validation_queries_only(tmp_path: Path) -> None:
    directory = make_dataset(tmp_path / "d", validation=6, test=4)
    questions = read_questions(directory, count=50, seed=1, run_name="run")
    assert sorted(q.text for q in questions) == sorted(
        f"validation question {n}" for n in range(1, 7)
    )


def test_the_same_seed_picks_the_same_questions_and_another_seed_other_ones(tmp_path: Path) -> None:
    directory = make_dataset(tmp_path / "d", validation=30)
    first = read_questions(directory, count=5, seed=1, run_name="run")
    again = read_questions(directory, count=5, seed=1, run_name="run")
    other = read_questions(directory, count=5, seed=2, run_name="run")
    assert first == again
    assert {q.query_id for q in first} != {q.query_id for q in other}
    assert len(first) == 5


def test_a_question_gets_a_request_id_that_names_the_run_and_the_query(tmp_path: Path) -> None:
    directory = make_dataset(tmp_path / "d", validation=1, test=0)
    (question,) = read_questions(directory, count=1, seed=1, run_name="20261105-123000")
    assert question == EvalQuestion(1, "validation question 1", "rageval-20261105-123000-1")


def test_a_negative_count_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="negative"):
        read_questions(make_dataset(tmp_path / "d"), count=-1, seed=1, run_name="run")


def test_a_dataset_that_does_not_match_its_manifest_is_refused(tmp_path: Path) -> None:
    directory = make_dataset(tmp_path / "d")
    with (directory / "queries.jsonl").open("a", encoding="utf-8") as handle:
        handle.write('{"query":"x","query_id":999,"split":"validation"}\n')
    with pytest.raises(ManifestMismatch):
        read_questions(directory, count=1, seed=1, run_name="run")


# ---- asking the service ---------------------------------------------------------------------


def client_with(handler: Any) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler), base_url="http://rag")


QUESTIONS = [EvalQuestion(n, f"question {n}", f"rageval-r-{n}") for n in (1, 2, 3)]


def test_each_question_is_posted_with_its_own_request_id_and_the_stream_is_read_to_the_end() -> (
    None
):
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, text="event: done\ndata: {}\n\n")

    report = ask_service(client_with(handler), QUESTIONS)
    assert [json.loads(r.content) for r in seen] == [
        {"question": f"question {n}"} for n in (1, 2, 3)
    ]
    assert [r.headers["x-request-id"] for r in seen] == [q.request_id for q in QUESTIONS]
    assert [r.url.path for r in seen] == ["/v1/answer"] * 3
    assert (report.asked, report.answered, report.refused, report.failed) == (3, 3, 0, 0)


def test_an_answer_the_service_refuses_is_counted_as_refused_and_the_run_goes_on() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503 if "question 2" in request.content.decode() else 200, text="")

    report = ask_service(client_with(handler), QUESTIONS)
    assert (report.answered, report.refused, report.failed) == (2, 1, 0)


def test_a_connection_that_breaks_is_counted_as_failed_and_the_run_goes_on() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if "question 1" in request.content.decode():
            raise httpx.ConnectError("refused")
        return httpx.Response(200, text="")

    report = ask_service(client_with(handler), QUESTIONS)
    assert (report.answered, report.refused, report.failed) == (2, 0, 1)


# ---- the audit files ------------------------------------------------------------------------


def test_the_records_of_every_day_file_are_read_and_filtered_by_request_id(tmp_path: Path) -> None:
    one = a_recorded_answer([NIKE], "Pegasus weighs [1].", request_id="a")
    two = a_recorded_answer([NIKE], "Pegasus weighs [1].", request_id="b")
    three = a_recorded_answer([NIKE], "Pegasus weighs [1].", request_id="c")
    write_audit_file(tmp_path / "2026-11-04.jsonl", [one, two])
    write_audit_file(tmp_path / "2026-11-05.jsonl", [three])
    everything = read_audit_records(sorted(tmp_path.glob("*.jsonl")), None)
    assert sorted(r.request_id for r in everything.records) == ["a", "b", "c"]
    only = read_audit_records(sorted(tmp_path.glob("*.jsonl")), {"b", "c"})
    assert sorted(r.request_id for r in only.records) == ["b", "c"]


def test_a_line_that_is_not_a_record_is_counted_and_skipped(tmp_path: Path) -> None:
    good = a_recorded_answer([NIKE], "Pegasus weighs [1].", request_id="a")
    write_audit_file(
        tmp_path / "2026-11-05.jsonl", [good], extra=["not json", '{"request_id": "x"}']
    )
    read = read_audit_records([tmp_path / "2026-11-05.jsonl"], None)
    assert [r.request_id for r in read.records] == ["a"]
    assert read.unreadable_lines == 2


def test_each_file_is_listed_with_its_sha256(tmp_path: Path) -> None:
    path = tmp_path / "2026-11-05.jsonl"
    write_audit_file(path, [a_recorded_answer([NIKE], "Pegasus weighs [1].")])
    read = read_audit_records([path], None)
    assert read.file_hashes == {"2026-11-05.jsonl": hashlib.sha256(path.read_bytes()).hexdigest()}


def test_no_file_means_no_records(tmp_path: Path) -> None:
    read = read_audit_records([], None)
    assert (read.records, read.unreadable_lines, read.file_hashes) == ((), 0, {})


# ---- a whole run against the real rag app ---------------------------------------------------


def a_running_service(audit_dir: Path) -> TestClient:
    app = rag_main.build(
        RagSettings.model_validate({"audit_dir": audit_dir}), query_transport=FakeQuery()
    )
    return TestClient(app)


def test_a_run_asks_the_service_reads_its_audit_file_and_writes_a_result(tmp_path: Path) -> None:
    config = config_for(tmp_path)
    with a_running_service(config.audit_directory) as client:
        folder = run_evaluation(config, client, judge=None, cache=None)
    result = result_of(folder)
    metrics = result["metrics"]
    assert folder == tmp_path / "results" / "rag-eval" / "20261105-1230"
    assert result["command"] == "make rag-eval"
    assert (metrics["questions_asked"], metrics["answers_received"]) == (4.0, 4.0)
    assert (metrics["records_found"], metrics["records_missing"]) == (4.0, 0.0)
    assert metrics["outcome_stop"] == 4.0
    assert metrics["claims"] == 4.0 * 3
    assert (
        metrics["claims_passed"] + metrics["claims_failed"] + metrics["claims_without_facts"] == 12
    )
    assert result["llm_model_ids"] == ["stub"]
    assert result["judge_model_id"] is None
    assert "stand in model" in result["notes"]
    assert (result["mode"], result["question_count"], result["seed"]) == ("ask", 4, 1)
    assert (result["resamples"], result["confidence"]) == (200, 0.95)
    # no judge ran, so a sample size and a spend cap would be statements about nothing
    assert (result["judge_sample_size"], result["max_spend_dollars"]) == (None, None)
    assert (result["judge_prompt_hash"], "config" in result, "dataset" in result) == (
        None,
        False,
        False,
    )


def test_tier_one_gives_the_pass_rate_with_an_interval_when_some_claim_had_a_fact(
    tmp_path: Path,
) -> None:
    config = config_for(tmp_path, replay_file=tmp_path / "audit" / "2026-11-05.jsonl")
    answer = "Pegasus weighs 8.5 oz [1]. Pegasus has a 12 mm drop [1]."
    records = [a_recorded_answer([NIKE], answer, request_id=f"r-{n}") for n in range(4)]
    write_audit_file(tmp_path / "audit" / "2026-11-05.jsonl", records)
    metrics = result_of(run_evaluation(config, None, judge=None, cache=None))["metrics"]
    assert metrics["claims_passed"] == 4.0
    assert metrics["claims_failed"] == 4.0
    assert metrics["pass_rate"] == 0.5
    assert metrics["pass_rate_low"] <= 0.5 <= metrics["pass_rate_high"]
    assert metrics["answers_checked"] == 4.0


def test_only_answers_that_ended_normally_are_checked_and_every_outcome_is_counted(
    tmp_path: Path,
) -> None:
    config = config_for(tmp_path, replay_file=tmp_path / "audit" / "day.jsonl")
    good = a_recorded_answer([NIKE], "Pegasus weighs [1].", request_id="a")
    cut = a_recorded_answer([NIKE], "Pegasus weighs [1].", request_id="b").model_copy(
        update={"outcome": "llm_unavailable"}
    )
    nothing = a_recorded_answer([NIKE], None, request_id="c", with_prompt=False).model_copy(
        update={"outcome": "no_results"}
    )
    write_audit_file(tmp_path / "audit" / "day.jsonl", [good, cut, nothing])
    metrics = result_of(run_evaluation(config, None, judge=None, cache=None))["metrics"]
    assert (metrics["outcome_stop"], metrics["outcome_llm_unavailable"]) == (1.0, 1.0)
    assert (metrics["outcome_no_results"], metrics["outcome_client_left"]) == (1.0, 0.0)
    assert metrics["answers_checked"] == 1.0


def test_a_record_that_cannot_be_checked_is_counted_as_unusable(tmp_path: Path) -> None:
    config = config_for(tmp_path, replay_file=tmp_path / "audit" / "day.jsonl")
    broken = a_recorded_answer([NIKE], "Pegasus weighs [1].", request_id="a").model_copy(
        update={"prompt": "no passages block at all"}
    )
    write_audit_file(tmp_path / "audit" / "day.jsonl", [broken])
    metrics = result_of(run_evaluation(config, None, judge=None, cache=None))["metrics"]
    assert (metrics["answers_unusable"], metrics["answers_checked"], metrics["claims"]) == (
        1.0,
        0.0,
        0.0,
    )
    assert "pass_rate" not in metrics


def test_the_audit_files_are_hashed_in_the_result_and_no_text_goes_into_it(
    tmp_path: Path,
) -> None:
    config = config_for(tmp_path, replay_file=tmp_path / "audit" / "day.jsonl")
    record = a_recorded_answer([NIKE], "Pegasus weighs [1].", request_id="a")
    write_audit_file(tmp_path / "audit" / "day.jsonl", [record])
    folder = run_evaluation(config, None, judge=None, cache=None)
    result = result_of(folder)
    expected = {
        "day.jsonl": hashlib.sha256((tmp_path / "audit" / "day.jsonl").read_bytes()).hexdigest()
    }
    assert result["audit_file_sha256"] == expected
    manifest = (tmp_path / "dataset" / "manifest.json").read_bytes()
    assert result["dataset_manifest_sha256"] == hashlib.sha256(manifest).hexdigest()
    assert (result["mode"], result["question_count"]) == ("replay", None)
    text = (folder / "result.json").read_text(encoding="utf-8")
    assert "Pegasus" not in text
    assert "light running shoes" not in text


def test_a_service_that_wrote_no_record_gives_a_result_that_says_so(tmp_path: Path) -> None:
    config = config_for(tmp_path, wait_s=0.1)
    client = client_with(lambda request: httpx.Response(200, text=""))
    metrics = result_of(run_evaluation(config, client, judge=None, cache=None))["metrics"]
    assert (metrics["answers_received"], metrics["records_found"]) == (4.0, 0.0)
    assert metrics["records_missing"] == 4.0
    assert "pass_rate" not in metrics


def test_the_judge_looks_at_a_sample_of_the_checked_answers(tmp_path: Path) -> None:
    config = config_for(tmp_path, replay_file=tmp_path / "audit" / "day.jsonl", judge_sample_size=2)
    records = [
        a_recorded_answer([NIKE], "Pegasus weighs [1].", request_id=f"r-{n}") for n in range(5)
    ]
    write_audit_file(tmp_path / "audit" / "day.jsonl", records)
    with JudgeCache(tmp_path / "judge.sqlite") as cache:
        folder = run_evaluation(config, None, judge=StubJudge(), cache=cache)
    result = result_of(folder)
    metrics = result["metrics"]
    assert metrics["judge_answers"] == 2.0
    assert metrics["judge_claims"] == 2.0
    assert metrics["judge_supported_rate"] == 1.0
    # the two sampled answers hold the same claim and passage, the second is served by the cache
    assert (metrics["judge_calls"], metrics["judge_cache_hits"]) == (1.0, 1.0)
    assert metrics["judge_stopped_by_cap"] == 0.0
    assert result["judge_model_id"] == "stub-judge"
    assert result["judge_prompt_hash"] == PROMPT_HASH
    assert result["judge_sample_size"] == 2
    assert result["max_spend_dollars"] == 0.0


def test_a_judge_with_no_money_stops_at_once_and_the_result_says_so(tmp_path: Path) -> None:
    config = config_for(tmp_path, replay_file=tmp_path / "audit" / "day.jsonl", max_spend=0.0)
    write_audit_file(
        tmp_path / "audit" / "day.jsonl", [a_recorded_answer([NIKE], "Pegasus weighs [1].")]
    )
    price = JudgePrice(input_per_million=1.0, output_per_million=1.0)
    with JudgeCache(tmp_path / "judge.sqlite") as cache:
        folder = run_evaluation(config, None, judge=StubJudge(price=price), cache=cache)
    metrics = result_of(folder)["metrics"]
    assert (metrics["judge_calls"], metrics["judge_stopped_by_cap"]) == (0.0, 1.0)
    assert "judge_supported_rate" not in metrics


def test_a_judge_that_is_the_answering_model_is_refused(tmp_path: Path) -> None:
    config = config_for(tmp_path, replay_file=tmp_path / "audit" / "day.jsonl")
    write_audit_file(
        tmp_path / "audit" / "day.jsonl", [a_recorded_answer([NIKE], "Pegasus weighs [1].")]
    )
    with JudgeCache(tmp_path / "judge.sqlite") as cache, pytest.raises(JudgeIsAnswerer):
        run_evaluation(config, None, judge=StubJudge(model_id="stub"), cache=cache)
    assert not (tmp_path / "results").exists()


# ---- the command line -----------------------------------------------------------------------


def test_the_command_line_can_replay_an_audit_file_without_a_service(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    dataset = make_dataset(tmp_path / "dataset")
    audit = tmp_path / "day.jsonl"
    write_audit_file(audit, [a_recorded_answer([NIKE], "Pegasus weighs [1].")])
    code = main(
        [
            "--dataset", str(dataset),
            "--results", str(tmp_path / "results"),
            "--replay", str(audit),
            "--judge", "none",
        ]
    )  # fmt: skip
    assert code == 0
    printed = capsys.readouterr().out.strip()
    assert Path(printed).name.startswith("2")
    assert (Path(printed) / "result.json").exists()


def test_the_command_line_refuses_an_unknown_judge(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        main(["--judge", "gpt"])


def test_the_confidence_that_is_recorded_is_the_one_the_intervals_used(tmp_path: Path) -> None:
    answer = "Pegasus weighs 8.5 oz [1]. Pegasus has a 12 mm drop [1]."
    wrong = "Pegasus weighs 9 oz [1]."
    records = [
        a_recorded_answer([NIKE], answer if n % 2 else wrong, request_id=f"r-{n}") for n in range(8)
    ]
    write_audit_file(tmp_path / "audit" / "day.jsonl", records)
    widths = {}
    for confidence in (0.5, 0.99):
        config = config_for(
            tmp_path,
            replay_file=tmp_path / "audit" / "day.jsonl",
            results_root=tmp_path / f"results-{confidence}",
            confidence=confidence,
        )
        result = result_of(run_evaluation(config, None, judge=None, cache=None))
        assert result["confidence"] == confidence
        widths[confidence] = (
            result["metrics"]["pass_rate_high"] - result["metrics"]["pass_rate_low"]
        )
    assert widths[0.5] < widths[0.99]
