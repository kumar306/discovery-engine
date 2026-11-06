"""The rag evaluation run: ask the questions, read what the service recorded, check it, report it.

A run takes validation questions (never the test queries), asks each one of the running rag
service, waits for the service to write its audit records, and checks the recorded answers with
tier 1 (`eval/rag_claims.py`, every answer) and tier 2 (`eval/rag_judge.py`, a sample, optional).
The result goes to `benchmarks/results/rag-eval/<minute>/` through its own writer in
`eval/results.py`, next to the one of the other studies. A run can also replay an audit file
that already exists, without asking anything.

The numbers are about the answers that were recorded, so they describe whichever model wrote
them. With the stand in model they only prove that the machinery works, and the result says so.
Product text and questions never go into the result: the audit files stay private and only their
sha256 is written in the result.
"""

# the flow of one run
#
#   run_evaluation(config, client, judge, cache)       the orchestrator
#     read_questions(dataset, count, seed, run_name)   validation queries only, a seeded pick
#     ask_service(client, questions)                   POST /v1/answer for each, own request id
#     read_audit_records(files, request_ids)           until every answered question has a record
#     check_record, summarize                          tier 1 on every answer that ended normally
#     sample_records, judge_answers, summarize_...     tier 2 on a sample, when a judge is given
#     cluster_rate_interval                            the interval of the tier 1 pass rate
#     write_rag_result                                 result.json under benchmarks/results/
#   main(argv)                                         the command line behind `make rag-eval`
#
# why it is built this way
#   the service writes the audit record itself, so the runner does not parse the stream of events:
#   it only has to read each answer to the end (a client that leaves would cancel the answer and
#   the record would say client_left). the record is the one source of truth for both tiers, so a
#   replay of an old file and a live run go through exactly the same code after the reading.
#   the questions get their own request id, which is how the runner finds its records among
#   those of other callers in the same day file. only answers that ended normally (stop) are
#   checked, the other outcomes are counted so a bad day shows up as numbers and not as silence.

import argparse
import hashlib
import json
import time
from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Literal, get_args

import httpx
from pydantic import ValidationError

from eval.dataset import stable_rank, verify_dataset
from eval.metrics import cluster_rate_interval
from eval.rag_claims import AnswerCheck, RecordNotUsable, check_record, summarize
from eval.rag_judge import (
    JudgeCache,
    JudgeClient,
    JudgeSettings,
    StubJudge,
    judge_answers,
    sample_records,
    summarize_judgements,
)
from eval.results import write_rag_result
from services.rag.audit import AuditOutcome, AuditRecord

BENCHMARK_ID = "rag-eval"
# the shared judge cache, next to the embedding caches, under the ignored data folder
JUDGE_CACHE_PATH = Path("data") / "cache" / "rag-judge.sqlite"
# how often the audit files are looked at while waiting for the service to write its records
POLL_S = 0.1


@dataclass(frozen=True)
class EvalQuestion:
    query_id: int
    text: str
    # the id the service writes in its audit record, so the runner can find its own records
    request_id: str


@dataclass(frozen=True)
class AskReport:
    asked: int
    # answers the service started (status 200)
    answered: int
    # answers it refused with another status (full house, query down, too long)
    refused: int
    # questions where the connection broke before or during the answer
    failed: int
    answered_ids: tuple[str, ...]


@dataclass(frozen=True)
class AuditRead:
    records: tuple[AuditRecord, ...]
    # lines that are not json or not an audit record
    unreadable_lines: int
    # file name -> sha256 of the bytes that were read
    file_hashes: dict[str, str]


@dataclass(frozen=True)
class EvalConfig:
    dataset_directory: Path
    audit_directory: Path
    results_root: Path
    question_count: int
    seed: int
    judge_sample_size: int
    resamples: int
    max_spend: float
    # how long to wait for the service to write the records of the answers it gave
    wait_s: float
    environment_kind: Literal["local", "ci", "aws"]
    clock: Callable[[], datetime]
    command: str
    # an audit file to read instead of asking the service
    replay_file: Path | None = None
    # the share of the resampled rates the intervals keep, recorded in the result
    confidence: float = 0.95


# what it does: picks `count` validation questions, the same ones for the same seed, and gives
# each one a request id that names the run and the query.
# steps: check the dataset against its manifest, read queries.jsonl, keep the validation split,
# order it by the repeatable hash rank of the seed, take the first `count`.
# example: count 2, seed 1 gives two questions with ids like "rageval-20261105-123000-64".
# why validation only: the 50 test queries are kept for the final numbers and must not shape a
# choice. why the manifest is checked: write_rag_result writes its hash as the provenance of the
# numbers, so the files must be the ones it describes.
def read_questions(
    dataset_directory: Path, count: int, seed: int, run_name: str
) -> list[EvalQuestion]:
    if count < 0:
        raise ValueError(f"the question count cannot be negative, not {count}")
    verify_dataset(dataset_directory)
    with (dataset_directory / "queries.jsonl").open(encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle]
    validation = [row for row in rows if row["split"] == "validation"]
    validation.sort(key=lambda row: stable_rank(seed, "rag-eval", str(row["query_id"])))
    return [
        EvalQuestion(row["query_id"], row["query"], f"rageval-{run_name}-{row['query_id']}")
        for row in validation[:count]
    ]


# what it does: sends each question to POST /v1/answer, one after another, and reads the answer
# to its end.
# steps: post the question with the question's own X-Request-ID, read the whole body (this is
# what lets the service finish the answer and write its record), count the status. a refusal or
# a broken connection is counted and the run goes on with the next question.
# example: three questions, the second one answered 503: answered 2, refused 1, failed 0.
# why one at a time: the run is about the answers, not about load. the load test is a separate
# study on the AWS deployment. why the events are not parsed: the audit record has the full
# answer and the citations as the service saw them.
def ask_service(client: httpx.Client, questions: Sequence[EvalQuestion]) -> AskReport:
    answered_ids: list[str] = []
    refused = 0
    failed = 0
    for question in questions:
        try:
            with client.stream(
                "POST",
                "/v1/answer",
                json={"question": question.text},
                headers={"X-Request-ID": question.request_id},
            ) as response:
                response.read()
                status = response.status_code
        except httpx.HTTPError:
            failed += 1
            continue
        if status == 200:
            answered_ids.append(question.request_id)
        else:
            refused += 1
    return AskReport(
        asked=len(questions),
        answered=len(answered_ids),
        refused=refused,
        failed=failed,
        answered_ids=tuple(answered_ids),
    )


# what it does: reads the audit records of the given day files, all of them or only the ones
# with a wanted request id.
# steps: for each file read the bytes (and hash them), split on new lines (not splitlines: a
# product text may hold characters that splitlines would cut at), validate each line as an
# AuditRecord, count the lines that are not one.
# example: two files with 3 and 5 lines, ids {"a"}: the records with request id "a" only.
# why the hash is of the bytes that were read: the result keeps it as the proof of which records
# the numbers come from, since the files themselves stay private.
def read_audit_records(files: Sequence[Path], request_ids: Collection[str] | None) -> AuditRead:
    records: list[AuditRecord] = []
    unreadable = 0
    hashes: dict[str, str] = {}
    for path in files:
        raw = path.read_bytes()
        hashes[path.name] = hashlib.sha256(raw).hexdigest()
        for line in raw.decode("utf-8").split("\n"):
            if not line.strip():
                continue
            try:
                record = AuditRecord.model_validate_json(line)
            except ValidationError:
                unreadable += 1
                continue
            if request_ids is None or record.request_id in request_ids:
                records.append(record)
    return AuditRead(tuple(records), unreadable, hashes)


# what it does: the orchestrator. one whole run, from the questions to the result folder.
# steps: 1 name the run by the minute. 2 get the records: ask the service and wait for the
# records of what it answered, or read the replay file. 3 count the outcomes and keep the answers
# that ended with stop. 4 tier 1 on each (an unreadable one is counted as unusable), the summary
# and the interval of the pass rate. 5 if a judge is given: a repeatable sample of those answers,
# judge_answers within the spend cap, the summary and its interval. 6 turn everything into
# numbers, a config and a note, and write the result. a rate with nothing under it is left out of
# the metrics, not written as 0.
# example: 200 questions, 200 answers, 200 records, 196 stop, tier 1 on 196, the judge on 50 of
# them: one result.json with the pass rate and the supported rate, each with its interval.
# why the judge runs before anything is written: a judge that wrote the answers is refused and
# the run leaves no result behind. why the note is generated here: a result made with the stand
# in model must say so inside the file, whoever reads it later.
def run_evaluation(
    config: EvalConfig,
    client: httpx.Client | None,
    judge: JudgeClient | None,
    cache: JudgeCache | None,
) -> Path:
    run_name = f"{config.clock():%Y%m%d-%H%M%S}"
    ask: AskReport | None = None
    if config.replay_file is not None:
        audit = read_audit_records([config.replay_file], None)
        answered_ids: tuple[str, ...] = ()
    else:
        if client is None:
            raise ValueError("a run that asks the service needs a client")
        questions = read_questions(
            config.dataset_directory, config.question_count, config.seed, run_name
        )
        ask = ask_service(client, questions)
        answered_ids = ask.answered_ids
        asked_ids = {question.request_id for question in questions}
        deadline = time.monotonic() + config.wait_s
        while True:
            audit = read_audit_records(sorted(config.audit_directory.glob("*.jsonl")), asked_ids)
            found_answered = sum(1 for record in audit.records if record.request_id in answered_ids)
            if found_answered >= len(answered_ids) or time.monotonic() >= deadline:
                break
            time.sleep(POLL_S)

    outcomes = [record.outcome for record in audit.records]
    normal = [record for record in audit.records if record.outcome == "stop"]
    checks: list[AnswerCheck] = []
    unusable = 0
    for record in normal:
        try:
            checks.append(check_record(record))
        except RecordNotUsable:
            unusable += 1
    tier_one = summarize(checks, unusable)
    clusters = []
    for check in checks:
        verdicts = [claim_check.verdict for claim_check in check.claim_checks]
        clusters.append((verdicts.count("pass"), verdicts.count("pass") + verdicts.count("fail")))
    pass_interval = cluster_rate_interval(
        clusters, resamples=config.resamples, seed=config.seed, confidence=config.confidence
    )

    metrics: dict[str, float] = {
        "records_found": float(len(audit.records)),
        "records_unreadable_lines": float(audit.unreadable_lines),
        "answers_checked": float(len(checks)),
        "answers_unusable": float(unusable),
        "claims": float(tier_one.claims),
        "claims_passed": float(tier_one.passed),
        "claims_failed": float(tier_one.failed),
        "claims_without_facts": float(tier_one.without_facts),
        "sentences": float(tier_one.sentences),
        "unmarked_sentences": float(tier_one.unmarked_sentences),
        "uncited_tails": float(tier_one.uncited_tails),
        "valid_markers": float(tier_one.valid_markers),
        "invalid_markers": float(tier_one.invalid_markers),
    }
    for outcome in get_args(AuditOutcome.__value__):
        metrics[f"outcome_{outcome}"] = float(outcomes.count(outcome))
    if ask is not None:
        found_answered = sum(1 for record in audit.records if record.request_id in answered_ids)
        metrics.update(
            {
                "questions_asked": float(ask.asked),
                "answers_received": float(ask.answered),
                "answers_refused": float(ask.refused),
                "answers_failed": float(ask.failed),
                "records_missing": float(ask.answered - found_answered),
            }
        )
    optional_rates = {
        "unmarked_share": tier_one.unmarked_share,
        "uncited_tail_share": tier_one.uncited_tail_share,
        "invalid_marker_rate": tier_one.invalid_marker_rate,
        "pass_rate": pass_interval.rate if pass_interval else None,
        "pass_rate_low": pass_interval.low if pass_interval else None,
        "pass_rate_high": pass_interval.high if pass_interval else None,
    }

    judge_model_id: str | None = None
    prompt_hash: str | None = None
    if judge is not None and cache is not None:
        sample = sample_records(normal, config.judge_sample_size, config.seed)
        run = judge_answers(sample, judge, cache, config.max_spend)
        summary = summarize_judgements(
            run, resamples=config.resamples, seed=config.seed, confidence=config.confidence
        )
        judge_model_id = run.model_id
        prompt_hash = run.prompt_hash
        metrics.update(
            {
                "judge_answers": float(run.answers),
                "judge_answers_unusable": float(run.unusable),
                "judge_claims": float(summary.claims),
                "judge_supported": float(summary.supported),
                "judge_not_supported": float(summary.not_supported),
                "judge_unjudged": float(summary.unjudged),
                "judge_calls": float(run.calls),
                "judge_cache_hits": float(run.cache_hits),
                "judge_failures": float(run.failures),
                "judge_spent_dollars": run.spent,
                "judge_stopped_by_cap": 1.0 if run.stopped == "spend_cap" else 0.0,
            }
        )
        optional_rates.update(
            {
                "judge_supported_rate": summary.supported_rate,
                "judge_supported_rate_low": summary.low,
                "judge_supported_rate_high": summary.high,
            }
        )
    metrics.update({name: rate for name, rate in optional_rates.items() if rate is not None})

    llm_model_ids = sorted({record.llm_model_id for record in audit.records})
    notes = (
        "Faithfulness of recorded answers: tier 1 is a floor (numbers and names in the cited "
        "passage), tier 2 is a model judge on a sample, with a wide interval. Neither says an "
        "answer is true."
    )
    if "stub" in llm_model_ids:
        notes += (
            " The answers were written by the stand in model (canned text): this run shows that "
            "the machinery works, its rates say nothing about the quality of answers."
        )
    return write_rag_result(
        config.results_root,
        BENCHMARK_ID,
        command=config.command,
        environment_kind=config.environment_kind,
        dataset_directory=config.dataset_directory,
        mode="replay" if config.replay_file is not None else "ask",
        llm_model_ids=llm_model_ids,
        judge_model_id=judge_model_id,
        judge_prompt_hash=prompt_hash,
        audit_file_sha256=audit.file_hashes,
        seed=config.seed,
        question_count=config.question_count if ask is not None else None,
        judge_sample_size=config.judge_sample_size if judge_model_id is not None else None,
        resamples=config.resamples,
        confidence=config.confidence,
        max_spend_dollars=config.max_spend if judge_model_id is not None else None,
        metrics=metrics,
        clock=config.clock,
        notes=notes,
    )


# what it does: the command line behind `make rag-eval`. it builds the config, the client, the
# judge and the cache from the arguments, runs, and prints the result folder.
# example: python -m eval.rag_eval --questions 200 --judge stub --judge-sample 50
# why the judge choices are none and stub: the real provider is not chosen yet (D18). why the
# spend cap is not an argument: it is RAG_JUDGE_MAX_SPEND, one place for a number that is money.
def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="check the recorded answers of the rag service")
    parser.add_argument("--dataset", type=Path, default=Path("data/processed/validation"))
    parser.add_argument("--audit", type=Path, default=Path("data/audit/rag"))
    parser.add_argument("--results", type=Path, default=Path("benchmarks/results"))
    parser.add_argument("--base-url", default="http://127.0.0.1:8020")
    parser.add_argument("--questions", type=int, default=200)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--judge", choices=["none", "stub"], default="none")
    parser.add_argument("--judge-sample", type=int, default=50)
    parser.add_argument("--resamples", type=int, default=1000)
    parser.add_argument("--wait", type=float, default=10.0)
    parser.add_argument("--environment", choices=["local", "ci", "aws"], default="local")
    parser.add_argument("--replay", type=Path, default=None)
    arguments = parser.parse_args(argv)

    config = EvalConfig(
        dataset_directory=arguments.dataset,
        audit_directory=arguments.audit,
        results_root=arguments.results,
        question_count=arguments.questions,
        seed=arguments.seed,
        judge_sample_size=arguments.judge_sample,
        resamples=arguments.resamples,
        max_spend=JudgeSettings().max_spend,
        wait_s=arguments.wait,
        environment_kind=arguments.environment,
        clock=lambda: datetime.now().astimezone(),
        command="make rag-eval",
        replay_file=arguments.replay,
    )
    judge: JudgeClient | None = StubJudge() if arguments.judge == "stub" else None
    cache = JudgeCache(JUDGE_CACHE_PATH) if judge is not None else None
    client = (
        httpx.Client(base_url=arguments.base_url, timeout=60.0)
        if arguments.replay is None
        else None
    )
    try:
        folder = run_evaluation(config, client, judge, cache)
    finally:
        if cache is not None:
            cache.close()
        if client is not None:
            client.close()
    print(folder)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
