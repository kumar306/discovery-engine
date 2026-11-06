"""Study S-A: which answering model gives the best cited answers for the money.

Every candidate answers the very same frozen prompts (taken from the audit records of one run of
the rag service, so retrieval, reranking and the prompt are the same for all of them). The answers
are checked by tier 1 (`eval/rag_claims.py`, free, every answer) and, on a sample, by a judge model
from another provider (`eval/rag_judge.py`). The cost of an answer is the tokens the provider says
it billed times the price list. The cheapest candidate is the baseline; each other candidate is
compared with it by a paired bootstrap on the tier 1 pass share of each prompt, and the verdict
weighs the gain against the cost ratio: switch, keep the baseline, or undecided. The verdict is the
tier 1 one: tier 1 runs on every prompt and the judge on a sample, so the judge rate and its
interval are reported beside the verdict and never decide it.

It spends real money. A hard cap stops it before a call that could pass the cap, everything paid
for is kept in a cache on disk, so a stopped run is continued, not repeated, by raising the cap.
"""

# the flow of one run
#
#   main(argv)                              the command line behind `make llm-study` and `llm-probe`
#     read_models_file, build_model         the models and the keys, checked before the first call
#   run_llm_study(config, models, ...)      the orchestrator
#     read_frozen_prompts(files, prefix)    the stop records of one run, a seeded pick, one setting
#     for each answerer, for each prompt    AnswerCache hit, or a paid call behind the cap
#     check_record                          tier 1 on every finished answer
#     paired_bootstrap, decide              the comparison with the cheapest answerer
#     judge_answers, summarize_judgements   the judge on one sample, the same prompts for everyone
#     write_llm_study_result                result.json under benchmarks/results/
#
# why it is built this way
#   the cap is checked before a call against its worst case (every byte of the prompt as an input
#   token, the whole output limit), and a call that cannot be afforded raises, so a result never
#   describes half a study. what was paid for is cached by (model, thinking, limit, prompt), so the
#   run that follows a raised cap pays only for the rest. a failed call is not cached and drops
#   that prompt for every model (the comparison is paired); five failures in a row stop the run,
#   because they mean a wrong key, a wrong model id or an outage, not bad luck. the judge gets what
#   is left of the cap. nothing that holds product text or a question goes into the result: only
#   the sha256 of the audit files and of the retrieval settings.

import argparse
import hashlib
import json
import os
import sqlite3
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from types import TracebackType
from typing import Literal

import httpx

from eval.llm_providers import (
    THINKING,
    MissingKey,
    ModelsFile,
    ModelSpec,
    ProviderError,
    ProviderJudge,
    ProviderModel,
    ProviderReply,
    build_model,
    read_models_file,
)
from eval.metrics import paired_bootstrap
from eval.rag_claims import RecordNotUsable, check_record
from eval.rag_eval import JUDGE_CACHE_PATH, read_audit_records
from eval.rag_judge import (
    PROMPT_HASH,
    JudgeCache,
    JudgeClient,
    judge_answers,
    sample_records,
    summarize_judgements,
)
from eval.rerank_study import decide
from eval.results import StudyModel, write_llm_study_result
from services.rag.audit import AuditRecord

BENCHMARK_ID = "m3-s-a-llm-choice"
# the answers that were paid for, next to the other caches, under the ignored data folder
ANSWER_CACHE_PATH = Path("data") / "cache" / "llm-study-answers.sqlite"
# calls that fail one after the other before the run is stopped
MAX_FAILURES_IN_A_ROW = 5


class StudyRefused(Exception):
    """The study cannot give a sound result from what it was given, and says why."""


class SpendCapReached(Exception):
    """The next call could pass the cap. Everything paid for so far is in the cache."""


@dataclass(frozen=True)
class StudyConfig:
    # the audit day files that hold the records of the run the prompts are taken from
    audit_files: Sequence[Path]
    # the request ids of that run start with this, for example rageval-20261108-101500-
    request_prefix: str
    prompt_count: int
    judge_sample_size: int
    seed: int
    resamples: int
    confidence: float
    # the gain in tier 1 pass rate that one doubling of the cost per answer must buy
    per_doubling: float
    # US dollars for the whole run, the answers and the judge together
    max_spend: float
    results_root: Path
    environment_kind: Literal["local", "ci", "aws"]
    clock: Callable[[], datetime]
    command: str


@dataclass(frozen=True)
class FrozenPrompts:
    records: tuple[AuditRecord, ...]
    # day file name -> sha256 of the bytes that were read
    audit_file_sha256: dict[str, str]
    # sha256 of the settings the records were written under, one value for all of them
    settings_sha256: str


class AnswerCache:
    """Answers on disk, one sqlite file, so a rerun or a raised cap never pays twice.

    The key is the model id, how much it thinks, the output limit and the hash of the prompt, so
    an answer is never served for another model, another limit or another prompt. The answers hold
    product text, the file lives under data/ which is never committed.
    """

    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._connection = sqlite3.connect(path)
        self._connection.execute(
            "create table if not exists answers ("
            "model_id text not null, thinking text not null, max_output_tokens integer not null, "
            "prompt_sha256 text not null, answer text not null, input_tokens integer not null, "
            "output_tokens integer not null, finished integer not null, "
            "primary key (model_id, thinking, max_output_tokens, prompt_sha256))"
        )
        self._connection.commit()

    def get(self, spec: ModelSpec, prompt_sha256: str) -> ProviderReply | None:
        row = self._connection.execute(
            "select answer, input_tokens, output_tokens, finished from answers "
            "where model_id = ? and thinking = ? and max_output_tokens = ? and prompt_sha256 = ?",
            (spec.model_id, THINKING[spec.provider], spec.max_output_tokens, prompt_sha256),
        ).fetchone()
        if row is None:
            return None
        return ProviderReply(row[0], row[1], row[2], bool(row[3]))

    def put(self, spec: ModelSpec, prompt_sha256: str, reply: ProviderReply) -> None:
        with self._connection:
            self._connection.execute(
                "insert or replace into answers values (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    spec.model_id,
                    THINKING[spec.provider],
                    spec.max_output_tokens,
                    prompt_sha256,
                    reply.text,
                    reply.input_tokens,
                    reply.output_tokens,
                    int(reply.finished),
                ),
            )

    def close(self) -> None:
        self._connection.close()

    def __enter__(self) -> "AnswerCache":
        return self

    def __exit__(
        self,
        error_type: type[BaseException] | None,
        error: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()


# what it does: picks the prompts of the study out of the audit files.
# steps: read the records of the files, keep the ones of the run (request id with the prefix) that
# ended with stop and hold a prompt, refuse if fewer than `count`, take `count` by the seeded hash
# rank of the request id (the same pick for the same seed, whatever the order of the files), refuse
# if the picked records were written under more than one set of settings, hash the files and the
# settings.
# example: 200 wanted, 203 usable: 200 records and one settings hash; 150 usable: StudyRefused
# "150 usable prompts, 200 wanted", it never shrinks the study by itself.
# why one setting: the study varies the model and nothing else, two retrieval settings in one
# study would mix the two effects. why the prompt and not the question: the prompt is what the
# stand in model saw, it holds the rules, the passages in order and the question.
def read_frozen_prompts(
    files: Sequence[Path], request_prefix: str, count: int, seed: int
) -> FrozenPrompts:
    audit = read_audit_records(files, None)
    usable = [
        record
        for record in audit.records
        if record.request_id.startswith(request_prefix)
        and record.outcome == "stop"
        and record.prompt is not None
    ]
    if len(usable) < count:
        raise StudyRefused(f"{len(usable)} usable prompts, {count} wanted")
    chosen = sample_records(usable, count, seed)
    settings = {json.dumps(r.settings, sort_keys=True, separators=(",", ":")) for r in chosen}
    if len(settings) > 1:
        raise StudyRefused("the prompts were recorded under more than one retrieval setting")
    return FrozenPrompts(
        records=tuple(chosen),
        audit_file_sha256=audit.file_hashes,
        settings_sha256=hashlib.sha256(next(iter(settings), "{}").encode()).hexdigest(),
    )


# what it does: the orchestrator. one whole study, from the frozen prompts to the result folder.
# steps: 1 freeze the prompts. 2 for each answerer and each prompt: serve the answer from the
# cache, or check the cap against the worst case of the call, call, add the real cost from the
# reported tokens, cache it. 3 tier 1 on every finished answer, a pass share for each prompt.
# 4 the cost per answer of each model, the cheapest is the baseline. 5 the prompts that every
# model answered and that have something to check for every model are the pairs; each other model
# against the baseline by a paired bootstrap, then decide() with the cost ratio. 6 one sample of
# the prompts that every model finished, the judge on each model's answers to them within what is
# left of the cap. 7 the metrics, the notes, write_llm_study_result.
# example: 200 prompts, two answerers: 400 calls (minus the cached ones), 190 pairs, one verdict
# for the strong model against the cheap one, two judge summaries.
# why the pairs need a tier 1 share on both sides: an answer with no number and no name has no
# share (nothing to check), and a pair with a missing side would change what is compared.
# why a call that fails is dropped for everyone: the bootstrap pairs the same prompts.
def run_llm_study(
    config: StudyConfig,
    models_file: ModelsFile,
    answerers: Sequence[ProviderModel],
    judge: JudgeClient,
    answer_cache: AnswerCache,
    judge_cache: JudgeCache,
) -> Path:
    frozen = read_frozen_prompts(
        config.audit_files, config.request_prefix, config.prompt_count, config.seed
    )
    records = frozen.records
    labels = [model.spec.label for model in answerers]
    spent = 0.0
    replies: dict[str, dict[str, ProviderReply]] = {label: {} for label in labels}
    failed: dict[str, int] = {label: 0 for label in labels}
    for model in answerers:
        spec = model.spec
        failures_in_a_row = 0
        for record in records:
            assert record.prompt is not None
            prompt_sha256 = hashlib.sha256(record.prompt.encode()).hexdigest()
            reply = answer_cache.get(spec, prompt_sha256)
            if reply is None:
                worst_case = (
                    len(record.prompt.encode()) * spec.input_per_million
                    + spec.max_output_tokens * spec.output_per_million
                ) / 1_000_000
                if spent + worst_case > config.max_spend:
                    raise SpendCapReached(
                        f"{spent:.4f} dollars spent, the next {spec.label} call could cost "
                        f"{worst_case:.4f} and the cap is {config.max_spend:.4f}"
                    )
                try:
                    reply = model.complete(record.prompt)
                except ProviderError as error:
                    failed[spec.label] += 1
                    failures_in_a_row += 1
                    if failures_in_a_row >= MAX_FAILURES_IN_A_ROW:
                        raise StudyRefused(
                            f"{spec.label} failed {MAX_FAILURES_IN_A_ROW} calls in a row, "
                            f"the last error: {error}"
                        ) from None
                    continue
                failures_in_a_row = 0
                spent += (
                    reply.input_tokens * spec.input_per_million
                    + reply.output_tokens * spec.output_per_million
                ) / 1_000_000
                answer_cache.put(spec, prompt_sha256, reply)
            replies[spec.label][record.request_id] = reply
        print(
            f"{spec.label}: {len(replies[spec.label])} answers, spent so far {spent:.4f} dollars",
            file=sys.stderr,
        )

    metrics: dict[str, float] = {"prompts": float(len(records))}
    shares: dict[str, dict[str, float | None]] = {label: {} for label in labels}
    cost_per_answer: dict[str, float] = {}
    for model in answerers:
        spec = model.spec
        label = spec.label
        received = replies[label]
        if not received:
            raise StudyRefused(f"{label} gave no answer")
        truncated = 0
        unusable = 0
        passed_total = 0
        failed_total = 0
        valid_markers = 0
        invalid_markers = 0
        for record in records:
            reply = received.get(record.request_id)
            if reply is None:
                continue
            if not reply.finished:
                truncated += 1
                continue
            try:
                check = check_record(
                    record.model_copy(
                        update={"response": reply.text, "llm_model_id": spec.model_id}
                    )
                )
            except RecordNotUsable:
                unusable += 1
                continue
            verdicts = [claim_check.verdict for claim_check in check.claim_checks]
            passed = verdicts.count("pass")
            failed_claims = verdicts.count("fail")
            shares[label][record.request_id] = (
                passed / (passed + failed_claims) if passed + failed_claims else None
            )
            passed_total += passed
            failed_total += failed_claims
            valid_markers += check.valid_markers
            invalid_markers += check.invalid_markers
        input_tokens = sum(reply.input_tokens for reply in received.values())
        output_tokens = sum(reply.output_tokens for reply in received.values())
        cost_per_answer[label] = (
            (input_tokens * spec.input_per_million + output_tokens * spec.output_per_million)
            / 1_000_000
            / len(received)
        )
        metrics.update(
            {
                f"{label}_answers": float(len(received)),
                f"{label}_answers_failed": float(failed[label]),
                f"{label}_answers_truncated": float(truncated),
                f"{label}_answers_unusable": float(unusable),
                f"{label}_claims_passed": float(passed_total),
                f"{label}_claims_failed": float(failed_total),
                f"{label}_input_tokens": float(input_tokens),
                f"{label}_output_tokens": float(output_tokens),
                f"{label}_cost_per_answer_dollars": cost_per_answer[label],
            }
        )
        if passed_total + failed_total:
            metrics[f"{label}_pass_rate"] = passed_total / (passed_total + failed_total)
        if valid_markers + invalid_markers:
            metrics[f"{label}_invalid_marker_rate"] = invalid_markers / (
                valid_markers + invalid_markers
            )

    baseline = min(labels, key=lambda label: cost_per_answer[label])
    if cost_per_answer[baseline] <= 0.0:
        raise StudyRefused("the cheapest model costs nothing per answer, there is no ratio")
    pair_ids = [
        record.request_id
        for record in records
        if all(shares[label].get(record.request_id) is not None for label in labels)
    ]
    metrics["pairs"] = float(len(pair_ids))
    metrics["pairs_dropped"] = float(len(records) - len(pair_ids))
    verdicts_of_study: dict[str, str] = {}
    if len(pair_ids) >= 2:
        before = [shares[baseline][i] or 0.0 for i in pair_ids]
        for label in labels:
            if label == baseline:
                continue
            after = [shares[label][i] or 0.0 for i in pair_ids]
            gain = paired_bootstrap(
                before,
                after,
                resamples=config.resamples,
                seed=config.seed,
                confidence=config.confidence,
            )
            ratio = cost_per_answer[label] / cost_per_answer[baseline]
            decision = decide(
                gain,
                [a - b for a, b in zip(after, before, strict=True)],
                per_doubling=config.per_doubling,
                ratio=ratio,
            )
            assert decision.verdict is not None
            verdicts_of_study[label] = decision.verdict
            metrics.update(
                {
                    f"{label}_gain_mean": gain.mean,
                    f"{label}_gain_low": gain.low,
                    f"{label}_gain_high": gain.high,
                    f"{label}_gain_sd": gain.sd,
                    f"{label}_cost_ratio": ratio,
                    f"{label}_switch_if_ratio_below": decision.switch_if_ratio_below,
                    f"{label}_keep_if_ratio_above": decision.keep_if_ratio_above,
                }
            )
            if decision.queries_needed is not None:
                metrics[f"{label}_queries_needed"] = float(decision.queries_needed)

    finished_by_all = [
        record
        for record in records
        if all(
            record.request_id in replies[label] and replies[label][record.request_id].finished
            for label in labels
        )
    ]
    sample = sample_records(finished_by_all, config.judge_sample_size, config.seed)
    stopped_by_cap = False
    for model in answerers:
        spec = model.spec
        judged_records = [
            record.model_copy(
                update={
                    "response": replies[spec.label][record.request_id].text,
                    "llm_model_id": spec.model_id,
                }
            )
            for record in sample
        ]
        run = judge_answers(judged_records, judge, judge_cache, max(config.max_spend - spent, 0.0))
        summary = summarize_judgements(
            run, resamples=config.resamples, seed=config.seed, confidence=config.confidence
        )
        spent += run.spent
        stopped_by_cap = stopped_by_cap or run.stopped == "spend_cap"
        metrics.update(
            {
                f"{spec.label}_judge_answers": float(run.answers),
                f"{spec.label}_judge_claims": float(summary.claims),
                f"{spec.label}_judge_supported": float(summary.supported),
                f"{spec.label}_judge_not_supported": float(summary.not_supported),
                f"{spec.label}_judge_unjudged": float(summary.unjudged),
                f"{spec.label}_judge_calls": float(run.calls),
                f"{spec.label}_judge_cache_hits": float(run.cache_hits),
                f"{spec.label}_judge_failures": float(run.failures),
                f"{spec.label}_judge_spent_dollars": run.spent,
            }
        )
        for name, value in {
            "supported_rate": summary.supported_rate,
            "supported_rate_low": summary.low,
            "supported_rate_high": summary.high,
        }.items():
            if value is not None:
                metrics[f"{spec.label}_judge_{name}"] = value
    metrics["judge_stopped_by_cap"] = 1.0 if stopped_by_cap else 0.0
    metrics["spent_dollars"] = spent

    notes = (
        "Faithfulness of the answers of candidate models to the same frozen prompts: tier 1 is a "
        "floor (numbers and names in the cited passage), tier 2 is a model judge from a different "
        "provider than every answerer, on one sample of the prompts, with a wide interval. "
        "Neither says an answer is true. The cost of an answer is the tokens the provider "
        "reported times the prices of the price date, thinking tokens included. The verdict "
        "compares each answerer with the cheapest one on the tier 1 pass share of each prompt."
    )
    return write_llm_study_result(
        config.results_root,
        BENCHMARK_ID,
        command=config.command,
        environment_kind=config.environment_kind,
        price_date=models_file.price_date,
        models=[
            StudyModel(**spec.model_dump(), thinking=THINKING[spec.provider])
            for spec in models_file.models
        ],
        baseline_label=baseline,
        verdicts=verdicts_of_study,
        judge_prompt_hash=PROMPT_HASH,
        audit_file_sha256=frozen.audit_file_sha256,
        prompt_settings_sha256=frozen.settings_sha256,
        prompt_count=config.prompt_count,
        judge_sample_size=config.judge_sample_size,
        seed=config.seed,
        resamples=config.resamples,
        confidence=config.confidence,
        per_doubling=config.per_doubling,
        max_spend_dollars=config.max_spend,
        metrics=metrics,
        clock=config.clock,
        notes=notes,
    )


# what it does: the command line behind `make llm-study` and `make llm-probe`. it reads the models
# file, checks every key, then either sends one tiny prompt to every model (probe) or runs the
# study and prints the result folder.
# example: python -m eval.llm_study --request-prefix rageval-20261108-101500- --confidence 0.99
# --per-doubling 0.02 --max-spend 10
# why the confidence, the price of a doubling and the cap have no default: they are the owner's
# decisions, a default would make one for them. why the probe: a request shape that a provider
# changed shows up as one failed tiny call and not as a stopped study.
def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="which answering model gives the best cited answers"
    )
    parser.add_argument("--models", type=Path, default=Path("data/llm-study/models.json"))
    parser.add_argument("--audit", type=Path, default=Path("data/audit/rag"))
    parser.add_argument("--results", type=Path, default=Path("benchmarks/results"))
    parser.add_argument("--request-prefix", default=None)
    parser.add_argument("--prompts", type=int, default=200)
    parser.add_argument("--judge-sample", type=int, default=60)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--resamples", type=int, default=10000)
    parser.add_argument("--confidence", type=float, default=None)
    parser.add_argument("--per-doubling", type=float, default=None)
    parser.add_argument("--max-spend", type=float, default=None)
    parser.add_argument("--environment", choices=["local", "ci", "aws"], default="local")
    parser.add_argument("--probe", action="store_true")
    arguments = parser.parse_args(argv)
    if not arguments.probe:
        for name in ["request_prefix", "confidence", "per_doubling", "max_spend"]:
            if getattr(arguments, name) is None:
                parser.error(f"--{name.replace('_', '-')} is required")

    models_file = read_models_file(arguments.models)
    client = httpx.Client()
    try:
        try:
            built = [build_model(spec, os.environ, client) for spec in models_file.models]
        except MissingKey as error:
            print(error, file=sys.stderr)
            return 2
        if arguments.probe:
            for model in built:
                spec = model.spec
                try:
                    reply = model.complete("Reply with exactly one word: ok")
                except ProviderError as error:
                    print(f"{spec.label}: {error}", file=sys.stderr)
                    return 1
                cost = (
                    reply.input_tokens * spec.input_per_million
                    + reply.output_tokens * spec.output_per_million
                ) / 1_000_000
                print(
                    f"{spec.label} ({spec.model_id}): {reply.text.strip()!r}, "
                    f"{reply.input_tokens} in, {reply.output_tokens} out, "
                    f"finished {reply.finished}, "
                    f"{cost:.6f} dollars"
                )
            return 0
        config = StudyConfig(
            audit_files=sorted(arguments.audit.glob("*.jsonl")),
            request_prefix=arguments.request_prefix,
            prompt_count=arguments.prompts,
            judge_sample_size=arguments.judge_sample,
            seed=arguments.seed,
            resamples=arguments.resamples,
            confidence=arguments.confidence,
            per_doubling=arguments.per_doubling,
            max_spend=arguments.max_spend,
            results_root=arguments.results,
            environment_kind=arguments.environment,
            clock=lambda: datetime.now().astimezone(),
            command="make llm-study",
        )
        answerers = [model for model in built if model.spec.role == "answerer"]
        judge = ProviderJudge(next(model for model in built if model.spec.role == "judge"))
        try:
            with (
                AnswerCache(ANSWER_CACHE_PATH) as answers,
                JudgeCache(JUDGE_CACHE_PATH) as verdicts,
            ):
                folder = run_llm_study(config, models_file, answerers, judge, answers, verdicts)
        except (StudyRefused, SpendCapReached) as error:
            print(error, file=sys.stderr)
            return 2
        print(folder)
        return 0
    finally:
        client.close()


if __name__ == "__main__":
    raise SystemExit(main())
