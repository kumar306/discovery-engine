"""The answer model study: frozen prompts, paid calls behind a cap, tier 1, a judge, a verdict."""

import hashlib
import json
import re
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from eval.llm_providers import ModelsFile, ModelSpec, ProviderError, ProviderReply
from eval.llm_study import (
    AnswerCache,
    SpendCapReached,
    StudyConfig,
    StudyRefused,
    main,
    read_frozen_prompts,
    run_llm_study,
)
from eval.rag_claims import check_record
from eval.rag_judge import JudgeCache, JudgePrice, StubJudge
from eval.results import ResultExists
from services.rag.audit import AuditRecord
from tests.support.rag_records import a_chunk, a_recorded_answer

NOW = datetime(2026, 11, 8, 10, 30, 0, tzinfo=UTC)
PREFIX = "rageval-run1-"
RIGHT = "It weighs 8.5 oz [1]."
WRONG = "It weighs 9.5 oz [1]."


def a_record(n: int, *, wrong_for_cheap: bool = False, **overrides: Any) -> AuditRecord:
    """A recorded answer of the stand in model, its prompt holds one passage that says 8.5 oz."""
    flag = " wrongcase" if wrong_for_cheap else ""
    record = a_recorded_answer(
        [a_chunk("a", f"Nike Pegasus | Nike | blue\nweighs 8.5 oz case{n}{flag}")],
        "Passage 1 supports the answer [1].",
        request_id=f"{PREFIX}{n}",
    )
    return record.model_copy(update=overrides) if overrides else record


def write_audit(path: Path, records: list[AuditRecord], extra: list[str] | None = None) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [record.model_dump_json() for record in records] + (extra or [])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    return path


def spec(label: str, role: str, provider: str, model_id: str, **overrides: Any) -> ModelSpec:
    values: dict[str, Any] = {
        "label": label,
        "role": role,
        "provider": provider,
        "model_id": model_id,
        "input_per_million": 1.0,
        "output_per_million": 4.0,
        "max_output_tokens": 300,
    }
    values.update(overrides)
    return ModelSpec(**values)


CHEAP = spec(
    "cheap", "answerer", "anthropic", "cheap-model", input_per_million=1.0, output_per_million=4.0
)
STRONG = spec(
    "strong", "answerer", "gemini", "strong-model", input_per_million=4.0, output_per_million=16.0
)
JUDGE = spec(
    "judge", "judge", "openai", "judge-model", input_per_million=0.0, output_per_million=0.0
)


def models(*answerers: ModelSpec, judge: ModelSpec = JUDGE) -> ModelsFile:
    return ModelsFile(price_date="2026-11-06", models=[*answerers, judge])


class FakeModel:
    """A provider that answers by a rule on the prompt, keeps the prompts it was asked, and costs
    1000 tokens in and 100 out for each call."""

    def __init__(
        self,
        model_spec: ModelSpec,
        rule: Callable[[str], str | Exception] | None = None,
        finished: bool = True,
    ) -> None:
        self.spec = model_spec
        self._rule = rule or (lambda prompt: RIGHT)
        self._finished = finished
        self.prompts: list[str] = []

    def complete(self, prompt: str) -> ProviderReply:
        self.prompts.append(prompt)
        outcome = self._rule(prompt)
        if isinstance(outcome, Exception):
            raise outcome
        return ProviderReply(outcome, 1000, 100, self._finished)


def cheap_gets_it_wrong_when_flagged(prompt: str) -> str:
    return WRONG if "wrongcase" in prompt else RIGHT


def config_for(tmp_path: Path, audit: Path, **overrides: Any) -> StudyConfig:
    values: dict[str, Any] = {
        "audit_files": [audit],
        "request_prefix": PREFIX,
        "prompt_count": 16,
        "judge_sample_size": 4,
        "seed": 7,
        "resamples": 1000,
        "confidence": 0.9,
        "per_doubling": 0.05,
        "max_spend": 100.0,
        "results_root": tmp_path / "results",
        "environment_kind": "local",
        "clock": lambda: NOW,
        "command": "make llm-study",
    }
    values.update(overrides)
    return StudyConfig(**values)


def sixteen_records() -> list[AuditRecord]:
    return [a_record(n, wrong_for_cheap=n % 2 == 0) for n in range(1, 17)]


def run(
    tmp_path: Path,
    cheap: FakeModel,
    strong: FakeModel,
    *,
    records: list[AuditRecord] | None = None,
    judge: StubJudge | None = None,
    models_file: ModelsFile | None = None,
    **overrides: Any,
) -> Path:
    audit = write_audit(tmp_path / "audit" / "2026-11-08.jsonl", records or sixteen_records())
    with (
        AnswerCache(tmp_path / "answers.sqlite") as answers,
        JudgeCache(tmp_path / "judge.sqlite") as verdicts,
    ):
        return run_llm_study(
            config_for(tmp_path, audit, **overrides),
            models_file or models(cheap.spec, strong.spec),
            [cheap, strong],
            judge or StubJudge(model_id="judge-model"),
            answers,
            verdicts,
        )


def result_of(folder: Path) -> dict[str, Any]:
    loaded: dict[str, Any] = json.loads((folder / "result.json").read_text(encoding="utf-8"))
    return loaded


# ---- the frozen prompts ------------------------------------------------------------------------


def test_the_prompts_are_the_stop_records_of_the_run_prefix(tmp_path: Path) -> None:
    other_run = a_recorded_answer([a_chunk("a", "x")], "ok [1].", request_id="someone-else-1")
    no_prompt = a_recorded_answer(
        [a_chunk("a", "x")], None, request_id=f"{PREFIX}90", with_prompt=False
    )
    refused = a_record(91).model_copy(update={"outcome": "llm_unavailable"})
    audit = write_audit(
        tmp_path / "a.jsonl",
        [a_record(1), a_record(2), other_run, no_prompt, refused],
        extra=["not json"],
    )
    frozen = read_frozen_prompts([audit], PREFIX, count=2, seed=1)
    assert sorted(record.request_id for record in frozen.records) == [f"{PREFIX}1", f"{PREFIX}2"]


def test_the_same_seed_picks_the_same_prompts_in_any_file_order(tmp_path: Path) -> None:
    records = [a_record(n) for n in range(1, 21)]
    first = write_audit(tmp_path / "a.jsonl", records)
    second = write_audit(tmp_path / "b.jsonl", list(reversed(records)))
    one = read_frozen_prompts([first], PREFIX, count=5, seed=3)
    two = read_frozen_prompts([second], PREFIX, count=5, seed=3)
    other = read_frozen_prompts([first], PREFIX, count=5, seed=4)
    assert {r.request_id for r in one.records} == {r.request_id for r in two.records}
    assert {r.request_id for r in one.records} != {r.request_id for r in other.records}


def test_fewer_prompts_than_wanted_is_refused_not_shrunk(tmp_path: Path) -> None:
    audit = write_audit(tmp_path / "a.jsonl", [a_record(1), a_record(2)])
    with pytest.raises(StudyRefused, match="2 usable prompts, 3 wanted"):
        read_frozen_prompts([audit], PREFIX, count=3, seed=1)


def test_prompts_recorded_with_different_settings_are_refused(tmp_path: Path) -> None:
    audit = write_audit(
        tmp_path / "a.jsonl",
        [a_record(1), a_record(2, settings={"chunks_in_prompt": 8})],
    )
    with pytest.raises(StudyRefused, match="more than one retrieval setting"):
        read_frozen_prompts([audit], PREFIX, count=2, seed=1)


def test_the_files_and_the_setting_are_named_by_hash(tmp_path: Path) -> None:
    audit = write_audit(tmp_path / "a.jsonl", [a_record(1, settings={"k": 6})])
    frozen = read_frozen_prompts([audit], PREFIX, count=1, seed=1)
    assert frozen.audit_file_sha256 == {"a.jsonl": hashlib.sha256(audit.read_bytes()).hexdigest()}
    canonical = json.dumps({"k": 6}, sort_keys=True, separators=(",", ":"))
    assert frozen.settings_sha256 == hashlib.sha256(canonical.encode()).hexdigest()


# ---- the fakes are what the tests think they are -----------------------------------------------


def test_the_right_answer_passes_tier_one_and_the_wrong_one_fails() -> None:
    record = a_record(1)
    right = check_record(record.model_copy(update={"response": RIGHT}))
    wrong = check_record(record.model_copy(update={"response": WRONG}))
    assert [c.verdict for c in right.claim_checks] == ["pass"]
    assert [c.verdict for c in wrong.claim_checks] == ["fail"]


# ---- the verdict -------------------------------------------------------------------------------


def test_every_model_is_asked_every_prompt_exactly_the_recorded_one(tmp_path: Path) -> None:
    cheap, strong = FakeModel(CHEAP), FakeModel(STRONG)
    run(tmp_path, cheap, strong)
    recorded = sorted(record.prompt or "" for record in sixteen_records())
    assert sorted(cheap.prompts) == recorded
    assert sorted(strong.prompts) == recorded


def test_the_strong_model_that_is_right_more_often_is_switched_to_when_the_price_is_low(
    tmp_path: Path,
) -> None:
    # strong costs 4 times more per answer: 2 doublings, 0.05 each, a price of 0.1 pass rate
    folder = run(
        tmp_path,
        FakeModel(CHEAP, cheap_gets_it_wrong_when_flagged),
        FakeModel(STRONG),
        per_doubling=0.05,
    )
    result = result_of(folder)
    assert result["baseline_label"] == "cheap"
    assert result["verdicts"] == {"strong": "switch"}
    metrics = result["metrics"]
    assert metrics["cheap_pass_rate"] == 0.5
    assert metrics["strong_pass_rate"] == 1.0
    assert metrics["strong_cost_ratio"] == pytest.approx(4.0)
    assert metrics["strong_gain_mean"] == pytest.approx(0.5)
    assert metrics["strong_switch_if_ratio_below"] == pytest.approx(
        2.0 ** (metrics["strong_gain_low"] / 0.05)
    )


def test_the_same_gain_is_kept_when_a_doubling_costs_a_lot(tmp_path: Path) -> None:
    folder = run(
        tmp_path,
        FakeModel(CHEAP, cheap_gets_it_wrong_when_flagged),
        FakeModel(STRONG),
        per_doubling=0.5,
    )
    assert result_of(folder)["verdicts"] == {"strong": "keep"}


def test_a_price_inside_the_interval_is_undecided_and_says_how_many_prompts_it_would_take(
    tmp_path: Path,
) -> None:
    folder = run(
        tmp_path,
        FakeModel(CHEAP, cheap_gets_it_wrong_when_flagged),
        FakeModel(STRONG),
        per_doubling=0.25,
    )
    result = result_of(folder)
    assert result["verdicts"] == {"strong": "undecided"}
    assert result["metrics"]["strong_queries_needed"] >= 2


def test_the_cheapest_model_is_the_baseline_wherever_it_stands_in_the_file(tmp_path: Path) -> None:
    cheap, strong = FakeModel(CHEAP, cheap_gets_it_wrong_when_flagged), FakeModel(STRONG)
    audit = write_audit(tmp_path / "audit" / "a.jsonl", sixteen_records())
    with (
        AnswerCache(tmp_path / "answers.sqlite") as answers,
        JudgeCache(tmp_path / "judge.sqlite") as verdicts,
    ):
        folder = run_llm_study(
            config_for(tmp_path, audit),
            models(STRONG, CHEAP),
            [strong, cheap],
            StubJudge(model_id="judge-model"),
            answers,
            verdicts,
        )
    result = result_of(folder)
    assert result["baseline_label"] == "cheap"
    assert list(result["verdicts"]) == ["strong"]


def test_a_cost_per_answer_is_the_reported_tokens_times_the_price(tmp_path: Path) -> None:
    folder = run(tmp_path, FakeModel(CHEAP), FakeModel(STRONG))
    metrics = result_of(folder)["metrics"]
    # 1000 tokens in and 100 out: 0.001 * 1 + 0.0001 * 4 dollars for cheap
    assert metrics["cheap_cost_per_answer_dollars"] == pytest.approx(0.0014)
    assert metrics["strong_cost_per_answer_dollars"] == pytest.approx(0.0056)
    assert metrics["cheap_input_tokens"] == 16_000
    assert metrics["cheap_output_tokens"] == 1_600


# ---- what is dropped from the pairs ------------------------------------------------------------


def test_a_failed_call_drops_that_prompt_for_both_models_and_is_counted(tmp_path: Path) -> None:
    def fails_on_case_3(prompt: str) -> str | Exception:
        return ProviderError("status 500") if re.search(r"case3\b", prompt) else RIGHT

    folder = run(tmp_path, FakeModel(CHEAP, fails_on_case_3), FakeModel(STRONG))
    metrics = result_of(folder)["metrics"]
    assert metrics["cheap_answers_failed"] == 1
    assert metrics["cheap_answers"] == 15
    assert metrics["strong_answers"] == 16
    assert metrics["pairs"] == 15
    assert metrics["prompts"] == 16


def test_five_failures_in_a_row_stop_the_run_and_name_the_model(tmp_path: Path) -> None:
    always_fails = FakeModel(CHEAP, lambda prompt: ProviderError("status 401"))
    with pytest.raises(StudyRefused, match=r"cheap.*5 calls in a row.*status 401"):
        run(tmp_path, always_fails, FakeModel(STRONG))
    assert len(always_fails.prompts) == 5


def test_a_success_between_failures_starts_the_count_again(tmp_path: Path) -> None:
    sequence = iter(
        [ProviderError("x")] * 4 + ["ok [1]."] + [ProviderError("x")] * 4 + [RIGHT] * 20
    )
    flaky = FakeModel(CHEAP, lambda prompt: next(sequence))
    folder = run(tmp_path, flaky, FakeModel(STRONG))
    assert result_of(folder)["metrics"]["cheap_answers_failed"] == 8


def test_an_answer_cut_by_the_token_limit_is_counted_and_not_paired(tmp_path: Path) -> None:
    folder = run(tmp_path, FakeModel(CHEAP, finished=False), FakeModel(STRONG), prompt_count=16)
    metrics = result_of(folder)["metrics"]
    assert metrics["cheap_answers_truncated"] == 16
    assert metrics["pairs"] == 0
    assert "cheap_gain_mean" not in metrics


def test_a_prompt_where_an_answer_has_nothing_to_check_is_not_paired(tmp_path: Path) -> None:
    def no_facts_on_case_5(prompt: str) -> str:
        return "It is a shoe [1]." if re.search(r"case5\b", prompt) else RIGHT

    folder = run(tmp_path, FakeModel(CHEAP, no_facts_on_case_5), FakeModel(STRONG))
    metrics = result_of(folder)["metrics"]
    assert metrics["pairs"] == 15
    assert metrics["cheap_answers"] == 16


def test_a_prompt_where_the_other_answer_has_nothing_to_check_is_not_paired_either(
    tmp_path: Path,
) -> None:
    def no_facts_on_case_5(prompt: str) -> str:
        return "It is a shoe [1]." if re.search(r"case5\b", prompt) else RIGHT

    folder = run(tmp_path, FakeModel(CHEAP), FakeModel(STRONG, no_facts_on_case_5))
    assert result_of(folder)["metrics"]["pairs"] == 15


# ---- the money ---------------------------------------------------------------------------------


def test_a_cap_below_the_worst_case_of_the_first_call_stops_before_any_call(tmp_path: Path) -> None:
    cheap = FakeModel(CHEAP)
    with pytest.raises(SpendCapReached):
        run(tmp_path, cheap, FakeModel(STRONG), max_spend=0.0001)
    assert cheap.prompts == []


def test_a_stopped_run_keeps_what_it_paid_for_and_the_next_run_pays_only_the_rest(
    tmp_path: Path,
) -> None:
    cheap = FakeModel(CHEAP)
    # one call costs 0.0014 dollars (1000 in, 100 out) and its worst case is a little above
    # that (every byte of the prompt as a token, 300 out), so a cap of 0.012 allows several
    with pytest.raises(SpendCapReached):
        run(tmp_path, cheap, FakeModel(STRONG), max_spend=0.012)
    paid = len(cheap.prompts)
    assert 0 < paid < 16
    again = FakeModel(CHEAP)
    folder = run(tmp_path, again, FakeModel(STRONG), max_spend=100.0)
    assert len(again.prompts) == 16 - paid
    assert result_of(folder)["metrics"]["cheap_answers"] == 16


def test_a_second_run_with_everything_cached_makes_no_call_and_spends_nothing(
    tmp_path: Path,
) -> None:
    run(tmp_path, FakeModel(CHEAP), FakeModel(STRONG))
    cheap, strong = FakeModel(CHEAP), FakeModel(STRONG)
    folder = run(tmp_path, cheap, strong, results_root=tmp_path / "second")
    assert cheap.prompts == []
    assert strong.prompts == []
    assert result_of(folder)["metrics"]["spent_dollars"] == 0.0


def test_the_spend_is_the_new_calls_only_and_includes_the_judge(tmp_path: Path) -> None:
    judge = StubJudge(
        model_id="judge-model", price=JudgePrice(input_per_million=1.0, output_per_million=0.0)
    )
    folder = run(tmp_path, FakeModel(CHEAP), FakeModel(STRONG), judge=judge)
    metrics = result_of(folder)["metrics"]
    answers = 16 * 0.0014 + 16 * 0.0056
    judged = metrics["cheap_judge_spent_dollars"] + metrics["strong_judge_spent_dollars"]
    assert judged > 0
    assert metrics["spent_dollars"] == pytest.approx(answers + judged)


def test_the_judge_gets_what_is_left_of_the_cap(tmp_path: Path) -> None:
    judge = StubJudge(
        model_id="judge-model", price=JudgePrice(input_per_million=70.0, output_per_million=0.0)
    )
    # the answers cost 0.112 in all and a judge call about 0.05 at its worst: the whole cap of
    # 0.13 would pay for two of them, what is left of it (0.018) pays for none
    folder = run(tmp_path, FakeModel(CHEAP), FakeModel(STRONG), judge=judge, max_spend=0.13)
    metrics = result_of(folder)["metrics"]
    assert metrics["spent_dollars"] <= 0.13
    assert metrics["cheap_judge_calls"] == 0
    assert metrics["cheap_judge_unjudged"] + metrics["strong_judge_unjudged"] > 0
    assert metrics["judge_stopped_by_cap"] == 1.0


# ---- the judge ---------------------------------------------------------------------------------


def test_the_judge_reads_the_same_prompts_for_every_model_and_a_sample_of_them(
    tmp_path: Path,
) -> None:
    judge = StubJudge(model_id="judge-model")
    folder = run(
        tmp_path, FakeModel(CHEAP, cheap_gets_it_wrong_when_flagged), FakeModel(STRONG), judge=judge
    )
    metrics = result_of(folder)["metrics"]
    assert metrics["cheap_judge_answers"] == 4
    assert metrics["strong_judge_answers"] == 4
    assert metrics["cheap_judge_calls"] > 0
    assert metrics["strong_judge_supported_rate"] == 1.0


def test_the_judge_is_not_asked_twice_for_the_same_claim_and_passage(tmp_path: Path) -> None:
    judge = StubJudge(model_id="judge-model")
    run(tmp_path, FakeModel(CHEAP), FakeModel(STRONG), judge=judge)
    # both models wrote the same text over the same passages, the second one is served from cache
    assert len(judge.pairs_received) == len(set(judge.pairs_received))


# ---- the result --------------------------------------------------------------------------------


def test_the_result_names_the_models_prices_inputs_and_settings(tmp_path: Path) -> None:
    folder = run(
        tmp_path,
        FakeModel(CHEAP, cheap_gets_it_wrong_when_flagged),
        FakeModel(STRONG),
        per_doubling=0.05,
    )
    result = result_of(folder)
    assert folder == tmp_path / "results" / "m3-s-a-llm-choice" / "20261108-1030"
    assert result["price_date"] == "2026-11-06"
    assert [m["label"] for m in result["models"]] == ["cheap", "strong", "judge"]
    assert result["models"][0] == {
        "label": "cheap",
        "role": "answerer",
        "provider": "anthropic",
        "model_id": "cheap-model",
        "input_per_million": 1.0,
        "output_per_million": 4.0,
        "max_output_tokens": 300,
        "thinking": "off",
    }
    assert [m["thinking"] for m in result["models"]] == ["off", "low", "low"]
    assert list(result["audit_file_sha256"]) == ["2026-11-08.jsonl"]
    assert len(result["prompt_settings_sha256"]) == 64
    assert len(result["judge_prompt_hash"]) == 64
    assert result["prompt_count"] == 16
    assert result["judge_sample_size"] == 4
    assert result["seed"] == 7
    assert result["resamples"] == 1000
    assert result["confidence"] == 0.9
    assert result["per_doubling"] == 0.05
    assert result["max_spend_dollars"] == 100.0
    assert result["environment"] == {"kind": "local"}


def test_no_question_prompt_answer_or_product_text_is_in_the_result(tmp_path: Path) -> None:
    folder = run(tmp_path, FakeModel(CHEAP, cheap_gets_it_wrong_when_flagged), FakeModel(STRONG))
    text = (folder / "result.json").read_text(encoding="utf-8")
    for private in ["light running shoes", "Nike Pegasus", "8.5 oz", "9.5 oz", "Passage"]:
        assert private not in text
    assert sorted(path.name for path in folder.iterdir()) == ["result.json"]


def test_a_result_that_exists_is_not_replaced(tmp_path: Path) -> None:
    run(tmp_path, FakeModel(CHEAP), FakeModel(STRONG))
    with pytest.raises(ResultExists):
        run(tmp_path, FakeModel(CHEAP), FakeModel(STRONG))


def test_a_stub_prompt_source_is_named_in_the_notes(tmp_path: Path) -> None:
    folder = run(tmp_path, FakeModel(CHEAP), FakeModel(STRONG))
    notes = result_of(folder)["notes"]
    assert "tier 1 is a floor" in notes
    assert "different provider" in notes


# ---- the command -------------------------------------------------------------------------------


def test_the_confidence_the_price_and_the_cap_have_no_default(tmp_path: Path) -> None:
    base = ["--models", str(tmp_path / "m.json"), "--request-prefix", PREFIX]
    for missing in ["--confidence", "--per-doubling", "--max-spend"]:
        arguments = [
            *base,
            *("--confidence", "0.99"),
            *("--per-doubling", "0.02"),
            *("--max-spend", "10"),
        ]
        index = arguments.index(missing)
        del arguments[index : index + 2]
        with pytest.raises(SystemExit):
            main(arguments)


def test_a_missing_key_stops_the_command_before_any_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    for variable in ["ANTHROPIC_API_KEY", "GEMINI_API_KEY", "OPENAI_API_KEY"]:
        monkeypatch.delenv(variable, raising=False)
    path = tmp_path / "m.json"
    path.write_text(
        json.dumps(
            {
                "price_date": "2026-11-06",
                "models": [m.model_dump() for m in models(CHEAP, STRONG).models],
            }
        ),
        encoding="utf-8",
    )
    code = main(
        [
            *("--models", str(path)),
            *("--request-prefix", PREFIX),
            *("--confidence", "0.99"),
            *("--per-doubling", "0.02"),
            *("--max-spend", "10"),
        ]
    )
    assert code == 2
    assert "ANTHROPIC_API_KEY" in capsys.readouterr().err
