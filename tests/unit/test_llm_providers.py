"""The model adapters of the answer study: what each provider is sent and how its reply is read."""

import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from pydantic import ValidationError

from eval.llm_providers import (
    AnthropicModel,
    GeminiModel,
    MissingKey,
    ModelSpec,
    OpenAiModel,
    ProviderError,
    ProviderJudge,
    build_model,
    read_models_file,
)
from eval.rag_judge import JudgeUnavailable

SECRET_KEY = "key-1234-do-not-leak"


def a_spec(provider: str = "anthropic", **overrides: Any) -> ModelSpec:
    values: dict[str, Any] = {
        "label": "cheap",
        "role": "answerer",
        "provider": provider,
        "model_id": "model-x",
        "input_per_million": 0.1,
        "output_per_million": 0.5,
        "max_output_tokens": 400,
    }
    values.update(overrides)
    return ModelSpec(**values)


class Server:
    """A stand in provider: it keeps the requests it got and answers with a fixed reply."""

    def __init__(
        self, status: int = 200, body: Any = None, raises: Exception | None = None
    ) -> None:
        self.requests: list[httpx.Request] = []
        self._status = status
        self._body = body
        self._raises = raises

    def client(self) -> httpx.Client:
        return httpx.Client(transport=httpx.MockTransport(self._handle))

    def _handle(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if self._raises is not None:
            raise self._raises
        return httpx.Response(self._status, json=self._body)

    @property
    def sent(self) -> dict[str, Any]:
        loaded: dict[str, Any] = json.loads(self.requests[-1].content)
        return loaded


ANTHROPIC_OK = {
    "content": [{"type": "text", "text": "Nike is light [1]."}],
    "stop_reason": "end_turn",
    "usage": {"input_tokens": 1200, "output_tokens": 30},
}
GEMINI_OK = {
    "status": "completed",
    "steps": [
        {"type": "thought", "content": [{"type": "text", "text": "thinking about it"}]},
        {"type": "model_output", "content": [{"type": "text", "text": "Nike is light [1]."}]},
    ],
    "usage": {"total_input_tokens": 1200, "total_output_tokens": 30, "total_thought_tokens": 70},
}
OPENAI_OK = {
    "status": "completed",
    "output": [
        {"type": "reasoning", "summary": []},
        {"type": "message", "content": [{"type": "output_text", "text": "Nike is light [1]."}]},
    ],
    "usage": {"input_tokens": 1200, "output_tokens": 100},
}


# ---- what is sent -----------------------------------------------------------------------------


def test_anthropic_gets_the_prompt_with_thinking_turned_off() -> None:
    server = Server(body=ANTHROPIC_OK)
    AnthropicModel(a_spec(), SECRET_KEY, server.client()).complete("the prompt")
    request = server.requests[0]
    assert str(request.url) == "https://api.anthropic.com/v1/messages"
    assert request.headers["x-api-key"] == SECRET_KEY
    assert request.headers["anthropic-version"] == "2023-06-01"
    assert server.sent == {
        "model": "model-x",
        "max_tokens": 400,
        "thinking": {"type": "disabled"},
        "messages": [{"role": "user", "content": "the prompt"}],
    }


def test_gemini_gets_the_prompt_with_thinking_at_low() -> None:
    server = Server(body=GEMINI_OK)
    GeminiModel(a_spec("gemini"), SECRET_KEY, server.client()).complete("the prompt")
    request = server.requests[0]
    assert str(request.url) == "https://generativelanguage.googleapis.com/v1beta/interactions"
    assert request.headers["x-goog-api-key"] == SECRET_KEY
    assert server.sent == {
        "model": "model-x",
        "input": "the prompt",
        "generation_config": {"max_output_tokens": 400, "thinking_level": "low"},
    }


def test_openai_gets_the_prompt_with_reasoning_at_low_and_nothing_stored() -> None:
    server = Server(body=OPENAI_OK)
    OpenAiModel(a_spec("openai"), SECRET_KEY, server.client()).complete("the prompt")
    request = server.requests[0]
    assert str(request.url) == "https://api.openai.com/v1/responses"
    assert request.headers["authorization"] == f"Bearer {SECRET_KEY}"
    assert server.sent == {
        "model": "model-x",
        "input": "the prompt",
        "max_output_tokens": 400,
        "reasoning": {"effort": "low"},
        "store": False,
    }


# ---- how the reply is read ---------------------------------------------------------------------


def test_anthropic_reply_is_read_with_its_tokens() -> None:
    reply = AnthropicModel(a_spec(), SECRET_KEY, Server(body=ANTHROPIC_OK).client()).complete("p")
    assert (reply.text, reply.input_tokens, reply.output_tokens, reply.finished) == (
        "Nike is light [1].",
        1200,
        30,
        True,
    )


def test_gemini_bills_the_thinking_tokens_as_output() -> None:
    reply = GeminiModel(a_spec("gemini"), SECRET_KEY, Server(body=GEMINI_OK).client()).complete("p")
    # the thought step is not part of the answer, its tokens are part of the bill
    assert reply.text == "Nike is light [1]."
    assert (reply.input_tokens, reply.output_tokens, reply.finished) == (1200, 100, True)


def test_openai_reply_is_read_from_the_message_item_only() -> None:
    reply = OpenAiModel(a_spec("openai"), SECRET_KEY, Server(body=OPENAI_OK).client()).complete("p")
    assert (reply.text, reply.input_tokens, reply.output_tokens, reply.finished) == (
        "Nike is light [1].",
        1200,
        100,
        True,
    )


def test_a_reply_cut_by_the_token_limit_is_not_finished() -> None:
    cut_anthropic = {**ANTHROPIC_OK, "stop_reason": "max_tokens"}
    cut_gemini = {**GEMINI_OK, "status": "incomplete"}
    cut_openai = {**OPENAI_OK, "status": "incomplete", "incomplete_details": {"reason": "max"}}
    finished = [
        AnthropicModel(a_spec(), SECRET_KEY, Server(body=cut_anthropic).client()).complete("p"),
        GeminiModel(a_spec("gemini"), SECRET_KEY, Server(body=cut_gemini).client()).complete("p"),
        OpenAiModel(a_spec("openai"), SECRET_KEY, Server(body=cut_openai).client()).complete("p"),
    ]
    assert [reply.finished for reply in finished] == [False, False, False]


# ---- what goes wrong ---------------------------------------------------------------------------


def test_a_provider_error_names_the_status_and_nothing_else() -> None:
    body = {"error": {"message": f"bad request for the prompt SECRET-PROMPT-TEXT {SECRET_KEY}"}}
    model = AnthropicModel(a_spec(), SECRET_KEY, Server(status=400, body=body).client())
    with pytest.raises(ProviderError) as caught:
        model.complete("SECRET-PROMPT-TEXT")
    assert "400" in str(caught.value)
    assert "SECRET-PROMPT-TEXT" not in str(caught.value)
    assert SECRET_KEY not in str(caught.value)


@pytest.mark.parametrize(
    ("make", "body"),
    [
        (lambda client: AnthropicModel(a_spec(), SECRET_KEY, client), {"content": "nope"}),
        (lambda client: GeminiModel(a_spec("gemini"), SECRET_KEY, client), {"steps": 5}),
        (lambda client: OpenAiModel(a_spec("openai"), SECRET_KEY, client), {"output": None}),
        (lambda client: AnthropicModel(a_spec(), SECRET_KEY, client), ["not", "an", "object"]),
        (
            lambda client: AnthropicModel(a_spec(), SECRET_KEY, client),
            {**ANTHROPIC_OK, "usage": {}},
        ),
    ],
)
def test_a_reply_that_cannot_be_read_is_a_provider_error(make: Any, body: Any) -> None:
    with pytest.raises(ProviderError, match="unreadable"):
        make(Server(body=body).client()).complete("p")


def test_a_network_failure_is_a_provider_error_without_the_key() -> None:
    server = Server(raises=httpx.ConnectTimeout(f"timed out {SECRET_KEY}"))
    with pytest.raises(ProviderError) as caught:
        AnthropicModel(a_spec(), SECRET_KEY, server.client()).complete("p")
    assert SECRET_KEY not in str(caught.value)


# ---- the judge ---------------------------------------------------------------------------------


def a_judge(body: Any) -> ProviderJudge:
    spec = a_spec("openai", label="judge", role="judge", model_id="judge-x", max_output_tokens=200)
    return ProviderJudge(OpenAiModel(spec, SECRET_KEY, Server(body=body).client()))


def judge_reply(text: str, status: str = "completed") -> dict[str, Any]:
    return {
        "status": status,
        "output": [{"type": "message", "content": [{"type": "output_text", "text": text}]}],
        "usage": {"input_tokens": 500, "output_tokens": 20},
    }


@pytest.mark.parametrize(
    ("text", "verdict"),
    [
        ("supported", "supported"),
        (" Supported.\n", "supported"),
        ("not_supported", "not_supported"),
        ("NOT_SUPPORTED", "not_supported"),
    ],
)
def test_the_judge_reads_one_word_and_keeps_the_tokens(text: str, verdict: str) -> None:
    reply = a_judge(judge_reply(text)).judge("a claim", "a passage")
    assert (reply.verdict, reply.input_tokens, reply.output_tokens) == (verdict, 500, 20)


def test_the_judge_says_what_it_is() -> None:
    judge = a_judge(judge_reply("supported"))
    assert judge.model_id == "judge-x"
    assert judge.max_output_tokens == 200
    assert (judge.price.input_per_million, judge.price.output_per_million) == (0.1, 0.5)


@pytest.mark.parametrize("text", ["not supported", "maybe", "supported because it says so", ""])
def test_a_judge_reply_that_is_not_one_of_the_two_words_is_unavailable(text: str) -> None:
    with pytest.raises(JudgeUnavailable):
        a_judge(judge_reply(text)).judge("a claim", "a passage")


def test_a_judge_reply_that_was_cut_is_unavailable() -> None:
    with pytest.raises(JudgeUnavailable):
        a_judge(judge_reply("supported", status="incomplete")).judge("a claim", "a passage")


def test_a_judge_that_the_provider_refused_is_unavailable() -> None:
    spec = a_spec("openai", label="judge", role="judge", model_id="judge-x")
    judge = ProviderJudge(OpenAiModel(spec, SECRET_KEY, Server(status=429, body={}).client()))
    with pytest.raises(JudgeUnavailable):
        judge.judge("a claim", "a passage")


# ---- the keys ----------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("provider", "variable", "expected"),
    [
        ("anthropic", "ANTHROPIC_API_KEY", AnthropicModel),
        ("gemini", "GEMINI_API_KEY", GeminiModel),
        ("openai", "OPENAI_API_KEY", OpenAiModel),
    ],
)
def test_a_model_is_built_with_the_key_of_its_provider(
    provider: str, variable: str, expected: type
) -> None:
    model = build_model(a_spec(provider), {variable: SECRET_KEY}, httpx.Client())
    assert isinstance(model, expected)


def test_a_missing_key_names_the_variable() -> None:
    with pytest.raises(MissingKey, match="GEMINI_API_KEY"):
        build_model(a_spec("gemini"), {"ANTHROPIC_API_KEY": SECRET_KEY}, httpx.Client())


def test_an_empty_key_counts_as_missing() -> None:
    with pytest.raises(MissingKey, match="OPENAI_API_KEY"):
        build_model(a_spec("openai"), {"OPENAI_API_KEY": "  "}, httpx.Client())


# ---- the models file ---------------------------------------------------------------------------


def models_entry(label: str, role: str, provider: str, model_id: str) -> dict[str, Any]:
    return {
        "label": label,
        "role": role,
        "provider": provider,
        "model_id": model_id,
        "input_per_million": 1.0,
        "output_per_million": 5.0,
        "max_output_tokens": 300,
    }


def write_models(
    tmp_path: Path, models: list[dict[str, Any]], price_date: str = "2026-11-06"
) -> Path:
    path = tmp_path / "models.json"
    path.write_text(json.dumps({"price_date": price_date, "models": models}), encoding="utf-8")
    return path


GOOD = [
    models_entry("cheap", "answerer", "anthropic", "a"),
    models_entry("strong", "answerer", "gemini", "b"),
    models_entry("judge", "judge", "openai", "c"),
]


def test_a_good_models_file_is_read(tmp_path: Path) -> None:
    models = read_models_file(write_models(tmp_path, GOOD))
    assert models.price_date == "2026-11-06"
    assert [model.label for model in models.models] == ["cheap", "strong", "judge"]
    assert [model.label for model in models.answerers] == ["cheap", "strong"]
    assert models.judge.model_id == "c"


@pytest.mark.parametrize(
    ("models", "reason"),
    [
        ([GOOD[0], GOOD[2]], "at least two answerers"),
        ([GOOD[0], GOOD[1]], "exactly one judge"),
        (
            [
                *GOOD,
                models_entry("more", "answerer", "anthropic", "d"),
                models_entry("x", "answerer", "gemini", "e"),
            ],
            "at most three answerers",
        ),
        ([*GOOD, models_entry("judge2", "judge", "openai", "z")], "exactly one judge"),
        (
            [
                models_entry("cheap", "answerer", "anthropic", "a"),
                models_entry("cheap", "answerer", "gemini", "b"),
                GOOD[2],
            ],
            "labels must be different",
        ),
        (
            [
                models_entry("cheap", "answerer", "anthropic", "a"),
                models_entry("strong", "answerer", "gemini", "a"),
                GOOD[2],
            ],
            "model ids must be different",
        ),
        (
            [GOOD[0], GOOD[1], models_entry("judge", "judge", "anthropic", "j")],
            "provider as an answerer",
        ),
    ],
)
def test_a_models_file_that_breaks_a_rule_is_refused(
    tmp_path: Path, models: list[dict[str, Any]], reason: str
) -> None:
    with pytest.raises(ValidationError, match=reason):
        read_models_file(write_models(tmp_path, models))


def test_a_price_date_must_be_a_date(tmp_path: Path) -> None:
    with pytest.raises(ValidationError):
        read_models_file(write_models(tmp_path, GOOD, price_date="last week"))


def test_an_unknown_field_or_provider_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValidationError):
        read_models_file(write_models(tmp_path, [{**GOOD[0], "temperature": 0.0}, *GOOD[1:]]))
    with pytest.raises(ValidationError):
        read_models_file(write_models(tmp_path, [{**GOOD[0], "provider": "mistral"}, *GOOD[1:]]))


def test_a_negative_price_or_a_zero_limit_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValidationError):
        read_models_file(
            write_models(tmp_path, [{**GOOD[0], "input_per_million": -1.0}, *GOOD[1:]])
        )
    with pytest.raises(ValidationError):
        read_models_file(write_models(tmp_path, [{**GOOD[0], "max_output_tokens": 0}, *GOOD[1:]]))
