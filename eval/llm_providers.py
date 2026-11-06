"""The paid models of the answer study: one small adapter for each provider, over plain http.

The study sends a recorded prompt to a model and needs three things back: the text, the tokens
the provider says it billed, and whether the model finished (a reply cut by the token limit is
not an answer). Each provider says these in its own words, so each has an adapter that turns its
reply into one `ProviderReply`. The judge of the study is a model too, so `ProviderJudge` puts
the judge port of `eval/rag_judge.py` on top of the same adapters.

Plain http and not the provider libraries: the study sends one request and reads one reply, a
test can feed the adapter a fake server through httpx, and no new dependency (and its updates)
enters the project. The price is that the request shapes are written here by hand, from the
documentation of each provider on 2026-11-06, and a change on their side shows up as a failed
call. `make llm-probe` sends one tiny prompt to every model to find that out before the study.
"""

# the flow of one call
#
#   read_models_file(path)             the owner's file: roles, providers, ids, prices, limits
#   build_model(spec, environ, client) the key of the provider from the environment, one adapter
#     AnthropicModel / GeminiModel / OpenAiModel .complete(prompt)
#       HttpModel._post(url, headers, body)   the one place that touches the network
#       the adapter reads the reply into a ProviderReply, or raises ProviderError
#   ProviderJudge.judge(claim, passage)  the same call with the judge prompt, one word back
#
# why it is built this way
#   thinking is part of the bill (thinking tokens are billed as output tokens), so it is fixed in
#   the adapter and written in the result: off where the provider allows it (Claude Haiku), low
#   where it cannot be turned off (Gemini 4, GPT-6.1). a reply that cannot be read, a bad status
#   and a network failure are all ProviderError, and the message never holds the prompt, the
#   reply body or the key: those can hold licensed product text or a secret, and error messages
#   end up in logs. the key comes from the environment of the process and is never in a file.

import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Protocol

import httpx
from pydantic import BaseModel, ConfigDict, Field, model_validator

from eval.rag_judge import JudgePrice, JudgeReply, JudgeUnavailable, render_judge_prompt

type Provider = Literal["anthropic", "gemini", "openai"]

# the variable that holds the key of each provider, set in the environment of the owner
KEY_VARIABLES: Mapping[Provider, str] = {
    "anthropic": "ANTHROPIC_API_KEY",
    "gemini": "GEMINI_API_KEY",
    "openai": "OPENAI_API_KEY",
}
# how much each provider's model thinks, as sent in the request
THINKING: Mapping[Provider, Literal["off", "low"]] = {
    "anthropic": "off",
    "gemini": "low",
    "openai": "low",
}
# the longest a single call may take, the whole answer comes back in one piece
CALL_TIMEOUT_S = 90.0

# the one word a judge answers with, nothing else counts as a verdict
VERDICT_WORD = re.compile(r"(supported|not_supported)")


class ProviderError(Exception):
    """One call failed: a network error, a bad status or a reply that could not be read."""


class MissingKey(Exception):
    """The environment has no key for a provider the models file uses."""


@dataclass(frozen=True)
class ProviderReply:
    text: str
    input_tokens: int
    # what the provider bills as output: the thinking tokens are in it
    output_tokens: int
    # False when the reply was cut by the token limit
    finished: bool


class ModelSpec(BaseModel):
    """One line of the models file."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True, allow_inf_nan=False)

    # the short name the metrics use, for example cheap or strong
    label: str = Field(pattern=r"^[a-z][a-z0-9_]{0,30}$")
    role: Literal["answerer", "judge"]
    provider: Provider
    model_id: str = Field(min_length=1)
    # US dollars for a million tokens, as the provider page lists them
    input_per_million: float = Field(ge=0.0)
    output_per_million: float = Field(ge=0.0)
    # the most tokens one reply may have, the thinking tokens are counted in it
    max_output_tokens: int = Field(gt=0)


class ModelsFile(BaseModel):
    """The models of one study: two or three answerers and one judge from another provider."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    # the day the prices were read, written in the result next to the prices
    price_date: str = Field(pattern=r"^\d{4}-\d{2}-\d{2}$")
    models: list[ModelSpec]

    @property
    def answerers(self) -> list[ModelSpec]:
        return [model for model in self.models if model.role == "answerer"]

    @property
    def judge(self) -> ModelSpec:
        return next(model for model in self.models if model.role == "judge")

    @model_validator(mode="after")
    def _the_rules_of_the_study(self) -> "ModelsFile":
        answerers = self.answerers
        if len(answerers) < 2:
            raise ValueError("a comparison needs at least two answerers")
        if len(answerers) > 3:
            raise ValueError("the study has at most three answerers")
        if len(self.models) - len(answerers) != 1:
            raise ValueError("the study has exactly one judge")
        if len({model.label for model in self.models}) != len(self.models):
            raise ValueError("labels must be different")
        if len({model.model_id for model in self.models}) != len(self.models):
            raise ValueError("model ids must be different")
        if self.judge.provider in {model.provider for model in answerers}:
            raise ValueError("the judge has the same provider as an answerer")
        return self


# what it does: reads and checks the models file of the owner.
# example: a file with cheap (anthropic), strong (gemini) and judge (openai) is read; a file whose
# judge is from anthropic too is refused with "the judge has the same provider as an answerer".
# why a file and not arguments: the prices and ids change with the providers and have to be
# written down with their date, the result copies them so a number can be read years later.
def read_models_file(path: Path) -> ModelsFile:
    return ModelsFile.model_validate_json(path.read_text(encoding="utf-8"))


class ProviderModel(Protocol):
    """What the study needs from a model: its line of the file, and one call."""

    @property
    def spec(self) -> ModelSpec: ...

    def complete(self, prompt: str) -> ProviderReply:
        """Send the prompt, return the reply. Raises ProviderError on any failure."""
        ...


class HttpModel:
    """The part the three adapters share: one post, one json object back, no secrets in errors."""

    def __init__(self, spec: ModelSpec, api_key: str, client: httpx.Client) -> None:
        self.spec = spec
        self._api_key = api_key
        self._client = client

    # what it does: posts a json body and returns the json object of the reply.
    # why the errors say so little: the body of an error reply can echo the prompt (licensed
    # product text) and a network error can echo the url or headers, so only the status or the
    # kind of error is kept.
    def _post(
        self, url: str, headers: Mapping[str, str], body: Mapping[str, Any]
    ) -> dict[str, Any]:
        try:
            response = self._client.post(
                url, headers=dict(headers), json=body, timeout=CALL_TIMEOUT_S
            )
        except httpx.HTTPError as error:
            raise ProviderError(
                f"{self.spec.provider} call failed: {type(error).__name__}"
            ) from None
        if response.status_code != 200:
            raise ProviderError(f"{self.spec.provider} answered status {response.status_code}")
        try:
            loaded = response.json()
        except ValueError:
            raise ProviderError(f"{self.spec.provider} reply is unreadable: not json") from None
        if not isinstance(loaded, dict):
            raise ProviderError(f"{self.spec.provider} reply is unreadable: not an object")
        return loaded


class AnthropicModel(HttpModel):
    """Claude, over the Messages API. Thinking is turned off: it is on by default and billed."""

    # what it does: one user message, thinking disabled; the text blocks of the reply are joined.
    # example: {"content": [{"type": "text", "text": "Nike is light [1]."}], "stop_reason":
    # "end_turn", "usage": {"input_tokens": 1200, "output_tokens": 30}} is a finished reply
    # of 1200 tokens in and 30 out.
    def complete(self, prompt: str) -> ProviderReply:
        reply = self._post(
            "https://api.anthropic.com/v1/messages",
            {"x-api-key": self._api_key, "anthropic-version": "2023-06-01"},
            {
                "model": self.spec.model_id,
                "max_tokens": self.spec.max_output_tokens,
                "thinking": {"type": "disabled"},
                "messages": [{"role": "user", "content": prompt}],
            },
        )
        try:
            text = "".join(block["text"] for block in reply["content"] if block["type"] == "text")
            return ProviderReply(
                text=text,
                input_tokens=reply["usage"]["input_tokens"],
                output_tokens=reply["usage"]["output_tokens"],
                finished=reply["stop_reason"] == "end_turn",
            )
        except (KeyError, TypeError):
            raise ProviderError("anthropic reply is unreadable") from None


class GeminiModel(HttpModel):
    """Gemini, over the Interactions API. Thinking cannot be turned off on these models: low."""

    # what it does: one input, thinking level low; the text of the model_output steps is joined,
    # the thought steps are left out of the text but their tokens are billed as output.
    # example: usage {"total_input_tokens": 1200, "total_output_tokens": 30,
    # "total_thought_tokens": 70} is 1200 in and 100 out. a status other than completed (for
    # example incomplete, the token limit was hit) is a reply that did not finish.
    def complete(self, prompt: str) -> ProviderReply:
        reply = self._post(
            "https://generativelanguage.googleapis.com/v1beta/interactions",
            {"x-goog-api-key": self._api_key},
            {
                "model": self.spec.model_id,
                "input": prompt,
                "generation_config": {
                    "max_output_tokens": self.spec.max_output_tokens,
                    "thinking_level": "low",
                },
            },
        )
        try:
            text = "".join(
                item["text"]
                for step in reply["steps"]
                if step["type"] == "model_output"
                for item in step["content"]
                if item["type"] == "text"
            )
            usage = reply["usage"]
            return ProviderReply(
                text=text,
                input_tokens=usage["total_input_tokens"],
                output_tokens=usage["total_output_tokens"] + usage.get("total_thought_tokens", 0),
                finished=reply["status"] == "completed",
            )
        except (KeyError, TypeError):
            raise ProviderError("gemini reply is unreadable") from None


class OpenAiModel(HttpModel):
    """GPT, over the Responses API. Reasoning effort is low, and nothing is stored at OpenAI."""

    # what it does: one input, reasoning low, store false (the prompts hold licensed product
    # text, there is no reason for the provider to keep them); the output_text parts of the
    # message items are joined, the reasoning items are left out but their tokens are in
    # usage.output_tokens.
    # example: status "incomplete" is a reply cut by the token limit.
    def complete(self, prompt: str) -> ProviderReply:
        reply = self._post(
            "https://api.openai.com/v1/responses",
            {"authorization": f"Bearer {self._api_key}"},
            {
                "model": self.spec.model_id,
                "input": prompt,
                "max_output_tokens": self.spec.max_output_tokens,
                "reasoning": {"effort": "low"},
                "store": False,
            },
        )
        try:
            text = "".join(
                part["text"]
                for item in reply["output"]
                if item["type"] == "message"
                for part in item["content"]
                if part["type"] == "output_text"
            )
            return ProviderReply(
                text=text,
                input_tokens=reply["usage"]["input_tokens"],
                output_tokens=reply["usage"]["output_tokens"],
                finished=reply["status"] == "completed",
            )
        except (KeyError, TypeError):
            raise ProviderError("openai reply is unreadable") from None


# what it does: the adapter for a spec, with the key of its provider read from the environment.
# example: build_model(spec_of_gemini, {"GEMINI_API_KEY": "..."}, client) is a GeminiModel; with
# no such variable, or an empty one, it raises MissingKey naming GEMINI_API_KEY.
# why the key is looked up here and not in the adapter: the study can check every key before it
# makes the first call, so a typo costs nothing.
def build_model(spec: ModelSpec, environ: Mapping[str, str], client: httpx.Client) -> ProviderModel:
    variable = KEY_VARIABLES[spec.provider]
    api_key = environ.get(variable, "").strip()
    if not api_key:
        raise MissingKey(f"the environment has no {variable}, the {spec.label} model needs it")
    match spec.provider:
        case "anthropic":
            return AnthropicModel(spec, api_key, client)
        case "gemini":
            return GeminiModel(spec, api_key, client)
        case "openai":
            return OpenAiModel(spec, api_key, client)


class ProviderJudge:
    """The judge port of eval/rag_judge.py on a paid model: one word back for one claim."""

    def __init__(self, model: ProviderModel) -> None:
        self._model = model

    @property
    def model_id(self) -> str:
        return self._model.spec.model_id

    @property
    def price(self) -> JudgePrice:
        return JudgePrice(
            input_per_million=self._model.spec.input_per_million,
            output_per_million=self._model.spec.output_per_million,
        )

    @property
    def max_output_tokens(self) -> int:
        return self._model.spec.max_output_tokens

    # what it does: asks the model whether the passage supports the claim, reads one word.
    # steps: send the fixed judge prompt, refuse a reply that was cut or is not exactly one of
    # the two words (after trimming spaces, a final dot and case), keep the billed tokens.
    # example: " Supported.\n" is supported; "supported because it says so" is JudgeUnavailable,
    # the pair stays undecided and is asked again by the next run (a failure is not cached).
    def judge(self, claim: str, passage: str) -> JudgeReply:
        try:
            reply = self._model.complete(render_judge_prompt(claim, passage))
        except ProviderError as error:
            raise JudgeUnavailable(str(error)) from None
        word = VERDICT_WORD.fullmatch(reply.text.strip().rstrip(".").strip().casefold())
        if not reply.finished or word is None:
            raise JudgeUnavailable("the judge did not answer with one of the two words")
        return JudgeReply(
            verdict="supported" if word.group(1) == "supported" else "not_supported",
            input_tokens=reply.input_tokens,
            output_tokens=reply.output_tokens,
        )
