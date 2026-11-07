"""The real model of the rag service: Claude over the Messages API, read as a stream.

`AnthropicLlm` fits the `LlmClient` port. It sends the prompt as one user message and hands the
text pieces back as the provider writes them, so the answer flow, the parser and the circuit
breaker (`BreakerLlm`) treat it exactly like the stand in.
"""

# the flow of one answer
#
#   AnthropicLlm.stream(prompt)           the only function, an async generator
#     POST /v1/messages with stream true  one request, thinking switched off
#     status check                        anything but 200 is LlmUnavailable, the body is not read
#     read the lines of the event stream  `data: {json}` lines, the `event:` lines are not needed
#       content_block_delta text_delta    a piece of text, yielded as it arrives
#       message_delta                     only the stop reason, to log an answer cut by the limit
#       message_stop                      the end, a stream that ends without it was cut
#       error                             the provider failed in the middle: LlmUnavailable
#
# why it is built this way
#   one function and no provider library: the study of the answering models (eval/llm_providers.py)
#   already talks to the same endpoint with httpx, and a streaming read is a loop over lines, so a
#   library would add a dependency and hide the three places where this has to be strict. every
#   failure is LlmUnavailable with a short fixed text (a status, the kind of a network error or
#   the type of an error event) and never the body, the url or the key, because the body of an
#   error can echo the prompt, and the prompt holds licensed product text. nothing is retried here:
#   the flow has its own time limits and the breaker in front counts the failures. a reader that
#   stops (a close or a cancel) leaves the `async with`, which closes the connection, so the
#   provider stops writing words nobody reads.

import json
import logging
import re
from collections.abc import AsyncGenerator

import httpx

from services.rag.llm import LlmUnavailable, Prompt

log = logging.getLogger("rag.llm")

MESSAGES_URL = "https://api.anthropic.com/v1/messages"
API_VERSION = "2023-06-01"
# the type of an error event is a short word such as overloaded_error, anything else is not copied
ERROR_TYPE = re.compile(r"[a-z_]{1,40}")


class AnthropicLlm:
    def __init__(
        self,
        client: httpx.AsyncClient,
        api_key: str,
        model_id: str,
        max_output_tokens: int,
        url: str = MESSAGES_URL,
    ) -> None:
        self._client = client
        self._api_key = api_key
        self._model_id = model_id
        self._max_output_tokens = max_output_tokens
        self._url = url

    @property
    def model_id(self) -> str:
        return self._model_id

    # what it does: sends the prompt and yields the answer text piece by piece.
    # steps: 1 post the request with `stream` true and thinking disabled (it is on by default and
    # billed as output). 2 refuse any status but 200 without reading the body. 3 read the event
    # stream line by line, yield the text of every text_delta, remember a max_tokens stop. 4 end
    # at message_stop; a stream that ends before it, an error event or a broken connection is
    # LlmUnavailable.
    # example: events message_start, text_delta "Nike", text_delta " is light [1].", message_stop
    # yield "Nike" and " is light [1]." and end; the same events with the connection cut before
    # message_stop yield the same two pieces and then raise LlmUnavailable.
    # why an answer cut by max_tokens ends normally: the model did not fail, it ran out of room,
    # and a breaker that counted it would open on a question that simply has a long answer. the
    # flow keeps the text so far, the log line says it happened (no text in it) so the limit can
    # be raised by a study, not by a surprise.
    async def stream(self, prompt: Prompt) -> AsyncGenerator[str, None]:
        body = {
            "model": self._model_id,
            "max_tokens": self._max_output_tokens,
            "stream": True,
            "thinking": {"type": "disabled"},
            "messages": [{"role": "user", "content": prompt.text}],
        }
        headers = {"x-api-key": self._api_key, "anthropic-version": API_VERSION}
        try:
            async with self._client.stream(
                "POST", self._url, headers=headers, json=body
            ) as response:
                if response.status_code != 200:
                    raise LlmUnavailable(f"anthropic answered status {response.status_code}")
                finished = False
                async for line in response.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    try:
                        data = json.loads(line.removeprefix("data:"))
                    except ValueError:
                        raise LlmUnavailable("anthropic stream is unreadable") from None
                    kind = data.get("type") if isinstance(data, dict) else None
                    if kind == "content_block_delta":
                        delta = data.get("delta")
                        if (
                            isinstance(delta, dict)
                            and delta.get("type") == "text_delta"
                            and isinstance(delta.get("text"), str)
                            and delta["text"]
                        ):
                            yield delta["text"]
                    elif kind == "message_delta":
                        delta = data.get("delta")
                        if isinstance(delta, dict) and delta.get("stop_reason") == "max_tokens":
                            log.warning("the answer was cut by the output limit")
                    elif kind == "message_stop":
                        finished = True
                        break
                    elif kind == "error":
                        error = data.get("error")
                        error_type = error.get("type") if isinstance(error, dict) else None
                        if not isinstance(error_type, str) or not ERROR_TYPE.fullmatch(error_type):
                            error_type = "unknown"
                        raise LlmUnavailable(f"anthropic stream error: {error_type}")
                if not finished:
                    raise LlmUnavailable(
                        "the anthropic stream ended before the answer was complete"
                    )
        except httpx.HTTPError as error:
            raise LlmUnavailable(f"anthropic call failed: {type(error).__name__}") from None
