"""The relevance service over plain http, as the search flow sees it.

Only product search uses it: the model judges a query against a whole product record, so it cannot
tell which chunk of a product answers a question; the chunk flow keeps its cross encoder on the
chunk text. Any failure, a refusal, a timeout or a malformed answer, becomes RerankUnavailable with
a reason: search keeps its fusion order and says so, it never fails the request.
"""

import math
from collections.abc import Sequence

import httpx

from libs.observability.logging import request_id_var
from services.query.rerank import RerankUnavailable


class RelevanceClient:
    def __init__(self, http: httpx.AsyncClient, url: str, timeout_s: float) -> None:
        self._http = http
        self._url = url.rstrip("/") + "/v1/score"
        self._timeout_s = timeout_s

    async def score_products(self, query: str, doc_ids: Sequence[str]) -> list[float | None]:
        """One score per product, in the same order; None for a product the service cannot score."""
        # the caller's request id travels on, so the two services' logs join
        request_id = request_id_var.get()
        try:
            response = await self._http.post(
                self._url,
                json={"query": query, "product_ids": list(doc_ids)},
                headers={"X-Request-ID": request_id} if request_id else {},
                timeout=self._timeout_s,
            )
        except httpx.TimeoutException:
            raise RerankUnavailable("timeout") from None
        except httpx.HTTPError:
            raise RerankUnavailable("error") from None
        # 503 is the service's own refusal: its queue is full, it ran out of time or it is loading
        if response.status_code == 503:
            raise RerankUnavailable("overloaded")
        if response.status_code != 200:
            raise RerankUnavailable("error")
        # the answer is checked, not trusted: anything but one finite number (or null) per product,
        # in a json object under "scores", is a broken answer and search keeps its fusion order
        try:
            raw = response.json()["scores"]
            if not isinstance(raw, list) or len(raw) != len(doc_ids):
                raise ValueError("not one score per product")
            scores: list[float | None] = []
            for value in raw:
                if value is None:
                    scores.append(None)
                elif (
                    isinstance(value, int | float)
                    and not isinstance(value, bool)
                    and math.isfinite(value)
                ):
                    scores.append(float(value))
                else:
                    raise ValueError("a score is not a finite number")
        except (ValueError, KeyError, TypeError):
            raise RerankUnavailable("error") from None
        return scores
