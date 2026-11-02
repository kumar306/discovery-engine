"""Query service settings: the reranker is off by default and the numbers must be positive."""

import os

import pytest
from pydantic import ValidationError

from services.query.settings import QuerySettings


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    # a variable set in the developer's shell must not change what these tests see
    for name in [name for name in os.environ if name.startswith("QUERY_")]:
        monkeypatch.delenv(name)


def test_the_reranker_is_off_by_default() -> None:
    settings = QuerySettings()
    assert (settings.rerank_model, settings.rerank_threads, settings.rerank_batch) == (None, 2, 32)


def test_environment_variables_choose_the_reranker(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("QUERY_RERANK_MODEL", "Xenova/ms-marco-MiniLM-L-12-v2")
    monkeypatch.setenv("QUERY_RERANK_THREADS", "4")
    monkeypatch.setenv("QUERY_RERANK_BATCH", "16")
    settings = QuerySettings()
    assert (settings.rerank_model, settings.rerank_threads, settings.rerank_batch) == (
        "Xenova/ms-marco-MiniLM-L-12-v2",
        4,
        16,
    )


@pytest.mark.parametrize("name", ["QUERY_RERANK_THREADS", "QUERY_RERANK_BATCH"])
def test_threads_and_batch_must_be_positive(monkeypatch: pytest.MonkeyPatch, name: str) -> None:
    monkeypatch.setenv(name, "0")
    with pytest.raises(ValidationError):
        QuerySettings()
