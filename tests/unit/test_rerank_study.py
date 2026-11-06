"""The fetch size and reranker study: the product walk, the gain per arm, the price, the result."""

import asyncio
import json
import math
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from prometheus_client import CollectorRegistry

from eval.dataset import (
    JudgementRow,
    ManifestMismatch,
    Product,
    QueryRow,
    Selection,
    SelectionConfig,
    write_dataset,
)
from eval.metrics import PairedGain
from eval.rerank_study import (
    OFF,
    ArmInfo,
    CachedPairReranker,
    FetchedList,
    PairScoreCache,
    StudyConfig,
    StudyRefused,
    decide,
    make_fetch,
    read_study_queries,
    run_study,
    tokenizer_lowercases,
)
from libs.observability.metrics import QueryMetrics
from services.query.flow_chunks import ChunkFlow
from services.query.settings import QuerySettings
from tests.unit.test_eval_loader import REVISION
from tests.unit.test_query_api import FakeEncoder, FakeReranker, FakeSearch, hit

NOW = datetime(2026, 11, 6, 9, 30, 0, tzinfo=UTC)
ALPHA = ArmInfo("alpha", "org/model-alpha", 512, True)
BETA = ArmInfo("beta", "org/model-beta", 512, False)

# validation query 1: the exact product a sits below the irrelevant b in the plain order
# validation query 2: both orders are the same
# validation query 3: no exact product is judged for it, so recall has nothing to find
JUDGED = {
    1: ("red shoes", "validation", {"prod-a": "E", "prod-b": "I"}),
    2: ("blue hat", "validation", {"prod-c": "E", "prod-d": "S"}),
    3: ("green sock", "validation", {"prod-e": "S"}),
    4: ("test only", "test", {"prod-a": "E"}),
}


def make_dataset(directory: Path, unjudged_validation_query: bool = True) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    queries = [QueryRow(number, text, split) for number, (text, split, _) in JUDGED.items()]
    if unjudged_validation_query:
        queries.append(QueryRow(5, "nobody judged me", "validation"))
    judgements = [
        JudgementRow(number, product, label)
        for number, (_, _, labels) in JUDGED.items()
        for product, label in labels.items()
    ]
    names = sorted({row.product_id for row in judgements})
    items = [Product(name, "us", f"title {name}", None, None, None, None) for name in names]
    selection = Selection(
        queries=tuple(queries),
        judgements=tuple(judgements),
        product_ids=tuple(names),
    )
    write_dataset(directory, selection, items, SelectionConfig(seed=1), REVISION)
    return directory


def lists(**overrides: list[str]) -> dict[tuple[str, str], FetchedList]:
    """What the fake fetch answers: (setting, question) -> the product of each chunk, in order."""
    plain = {
        "red shoes": ["prod-b", "prod-b", "prod-a"],
        "blue hat": ["prod-c", "prod-d", "prod-c"],
        "green sock": ["prod-e", "prod-e", "prod-f"],
    }
    better = {
        **plain,
        "red shoes": ["prod-a", "prod-b", "prod-b"],
        "blue hat": ["prod-c", "prod-c", "prod-d"],
    }
    answers = {(OFF, question): FetchedList(tuple(chunks), 0) for question, chunks in plain.items()}
    for arm in ("alpha", "beta"):
        for question, chunks in better.items():
            answers[(arm, question)] = FetchedList(tuple(chunks), 0)
    for key, chunks in overrides.items():
        setting, question = key.split("__", 1)
        answers[(setting, question.replace("_", " "))] = FetchedList(tuple(chunks), 0)
    return answers


class FakeFetch:
    def __init__(self, answers: Mapping[tuple[str, str], FetchedList]) -> None:
        self.answers = answers
        self.calls: list[tuple[str, str, int]] = []

    async def __call__(self, setting: str, question: str, per_retriever_limit: int) -> FetchedList:
        self.calls.append((setting, question, per_retriever_limit))
        return self.answers[(setting, question)]


def config_for(tmp_path: Path, **overrides: Any) -> StudyConfig:
    values: dict[str, Any] = {
        "dataset_directory": make_dataset(tmp_path / "dataset"),
        "settings": QuerySettings(),
        "results_root": tmp_path / "results",
        "distractors": 500,
        "ns": (30, 50),
        "top_k_chunks": 2,
        "confidence": 0.95,
        "resamples": 200,
        "seed": 1,
        "cost_ratios": None,
        "environment_kind": "local",
        "clock": lambda: NOW,
        "command": "make rerank-study",
    }
    values.update(overrides)
    return StudyConfig(**values)


def result_of(folder: Path) -> dict[str, Any]:
    loaded: dict[str, Any] = json.loads((folder / "result.json").read_text(encoding="utf-8"))
    return loaded


def run(config: StudyConfig, arms: Sequence[ArmInfo], fetch: FakeFetch) -> Path:
    queries = read_study_queries(config.dataset_directory)
    return asyncio.run(run_study(config, arms, queries, fetch))


# ---- the queries ----------------------------------------------------------------------------


def test_only_judged_validation_queries_are_studied_in_the_order_of_the_file(
    tmp_path: Path,
) -> None:
    queries = read_study_queries(make_dataset(tmp_path / "d"))
    assert [(q.query_id, q.text) for q in queries] == [
        ("1", "red shoes"),
        ("2", "blue hat"),
        ("3", "green sock"),
    ]
    assert queries[0].judged == {"prod-a": "E", "prod-b": "I"}


def test_a_dataset_that_does_not_match_its_manifest_is_refused(tmp_path: Path) -> None:
    directory = make_dataset(tmp_path / "d")
    with (directory / "queries.jsonl").open("a", encoding="utf-8") as handle:
        handle.write("\n")
    with pytest.raises(ManifestMismatch):
        read_study_queries(directory)


# ---- the price rule -------------------------------------------------------------------------


def gain(mean: float, low: float, high: float) -> PairedGain:
    return PairedGain(mean=mean, low=low, high=high, sd=0.1)


def test_the_break_even_ratios_are_two_to_the_gain_over_the_price_per_doubling() -> None:
    # a price of 0.25 per doubling (a power of two, so the arithmetic is exact): a gain of 0.5 pays
    # for two doublings (a ratio of 4), a gain of 0.75 for three (a ratio of 8)
    decision = decide(gain(0.6, 0.5, 0.75), [0.1] * 10, per_doubling=0.25, ratio=None)
    assert decision.switch_if_ratio_below == pytest.approx(4.0)
    assert decision.keep_if_ratio_above == pytest.approx(8.0)
    assert (decision.verdict, decision.queries_needed) == (None, None)


@pytest.mark.parametrize(
    ("ratio", "expected"),
    [(1.5, "switch"), (3.99, "switch"), (4.0, "undecided"), (6.0, "undecided"), (8.0, "undecided"),
     (8.01, "keep"), (20.0, "keep")],
)  # fmt: skip
def test_the_verdict_at_a_measured_ratio_follows_the_interval(ratio: float, expected: str) -> None:
    decision = decide(
        gain(0.6, 0.5, 0.75), [0.0, 0.2, 0.1, 0.3, 0.0, 0.1], per_doubling=0.25, ratio=ratio
    )
    assert decision.verdict == expected
    assert (decision.queries_needed is not None) == (expected == "undecided")


def test_an_arm_that_does_not_gain_cannot_switch_at_any_price_and_a_loser_always_keeps() -> None:
    flat = decide(gain(0.0, -0.02, 0.02), [0.0, 0.1, -0.1], per_doubling=0.05, ratio=None)
    assert flat.switch_if_ratio_below < 1.0 < flat.keep_if_ratio_above
    loser = decide(gain(-0.05, -0.08, -0.02), [-0.1, 0.0, -0.05], per_doubling=0.05, ratio=1.0)
    assert loser.keep_if_ratio_above < 1.0
    assert loser.verdict == "keep"


@pytest.mark.parametrize(("ratio", "per_doubling"), [(0.0, 0.05), (-1.0, 0.05), (2.0, 0.0)])
def test_a_ratio_or_a_price_that_is_not_above_zero_is_refused(
    ratio: float, per_doubling: float
) -> None:
    with pytest.raises(ValueError, match="above zero"):
        decide(gain(0.1, 0.0, 0.2), [0.1, 0.2], per_doubling=per_doubling, ratio=ratio)


# ---- one study ------------------------------------------------------------------------------


def test_the_walk_keeps_a_product_at_its_first_chunk_and_scores_the_distinct_products(
    tmp_path: Path,
) -> None:
    metrics = result_of(run(config_for(tmp_path), [ALPHA], FakeFetch(lists())))["metrics"]
    # query 1 plain: chunks b b a give the products b, a: the exact product is second
    plain_1 = 1 / math.log2(3)
    assert metrics["off_n30_ndcg_at_10"] == pytest.approx((plain_1 + 1.0 + 1.0) / 3)
    assert metrics["alpha_n30_ndcg_at_10"] == pytest.approx(1.0)
    assert metrics["alpha_n30_gain_mean"] == pytest.approx(1.0 - (plain_1 + 2.0) / 3)
    assert (
        metrics["alpha_n30_gain_low"]
        <= metrics["alpha_n30_gain_mean"]
        <= metrics["alpha_n30_gain_high"]
    )
    assert metrics["queries"] == 3.0


def test_recall_is_over_the_first_k_chunks_and_only_for_queries_with_an_exact_product(
    tmp_path: Path,
) -> None:
    metrics = result_of(run(config_for(tmp_path), [ALPHA], FakeFetch(lists())))["metrics"]
    # k is 2 chunks: plain query 1 has b b (no exact product), query 2 has c d (the exact one),
    # query 3 has no exact product and is left out
    assert metrics["off_n30_recall_top_chunks"] == pytest.approx(0.5)
    assert metrics["alpha_n30_recall_top_chunks"] == pytest.approx(1.0)
    assert metrics["queries_with_exact"] == 2.0


def test_the_distinct_products_of_the_fetched_list_are_counted_per_n(tmp_path: Path) -> None:
    eleven = [f"prod-{n}" for n in range(11)]
    answers = lists(off__blue_hat=eleven, alpha__blue_hat=eleven, beta__blue_hat=eleven)
    metrics = result_of(run(config_for(tmp_path), [ALPHA], FakeFetch(answers)))["metrics"]
    # distinct products per query: 2, 11, 2
    assert metrics["n30_distinct_products_min"] == 2.0
    assert metrics["n30_distinct_products_median"] == 2.0
    assert metrics["n30_share_below_10"] == pytest.approx(2 / 3)


def test_every_setting_is_asked_every_query_at_every_n(tmp_path: Path) -> None:
    fetch = FakeFetch(lists())
    run(config_for(tmp_path), [ALPHA, BETA], fetch)
    assert len(fetch.calls) == 2 * 3 * 3
    assert {(setting, n) for setting, _, n in fetch.calls} == {
        (setting, n) for setting in (OFF, "alpha", "beta") for n in (30, 50)
    }


def test_pairs_that_were_too_long_are_counted_per_arm_and_n(tmp_path: Path) -> None:
    answers = lists()
    answers[("alpha", "red shoes")] = FetchedList(("prod-a", "prod-b", "prod-b"), 2)
    metrics = result_of(run(config_for(tmp_path), [ALPHA], FakeFetch(answers)))["metrics"]
    assert metrics["alpha_n30_pairs"] == 9.0
    assert metrics["alpha_n30_pairs_too_long"] == 2.0
    assert "off_n30_pairs_too_long" not in metrics


def test_a_reranker_that_changes_which_chunks_are_in_the_list_is_refused(tmp_path: Path) -> None:
    answers = lists(alpha__red_shoes=["prod-a", "prod-b"])
    with pytest.raises(StudyRefused, match="alpha"):
        run(config_for(tmp_path), [ALPHA], FakeFetch(answers))
    assert not (tmp_path / "results").exists()


def test_a_run_with_no_judged_validation_query_is_refused(tmp_path: Path) -> None:
    config = config_for(tmp_path)
    with pytest.raises(StudyRefused, match="no query"):
        asyncio.run(run_study(config, [ALPHA], [], FakeFetch(lists())))


def test_without_a_measured_ratio_the_result_has_break_even_ratios_and_no_verdict(
    tmp_path: Path,
) -> None:
    folder = run(config_for(tmp_path), [ALPHA], FakeFetch(lists()))
    result = result_of(folder)
    metrics = result["metrics"]
    # the ratios are 2 to the (end of the interval over the price per doubling of 0.05)
    assert metrics["alpha_n30_switch_if_ratio_below"] == pytest.approx(
        2 ** (metrics["alpha_n30_gain_low"] / 0.05)
    )
    assert metrics["alpha_n30_keep_if_ratio_above"] == pytest.approx(
        2 ** (metrics["alpha_n30_gain_high"] / 0.05)
    )
    assert not [key for key in result["config"] if key.startswith("verdict_")]


def test_the_configured_confidence_sets_the_width_of_every_gain_interval(tmp_path: Path) -> None:
    widths = {}
    for confidence in (0.5, 0.99):
        config = config_for(
            tmp_path, confidence=confidence, results_root=tmp_path / f"results-{confidence}"
        )
        metrics = result_of(run(config, [ALPHA], FakeFetch(lists())))["metrics"]
        widths[confidence] = metrics["alpha_n30_gain_high"] - metrics["alpha_n30_gain_low"]
    assert widths[0.5] < widths[0.99]


def test_with_measured_ratios_every_arm_and_n_gets_a_verdict(tmp_path: Path) -> None:
    ratios = {"alpha@30": 1.001, "alpha@50": 1e9}
    folder = run(config_for(tmp_path, cost_ratios=ratios), [ALPHA], FakeFetch(lists()))
    result_config = result_of(folder)["config"]
    assert result_config["verdict_alpha_n30"] in {"switch", "undecided"}
    assert result_config["verdict_alpha_n50"] == "keep"
    assert result_config["ratio_alpha_n30"] == 1.001


def test_a_ratio_for_an_arm_that_does_not_exist_or_is_missing_is_refused(tmp_path: Path) -> None:
    with pytest.raises(StudyRefused, match="alpha@50"):
        run(config_for(tmp_path, cost_ratios={"alpha@30": 2.0}), [ALPHA], FakeFetch(lists()))
    with pytest.raises(StudyRefused, match="gamma@30"):
        run(
            config_for(tmp_path, cost_ratios={"alpha@30": 2.0, "alpha@50": 2.0, "gamma@30": 2.0}),
            [ALPHA],
            FakeFetch(lists()),
        )


def test_the_result_records_the_study_setting_and_each_model_in_the_notes(tmp_path: Path) -> None:
    folder = run(config_for(tmp_path), [ALPHA, BETA], FakeFetch(lists()))
    result = result_of(folder)
    assert folder == tmp_path / "results" / "m3-s-c-fetch-and-rerank" / "20261106-0930"
    config = result["config"]
    assert (config["confidence"], config["resamples"], config["seed"]) == (0.95, 200, 1)
    assert (config["ns"], config["top_k_chunks"], config["distractors"]) == ("30,50", 2, 500)
    assert (config["price_per_doubling"], config["queries"]) == (0.05, 3)
    assert config["model_alpha"] == "org/model-alpha"
    assert (config["pair_limit_alpha"], config["lowercases_alpha"]) == (512, True)
    assert config["lowercases_beta"] is False
    assert "alpha: uncased, pair limit 512 tokens" in result["notes"]
    assert "beta: cased, pair limit 512 tokens" in result["notes"]


def test_the_per_query_numbers_are_a_raw_file_without_product_ids(tmp_path: Path) -> None:
    folder = run(config_for(tmp_path), [ALPHA], FakeFetch(lists()))
    rows = [
        json.loads(line)
        for line in (folder / "raw" / "per_query.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert len(rows) == 3 * 2
    first = rows[0]
    assert (first["query_id"], first["n"]) == ("1", 30)
    assert first["off_ndcg_at_10"] == pytest.approx(1 / math.log2(3))
    assert first["alpha_ndcg_at_10"] == pytest.approx(1.0)
    assert first["distinct_products"] == 2
    text = (folder / "result.json").read_text(encoding="utf-8") + (
        folder / "raw" / "per_query.jsonl"
    ).read_text(encoding="utf-8")
    assert "prod-" not in text
    assert "red shoes" not in text


@pytest.mark.parametrize(
    "overrides",
    [
        {"ns": ()},
        {"ns": (0,)},
        {"ns": (101,)},
        {"ns": (30, 30)},
        {"ns": (50, 30)},
        {"top_k_chunks": 0},
        {"confidence": 1.0},
        {"confidence": 0.0},
        {"resamples": 0},
    ],
)
def test_a_setting_that_makes_no_sense_is_refused_before_anything_is_asked(
    tmp_path: Path, overrides: dict[str, Any]
) -> None:
    fetch = FakeFetch(lists())
    with pytest.raises(ValueError, match=r"."):
        run(config_for(tmp_path, **overrides), [ALPHA], fetch)
    assert fetch.calls == []


@pytest.mark.parametrize(
    "arms",
    [
        [ArmInfo("off", "m", 512, True)],
        [ArmInfo("Bad Name", "m", 512, True)],
        [ALPHA, ArmInfo("alpha", "other", 512, True)],
        [],
    ],
)
def test_arm_names_are_plain_unique_and_never_off(tmp_path: Path, arms: list[ArmInfo]) -> None:
    fetch = FakeFetch(lists())
    with pytest.raises(ValueError, match=r"."):
        run(config_for(tmp_path), arms, fetch)
    assert fetch.calls == []


# ---- the score cache and the reranker that uses it ------------------------------------------


class FakeScorer:
    """Stands in for the cross encoder: a text scores its length, a text with 'long' gets None."""

    def __init__(self, nonfinite: list[int] | None = None) -> None:
        self.model_name = "org/model-alpha"
        self.calls: list[tuple[str, list[str]]] = []
        self.nonfinite_reports = nonfinite if nonfinite is not None else []
        self.report_garbage = False

    def score_blocking(
        self, question: str, texts: Sequence[str], deadline: float
    ) -> list[float | None]:
        self.calls.append((question, list(texts)))
        if self.report_garbage:
            self.nonfinite_reports.append(1)
        return [None if "long" in text else float(len(text)) for text in texts]


def a_reranker(
    tmp_path: Path, scorer: FakeScorer | None = None
) -> tuple[CachedPairReranker, FakeScorer]:
    scorer = scorer or FakeScorer()
    cache = PairScoreCache(tmp_path / "scores.sqlite")
    return CachedPairReranker(scorer, cache, scorer.nonfinite_reports, deadline_s=60.0), scorer


def test_a_pair_is_scored_once_and_served_from_the_cache_afterwards(tmp_path: Path) -> None:
    reranker, scorer = a_reranker(tmp_path)
    first = asyncio.run(reranker.score("q", ["aa", "bbb"]))
    second = asyncio.run(reranker.score("q", ["bbb", "aa"]))
    assert first == [2.0, 3.0]
    assert second == [3.0, 2.0]
    assert len(scorer.calls) == 1
    assert (reranker.pairs_scored, reranker.pairs_from_cache) == (2, 2)


def test_only_the_new_pairs_go_to_the_model_and_the_answer_keeps_the_input_order(
    tmp_path: Path,
) -> None:
    reranker, scorer = a_reranker(tmp_path)
    asyncio.run(reranker.score("q", ["aa", "bbb"]))
    answer = asyncio.run(reranker.score("q", ["c", "aa", "dddd", "bbb"]))
    assert answer == [1.0, 2.0, 4.0, 3.0]
    assert scorer.calls[1] == ("q", ["c", "dddd"])


def test_a_pair_without_a_score_is_cached_too(tmp_path: Path) -> None:
    reranker, scorer = a_reranker(tmp_path)
    assert asyncio.run(reranker.score("q", ["a long one"])) == [None]
    assert asyncio.run(reranker.score("q", ["a long one"])) == [None]
    assert len(scorer.calls) == 1


def test_another_question_or_another_model_does_not_share_a_score(tmp_path: Path) -> None:
    reranker, scorer = a_reranker(tmp_path)
    asyncio.run(reranker.score("q", ["aa"]))
    asyncio.run(reranker.score("other question", ["aa"]))
    assert len(scorer.calls) == 2
    other_model = FakeScorer()
    other_model.model_name = "org/model-beta"
    shared = CachedPairReranker(other_model, reranker.cache, [], deadline_s=60.0)
    asyncio.run(shared.score("q", ["aa"]))
    assert len(other_model.calls) == 1


def test_a_question_that_ends_where_a_text_starts_cannot_be_mixed_up_with_another_pair(
    tmp_path: Path,
) -> None:
    reranker, scorer = a_reranker(tmp_path)
    # joined with a line break both would read "a", "b", "c" without the length of the question
    asyncio.run(reranker.score("a" + chr(10) + "b", ["c"]))
    asyncio.run(reranker.score("a", ["b" + chr(10) + "c"]))
    assert len(scorer.calls) == 2


def test_scores_survive_a_restart(tmp_path: Path) -> None:
    reranker, _ = a_reranker(tmp_path)
    asyncio.run(reranker.score("q", ["aa"]))
    reranker.cache.close()
    again, scorer = a_reranker(tmp_path)
    assert asyncio.run(again.score("q", ["aa"])) == [2.0]
    assert scorer.calls == []


def test_scores_that_were_not_finite_stop_the_study_and_are_not_cached(tmp_path: Path) -> None:
    reranker, scorer = a_reranker(tmp_path)
    scorer.report_garbage = True
    with pytest.raises(StudyRefused, match="not finite"):
        asyncio.run(reranker.score("q", ["aa"]))
    scorer.report_garbage = False
    assert asyncio.run(reranker.score("q", ["aa"])) == [2.0]
    assert len(scorer.calls) == 2


# ---- the fetch over the real chunk flow -----------------------------------------------------


def a_flow(reranker: Any = None) -> tuple[ChunkFlow, FakeEncoder, FakeSearch]:
    encoder, search = FakeEncoder(), FakeSearch()
    search.chunks["dense"] = [hit("p1", 0), hit("p2", 0), hit("p1", 1)]
    search.chunks["bm25"] = [hit("p2", 1), hit("p3", 0)]
    flow = ChunkFlow(
        encoder,
        search,  # type: ignore[arg-type]
        QuerySettings(),
        QueryMetrics(CollectorRegistry()),
        reranker,
    )
    return flow, encoder, search


def test_the_fetch_gives_the_products_of_the_chunks_in_the_order_the_flow_returned_them() -> None:
    plain, _, search = a_flow()
    ranked, _, _ = a_flow(FakeReranker({"p3 chunk 0": 9.0, "p1 chunk 0": 5.0}))
    fetch = make_fetch({OFF: plain, "alpha": ranked})
    plain_list = asyncio.run(fetch(OFF, "shoes", 30))
    ranked_list = asyncio.run(fetch("alpha", "shoes", 30))
    assert sorted(plain_list.product_ids) == sorted(ranked_list.product_ids)
    assert plain_list.product_ids[0] != ranked_list.product_ids[0]
    assert ranked_list.product_ids[0] == "p3"
    assert (plain_list.unscored, ranked_list.unscored) == (0, 0)
    assert {call[3] for call in search.calls} == {30}


def test_the_off_setting_never_reranks_and_an_arm_always_does() -> None:
    reranker = FakeReranker()
    plain, _, _ = a_flow(reranker)
    fetch = make_fetch({OFF: plain, "alpha": plain})
    asyncio.run(fetch(OFF, "shoes", 30))
    assert reranker.calls == []
    asyncio.run(fetch("alpha", "shoes", 30))
    assert len(reranker.calls) == 1


def test_pairs_that_were_too_long_are_counted() -> None:
    flow, _, _ = a_flow(FakeReranker({"p1 chunk 0": None, "p2 chunk 0": 1.0}))
    fetched = asyncio.run(make_fetch({"alpha": flow})("alpha", "shoes", 30))
    assert fetched.unscored == 1


def test_an_answer_that_lost_a_retriever_or_the_reranker_stops_the_study() -> None:
    flow, encoder, _ = a_flow()
    encoder.dense_error = RuntimeError("down")
    with pytest.raises(StudyRefused, match="degraded"):
        asyncio.run(make_fetch({OFF: flow})(OFF, "shoes", 30))
    failing = FakeReranker()
    failing.error = RuntimeError("model broke")
    flow, _, _ = a_flow(failing)
    with pytest.raises(StudyRefused, match="degraded"):
        asyncio.run(make_fetch({"alpha": flow})("alpha", "shoes", 30))


# ---- cased or uncased -----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("tokenizer", "expected"),
    [
        ({"normalizer": {"type": "BertNormalizer", "lowercase": True}}, True),
        ({"normalizer": {"type": "BertNormalizer", "lowercase": False}}, False),
        (
            {
                "normalizer": {
                    "type": "Sequence",
                    "normalizers": [{"type": "NFC"}, {"type": "Lowercase"}],
                }
            },
            True,
        ),
        ({"normalizer": {"type": "Sequence", "normalizers": [{"type": "Precompiled"}]}}, False),
        ({"normalizer": None}, False),
    ],
)
def test_a_tokenizer_that_lowercases_is_found_in_its_settings(
    tokenizer: dict[str, Any], expected: bool
) -> None:
    assert tokenizer_lowercases(json.dumps(tokenizer)) is expected
