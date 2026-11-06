"""The fetch size and reranker study: does a cross encoder earn its cost, which one, at which N.

Every validation query is asked of the chunk flow of the query service at several fetch sizes N
(chunks per retriever) in five settings: reranker off (the fusion order) and one setting per cross
encoder. Each list is turned into products the way the spec defines it (walk the chunks from the
top, a product sits at the place of its first chunk) and scored against the ESCI judgements with
nDCG@10 over the whole fetched list and with the recall of the Exact products inside the first K
chunks. Each reranker is then compared with the reranker off at the same N by a paired bootstrap.

This is the quality half only. The price of a reranker is 0.05 nDCG per doubling of the cost ratio
(chunk api time with the reranker over time without it), and that ratio is measured on AWS. So the
result holds the two ratios that decide the verdict, below which the arm switches and above which
it is kept, and the verdict itself only when the measured ratios are given.
"""

# the flow of one study
#
#   run_study(config, arms, queries, fetch)            the orchestrator
#     read_study_queries(dataset)                      judged validation queries, called before
#     fetch(setting, question, n)                      the chunk flow once per setting, query and n
#     (walk, nDCG, recall, distinct products)          inline: the products of each list
#     paired_bootstrap per arm and n                   the gain over the reranker off
#     decide(gain, gains, per_doubling, ratio)         the two break even ratios, the verdict
#     write_result                                     result.json and per_query.jsonl
#   run_on_dev_stack(config, specs, threads, batch)    the real thing: index, models, flows
#     CachedPairReranker(PairScoreCache)               a pair is scored once for all the fetch sizes
#     make_fetch(flows)                                the fetch of the study over real chunk flows
#   main(argv)                                         the command line
#
# why it is built this way
#   the study asks the real ChunkFlow, so the fusion, the reorder by score and the rule that a pair
#   too long stays after the scored chunks are the production code and not a copy of it. the
#   orchestrator gets the fetch as an argument, so everything it computes is tested without Qdrant
#   or a model, as in the bake off. a cross encoder score depends on the question and the chunk
#   text only, and the chunks of a smaller N are inside those of a larger N, so a score cache lets
#   every pair be scored once for all the fetch sizes. a study that lost a retriever or the
#   reranker for one request would count the fallback as the reranker, so any degraded answer
#   stops the run.

import argparse
import asyncio
import hashlib
import importlib.metadata
import json
import math
import os
import sqlite3
import statistics
import tempfile
import time
from collections.abc import Callable, Coroutine, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from types import TracebackType
from typing import Any, Literal, Protocol

from fastembed.rerank.cross_encoder import TextCrossEncoder
from prometheus_client import CollectorRegistry
from qdrant_client import AsyncQdrantClient

from eval.bakeoff import BAKEOFF_EMBED_TIMEOUT_S, MIN_TARGET_GAIN
from eval.dataset import verify_dataset
from eval.distractor_ladder import rank_distractors
from eval.embedding_cache import EmbeddingCache, embedding_cache_path
from eval.index_builder import build_index
from eval.ladder import live_product_ids
from eval.metrics import (
    RELEVANT_LABELS,
    PairedGain,
    ndcg_at_k,
    paired_bootstrap,
    queries_needed,
    recall_at_k,
)
from eval.results import write_result
from libs.embedding.model import build_onnx_embedder
from libs.observability.metrics import QueryMetrics
from services.embed.settings import EmbedSettings
from services.query.encoder import OnnxQueryEncoder
from services.query.flow_chunks import ChunkFlow, ChunkRequest
from services.query.rerank_onnx import OnnxCrossEncoder, UntruncatedPairCounter
from services.query.search import QdrantSearch
from services.query.settings import QuerySettings
from services.rag.settings import RagSettings

BENCHMARK_ID = "m3-s-c-fetch-and-rerank"
# the setting without a reranker, the fusion order, every arm is compared with it
OFF = "off"
# the owner's price rule: nDCG a reranker must gain for each doubling of its cost ratio
PRICE_PER_DOUBLING = 0.05
# the api takes at most 100 chunks per retriever
MAX_FETCH_SIZE = 100
# one call to the model scores the pairs of one question, 2N pairs at most
SCORE_DEADLINE_S = 600.0
# the products nDCG looks at, and the number of products the shopper must be able to see
NDCG_DEPTH = 10
# the arm names become keys of result.json
_NAME_CHARACTERS = frozenset("abcdefghijklmnopqrstuvwxyz0123456789_")


class StudyRefused(Exception):
    """The study cannot give a fair number: a list is not the one it should be, or a model broke."""


@dataclass(frozen=True)
class StudyQuery:
    query_id: str
    text: str
    # product id -> E, S, C or I, what the judges said about this query
    judged: Mapping[str, str]


@dataclass(frozen=True)
class FetchedList:
    # the product id of each chunk, in the order the setting put the chunks
    product_ids: tuple[str, ...]
    # chunks whose pair was too long to score, they stay in the list after the scored chunks
    unscored: int


@dataclass(frozen=True)
class ArmInfo:
    name: str
    # the fastembed model name
    model: str
    # the longest pair, in tokens, that the model reads, a longer one is not scored
    max_tokens: int
    # the model's tokenizer lowercases before the model sees the text
    lowercases: bool


@dataclass(frozen=True)
class ArmSpec:
    name: str
    model: str


# the four cross encoders of the study, the plan of the spec (names as fastembed lists them)
DEFAULT_ARMS = (
    ArmSpec("minilm_l6", "Xenova/ms-marco-MiniLM-L-6-v2"),
    ArmSpec("minilm_l12", "Xenova/ms-marco-MiniLM-L-12-v2"),
    ArmSpec("jina_turbo", "jinaai/jina-reranker-v1-turbo-en"),
    ArmSpec("bge_reranker", "BAAI/bge-reranker-base"),
)


@dataclass(frozen=True)
class Decision:
    # the arm switches when its cost ratio is below this: 2 ** (low end of the gain / price)
    switch_if_ratio_below: float
    # the arm is kept off when its cost ratio is above this: 2 ** (high end of the gain / price)
    keep_if_ratio_above: float
    # None until a ratio is known
    verdict: Literal["switch", "keep", "undecided"] | None
    # for an undecided arm: the queries it would take to settle it, else None
    queries_needed: int | None


@dataclass(frozen=True)
class StudyConfig:
    dataset_directory: Path
    settings: QuerySettings
    results_root: Path
    # products and distractors the index was built with, written in the result
    distractors: int
    # the fetch sizes (chunks per retriever), strictly increasing
    ns: tuple[int, ...]
    # the chunks that go to the language model: the recall is measured inside them
    top_k_chunks: int
    # written before the run and chosen with the whole set of verdicts in view
    confidence: float
    resamples: int
    seed: int
    # "<arm>@<n>" -> measured cost ratio, None before the AWS measurement
    cost_ratios: Mapping[str, float] | None
    environment_kind: Literal["local", "ci", "aws"]
    clock: Callable[[], datetime]
    command: str
    per_doubling: float = PRICE_PER_DOUBLING


# the chunk flow asked for one setting: (setting, question, chunks per retriever) -> the list
type Fetch = Callable[[str, str, int], Coroutine[Any, Any, FetchedList]]


# what it does: turns the gain of an arm over the reranker off into the two cost ratios that decide
# it, and into the verdict when the cost ratio is known.
# steps: the price of a cost ratio r is per_doubling * log2(r). the arm is worth it when the low end
# of the gain interval is above the price: r < 2 ** (low / per_doubling). it is not worth it when
# the high end is below the price: r > 2 ** (high / per_doubling). in between nobody knows, and
# queries_needed says how many queries would settle it. with a ratio the verdict is read from the
# same two comparisons.
# example: per_doubling 0.25, interval 0.5 to 0.75: switch below ratio 4, keep above ratio 8, a
# ratio of 6 is undecided.
# why ratios and not only a verdict: the cost ratio is measured on AWS after this run, and the price
# per doubling is fixed before it, so the quality run can hand over the exact thresholds and the
# verdict cannot be tuned to the measurement afterwards. a reranker only adds work, so a ratio under
# 1 does not happen, an arm whose interval does not clear zero cannot switch at any real ratio
# (its switch_if_ratio_below is under 1) and an arm whose high end is below zero is kept at any.
def decide(
    gain: PairedGain,
    gains: Sequence[float],
    *,
    per_doubling: float,
    ratio: float | None,
) -> Decision:
    if per_doubling <= 0.0:
        raise ValueError("the price per doubling must be above zero")
    if ratio is not None and ratio <= 0.0:
        raise ValueError("the cost ratio must be above zero")
    switch_below = 2.0 ** (gain.low / per_doubling)
    keep_above = 2.0 ** (gain.high / per_doubling)
    if ratio is None:
        return Decision(switch_below, keep_above, None, None)
    price = per_doubling * math.log2(ratio)
    if gain.low > price:
        return Decision(switch_below, keep_above, "switch", None)
    if gain.high < price:
        return Decision(switch_below, keep_above, "keep", None)
    needed = queries_needed(gains, max(abs(gain.mean - price), MIN_TARGET_GAIN))
    return Decision(switch_below, keep_above, "undecided", needed)


# what it does: reads the queries of the study from a dataset folder.
# steps: check the folder against its manifest, read queries.jsonl and judgements.jsonl line by
# line (never splitlines: real product texts hold U+2028), keep the validation queries that have at
# least one judgement, in the order of the file.
# example: 500 validation queries, 498 judged: 498 StudyQuery.
# why validation only: the 50 test queries are kept for the final numbers and must not shape a
# choice. why the order of the file: the scores of the settings are paired by position.
def read_study_queries(dataset_directory: Path) -> list[StudyQuery]:
    verify_dataset(dataset_directory)
    judgements: dict[str, dict[str, str]] = {}
    with (dataset_directory / "judgements.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            judgements.setdefault(str(row["query_id"]), {})[row["product_id"]] = row["label"]
    queries: list[StudyQuery] = []
    with (dataset_directory / "queries.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            query_id = str(row["query_id"])
            if row["split"] == "validation" and query_id in judgements:
                queries.append(StudyQuery(query_id, row["query"], judgements[query_id]))
    return queries


# what it does: the orchestrator. one whole study, from the fetched lists to the result folder.
# steps: 1 check the settings and the arms before anything is asked. 2 for every n, every query
# and every setting (off first) ask the fetch, check that an arm holds the very chunks that off
# holds (a reranker reorders, it never adds or drops), walk the chunks into distinct products
# (a product sits at its first chunk), score nDCG@10 over all of them, and the recall of the Exact
# products inside the first K chunks. 3 per n the distinct products of the fetched list, per arm
# the pairs and the pairs too long. 4 per arm and n a paired bootstrap of the nDCG against off and
# decide(). 5 the metrics, the config and the notes, per_query.jsonl, write_result.
# example: 500 queries, ns (30, 40, 50), 4 arms: 7500 fetches and 12 verdicts.
# why recall averages only the queries that have an Exact product: recall_at_k scores 0 for a
# query with nothing to find, which would pull every setting down by the same unknown amount. why
# the chunk sets are compared: a list that lost a chunk would score on another list.
async def run_study(
    config: StudyConfig,
    arms: Sequence[ArmInfo],
    queries: Sequence[StudyQuery],
    fetch: Fetch,
) -> Path:
    if not config.ns or any(n < 1 or n > MAX_FETCH_SIZE for n in config.ns):
        raise ValueError(f"every fetch size must be between 1 and {MAX_FETCH_SIZE}")
    if any(later <= earlier for earlier, later in zip(config.ns, config.ns[1:], strict=False)):
        raise ValueError("the fetch sizes must be strictly increasing")
    if config.top_k_chunks < 1:
        raise ValueError("the chunks that go to the model must be at least 1")
    if config.resamples < 1:
        raise ValueError("at least one resample is needed")
    if not 0.0 < config.confidence < 1.0:
        raise ValueError(f"the confidence must be between 0 and 1, not {config.confidence}")
    if not arms:
        raise ValueError("at least one reranker arm is needed")
    names = [arm.name for arm in arms]
    if len(set(names)) != len(names) or OFF in names:
        raise ValueError(f"the arm names must be distinct and not {OFF!r}")
    for name in names:
        if not name or len(name) > 32 or not set(name) <= _NAME_CHARACTERS:
            raise ValueError(f"arm name {name!r} must be 1 to 32 of a-z, 0-9 and _")
    if config.cost_ratios is not None:
        wanted = {f"{name}@{n}" for name in names for n in config.ns}
        if missing := sorted(wanted - set(config.cost_ratios)):
            raise StudyRefused(f"no cost ratio for {', '.join(missing)}")
        if extra := sorted(set(config.cost_ratios) - wanted):
            raise StudyRefused(f"a cost ratio for {', '.join(extra)}, which is not an arm and n")
    if not queries:
        raise StudyRefused("no query to study")

    settings_in_order = [OFF, *names]
    queries_with_exact = sum(
        1 for query in queries if any(label in RELEVANT_LABELS for label in query.judged.values())
    )
    ndcg: dict[tuple[str, int], list[float]] = {}
    recall: dict[tuple[str, int], list[float]] = {}
    pairs: dict[tuple[str, int], int] = {}
    pairs_too_long: dict[tuple[str, int], int] = {}
    distinct_products: dict[int, list[int]] = {}
    per_query_rows: list[dict[str, object]] = []
    for n in config.ns:
        distinct_products[n] = []
        for setting in settings_in_order:
            ndcg[(setting, n)] = []
            recall[(setting, n)] = []
            pairs[(setting, n)] = 0
            pairs_too_long[(setting, n)] = 0
        for query in queries:
            row: dict[str, object] = {"query_id": query.query_id, "n": n}
            has_exact = any(label in RELEVANT_LABELS for label in query.judged.values())
            chunks_of_off: list[str] = []
            for setting in settings_in_order:
                fetched = await fetch(setting, query.text, n)
                if setting == OFF:
                    chunks_of_off = sorted(fetched.product_ids)
                elif sorted(fetched.product_ids) != chunks_of_off:
                    raise StudyRefused(
                        f"setting {setting!r} holds other chunks than {OFF!r} for query "
                        f"{query.query_id} at n={n}, a reranker must only reorder"
                    )
                # the products of the list, each at the place of its first chunk
                products = list(dict.fromkeys(fetched.product_ids))
                score = ndcg_at_k(products, query.judged, NDCG_DEPTH)
                ndcg[(setting, n)].append(score)
                row[f"{setting}_ndcg_at_10"] = score
                if has_exact:
                    inside = list(dict.fromkeys(fetched.product_ids[: config.top_k_chunks]))
                    found = recall_at_k(inside, query.judged, config.top_k_chunks)
                    recall[(setting, n)].append(found)
                    row[f"{setting}_recall_top_chunks"] = found
                else:
                    row[f"{setting}_recall_top_chunks"] = None
                if setting == OFF:
                    distinct_products[n].append(len(products))
                    row["distinct_products"] = len(products)
                else:
                    pairs[(setting, n)] += len(fetched.product_ids)
                    pairs_too_long[(setting, n)] += fetched.unscored
            per_query_rows.append(row)

    metrics: dict[str, float] = {
        "queries": float(len(queries)),
        "queries_with_exact": float(queries_with_exact),
    }
    result_config: dict[str, str | int | float | bool | None] = {
        "queries": len(queries),
        "distractors": config.distractors,
        "dense_model": config.settings.dense_model,
        "rrf_k": config.settings.rrf_k,
        "ns": ",".join(str(n) for n in config.ns),
        "top_k_chunks": config.top_k_chunks,
        "confidence": config.confidence,
        "resamples": config.resamples,
        "seed": config.seed,
        "price_per_doubling": config.per_doubling,
        "arms": ",".join(names),
    }
    for arm in arms:
        result_config[f"model_{arm.name}"] = arm.model
        result_config[f"pair_limit_{arm.name}"] = arm.max_tokens
        result_config[f"lowercases_{arm.name}"] = arm.lowercases
    for n in config.ns:
        counts = distinct_products[n]
        metrics[f"n{n}_distinct_products_min"] = float(min(counts))
        metrics[f"n{n}_distinct_products_median"] = float(statistics.median(counts))
        metrics[f"n{n}_share_below_10"] = sum(1 for count in counts if count < 10) / len(counts)
        for setting in settings_in_order:
            metrics[f"{setting}_n{n}_ndcg_at_10"] = statistics.fmean(ndcg[(setting, n)])
            if recall[(setting, n)]:
                metrics[f"{setting}_n{n}_recall_top_chunks"] = statistics.fmean(
                    recall[(setting, n)]
                )
            if setting == OFF:
                continue
            metrics[f"{setting}_n{n}_pairs"] = float(pairs[(setting, n)])
            metrics[f"{setting}_n{n}_pairs_too_long"] = float(pairs_too_long[(setting, n)])
            gain = paired_bootstrap(
                ndcg[(OFF, n)],
                ndcg[(setting, n)],
                resamples=config.resamples,
                seed=config.seed,
                confidence=config.confidence,
            )
            gains = [
                after - before
                for before, after in zip(ndcg[(OFF, n)], ndcg[(setting, n)], strict=True)
            ]
            ratio = None if config.cost_ratios is None else config.cost_ratios[f"{setting}@{n}"]
            decision = decide(gain, gains, per_doubling=config.per_doubling, ratio=ratio)
            metrics[f"{setting}_n{n}_gain_mean"] = gain.mean
            metrics[f"{setting}_n{n}_gain_low"] = gain.low
            metrics[f"{setting}_n{n}_gain_high"] = gain.high
            metrics[f"{setting}_n{n}_gain_sd"] = gain.sd
            metrics[f"{setting}_n{n}_switch_if_ratio_below"] = decision.switch_if_ratio_below
            metrics[f"{setting}_n{n}_keep_if_ratio_above"] = decision.keep_if_ratio_above
            if ratio is not None:
                result_config[f"ratio_{setting}_n{n}"] = ratio
                result_config[f"verdict_{setting}_n{n}"] = decision.verdict
                result_config[f"queries_needed_{setting}_n{n}"] = decision.queries_needed

    models = "; ".join(
        f"{arm.name}: {'uncased' if arm.lowercases else 'cased'}, "
        f"pair limit {arm.max_tokens} tokens"
        for arm in arms
    )
    notes = (
        "Product level numbers: nDCG@10 over the distinct products of the whole fetched list, and "
        f"the recall of the Exact products inside the first {config.top_k_chunks} chunks; neither "
        "says whether the right chunk reached the language model. Every arm is compared with the "
        f"reranker off at the same fetch size on the same queries by a paired bootstrap at "
        f"{config.confidence:.1%}; the verdicts of all arms and fetch sizes together carry a "
        "family error, so a SWITCH is confirmed on the final pick. The price is "
        f"{config.per_doubling} nDCG per doubling of the cost ratio of /v1/chunks with the "
        "reranker over without it, a ratio that is measured on AWS: until then the result holds "
        "the ratio below which an arm switches and the ratio above which it is kept "
        "(<arm>_n<N>_switch_if_ratio_below and <arm>_n<N>_keep_if_ratio_above), not a verdict. A "
        "pair longer than the model reads is not scored and stays after the scored chunks "
        "(<arm>_n<N>_pairs_too_long). The question reaches every model as typed. Models: "
        f"{models}."
    )
    with tempfile.TemporaryDirectory() as scratch:
        per_query_path = Path(scratch) / "per_query.jsonl"
        per_query_path.write_text(
            "".join(json.dumps(row, sort_keys=True) + "\n" for row in per_query_rows),
            encoding="utf-8",
            newline="\n",
        )
        return write_result(
            config.results_root,
            BENCHMARK_ID,
            command=config.command,
            environment_kind=config.environment_kind,
            dataset_directory=config.dataset_directory,
            model_version=config.settings.model_version,
            config=result_config,
            metrics=metrics,
            clock=config.clock,
            raw_files=[per_query_path],
            notes=notes,
        )


# what it does: tells whether a tokenizer lowercases the text before the model sees it.
# steps: read the normalizer part of the tokenizer settings and look for a Lowercase step, or a
# BertNormalizer with lowercase true, anywhere inside it.
# example: a normalizer holding NFC and Lowercase is uncased, one holding only Precompiled is cased.
# why from the settings and not by a test: the model is cased or not by how it was built, and the
# results note states it for the reader of the numbers.
def tokenizer_lowercases(tokenizer_json: str) -> bool:
    pending: list[object] = [json.loads(tokenizer_json).get("normalizer")]
    while pending:
        node = pending.pop()
        if isinstance(node, dict):
            if node.get("type") == "Lowercase" or node.get("lowercase") is True:
                return True
            pending.extend(node.values())
        elif isinstance(node, list):
            pending.extend(node)
    return False


def pair_hash(question: str, text: str) -> str:
    """The key of a pair: the length of the question keeps ("ab", "c") apart from ("a", "bc")."""
    return hashlib.sha256(f"{len(question)}:{question}\n{text}".encode()).hexdigest()


# what it does: remembers the score of a (model, question, text) pair on disk, a score can be
# None (the pair was too long to score).
# why: the chunks of a smaller fetch size are inside those of a larger one, so most pairs of the
# second rung were scored in the first. why on disk: a crash after hours of scoring must not start
# from zero. why the key holds a hash of the pair: the file never holds a question or a product
# text. why a model name and not its file: the cache file name holds the fastembed version.
class PairScoreCache:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._connection = sqlite3.connect(path)
        self._connection.execute(
            "create table if not exists pair_scores ("
            "model text not null, pair_hash text not null, score real, "
            "primary key (model, pair_hash))"
        )
        self._connection.commit()

    def get_many(self, model: str, question: str, texts: Sequence[str]) -> dict[int, float | None]:
        """The scores that are in the cache by position in texts, an unknown pair is left out."""
        found: dict[int, float | None] = {}
        for position, text in enumerate(texts):
            row = self._connection.execute(
                "select score from pair_scores where model = ? and pair_hash = ?",
                (model, pair_hash(question, text)),
            ).fetchone()
            if row is not None:
                found[position] = row[0]
        return found

    def put_many(
        self, model: str, question: str, texts: Sequence[str], scores: Mapping[int, float | None]
    ) -> None:
        self._connection.executemany(
            "insert or replace into pair_scores (model, pair_hash, score) values (?, ?, ?)",
            [(model, pair_hash(question, texts[p]), score) for p, score in scores.items()],
        )
        self._connection.commit()

    def close(self) -> None:
        self._connection.close()

    def __enter__(self) -> "PairScoreCache":
        return self

    def __exit__(
        self,
        error_type: type[BaseException] | None,
        error: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()


class PairScorer(Protocol):
    """The part of the cross encoder adapter that the study uses."""

    model_name: str

    def score_blocking(
        self, question: str, texts: Sequence[str], deadline: float
    ) -> list[float | None]: ...


# what it does: the Reranker of the chunk flow for one model, with the cache in front of it.
# steps: look up the pairs, send only the unknown ones to the model on a worker thread (the model
# blocks), put the new scores in the cache, answer in the order of the texts.
# example: scoring [a, b] and then [c, a, b] sends only c the second time.
# why a model that gave a score that is not finite stops the study: the adapter turns such a score
# into None, which would be cached as "too long" for good; the adapter reports it through the list
# it was given, and nothing of that call is kept.
class CachedPairReranker:
    def __init__(
        self,
        scorer: PairScorer,
        cache: PairScoreCache,
        nonfinite_reports: list[int],
        deadline_s: float,
    ) -> None:
        self._scorer = scorer
        self.cache = cache
        self._nonfinite_reports = nonfinite_reports
        self._deadline_s = deadline_s
        self.pairs_scored = 0
        self.pairs_from_cache = 0

    async def score(self, question: str, texts: Sequence[str]) -> list[float | None]:
        model = self._scorer.model_name
        scores = self.cache.get_many(model, question, texts)
        missing = [position for position in range(len(texts)) if position not in scores]
        if missing:
            reports_before = len(self._nonfinite_reports)
            fresh = await asyncio.to_thread(
                self._scorer.score_blocking,
                question,
                [texts[position] for position in missing],
                time.monotonic() + self._deadline_s,
            )
            if len(self._nonfinite_reports) > reports_before:
                raise StudyRefused(f"model {model} gave scores that are not finite")
            new_scores = dict(zip(missing, fresh, strict=True))
            self.cache.put_many(model, question, texts, new_scores)
            scores.update(new_scores)
        self.pairs_scored += len(missing)
        self.pairs_from_cache += len(texts) - len(missing)
        return [scores[position] for position in range(len(texts))]


# what it does: builds the fetch of the study over real chunk flows, one flow per setting.
# steps: ask the flow of the setting for the chunks of the question, with the fetch size as the
# limit per retriever and the reranker switched on for every setting but off, stop if the answer
# is degraded (a retriever or the reranker was lost), keep the product of each chunk in the order
# the flow returned them, and the number of pairs that were too long.
# example: fetch("alpha", "red shoes", 30) is the products of the 2 * 30 chunks, reordered.
# why degraded stops the study: the answer would be the fusion order under the name of a reranker.
def make_fetch(flows: Mapping[str, ChunkFlow]) -> Fetch:
    async def fetch(setting: str, question: str, per_retriever_limit: int) -> FetchedList:
        response = await flows[setting].run(
            ChunkRequest(
                query=question, per_retriever_limit=per_retriever_limit, rerank=setting != OFF
            ),
            "rerank-study",
        )
        if response.degraded:
            raise StudyRefused(
                f"the answer of setting {setting!r} was degraded ({', '.join(response.degraded)}), "
                "the study cannot count it"
            )
        return FetchedList(
            tuple(chunk.doc_id for chunk in response.chunks), len(response.rerank_skipped)
        )

    return fetch


# ---------------- the real thing: Qdrant and the models, checked by a real run, not by unit tests


@dataclass
class DevStackRun:
    settings: QuerySettings
    dataset_directory: Path
    distractors: int
    threads: int
    batch: int
    specs: Sequence[ArmSpec]


# what it does: builds the index (or reuses the one of an earlier run), loads the models and runs
# the study.
# steps: the judged products plus the first `distractors` others (the same corpus as the bake
# off) go into a collection of their own, built from the embedding cache the bake off filled;
# an existing collection is reused only when it holds exactly those products, otherwise it is
# deleted and rebuilt and checked; one chunk flow per setting, the arms with the cached cross
# encoder of their model; run_study. The collection stays after the run: the corpus is fixed.
# why one process loads all models: the score cache and the fetch are shared, and the sizes (0.08
# to 1.04 GB) fit together.
async def run_on_dev_stack(
    run: DevStackRun,
    config: StudyConfig,
    queries: Sequence[StudyQuery],
) -> Path:
    settings = run.settings
    qdrant = AsyncQdrantClient(url=settings.qdrant_url, timeout=120)
    judged, ranked = rank_distractors(run.dataset_directory, 7)
    product_ids = judged | set(ranked[: run.distractors])
    collection = f"{settings.qdrant_collection}_rerank_study"
    build_settings = EmbedSettings(
        qdrant_url=settings.qdrant_url,
        qdrant_collection=collection,
        dense_model=settings.dense_model,
        dense_dim=settings.dense_dim,
        model_revision=settings.model_revision,
        bm25_avg_len=settings.bm25_avg_len,
        embed_threads=run.threads,
        embed_timeout_s=BAKEOFF_EMBED_TIMEOUT_S,
    )
    # a study asks hundreds of thousands of searches: a retriever that times out once would stop it
    query_settings = settings.model_copy(
        update={"qdrant_collection": collection, "retriever_timeout_s": 60.0}
    )
    embedder = build_onnx_embedder(build_settings)
    score_cache = PairScoreCache(
        Path("data")
        / "cache"
        / f"rerank-scores-fastembed-{importlib.metadata.version('fastembed')}.sqlite"
    )
    try:
        # the corpus is fixed, so the collection of an earlier run is reused when it holds exactly
        # the products of the study; otherwise it is deleted, rebuilt and checked again
        if (
            not await qdrant.collection_exists(collection)
            or await live_product_ids(qdrant, collection) != product_ids
        ):
            if await qdrant.collection_exists(collection):
                await qdrant.delete_collection(collection)
            with EmbeddingCache(embedding_cache_path(build_settings.model_version)) as embeddings:
                await build_index(
                    run.dataset_directory,
                    build_settings,
                    qdrant,
                    embedder,
                    cache=embeddings,
                    product_ids=product_ids,
                )
            if await live_product_ids(qdrant, collection) != product_ids:
                raise StudyRefused("the index does not hold exactly the products of the study")
        encoder = OnnxQueryEncoder(embedder, query_settings.encode_timeout_s)
        search = QdrantSearch(qdrant, collection)
        metrics = QueryMetrics(CollectorRegistry())
        flows = {OFF: ChunkFlow(encoder, search, query_settings, metrics)}
        arms: list[ArmInfo] = []
        for spec in run.specs:
            nonfinite_reports: list[int] = []
            model = TextCrossEncoder(spec.model, threads=run.threads)
            # fastembed types its model as a base class that has no tokenizer, the onnx one has
            hf_tokenizer = model.model.tokenizer  # type: ignore[attr-defined]
            max_tokens = hf_tokenizer.truncation["max_length"]
            scorer = OnnxCrossEncoder(
                model=model,
                counter=UntruncatedPairCounter(hf_tokenizer),
                max_tokens=max_tokens,
                batch_size=run.batch,
                model_name=spec.model,
                on_nonfinite=nonfinite_reports.append,
            )
            arms.append(
                ArmInfo(
                    spec.name, spec.model, max_tokens, tokenizer_lowercases(hf_tokenizer.to_str())
                )
            )
            reranker = CachedPairReranker(scorer, score_cache, nonfinite_reports, SCORE_DEADLINE_S)
            flows[spec.name] = ChunkFlow(encoder, search, query_settings, metrics, reranker)
        return await run_study(config, arms, queries, make_fetch(flows))
    finally:
        score_cache.close()
        embedder.close()
        await qdrant.close()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="fetch size and reranker study on the validation set"
    )
    parser.add_argument("--dataset", type=Path, default=Path("data/processed/validation"))
    parser.add_argument("--distractors", type=int, default=500)
    parser.add_argument("--ns", default="20,30,40,50,75")
    parser.add_argument("--top-k", type=int, default=RagSettings().chunks_in_prompt)
    # no default: the level is chosen with the whole set of verdicts in view, before the run
    parser.add_argument("--confidence", type=float, required=True)
    parser.add_argument("--resamples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--threads", type=int, default=os.cpu_count() or 2)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--arms", default=",".join(spec.name for spec in DEFAULT_ARMS))
    parser.add_argument("--limit-queries", type=int, default=None)
    parser.add_argument("--ratios", type=Path, default=None)
    parser.add_argument("--environment", choices=["local", "ci", "aws"], default="local")
    arguments = parser.parse_args(argv)

    chosen = arguments.arms.split(",")
    known = {spec.name: spec for spec in DEFAULT_ARMS}
    if unknown := [name for name in chosen if name not in known]:
        parser.error(f"unknown arm {', '.join(unknown)}, the arms are {', '.join(known)}")
    ratios = (
        None
        if arguments.ratios is None
        else json.loads(arguments.ratios.read_text(encoding="utf-8"))
    )
    settings = QuerySettings()
    config = StudyConfig(
        dataset_directory=arguments.dataset,
        settings=settings,
        results_root=Path("benchmarks/results"),
        distractors=arguments.distractors,
        ns=tuple(int(n) for n in arguments.ns.split(",")),
        top_k_chunks=arguments.top_k,
        confidence=arguments.confidence,
        resamples=arguments.resamples,
        seed=arguments.seed,
        cost_ratios=ratios,
        environment_kind=arguments.environment,
        clock=lambda: datetime.now(UTC),
        command="make rerank-study",
    )
    queries = read_study_queries(arguments.dataset)[: arguments.limit_queries]
    run = DevStackRun(
        settings=settings,
        dataset_directory=arguments.dataset,
        distractors=arguments.distractors,
        threads=arguments.threads,
        batch=arguments.batch,
        specs=[known[name] for name in chosen],
    )
    folder = asyncio.run(run_on_dev_stack(run, config, queries))
    result = json.loads((folder / "result.json").read_text(encoding="utf-8"))
    print(f"result written to {folder}")
    for name in chosen:
        for n in config.ns:
            m = result["metrics"]
            print(
                f"{name:13} n={n:<3} gain {m[f'{name}_n{n}_gain_mean']:+.4f} "
                f"[{m[f'{name}_n{n}_gain_low']:+.4f}, {m[f'{name}_n{n}_gain_high']:+.4f}]  "
                f"switch below ratio {m[f'{name}_n{n}_switch_if_ratio_below']:.2f}  "
                f"keep above ratio {m[f'{name}_n{n}_keep_if_ratio_above']:.2f}"
            )


if __name__ == "__main__":
    main()
