"""The relevance model: DeBERTa-v3-base trained on the ESCI human labels (four classes), as onnx.

One request is one query and up to a few hundred product ids. Every product's input is built with
libs.relevance.text exactly as in training, the pairs run through the model in batches of similar
length, and each product gets the expected gain P(Exact) + 0.1 P(Substitute) + 0.01 P(Complement),
the score the model was evaluated on. A product id the store does not know gets None, not a guess.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import pyarrow.parquet as pq
from tokenizers import Tokenizer

from libs.relevance.text import (
    CLS_ID,
    FIELDS,
    MAX_LEN,
    MAX_QUERY_TOKENS,
    PREFIX,
    SEP_ID,
    SEPARATOR,
    clean,
    encode,
)

# the expected gain of each class, in the order of the model's outputs: Exact, Substitute,
# Complement, Irrelevant
GAINS = np.array([1.0, 0.1, 0.01, 0.0], dtype=np.float32)
# the product columns of the ESCI products file, by field
COLUMNS = {
    "title": "product_title",
    "brand": "product_brand",
    "colour": "product_color",
    "bullets": "product_bullet_point",
    "description": "product_description",
}


class QueryTooLong(ValueError):
    """The query has more tokens than the model ever saw in training; it is refused, never cut."""


@dataclass(frozen=True)
class ProductTokens:
    """One product's fields as token ids, each cut at MAX_LEN (a field never gets more)."""

    fields: dict[str, list[int]]


class RelevanceModel:
    def __init__(
        self,
        session: ort.InferenceSession,
        tokenizer: Tokenizer,
        products: dict[str, ProductTokens],
        batch_size: int,
    ) -> None:
        self._session = session
        self._tokenizer = tokenizer
        self._products = products
        self._batch_size = batch_size
        self._separator_id = self._ids(SEPARATOR)[0]
        self._prefix_ids = {field: self._ids(PREFIX[field]) for field in FIELDS if PREFIX[field]}

    @property
    def product_count(self) -> int:
        return len(self._products)

    @property
    def sample_product_id(self) -> str:
        # any product of the store, for the warm up call at start up
        return next(iter(self._products))

    def score_blocking(self, query: str, product_ids: Sequence[str]) -> list[float | None]:
        """One score per product id, in the same order; None for a product the store does not know.

        Blocking: it runs the model, so the service calls it on its own thread, not the loop."""
        query_ids = self._ids(query)
        if len(query_ids) > MAX_QUERY_TOKENS:
            raise QueryTooLong(
                f"the query has {len(query_ids)} tokens, the model reads at most {MAX_QUERY_TOKENS}"
            )
        known = [i for i, product_id in enumerate(product_ids) if product_id in self._products]
        inputs = {
            i: encode(
                query_ids,
                self._products[product_ids[i]].fields,
                self._separator_id,
                self._prefix_ids,
            )
            for i in known
        }
        scores: list[float | None] = [None] * len(product_ids)
        # longest first, so a batch is padded as little as possible; a pair's score does not
        # depend on the other pairs of its batch
        order = sorted(known, key=lambda i: -len(inputs[i]))
        for start in range(0, len(order), self._batch_size):
            picked = order[start : start + self._batch_size]
            width = max(len(inputs[i]) for i in picked)
            ids = np.zeros((len(picked), width), dtype=np.int64)
            mask = np.zeros((len(picked), width), dtype=np.int64)
            for row, i in enumerate(picked):
                ids[row, : len(inputs[i])] = inputs[i]
                mask[row, : len(inputs[i])] = 1
            logits = self._session.run(["logits"], {"input_ids": ids, "attention_mask": mask})[0]
            # softmax over the four classes, then the expected gain
            shifted = np.exp(logits - logits.max(axis=1, keepdims=True))
            gains = (shifted / shifted.sum(axis=1, keepdims=True)) @ GAINS
            for row, i in enumerate(picked):
                scores[i] = float(gains[row])
        return scores

    def _ids(self, text: str) -> list[int]:
        # no special tokens, cut at MAX_LEN, the same call as in training
        return list(self._tokenizer.encode(text, add_special_tokens=False).ids[:MAX_LEN])


def read_products(path: Path, tokenizer: Tokenizer) -> dict[str, ProductTokens]:
    """Every product of the file as token ids: cleaned the training way, tokenized in one batch per
    field (the tokenizer runs on all cores), each field cut at MAX_LEN."""
    table = pq.read_table(path, columns=["product_id", *COLUMNS.values()])
    product_ids = table.column("product_id").to_pylist()
    tokens: dict[str, list[list[int]]] = {}
    for field, column in COLUMNS.items():
        texts = [clean(field, value) for value in table.column(column).to_pylist()]
        encoded = tokenizer.encode_batch(texts, add_special_tokens=False)
        tokens[field] = [list(item.ids[:MAX_LEN]) for item in encoded]
    return {
        product_id: ProductTokens({field: tokens[field][row] for field in FIELDS})
        for row, product_id in enumerate(product_ids)
    }


def load_relevance_model(
    model_dir: Path, products_path: Path, device: str, batch_size: int, runtime: str = "onnx"
) -> RelevanceModel:
    """The tokenizer and the onnx file from model_dir, the product fields from products_path."""
    tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
    # the layout in libs.relevance.text hard codes these two ids, another vocabulary stops here
    if tokenizer.token_to_id("[CLS]") != CLS_ID or tokenizer.token_to_id("[SEP]") != SEP_ID:
        raise ValueError("the tokenizer's [CLS] or [SEP] id is not the one the input layout uses")
    session: Any
    if runtime == "torch_fp16":
        # the gpu runtime (see torch_runtime.py for why); PyTorch is only in the gpu image
        from services.relevance.torch_runtime import TorchFp16Session

        session = TorchFp16Session(model_dir)
    else:
        # the cuda provider when asked for; onnx runtime falls back to the cpu one by itself when
        # the gpu is missing, so the service checks which one it really got
        providers = (
            ["CUDAExecutionProvider", "CPUExecutionProvider"]
            if device == "cuda"
            else ["CPUExecutionProvider"]
        )
        session = ort.InferenceSession(str(model_dir / "model.onnx"), providers=providers)
        if device == "cuda" and session.get_providers()[0] != "CUDAExecutionProvider":
            raise RuntimeError("the gpu was asked for but onnx runtime runs on the cpu")
    return RelevanceModel(session, tokenizer, read_products(products_path, tokenizer), batch_size)
