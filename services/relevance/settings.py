from typing import Literal

from pydantic import PositiveFloat, PositiveInt
from pydantic_settings import SettingsConfigDict

from libs.settings import HealthSettings


# fallbacks for when an environment variable is missing; the numbers about batches, time and
# concurrency are guesses until the aws benchmark measures them on the gpu
class RelevanceSettings(HealthSettings):
    model_config = SettingsConfigDict(env_prefix="RELEVANCE_", env_file=None)

    host: str = "127.0.0.1"
    port: PositiveInt = 8020
    max_body_bytes: PositiveInt = 64 * 1024
    # the folder with model.onnx and tokenizer.json, and the parquet file with the product fields
    # (ESCI products, licensed data, never in the repo)
    model_dir: str = "models/deberta-v3-base-esci"
    products_path: str = "data/relevance/products.parquet"
    # cuda on the gpu box, cpu on a laptop (slow, for correctness only)
    device: Literal["cuda", "cpu"] = "cuda"
    # onnx (fp32, any device) or torch_fp16 (the gpu box: 3x faster on the T4, same top 10; it
    # needs model.pt and config.json in model_dir and PyTorch, which only the gpu image has)
    runtime: Literal["onnx", "torch_fp16"] = "onnx"
    # pairs per model call; a guess until the aws benchmark
    batch_size: PositiveInt = 64
    # the most products one request may ask about; search sends 200
    max_products: PositiveInt = 300
    # requests inside the model at once, running or queued; a full house answers 503 at once.
    # one gpu runs one call at a time (about 82 ms for 30 products), so 4 is one running and
    # three waiting, about 330 ms for the last one. aws load test 2026-12-08: at 4 users every
    # search was reranked; with 2, only 22% were
    max_inflight: PositiveInt = 4
    # the whole score of one request, queue wait included, then 503 and the caller falls back
    timeout_s: PositiveFloat = 1.0
    # loading the model and the product fields may take this long, then the process stops
    start_timeout_s: PositiveFloat = 600.0
