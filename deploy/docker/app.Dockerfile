# The cpu services (query, rag) in one image; the command picks the service. Dependencies first, in a
# layer of their own, so a code change rebuilds only the last layers.
FROM python:3.12-slim
COPY --from=ghcr.io/astral-sh/uv:0.12.24 /uv /usr/local/bin/uv
WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PROJECT_ENVIRONMENT=/app/.venv \
    FASTEMBED_CACHE_PATH=/app/fastembed-cache PATH=/app/.venv/bin:$PATH PYTHONPATH=/app
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project
# only the dependencies are installed, the code runs from /app (the services need no wheel of the project)
COPY libs libs
COPY services services
# the bm25 tokenizer files are baked in, so a container starts without the internet; the dense model
# is a mounted folder (the fine tuned retriever, not in the image)
RUN python -c "from fastembed import SparseTextEmbedding; SparseTextEmbedding('Qdrant/bm25')"
# not root
RUN useradd --uid 10001 --no-create-home app && chown -R app /app/fastembed-cache
USER 10001
CMD ["python", "-m", "services.query.main"]
