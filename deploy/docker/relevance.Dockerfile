# The relevance service on the gpu: DeBERTa as onnx on the cuda execution provider. CUDA 12 and cuDNN 9
# come from the base image, onnxruntime-gpu replaces the cpu onnxruntime the lock file brings.
FROM nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04
COPY --from=ghcr.io/astral-sh/uv:0.12.24 /uv /usr/local/bin/uv
WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PROJECT_ENVIRONMENT=/app/.venv \
    UV_PYTHON_INSTALL_DIR=/opt/python PATH=/app/.venv/bin:$PATH PYTHONPATH=/app
RUN uv python install 3.12
COPY pyproject.toml uv.lock ./
# only the dependencies are installed, the code runs from /app (the service needs no wheel of the project)
RUN uv sync --frozen --no-dev --no-install-project --python 3.12 \
    && uv pip uninstall --python /app/.venv onnxruntime \
    && uv pip install --python /app/.venv onnxruntime-gpu==1.22.0     && uv pip install --python /app/.venv torch==2.5.1 --index-url https://download.pytorch.org/whl/cu124     && uv pip install --python /app/.venv transformers==4.46.3 sentencepiece protobuf
COPY libs libs
COPY services services
RUN useradd --uid 10001 --no-create-home app
USER 10001
# the model folder and the product fields are mounted, not baked: licensed data never goes in an image
CMD ["python", "-m", "services.relevance.main"]
