# Tamil AI server image.  NOTE: not built or run by the author (no Docker daemon was available);
# test it before relying on it.  CPU-only PyTorch keeps the image small; for GPUs, start from an
# NVIDIA CUDA runtime image and install a matching CUDA build of torch instead.
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app

RUN pip install torch --index-url https://download.pytorch.org/whl/cpu

COPY pyproject.toml README.md ./
COPY tamil_ai ./tamil_ai
RUN pip install ".[serve,vision]"

RUN useradd --system --uid 10001 --no-create-home tamil
USER 10001

EXPOSE 8000
ENTRYPOINT ["tamil-ai"]
# Mount a model directory at /model.  Set TAMIL_AI_API_KEY when binding to 0.0.0.0.
CMD ["serve", "--model", "/model", "--host", "0.0.0.0", "--port", "8000"]
