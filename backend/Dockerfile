# One image for the API, the worker and the janitor (compose.yaml picks the command). CPU-only: torch comes from
# PyTorch's CPU index on Linux (pyproject.toml), and the layout and TableFormer weights are fetched at build time,
# so containers start without network access to Hugging Face.
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    HF_HOME=/opt/hf \
    LEXER_STUDIO_DEVICE=cpu \
    LEXER_STUDIO_STORAGE_DIR=/data/storage \
    LEXER_STUDIO_DELETION_LEDGER=/data/ledger/deletions.jsonl \
    LEXER_STUDIO_WRITER_LOCKS=/data/writer-locks \
    PATH=/app/.venv/bin:$PATH

# Tesseract only detects page orientation (OSD); OCR itself is RapidOCR, whose models ship in its wheel (SPEC §4).
# procps provides `ps`, which lexer_studio.procs uses to identify converter processes by pid and start time.
# openssh-client: the models-supervisor reaches the model pod and runs its tunnel over ssh (docs/model-server.md §5).
RUN apt-get update \
 && apt-get install -y --no-install-recommends tesseract-ocr procps openssh-client \
 && rm -rf /var/lib/apt/lists/* \
 && useradd --system --uid 10001 --create-home app \
 && mkdir -p /opt/hf /data/storage /data/ledger /data/writer-locks \
 && chown -R app:app /opt/hf /data

COPY --from=ghcr.io/astral-sh/uv:0.13.5 /uv /usr/local/bin/uv

WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv uv sync --locked --no-dev --no-install-project
COPY lexer_studio ./lexer_studio
RUN --mount=type=cache,target=/root/.cache/uv uv sync --locked --no-dev

# bench.py and the generated fixtures, for scripts/measure_host.py on the worker host.
COPY tools ./tools
COPY tests/fixtures/generated ./tests/fixtures/generated

USER app
# First parses download the models into HF_HOME (a scanned page's, the orientation model's, the formula model's);
# they also prove the image can parse before it ships.
RUN python tools/bench.py --device cpu tests/fixtures/generated/digital.pdf tests/fixtures/generated/scanned.pdf
RUN python -m lexer_studio.parse.figure_classifier
ENV HF_HUB_OFFLINE=1

CMD ["lexer-studio", "api", "--host", "0.0.0.0", "--port", "8000"]
