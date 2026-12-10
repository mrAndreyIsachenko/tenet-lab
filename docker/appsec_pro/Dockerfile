FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    TENET_AUDIT_API_BASE="http://tenet-model:8080/v1" \
    TENET_AUDIT_MODEL="tenet-appsec-pro" \
    TENET_SANDBOX_FALLBACK_PYTHON="/opt/tenet-sandbox-venv/bin/python"

RUN useradd --create-home --shell /bin/bash tenet
WORKDIR /opt/tenet-appsec

COPY pyproject.toml README.md LICENSE ./
COPY src ./src

# Zero-torch lightweight install (<50 MB footprint)
RUN pip install --no-deps . && pip install "rich>=13.7.0,<15.0.0" "pyyaml>=6.0.2,<7.0.0"

# Battery-included sandbox interpreter (pytest + web frameworks) used for repo verification.
RUN python -m venv /opt/tenet-sandbox-venv \
    && /opt/tenet-sandbox-venv/bin/pip install --no-cache-dir \
        pytest fastapi pydantic starlette httpx requests sqlalchemy pyyaml jinja2 aiohttp mcp

# Air-gapped Node.js 22 runtime so TypeScript `node --test` reproducers can run offline.
COPY --from=node:22-bookworm-slim /usr/local/bin/node /usr/local/bin/node

USER tenet
WORKDIR /workspace

ENTRYPOINT ["tenet", "audit"]
CMD ["/workspace", "--out-dir", "/out", "--sarif-out", "/out/audit_report.sarif.json"]
