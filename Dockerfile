# Multi-stage build: Node builds the React frontend, Python runs the engine
# and serves the built static files. One image, one process, one port —
# matches how `python server.py` already works locally.

# ---- stage 1: build the frontend ----
FROM node:20-slim AS frontend
WORKDIR /app/frontend
COPY token_optimizer/frontend/package.json token_optimizer/frontend/package-lock.json ./
RUN npm ci
COPY token_optimizer/frontend/ ./
RUN npm run build

# ---- stage 2: the engine + built frontend ----
FROM python:3.11-slim
WORKDIR /app

COPY token_optimizer/requirements.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

COPY token_optimizer/ ./
COPY --from=frontend /app/frontend/dist ./frontend/dist

RUN useradd --create-home --uid 10001 appuser \
    && chown -R appuser:appuser /app

USER appuser

ENV HOST=0.0.0.0
ENV PORT=8000
EXPOSE 8000

CMD ["python", "server.py"]
