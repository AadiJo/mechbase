FROM python:3.12-slim

WORKDIR /app
COPY pyproject.toml README.md ./
RUN pip install --no-cache-dir -e .

COPY app ./app
COPY catalog ./catalog
COPY tests ./tests
COPY evals ./evals

EXPOSE 8000
