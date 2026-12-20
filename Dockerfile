FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install ".[app]"

COPY configs ./configs
COPY scripts ./scripts

EXPOSE 12000

# Train on synthetic phantoms at build time so the image is self-contained.
# Pass a real checkpoint with `-v $PWD/artifacts:/app/artifacts` to skip this.
RUN python -m knee_mri demo --workdir /app/artifacts/demo --quick --studies 80

CMD ["python", "-m", "knee_mri", "serve", \
     "--checkpoint", "artifacts/demo/runs/best.pt", \
     "--cache", "artifacts/demo/data/cache", \
     "--data", "artifacts/demo/data/synthetic", \
     "--host", "0.0.0.0", "--port", "12000"]
