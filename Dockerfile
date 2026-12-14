# syntax=docker/dockerfile:1
FROM python:3.13.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace

# Copy repository files (excluding .venv, data/, reproduction_runs/, .git via .dockerignore)
COPY . /workspace

# Install SALT, pinned reproduction tools (LibCST 1.8.6, Jedi 0.20.0, Pyrefly 1.0.0),
# pytest, and the bundled Aider fork in editable mode.
RUN python -m pip install --no-cache-dir -c reproduce/constraints-py313.txt \
        -e '.[reproduce,dev]' -e ./vendor \
    && python -m pip check \
    && python -c "import aider; from aider.coders.type_annotation_coder import TypeAnnotationCoder; print(aider.__file__)"

# Default command runs the self-contained ~20s Kick-the-Tires verification
# (environment check, Paper Fig. 1 static/prioritization/context/dry-run/eval,
# and archived RQ1-RQ3 checksum verification).
CMD ["python", "scripts/kick_the_tires.py"]
