FROM python:3.12-slim

WORKDIR /app

# System deps for lxml / sentence-transformers' torch wheel.
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Pre-download the embedding model at build time so the container has no
# runtime dependency on internet access for it, and the first Step 5/8 run
# isn't slowed down by a cold download.
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')"

COPY content_gap_pipeline/ ./content_gap_pipeline/
COPY webapp/ ./webapp/
COPY brands.yaml .

# All API keys and brand-agnostic pipeline settings come from environment
# variables at `docker run` time (-e / --env-file) - no secrets baked into
# the image. data/ holds per-job working directories; mount it as a volume
# to keep job outputs after the container exits.
VOLUME ["/app/data"]

EXPOSE 8000

CMD ["uvicorn", "webapp.main:app", "--host", "0.0.0.0", "--port", "8000"]
